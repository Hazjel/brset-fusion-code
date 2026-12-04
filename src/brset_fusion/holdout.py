"""Final holdout: the one evaluation on the locked test split, for the final model list (Q0 per image, F1 per
patient; frozen stage4.backbone) and the secondary comparators that were fixed before the test split was opened.

    python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # primary analysis
    python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_all_full.yaml        # second analysis

ONCE per patient group. What the lock guarantees: before holdout_lock.json is written, no test-split value is used
and no test image, embedding or prediction is read or made. It does not say that no byte of a test row was read: the
label file is shared by all splits, so it is read whole and the rows of test-split patients are dropped right after
reading, unused, as in every stage since the split (run._with_split with a split filter).

The order of main() is the protocol:

1. mutex: one holdout process per run folder, from the first check to the last write. finish: if the reports of the
   last attempt are complete and only the lock still says `started`, the lock is finalised and nothing else is done.
   prior_attempts: stops when the test split of this run was evaluated before (a completed holdout_lock.json,
   fm_holdout.json of `probe --stage holdout`, metrics.json of `run --stage eval`).
2. Development rows only (train + val_a + val_b, loaded as probe's default stage loads them). load_selections stops
   unless stage4_selection.json lists K1 = Q0 and K2 = F1 and was made with this config, split.csv and development
   data, and preproc_selection.json selected crop. recheck: a dry run of the extraction on train images.
3. First attempt: fit_models, on development rows only. Every model is fitted on train; Q0 with the tuning of stage 4
   (stage4.search), RETFound-Green with the stage-3 probe (probe.fit_probe), the CNN with the cnn_cv recipe (one
   network per learning rate of cnn_cv.lrs, early stopping and the choice of the learning rate on the val_a AUROC).
   Thresholds: Youden on val_b, per image for the image models and per patient for F0 / F1. freeze writes all of it to
   run_dir/holdout/frozen.joblib. A later attempt fits nothing: thaw takes that snapshot as it is, and stops when the
   selections, the split, the development data, the model list or the CNN recipe differ from it.
4. verify: the frozen models are applied to val_b the way they are applied to the test split and must give the
   stored val_b probabilities; the chosen CNN checkpoint (sha256 frozen) is loaded here and kept for the test rows.
   rehearse: evaluation, plots and both report files once on val_b, thrown away.
5. save_lock writes holdout_lock.json (new_lock: attempt id, UTC time, git commit, input hashes, model list, the
   hyperparameters, thresholds and snapshot hash). A first run creates the file. After a failed run,
   --resume-after-failure records a further attempt; a completed lock is never overwritten.
6. open_test: only now the test rows are kept (run._with_split without a split filter), their embeddings extracted
   and the frozen models applied. evaluate_test: metrics, paired comparisons, subgroups of the primary model.
   final_holdout.json is written last; the lock is then set to `completed` (finish repeats that step after a crash).

Writes final_holdout.json / .md, roc.png, calibration.png and holdout_lock.json next to the other reports, which are
read at most and never written. Aggregates and hashes only. Per-image output (snapshot, CNN checkpoints,
probabilities) stays in run_dir/holdout/. Everything is descriptive: nothing here selects a model."""
import argparse
import hashlib
import json
import os
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from filelock import FileLock, Timeout  # installed with torch
from sklearn.metrics import roc_curve

from . import cnn_cv, probe, stage4
from .config import load_config
from .embed import extract
from .evaluate import age_band, metrics, paired_bootstrap_delta, subgroup_table, youden
from .preproc import VARIANTS, cache_counts
from .probe import DEV, check_split
from .report import plt
from .run import SPLITS, _counts, _with_split, disclosure_gate
from .stage4 import _agg, _d, _show
from .train import device_of

LOCK = "holdout_lock.json"
OWN = ("final_holdout.json", "final_holdout.md", "roc.png", "calibration.png")
# reports of the two older commands that evaluate the test split
EARLIER = {"fm_holdout.json": "python -m brset_fusion.probe ... --stage holdout",
           "metrics.json": "python -m brset_fusion.run ... --stage eval"}
RFG = "retfound_green"
FUSION = {"F1": ("Q0", "mean"), "F0": ("Q0", "max"), "F1-CNN": ("CNN", "mean")}  # patient score <- image model, how
PAIRS = (("F1", "F0"), (RFG, "Q0"), ("CNN", "Q0"), ("F1-CNN", "F1"))  # a - b on the same images or patients
RECHECK_N, RECHECK_MIN_COS = 32, 0.999
FROZEN, MUTEX, PID = "frozen.joblib", "holdout.mutex", "holdout.pid"  # in run_dir/holdout, local only
# largest difference allowed between the val_b probabilities a frozen model gives now and the stored ones
ATOL, ATOL_CNN = 1e-6, 1e-3
UNUSED = "No test-split value was used, and no test image, embedding or prediction was read or made."
SHARED = ("The label file is shared by all splits: it is read whole and the rows of test-split patients are dropped "
          "right after reading, unused, as in every stage since the split.")
LOCK_NOTE = ("Written before any test-split value was used and before any test image, embedding or prediction was read "
             f"or made. {SHARED} From the first attempt on, the test split of this run counts as used: the command "
             "refuses to run again, and after a failed run only --resume-after-failure continues, with the models and "
             "thresholds frozen before the first attempt, as a further attempt listed here. This file is committed, so "
             "every attempt is in the git history.")
DEVIATION = ("{} Continuing would be a protocol deviation, not a resume: after the test split was opened, the run may "
             "only be finished with what was frozen before it. Restore the state of the first attempt. " + UNUSED)
NOTES = [
    "Every model is fitted on the train split only. val_a is used by the CNN alone (early stopping and the choice of "
    "the learning rate); val_b gives the decision threshold of every model (Youden; per image for the image models, "
    "per patient for F0 / F1 / F1-CNN). The models, hyperparameters and thresholds were frozen before the lock and "
    "are listed in it; a resumed attempt reuses them unchanged.",
    "Before the lock no test-split value is used, and no test image, embedding or prediction is read or made. " + SHARED,
    "Secondary rows and the paired comparisons are descriptive. They were listed before the test split was opened and "
    "are not used to choose anything.",
    "AUROC CI: 95% percentile interval of the patient bootstrap (whole patients resampled; per patient every patient "
    "is one unit). Sensitivity, specificity, PPV and NPV are taken at the val_b threshold; sensitivity at 90% "
    "specificity is read off the test ROC curve and uses no threshold from val_b.",
    "Calibration (Brier, ECE): Q0 may be fitted with balanced class weights (see the hyperparameters), and the CNN "
    "uses class-weighted BCE; both shift probabilities upward. F0 / F1 are aggregates of image probabilities scored "
    "against the patient label (referable when any image is), for which they were not calibrated. AUROC does not "
    "depend on any of this.",
    "The CNN is one network (one training seed), trained for the diabetes cohort only (computing time).",
    "Patient subgroups use the patient's first recorded camera, age and sex.",
    "The diabetes and the all-patients run have separate patient splits, each made on its own cohort, so a patient in "
    "the test split of one run can be in the development split of the other. Within a run no test-split patient was "
    "used before this evaluation. The two reports are therefore not independent of each other, and decisions that "
    "drew on both development sets (the supervisor's choice of the backbone followed both stage-3 CV reports) were "
    "not blind to those patients.",
]


def model_list(cfg) -> list[dict]:
    """The models of this run and their roles. Fixed before the test split is opened; it goes into the lock."""
    b = cfg["stage4"]["backbone"]
    cnn = [{"name": "CNN", "role": "secondary", "unit": "image",
            "what": "EfficientNet-B0, ImageNet weights, every layer fine-tuned on train (recipe of cnn_cv; early "
                    "stopping and the learning rate on val_a)"},
           {"name": "F1-CNN", "role": "secondary", "unit": "patient",
            "what": "mean of the patient's CNN image probabilities"}]
    return [{"name": "Q0", "role": "primary", "unit": "image",
             "what": f"frozen `{b}` embedding + logistic regression, tuned with the stage-4 procedure (C and "
                     "class_weight by grouped inner CV on train)"},
            {"name": "F1", "role": "primary", "unit": "patient", "what": "mean of the patient's Q0 image probabilities"},
            {"name": "F0", "role": "secondary", "unit": "patient",
             "what": "max of the patient's Q0 image probabilities (baseline of K2)"},
            {"name": RFG, "role": "secondary", "unit": "image",
             "what": "frozen RETFound-Green embedding + the stage-3 probe (C by grouped inner CV on train)"},
            *(cnn if cfg["cohort"] == "diabetes" else [])]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def _write(f: Path, text: str):
    """Replaces f in one step, so a crash leaves the old file or the new one, never a part of it."""
    tmp = f.with_name(f.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, f)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def mutex(work: Path):
    """One holdout process per run folder, from the first check to the last write. The operating system holds the
    file lock for the life of the process: a live run always blocks a second one, and a killed run never does. Yields
    the PID that a killed earlier run left behind, or None."""
    lock, pid = FileLock(work / MUTEX), work / PID
    try:
        lock.acquire(timeout=0)
    except Timeout:
        owner = pid.read_text().strip() if pid.exists() else "unknown"
        raise SystemExit(f"{work / MUTEX} is held: another holdout run of this folder is running (PID {owner}). Wait "
                         "for it to finish; --resume-after-failure applies only when no run is alive. Nothing was "
                         "read by this run.") from None
    try:
        stale = pid.read_text().strip() if pid.exists() else None  # its owner died without removing it
        pid.write_text(str(os.getpid()))
        yield stale
    finally:
        pid.unlink(missing_ok=True)
        lock.release()


def reports_of(out: Path, attempt: dict) -> dict | None:
    """final_holdout.json, if the reports of this attempt are complete: it is written last, in one step, and names the
    attempt as completed; the other three files exist and the .md carries the attempt id. Otherwise None."""
    try:
        res = json.loads((out / "final_holdout.json").read_text())
        done = res["lock"]["attempts"][-1]
        md = (out / "final_holdout.md").read_text(encoding="utf-8")
    except (OSError, ValueError, KeyError, IndexError):
        return None
    complete = (done.get("id") == attempt["id"] and done["status"] == "completed" and attempt["id"] in md
                and all((out / n).is_file() for n in OWN))
    return res if complete else None


def finish(out: Path) -> bool:
    """Crash recovery of the last step. When the reports of the last attempt are complete and the lock still lists it
    as open (the process died, or the lock could not be replaced, after the reports were written), the lock gets the
    completed status of those reports. No inference or evaluation is run again. True when that was done."""
    f = out / LOCK
    if not f.exists():
        return False
    last = json.loads(f.read_text())["attempts"][-1]
    res = None if last["status"] == "completed" else reports_of(out, last)
    if not res:
        return False
    save_lock(out, res["lock"])
    print(f"{f}: the reports of attempt {last['attempt']} were complete and the lock still listed it as "
          f"`{last['status']}`. The lock now says completed, as the reports do. Nothing was read or evaluated again.")
    return True


def prior_attempts(out: Path, resume: bool, stale: str | None = None) -> tuple[list[dict], dict | None]:
    """The attempts already in the lock ([] for a first run) and, for a resumed run, the record of the recovery.
    Exits unless this run may open the test split. Called with the mutex held, so the lock is read after any other
    run has ended. Reads report files of this folder only."""
    for name, cmd in EARLIER.items():
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists: the test split of this run was already evaluated by `{cmd}`, so "
                             "the final holdout would not be its first use. Nothing was read. This command does not "
                             "run in a folder with an earlier test-split report.")
    f = out / LOCK
    if not f.exists():
        if resume:
            raise SystemExit(f"--resume-after-failure was given, but {f} does not exist: no holdout run has opened "
                             "the test split here, so there is nothing to resume. Run the command without the flag.")
        left = [n for n in OWN if (out / n).exists()]
        if left:
            raise SystemExit(f"{out} holds {', '.join(left)} but no {LOCK}: these files may come from an earlier "
                             "test-split evaluation, and they would be overwritten. Nothing was read.")
        return [], None
    attempts = json.loads(f.read_text())["attempts"]
    last = attempts[-1]
    if last["status"] == "completed":
        raise SystemExit(f"{f}: the final holdout of this run was completed on {last['finished_utc']} (attempt "
                         f"{last['attempt']}). The test split is evaluated once; nothing was read."
                         + (" --resume-after-failure applies only after a failed run." if resume else ""))
    if not resume:
        raise SystemExit(f"{f}: attempt {last['attempt']} started on {last['started_utc']} and did not finish (status "
                         f"`{last['status']}`), so the test split may have been read. Nothing was read now. To run "
                         "again, add --resume-after-failure: the new run is recorded as a further attempt in the lock "
                         "and in the report.")
    # Crash recovery: the mutex is held by this process, so no run that wrote `started` is still alive.
    recovery = {"of_attempt": last["attempt"], "status_found": last["status"],
                "mutex": "no live holdout process held the mutex of this run folder"
                         + (f"; a killed run (PID {stale}) had left it behind" if stale else "")}
    return [{**a, "status": "interrupted"} if a["status"] == "started" else a for a in attempts], recovery


def _selection(f: Path, now: dict, command: str) -> dict:
    """The selection file f, if every key of `now` has that value in it. Otherwise exits and names what differs."""
    again = f"run `{command}` with this --config/--preset first"
    if not f.exists():
        raise SystemExit(f"{f} not found: the final model list is fixed before the test split is opened; {again}. "
                         + UNUSED)
    sel = json.loads(f.read_text())
    for key, value in now.items():
        if sel.get(key) != value:
            inner = [k for k in value if (sel.get(key) or {}).get(k) != value[k]] if isinstance(value, dict) else []
            raise SystemExit(f"{f} was made with a different {key}" + (f" (differs in: {', '.join(inner)})" if inner else "")
                             + ": the config, split.csv or the development data (rows, labels, quality labels, eyes, "
                             "image folder or extension, fp16/fp32) changed since the selection. Restore them, or "
                             f"{again}. {UNUSED}")
    return sel


def load_selections(cfg, rows, Q, eye) -> dict:
    """What the holdout must follow: the final model list of stage 4 and the preprocessing check. Exits unless they
    belong to this config, split.csv and development data and name the models this command evaluates. Uses no
    test-split row: the hashes are made of the development rows only."""
    out, split = probe._out(cfg), probe._split_hash(cfg)
    s4 = _selection(out / "stage4_selection.json",
                    {"config": stage4.selection_inputs(cfg), "config_hash": stage4.config_hash(cfg),
                     "split_sha256": split, "dev_inputs": stage4.dev_inputs(rows, Q, eye, cfg)},
                    "python -m brset_fusion.stage4")
    pre = _selection(out / "preproc_selection.json", {"split_sha256": split, "dev_inputs": probe.dev_inputs(rows, cfg)},
                     "python -m brset_fusion.preproc")
    final = {m["contribution"]: m["variant"] for m in s4["final_models"]}
    if final != {"K1": "Q0", "K2": "F1"}:
        raise SystemExit(f"stage4_selection.json lists {final} as the final models; this command evaluates K1 = Q0 and "
                         f"K2 = F1 only. {UNUSED}")
    if pre["selected"] != "crop" or s4["backbone"] != VARIANTS["crop"]:
        raise SystemExit(f"preproc_selection.json selected `{pre['selected']}` and stage 4 ran on `{s4['backbone']}`; "
                         f"this command evaluates the crop input (`{VARIANTS['crop']}`) only. {UNUSED}")
    names = ("stage4_selection.json", "preproc_selection.json", "fm_selection.json")
    files = {n: _sha(out / n) for n in names if (out / n).exists()}
    stage3 = json.loads((out / "fm_selection.json").read_text())["selected"] if "fm_selection.json" in files else None
    return {"stage4": s4, "preproc": pre, "stage3_selected": stage3, "files_sha256": files}


def patient_scores(p: dict, pid) -> dict:
    """F1 / F0 / F1-CNN from the image probabilities p: one score per patient 0..n-1 (pid: patient index per image)."""
    return {name: _agg(p[src], pid, how) for name, (src, how) in FUSION.items() if src in p}


def _patients(g) -> np.ndarray:
    """Patient index 0..n-1 of every row, in np.unique order."""
    return np.unique(np.asarray(g), return_inverse=True)[1]


def fit_models(rows, emb, cfg, work: Path) -> dict:
    """Everything that is fixed before the lock, on a first attempt. rows: the development rows only; emb: backbone ->
    their embeddings. Every model is fitted on train; the CNN also uses val_a (early stopping, learning rate); the
    thresholds are Youden on val_b. work: run_dir/holdout, an existing folder (CNN checkpoints and val_b
    probabilities, local only)."""
    e, seed, name = cfg["eval"], cfg["split"]["seed"], cfg["stage4"]["backbone"]
    sp, y, g = (rows[c].to_numpy() for c in ("split", "y", "patient_id"))
    tr, va, vb = (np.flatnonzero(sp == s) for s in DEV)
    stage4._guard(g[tr], g[np.r_[va, vb]])
    t0 = time.perf_counter()
    q0 = stage4.search(emb[name][tr], y[tr], g[tr], cfg)  # the tuning of stage4.fit; refitted on all train rows
    rfg = probe.fit_probe(emb[RFG][tr], y[tr], g[tr], cfg["fm"], seed)
    fitted = {"Q0": (q0, name), RFG: (rfg, RFG)}  # model, the backbone whose embeddings it takes
    p = {n: m.predict_proba(emb[b][vb])[:, 1] for n, (m, b) in fitted.items()}
    chosen = {"Q0": {k.split("__")[1]: v for k, v in q0.best_params_.items()},
              RFG: {"C": float(np.ravel(rfg[-1].C_)[0])}}
    print(f"Q0 and {RFG} fitted on train in {time.perf_counter() - t0:.0f} s", flush=True)
    cnn = None
    if cfg["cohort"] == "diabetes":
        if cfg["fm"]["export"]:  # its AUROC is reported per learning rate
            disclosure_gate(y[va], e["min_cell"], "val_a")
        print("CNN: one network per learning rate, fitted on train, early stopping on val_a (cnn_cv.run_fold; its "
              "messages and files call this single fit `fold 1` / fold0)", flush=True)
        r = cnn_cv.run_fold(0, rows, tr, va, vb, cfg, work)  # resumable; val_b is predicted by the chosen network
        best = max(range(len(r["inner_auroc"])), key=lambda j: r["inner_auroc"][j])  # run_fold's choice
        p["CNN"], ckpt = np.asarray(r["p"]), work / f"fold0_lr{best}.pt"
        if not ckpt.is_file():  # run_fold read a finished fold back and does not open its checkpoints
            raise SystemExit(f"{ckpt} is missing, but {work / 'fold0.json'} lists the CNN as trained. Delete "
                             f"{work / 'fold0.json'} to train it again. {UNUSED}")
        # key: cnn_cv.fold_key, everything the network depends on (recipe, device, rows); local paths, never reported
        cnn = {"ckpt": ckpt, "sha256": _sha(ckpt), "key": r["key"], "lrs": cfg["cnn_cv"]["lrs"],
               **{k: r[k] for k in ("lr", "inner_auroc", "epochs", "seconds", "peak_gpu_mb")}}
        chosen["CNN"] = {"lr": r["lr"], "val_a_auroc": r["inner_auroc"], "epochs": r["epochs"]}
    pid = _patients(g[vb])
    thr = {n: youden(y[vb], s) for n, s in p.items()}
    thr.update({n: youden(stage4.patient_labels(y[vb], pid, pid.max() + 1), s) for n, s in patient_scores(p, pid).items()})
    return {"fitted": fitted, "cnn": cnn, "val_b": p, "thresholds": thr, "chosen": chosen}


def freeze(fixed: dict, inputs: dict, cfg, work: Path) -> dict:
    """Writes the snapshot of a first attempt, before its lock: the selection, split and development hashes
    (`inputs`), the model list, the fitted Q0 and RETFound-Green models with their hyperparameters, the val_b
    probabilities and thresholds, and the CNN recipe (cnn_cv.fold_key) with the chosen checkpoint and its sha256.
    Local only (run_dir/holdout). Returns `fixed` with the sha256 of the snapshot, which goes into the lock."""
    snap = {"inputs": inputs, "models": model_list(cfg),
            **{k: fixed[k] for k in ("fitted", "val_b", "thresholds", "chosen")},
            "cnn": fixed["cnn"] and {**fixed["cnn"], "ckpt": fixed["cnn"]["ckpt"].name}}
    tmp = work / (FROZEN + ".tmp")
    joblib.dump(snap, tmp)
    os.replace(tmp, work / FROZEN)
    return {**fixed, "snapshot_sha256": _sha(work / FROZEN)}


def thaw(earlier: list, inputs: dict, rows, cfg, work: Path) -> dict:
    """What a resumed attempt runs with: the snapshot of the first attempt, as it is. Nothing is fitted again. Exits
    when the snapshot is not the file the lock recorded, or when the selections, split.csv, the development data, the
    model list or the CNN recipe of this run differ from it."""
    f = work / FROZEN
    if not f.is_file() or {_sha(f)} != {a["fixed_before_test"].get("snapshot_sha256") for a in earlier}:
        raise SystemExit(DEVIATION.format(f"{f} is missing or is not the snapshot recorded in {LOCK} (sha256)."))
    snap = joblib.load(f)
    parts = tuple(np.flatnonzero(rows["split"].to_numpy() == s) for s in DEV)
    now = {"inputs": inputs, "models": model_list(cfg), "cnn": snap["cnn"] and cnn_cv.fold_key(0, rows, parts, cfg)}
    was = {"inputs": snap["inputs"], "models": snap["models"], "cnn": snap["cnn"] and snap["cnn"]["key"]}
    changed = []
    for k in now:
        if now[k] != was[k]:
            both = isinstance(now[k], dict) and isinstance(was[k], dict)
            inner = sorted(i for i in {*now[k], *was[k]} if now[k].get(i) != was[k].get(i)) if both else []
            changed.append(k + (f" ({', '.join(inner)})" if inner else ""))
    if changed:
        raise SystemExit(DEVIATION.format(f"This run differs from the snapshot frozen before attempt 1 in: "
                                          f"{'; '.join(changed)}."))
    print(f"resumed: models, hyperparameters and thresholds are those of {f} (frozen before attempt 1); nothing is "
          "fitted again", flush=True)
    return {**{k: snap[k] for k in ("fitted", "val_b", "thresholds", "chosen")}, "snapshot_sha256": _sha(f),
            "cnn": snap["cnn"] and {**snap["cnn"], "ckpt": work / snap["cnn"]["ckpt"]}}


def verify(fixed: dict, rows, E: dict, cfg) -> tuple[object, dict]:
    """Before the lock: the frozen models, applied to val_b the way they are applied to the test split, must give the
    stored val_b probabilities, the ones the thresholds come from. The chosen CNN checkpoint must be the file whose
    sha256 was frozen; it is loaded here, once, and the loaded network is the one that predicts the test rows. A
    missing or damaged checkpoint therefore stops the run before the lock. E: backbone -> development embeddings.
    Returns the network (None without a CNN) and the largest absolute difference per model."""
    vb = (rows["split"] == "val_b").to_numpy()
    p = {n: m.predict_proba(E[b][vb])[:, 1] for n, (m, b) in fixed["fitted"].items()}
    net, c = None, fixed["cnn"]
    if c:
        if not c["ckpt"].is_file() or _sha(c["ckpt"]) != c["sha256"]:
            raise SystemExit(f"{c['ckpt']} is missing or is not the checkpoint that was frozen (sha256 "
                             f"{c['sha256'][:12]}). {UNUSED}")
        net = cnn_cv.load_net(cfg, c["ckpt"])
        p["CNN"] = cnn_cv.predict_net(net, rows[vb], cfg)
    diff = {n: float(np.abs(np.asarray(s, float) - np.asarray(fixed["val_b"][n], float)).max()) for n, s in p.items()}
    bad = {n: d for n, d in diff.items() if not d <= (ATOL_CNN if n == "CNN" else ATOL)}
    if bad:
        raise SystemExit(f"the frozen models no longer give their stored val_b probabilities (largest difference: {bad}; "
                         f"allowed {ATOL}, CNN {ATOL_CNN}): the embeddings, the checkpoint or the software changed, so "
                         f"the val_b thresholds would not fit the test predictions. {UNUSED}")
    return net, diff


def recheck(name, rows, E, cfg, work: Path) -> float:
    """Dry run of the test-split extraction, on train images: the first RECHECK_N are sent through the backbone again
    (embed.extract into a temporary folder) and compared with the embeddings the models were fitted on. Exits when
    they differ (other weights, library versions or preprocessing than at the time of the cache): the test embeddings
    would not match the training ones. Returns the lowest cosine similarity."""
    idx = np.flatnonzero(rows["split"].to_numpy() == "train")[:RECHECK_N]
    with tempfile.TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as tmp:  # per image: run dir only
        again, _ = extract(name, rows["image_id"].iloc[idx], {**cfg, "paths": {**cfg["paths"], "embed_cache": tmp}})
    a, b = again.astype(float), E[idx].astype(float)
    cos = float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).min())
    if not cos >= RECHECK_MIN_COS:
        raise SystemExit(f"{name}: {len(idx)} train images extracted again differ from their cached embeddings (lowest "
                         f"cosine similarity {cos:.6f}, required {RECHECK_MIN_COS}). The backbone, its weights, a "
                         "library version or the preprocessing changed since the cache was filled, so test embeddings "
                         f"would not match the embeddings the models are fitted on. {UNUSED}")
    return cos


def lock_inputs(sel: dict) -> dict:
    """What the run depends on, as it goes into the lock and into the snapshot: hashes and dates of the selections."""
    s4, pre = sel["stage4"], sel["preproc"]
    return {"stage4_selection": {k: s4[k] for k in ("config_hash", "split_sha256", "dev_inputs", "git_commit",
                                                    "created_utc")},
            "preproc_selection": {k: pre.get(k) for k in ("selected", "backbone", "role", "config_hash", "git_commit",
                                                          "created_utc")},
            "stage3_selected": sel["stage3_selected"], "selection_files_sha256": sel["files_sha256"]}


def new_lock(earlier: list, inputs: dict, fixed: dict, checks: dict, cfg, recovery: dict | None = None) -> dict:
    """The content of holdout_lock.json for this attempt, after the earlier ones: its id, what the run depends on
    (lock_inputs), what was frozen on the development data, the dry runs before the lock (`checks`) and, for a
    resumed run, the recovery. Hashes and aggregates only."""
    attempt = {"attempt": len(earlier) + 1, "id": uuid.uuid4().hex, "status": "started", "started_utc": _now(),
               "git_commit": probe._git_commit(), **({"resumes": recovery} if recovery else {}), "inputs": inputs,
               "fixed_before_test": {"hyperparameters": fixed["chosen"], "thresholds_val_b": fixed["thresholds"],
                                     "snapshot_sha256": fixed["snapshot_sha256"],
                                     "cnn_checkpoint_sha256": fixed["cnn"] and fixed["cnn"]["sha256"], **checks}}
    return {"note": LOCK_NOTE, "cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}",
            "models": model_list(cfg), "attempts": [*earlier, attempt]}


def save_lock(out: Path, lock: dict, new=False):
    """new: the first attempt creates the file and fails if it exists. Otherwise the file is replaced in one step,
    by a further attempt or by the final status of the current one, and only if the lock on disk is still the one
    this run read: its attempts are ours (ids), without the newest at most, and it is not completed. A completed
    lock is never overwritten."""
    text = json.dumps(lock, indent=2)
    if new:
        try:
            with open(out / LOCK, "x", encoding="utf-8") as fh:
                fh.write(text)
        except FileExistsError:
            raise SystemExit(f"{out / LOCK} appeared while this run was fitting its models: another holdout run of "
                             f"this folder got there first. {UNUSED}") from None
        return
    disk, ids = json.loads((out / LOCK).read_text())["attempts"], [a["id"] for a in lock["attempts"]]
    if disk[-1]["status"] == "completed" or [a.get("id") for a in disk] not in (ids, ids[:-1]):
        raise SystemExit(f"{out / LOCK} was completed, or changed by another run, since this run read it. It is not "
                         "overwritten.")
    _write(out / LOCK, text)


def open_test(rows, emb, fixed, net, cfg, work: Path) -> tuple[pd.DataFrame, dict, dict, dict, dict]:
    """The only place the test split is used; called once holdout_lock.json is on disk. Loads all rows as
    run._with_split gives them, extracts the test embeddings and applies the frozen models (net: the CNN that verify
    loaded). Returns the test rows, model -> image probabilities, the extraction facts per backbone, the split checks
    and the split counts."""
    e, full = cfg["eval"], _with_split(cfg)
    if probe.dev_inputs(full, cfg) != probe.dev_inputs(rows, cfg):
        raise SystemExit("split.csv does not match this cohort/config: the full loader gives other development rows "
                         "than the ones the models were fitted on")
    checks = check_split(full, SPLITS)
    test = full[full["split"] == "test"].reset_index(drop=True)
    stage4._guard(rows["patient_id"], test["patient_id"])  # no development patient among the test patients
    y_pat = test.groupby("patient_id")["y"].max()
    if cfg["fm"]["export"]:  # before anything is written: overall test metrics reveal the class sizes
        disclosure_gate(test["y"], e["min_cell"])
        disclosure_gate(y_pat, e["min_cell"], "the test split (patients)")
    te = {b: extract(b, test["image_id"], cfg) for b in emb}
    p = {n: m.predict_proba(te[b][0])[:, 1] for n, (m, b) in fixed["fitted"].items()}
    if fixed["cnn"]:
        p["CNN"] = cnn_cv.predict_net(net, test, cfg).astype(float)  # as the val_b probabilities
    vb = (rows["split"] == "val_b").to_numpy()
    local = pd.concat([rows.loc[vb, ["image_id", "patient_id", "split", "y"]].assign(**fixed["val_b"]),
                       test[["image_id", "patient_id", "split", "y"]].assign(**p)])
    local.to_csv(work / "predictions.csv", index=False)  # per image: run dir only
    return test, p, embedding_facts(emb, te, e["min_cell"]), checks, split_counts(full, "test", e["min_cell"])


def embedding_facts(dev: dict, test: dict, min_cell) -> dict:
    """Per backbone: how many development and test embeddings were reused from the cache / extracted, with
    preproc.cache_counts' small-cell rule. dev, test: backbone -> (embeddings, embed.extract's facts)."""
    keep = ("n_reused", "n_extracted", "extract_seconds", "peak_gpu_mb")
    return {b: {**{k: dev[b][1][k] for k in ("dim", "image_size", "device", "fp16")},
                **{s: cache_counts({k: m[b][1][k] for k in keep}, min_cell)
                   for s, m in (("development", dev), ("test", test))}} for b in dev}


def split_counts(df, evaluated: str, min_cell) -> dict:
    """run._counts per split, and the patients of the evaluated split (referable: any image positive), hidden with
    the same small-cell rule."""
    c = _counts(df, min_cell)
    y_pat = df[df["split"] == evaluated].groupby("patient_id")["y"].max()
    hidden = c[evaluated]["patients"] == "suppressed"
    return {"splits": c, "test_patients": "suppressed" if hidden else len(y_pat),
            "test_patients_referable": "suppressed" if hidden else _show(int(y_pat.sum()), len(y_pat), min_cell)}


def score(y, p, thr, groups, cfg) -> dict:
    """evaluate.metrics at the threshold thr, plus the AUROC CI, PPV, NPV and the sensitivity at 90% specificity."""
    e = cfg["eval"]
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= thr
    # the patient bootstrap of the paired comparisons, against a constant score (AUROC 0.5): same resamples
    _, lo, hi = paired_bootstrap_delta(y, p, np.zeros(len(y)), groups, e["n_bootstrap"], e["bootstrap_seed"])
    return {**metrics(y, p, thr, e["ece_bins"]), "auroc_ci95": [lo + 0.5, hi + 0.5],
            "ppv": float(y[pred].mean()) if pred.any() else None,
            "npv": float(1 - y[~pred].mean()) if (~pred).any() else None,
            "sens_at_spec90": stage4.sens_at_spec(y, p)}


def subgroups(frame, col, thr, min_cell) -> dict:
    """evaluate.subgroup_table (small-cell rule included) for the score column `col` of frame, by sex, age band and
    camera, as evaluate.evaluate groups them."""
    groups = {"sex": frame["female"].map({1.0: "female", 0.0: "male"}).fillna("missing"),
              "age_band": age_band(frame["age"]), "camera": frame["camera"].fillna("missing")}
    return {var: subgroup_table(frame["y"].to_numpy(), frame, {col: [col]}, {col: thr}, g, min_cell)
            for var, g in groups.items()}


def evaluate_test(rows, p: dict, thr: dict, cfg) -> tuple[dict, dict]:
    """rows: the rows to score (the test split) with y, patient_id, camera, age, female; p: image model -> its
    probabilities for those rows; thr: model -> threshold, fixed on val_b. Returns the results and, for the plots,
    unit -> (frame with one score column per model, bootstrap groups)."""
    e = cfg["eval"]
    pid = _patients(rows["patient_id"])
    by = rows.groupby(pid)  # keys 0..n-1: the order of patient_scores
    pat = by[["camera", "age", "female"]].first().assign(y=by["y"].max(), **patient_scores(p, pid))
    units = {"image": (rows.assign(**p), rows["patient_id"].to_numpy()), "patient": (pat, np.arange(len(pat)))}
    unit = {m["name"]: m["unit"] for m in model_list(cfg)}
    res = {"models": {}, "pairs": {}}
    for name, u in unit.items():
        frame, groups = units[u]
        res["models"][name] = score(frame["y"], frame[name], thr[name], groups, cfg)
    for a, b in PAIRS:
        if a in unit:
            frame, groups = units[unit[a]]
            d, lo, hi = paired_bootstrap_delta(frame["y"], frame[a], frame[b], groups, e["n_bootstrap"], e["bootstrap_seed"])
            res["pairs"][f"{a} - {b}"] = {"unit": unit[a], "delta": d, "ci95": [lo, hi]}
    res["subgroups"] = {n: subgroups(units[unit[n]][0], n, thr[n], e["min_cell"]) for n in ("Q0", "F1")}
    return res, units


def _once(n: int) -> str:
    return "evaluated once" if n == 1 else f"evaluation completed at attempt {n}"


def plots(units, res, cfg, out: Path, n: int = 1):
    """roc.png and calibration.png of the primary model: Q0 per image and F1 per patient. Calibration bins with fewer
    than eval.min_cell cases are not drawn (report._calibration's rule). n: the number of this attempt."""
    n_bins, min_cell = cfg["eval"]["ece_bins"], cfg["eval"]["min_cell"]
    (fig_r, ax_r), (fig_c, ax_c) = plt.subplots(figsize=(5, 5)), plt.subplots(figsize=(5, 5))
    for name, unit in (("Q0", "image"), ("F1", "patient")):
        y, p = (units[unit][0][c].to_numpy() for c in ("y", name))
        m = res["models"][name]
        fpr, tpr, _ = roc_curve(y, p)
        ax_r.plot(fpr, tpr, label=f"{name}, per {unit} (AUROC {m['auroc']:.3f} [{m['auroc_ci95'][0]:.3f}, "
                                  f"{m['auroc_ci95'][1]:.3f}])")
        b = np.minimum((p * n_bins).astype(int), n_bins - 1)
        keep = [k for k in range(n_bins) if (b == k).sum() >= min_cell]
        ax_c.plot([p[b == k].mean() for k in keep], [y[b == k].mean() for k in keep], "o-", ms=3,
                  label=f"{name}, per {unit} (Brier {m['brier']:.3f}, ECE {m['ece']:.3f})")
    for ax in (ax_r, ax_c):
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.legend(fontsize=7, loc="lower right")
    ax_r.set(xlabel="1 - specificity", ylabel="sensitivity", title=f"Test split, {_once(n)}: ROC of the primary model")
    ax_c.set(xlabel="mean predicted probability", ylabel="observed fraction positive", xlim=(0, 1), ylim=(0, 1),
             title=f"Test split: calibration of the primary model ({n_bins} bins, bins n < {min_cell} hidden)")
    for fig, ax, name in ((fig_r, ax_r, "roc.png"), (fig_c, ax_c, "calibration.png")):
        ax.title.set_fontsize(8)
        fig.tight_layout()
        fig.savefig(out / name, dpi=150)
        plt.close(fig)


def _f(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def results_md(res) -> str:
    h, lock, c = res["header"], res["lock"], res["header"]["counts"]
    attempts, models = lock["attempts"], lock["models"]
    fixed, s4, pre = attempts[-1]["fixed_before_test"], h["selection"]["stage4"], h["selection"]["preproc"]
    stage3, n = h["selection"]["stage3_selected"], len(attempts)
    lines = [f"# Final holdout (test split, {_once(n)}): cohort `{h['cohort']}`, target `{h['target']}`", "",
             "Primary analysis (diabetes cohort)." if h["analysis"] == "primary" else
             "Second analysis. The primary analysis is the whole diabetes cohort.", ""]
    if n == 1:
        lines += ["The test split was evaluated once, after `holdout_lock.json` was written."]
    else:
        prior = "; ".join(f"attempt {a['attempt']} (started {a['started_utc']}, {a['status']}"
                          + (f": {a['error']}" if a.get("error") else "") + ")" for a in attempts[:-1])
        lines += [f"**Evaluation completed at attempt {n}.** The test split was opened before this attempt: {prior}. "
                  "Each of these stopped after the lock was written, so test rows, images or embeddings may have been "
                  "read then. Every attempt ran with the models, hyperparameters and thresholds frozen before attempt "
                  "1 (same snapshot). See \"Lock and attempts\"."]
    lines += ["", "The model list, every hyperparameter and every threshold were fixed on the development data before "
              "the lock. Before the lock no test-split value was used, and no test image, embedding or prediction was "
              f"read or made. {SHARED} The numbers are reported as they came out; nothing here selects or changes a "
              f"model. Report of attempt {n}, id `{attempts[-1]['id']}`.", ""]
    if h["subset_patients"]:
        lines += [f"SUBSET RUN ({h['subset_patients']} patients): checks the pipeline; not a result to claim.", ""]
    lines += ["| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {n['images']} | {n['patients']} | {n['positives']} |" for s, n in c["splits"].items()]
    lines += ["", f"Test patients: {c['test_patients']} ({c['test_patients_referable']} referable: any image with the "
              f"target). `suppressed` = the count, or one it would reveal by subtraction, is under {h['min_cell']}.", "",
              "## Models", "",
              "| model | role | unit | what | fixed before the lock | threshold (Youden on val_b) |",
              "|---|---|---|---|---|---|"]
    for m in models:
        hp = fixed["hyperparameters"].get(m["name"])
        lines.append(f"| {m['name']} | {m['role']} | {m['unit']} | {m['what']} | "
                     f"{json.dumps(hp) if hp else 'no parameter'} | {fixed['thresholds_val_b'][m['name']]:.4f} |")
    if "CNN" not in res["models"]:
        lines += ["", "The fine-tuned CNN (secondary) is evaluated in the diabetes cohort only (computing time); it was "
                  "not trained for this run."]
    lines += ["", "How the list was fixed, before the test split was opened:", "",
              f"- {s4['backbone_note']}",
              *(f"- {m['contribution']} = **{m['variant']}** (per {m['unit']}), `stage4_selection.json` "
                f"({s4['created_utc']}, commit `{s4['git_commit'][:12]}`): {m['reason']}." for m in s4["final_models"]),
              f"- Input: **{pre['selected']}**, `preproc_selection.json` ({pre['role']} analysis of the preprocessing "
              f"check): {pre['reason']}.",
              "- Secondary rows, listed before the test split was opened and not used to choose anything: F0 (to "
              f"confirm K2 on the test split); `{RFG}`, the backbone the stage-3 rule selected before the supervisor's "
              "decision (" + (f"this folder's `fm_selection.json`: `{stage3}`" if stage3 else
                              "no `fm_selection.json` is in this folder") + "); the fine-tuned EfficientNet-B0 (data "
              # Date from git: the CNN code is feb8255 (2026-11-22 01:02 UTC+7) and its CV results cf3471c (2026-11-22
              # 12:49 UTC+7), both before the holdout (2026-11-22 14:18 UTC). The reports committed on 2026-11-22
              # print "2026-11-23" here, which was wrong; they are left as committed.
              "owner's decision of 2026-11-22 (UTC+7) at the latest, the date of its code, commit `feb8255`; diabetes "
              "cohort only).",
              "- Checked before the lock was written (hashes): `stage4_selection.json` against the current config, "
              "`split.csv` and the development data; `preproc_selection.json` against `split.csv` and the development "
              "rows (its own config hash is not compared)."]
    if h["selection"]["made_after_a_holdout_report"]:
        lines += ["", "NOTE: a selection file of this folder records that a holdout report existed when it was made."]
    table = ["| model | role | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sensitivity at 90% "
             "specificity | Brier | ECE |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += ["", "## Results on the test split", "",
              f"95% CI: patient bootstrap, {h['n_bootstrap']} resamples. Sensitivity, specificity, PPV and NPV at the "
              f"val_b threshold. ECE with {h['ece_bins']} bins."]
    for unit in ("image", "patient"):
        lines += ["", f"### Per {unit}", "", *table]
        for m in (m for m in models if m["unit"] == unit):
            r = res["models"][m["name"]]
            lo, hi = r["auroc_ci95"]
            lines.append(f"| {m['name']} | {m['role']} | {_f(r['auroc'])} [{lo:.3f}, {hi:.3f}] | "
                         + " | ".join(_f(r[k]) for k in ("auprc", "sensitivity", "specificity", "ppv", "npv",
                                                         "sens_at_spec90", "brier", "ece")) + " |")
    lines += ["", "## Paired comparisons (descriptive, no selection rule)", "",
              "ΔAUROC on the same images or patients, 95% CI from the patient bootstrap.", "",
              "| a − b | unit | ΔAUROC [95% CI] |", "|---|---|---|"]
    lines += [f"| {k.replace(' - ', ' − ')} | {v['unit']} | {_d(v)} |" for k, v in res["pairs"].items()]
    lines += ["", "## Subgroups of the primary model", "",
              f"Cells with n, positives or negatives under {h['min_cell']} are suppressed, and so is a second cell when "
              "the first could be recovered by subtraction; a cell with hidden counts has hidden metrics."]
    for name, unit in (("Q0", "image"), ("F1", "patient")):
        lines += ["", f"### {name}, per {unit}", "",
                  "| variable | group | n | positives | AUROC | sensitivity | specificity |", "|---|---|---|---|---|---|---|"]
        for var, groups in res["subgroups"][name].items():
            for g, cell in groups.items():
                ms, keys = cell["models"], ("auroc", "sensitivity", "specificity")
                vals = ["suppressed"] * 3 if ms == "suppressed" else [_f(ms[name][k]) for k in keys]
                lines.append(f"| {var} | {g} | {cell['n']} | {cell['n_pos']} | " + " | ".join(vals) + " |")
    if res["cnn"]:
        cnn, t = res["cnn"], h["train"]
        lines += ["", "## CNN training", "",
                  f"EfficientNet-B0, {t['image_size']} px, batch {t['batch_size']}, at most {t['epochs']} epochs, patience "
                  f"{t['patience']}, training seed {h['cnn_cv']['seed']}, {h['device']}. One network per learning rate of "
                  f"{cnn['lrs']}, fitted on train; val_a AUROC " + ", ".join(f"{a:.4f}" for a in cnn["inner_auroc"])
                  + "; epochs run " + ", ".join(map(str, cnn["epochs"])) + f". Chosen: **{cnn['lr']:g}** (best val_a "
                  f"AUROC). Training time {cnn['seconds']} s, peak GPU memory {cnn['peak_gpu_mb'] or 'n/a'} MB."]
    lines += ["", "## Embeddings", "", "| backbone | dim | development: reused / extracted | test: reused / extracted | "
              "test extraction (s) | device |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {b['dim']} | {b['development']['n_reused']} / {b['development']['n_extracted']} | "
              f"{b['test']['n_reused']} / {b['test']['n_extracted']} | {b['test']['extract_seconds']} | {b['device']} |"
              for n, b in h["embeddings"].items()]
    lines += ["", "Before the lock, " + "; ".join(f"`{n}`: lowest cosine similarity {v:.6f}" for n, v in
                                                 fixed["backbone_recheck_min_cosine"].items())
              + f" between {RECHECK_N} train images extracted again and their cached embeddings (dry run of the test "
              "extraction). The frozen models, applied to val_b as they are applied to the test split, gave their "
              "stored val_b probabilities: largest absolute difference "
              + ", ".join(f"`{k}` {v:.1e}" for k, v in fixed["val_b_reproduced_max_abs_diff"].items()) + ".", "",
              "## Lock and attempts", "", lock["note"], "",
              "| attempt | id | started (UTC) | finished (UTC) | status | git commit |", "|---|---|---|---|---|---|"]
    lines += [f"| {a['attempt']} | `{a['id'][:12]}` | {a['started_utc']} | {a.get('finished_utc', 'n/a')} | {a['status']}"
              + (f" ({a['error']})" if a.get("error") else "") + f" | `{a['git_commit'][:12]}` |" for a in attempts]
    lines += [f"Attempt {a['attempt']} resumed after attempt {a['resumes']['of_attempt']} (found as "
              f"`{a['resumes']['status_found']}`): {a['resumes']['mutex']}." for a in attempts if a.get("resumes")]
    cnn_sha = fixed["cnn_checkpoint_sha256"]
    lines += ["", f"Frozen before attempt 1 and used by every attempt: snapshot `{fixed['snapshot_sha256'][:12]}`"
              + (f", CNN checkpoint `{cnn_sha[:12]}`" if cnn_sha else "") + " (sha256; the files stay local)."]
    inp = attempts[-1]["inputs"]
    used = inp["stage4_selection"]
    lines += ["", "Inputs of this attempt (hashes, as in `holdout_lock.json`): stage-4 config "
              f"`{used['config_hash'][:12]}`, `split.csv` `{used['split_sha256'][:12]}`, development rows "
              f"`{used['dev_inputs']['rows_sha256'][:12]}`; selection files "
              + ", ".join(f"`{n}` `{v[:12]}`" for n, v in inp["selection_files_sha256"].items()) + ".",
              f"Run time: {h['seconds']['before_lock']} s before the lock (fits, CNN, dry runs), "
              f"{h['seconds']['after_lock']} s after it.",
              "", "## Notes", "", *(f"- {n}" for n in h["notes"]), "", "## Checks", "", f"- {json.dumps(h['checks'])}"]
    return "\n".join(lines) + "\n"


def build(core, cfg, sel, fixed, lock, meta, checks, counts, seconds) -> tuple[dict, str]:
    """final_holdout.json as a dict, and final_holdout.md. core: evaluate_test's results. Aggregates and hashes only."""
    e, s4, pre = cfg["eval"], sel["stage4"], sel["preproc"]
    primary = cfg["cohort"] == "diabetes" and not cfg["subset_patients"]
    head = {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}",
            "analysis": "primary" if primary else "second", "subset_patients": cfg["subset_patients"],
            "backbone": cfg["stage4"]["backbone"], "n_bootstrap": e["n_bootstrap"], "ece_bins": e["ece_bins"],
            "min_cell": e["min_cell"], "stage4": cfg["stage4"], "stage3_Cs": cfg["fm"]["Cs"],
            "inner_folds": cfg["fm"]["inner_folds"], "train": {k: cfg["train"][k] for k in cnn_cv.RECIPE},
            "cnn_cv": cfg["cnn_cv"], "device": str(device_of(cfg)), "counts": counts, "embeddings": meta,
            "selection": {"stage4": {k: s4[k] for k in ("final_models", "decision_rule", "backbone", "backbone_note",
                                                        "git_commit", "created_utc")},
                          "preproc": {k: pre.get(k) for k in ("selected", "backbone", "role", "reason", "git_commit",
                                                              "created_utc")},
                          "stage3_selected": sel["stage3_selected"],
                          "made_after_a_holdout_report": bool(s4.get("fm_holdout_report_existed")
                                                              or pre.get("fm_holdout_report_existed"))},
            "seconds": seconds, "git_commit": probe._git_commit(), "checks": checks, "notes": NOTES}
    cnn = fixed["cnn"] and {k: v for k, v in fixed["cnn"].items() if k not in ("ckpt", "key")}  # no local path
    res = {"header": head, **core, "cnn": cnn, "lock": lock}
    return res, results_md(res)


def rehearse(rows, emb, sel, fixed, lock, cfg, work: Path):
    """Dry run of what follows the lock, on val_b in place of the test split and with few resamples: evaluation,
    plots, both report files as text. A failure here happens before the lock. Nothing is kept."""
    vb, min_cell = rows[rows["split"] == "val_b"].reset_index(drop=True), cfg["eval"]["min_cell"]
    small = {**cfg, "eval": {**cfg["eval"], "n_bootstrap": 20}}
    core, units = evaluate_test(vb, fixed["val_b"], fixed["thresholds"], small)
    with tempfile.TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as tmp:
        plots(units, core, small, Path(tmp), len(lock["attempts"]))
    res, _ = build(core, small, sel, fixed, lock, embedding_facts(emb, emb, min_cell), {},
                   split_counts(rows, "val_b", min_cell), {"before_lock": 0, "after_lock": 0})
    json.dumps(res)


def run(cfg, out: Path, work: Path, resume: bool, stale: str | None):
    """One holdout run; the caller holds the mutex of the run folder."""
    t0 = time.perf_counter()
    if finish(out):  # only the last step of a finished attempt was missing
        return
    earlier, recovery = prior_attempts(out, resume, stale)  # refuses a second holdout before anything is read
    if stale:
        print(f"note: an earlier holdout run (PID {stale}) was killed; it is not running any more", flush=True)
    rows = _with_split(cfg, DEV)  # test patients' raw rows are dropped before the schema check and the targets
    check_split(rows, DEV)
    Q, eye = stage4.extras(rows, cfg)
    sel = load_selections(cfg, rows, Q, eye)  # refuses before a test value is used or a test image or embedding read
    inputs = lock_inputs(sel)
    emb = {b: extract(b, rows["image_id"], cfg) for b in (cfg["stage4"]["backbone"], RFG)}  # development images only
    E = {b: e for b, (e, _) in emb.items()}
    # a later attempt takes the snapshot of the first, unchanged, or stops here; a first attempt fits and freezes
    fixed = thaw(earlier, inputs, rows, cfg, work) if earlier else None
    cosines = {b: recheck(b, rows, E[b], cfg, work) for b in E}
    fixed = fixed or freeze(fit_models(rows, E, cfg, work), inputs, cfg, work)
    net, diff = verify(fixed, rows, E, cfg)
    lock = new_lock(earlier, inputs, fixed, {"backbone_recheck_min_cosine": cosines,
                                             "val_b_reproduced_max_abs_diff": diff}, cfg, recovery)
    rehearse(rows, emb, sel, fixed, lock, cfg, work)
    save_lock(out, lock, new=not earlier)  # on disk before a test value is used
    attempt, t1 = lock["attempts"][-1], time.perf_counter()
    try:  # from here on every failure, a failing print included, is recorded in the lock
        print(f"{out / LOCK} written (attempt {attempt['attempt']}); the test split is used from here on", flush=True)
        test, p, meta, checks, counts = open_test(rows, emb, fixed, net, cfg, work)
        core, units = evaluate_test(test, p, fixed["thresholds"], cfg)
        plots(units, core, cfg, out, attempt["attempt"])
        attempt.update(status="completed", finished_utc=_now())
        seconds = {"before_lock": round(t1 - t0), "after_lock": round(time.perf_counter() - t1)}
        res, md = build(core, cfg, sel, fixed, lock, meta, checks, counts, seconds)
        _write(out / "final_holdout.md", md)
        _write(out / "final_holdout.json", json.dumps(res, indent=2))  # last: its presence means the reports are complete
    except BaseException as err:  # Ctrl+C included: the attempt stays in the lock, with the kind of error only
        attempt.update(status="failed", finished_utc=_now(), error=type(err).__name__)
        save_lock(out, lock)
        print(f"FAILED after the lock was written: {out / LOCK} keeps this attempt. A further run needs "
              "--resume-after-failure and is reported as a further attempt.", flush=True)
        raise
    # If the process dies here, or the lock cannot be replaced, the reports are complete and the lock says `started`:
    # the next run of this command (finish) sets it to completed and evaluates nothing again.
    save_lock(out, lock)
    print(f"final_holdout.json / .md, roc.png, calibration.png and {LOCK} written to {out}")
    print("The holdout of this run is done. Do not run it again; send back the report folder only.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.holdout",
                                 description="Final holdout: the test split is evaluated ONCE per patient group.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml (primary) or fm_all_full.yaml")
    ap.add_argument("--resume-after-failure", action="store_true",
                    help="only after a run that wrote holdout_lock.json and did not finish, and only when no holdout "
                         "run of this folder is alive: finish it with the models and thresholds frozen before the "
                         "first attempt, recorded as a further attempt. Refused after a completed run")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    out, work = probe._out(cfg), Path(cfg["paths"]["run_dir"]) / "holdout"  # work: snapshot, checkpoints: local only
    work.mkdir(parents=True, exist_ok=True)
    with mutex(work) as stale:  # exclusive for the whole run, the checks included
        run(cfg, out, work, a.resume_after_failure, stale)


if __name__ == "__main__":
    main()
