"""Final holdout: the one evaluation on the locked test split, for the final model list (Q0 per image, F1 per
patient; frozen stage4.backbone) and the secondary comparators that were fixed before the test split was opened.

    python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # primary analysis
    python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_all_full.yaml        # second analysis

ONCE per patient group. The order of main() is the protocol:

1. prior_attempts: stops when the test split of this run was evaluated before (holdout_lock.json of a finished run,
   fm_holdout.json of `probe --stage holdout`, metrics.json of `run --stage eval`).
2. Development rows only (train + val_a + val_b, loaded as probe's default stage loads them). load_selections stops
   unless stage4_selection.json lists K1 = Q0 and K2 = F1 and was made with this config, split.csv and development
   data, and preproc_selection.json selected crop.
3. fit_models, still on development rows only: every model is fitted on train; Q0 with the tuning of stage 4
   (stage4.search), RETFound-Green with the stage-3 probe (probe.fit_probe), the CNN with the cnn_cv recipe (one
   network per learning rate of cnn_cv.lrs, early stopping and the choice of the learning rate on the val_a AUROC).
   Thresholds: Youden on val_b, per image for the image models and per patient for F0 / F1. recheck and rehearse are
   dry runs, on development data, of what comes after the lock (extraction; evaluation, plots and report).
4. save_lock writes holdout_lock.json (new_lock: UTC time, git commit, input hashes, model list, the hyperparameters
   and thresholds of step 3). A first run creates the file; an existing file stops the run in step 1. After a failed
   run, --resume-after-failure records a further attempt in the same file and in the report.
5. open_test: only now the test rows are loaded (run._with_split without a split filter), their embeddings extracted
   and the fixed models applied. evaluate_test: metrics, paired comparisons, subgroups of the primary model.

Writes final_holdout.json / .md, roc.png, calibration.png and holdout_lock.json next to the other reports, which are
read at most and never written. Aggregates and hashes only. Per-image output (CNN checkpoints, probabilities) stays in
run_dir/holdout/. Everything is descriptive: nothing here selects a model."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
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
LOCK_NOTE = ("Written before any test-split row, image or embedding was read. From then on the test split of this run "
             "counts as used: the command refuses to run again, and after a failed run only --resume-after-failure "
             "continues, as a further attempt listed here. This file is committed, so every attempt is in the git "
             "history.")
NOTES = [
    "Every model is fitted on the train split only. val_a is used by the CNN alone (early stopping and the choice of "
    "the learning rate); val_b gives the decision threshold of every model (Youden; per image for the image models, "
    "per patient for F0 / F1 / F1-CNN). The hyperparameters and thresholds were fixed before the test split was read "
    "and are listed in the lock.",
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


def prior_attempts(out: Path, resume: bool) -> list[dict]:
    """The attempts already in the lock ([] for a first run). Exits unless this run may open the test split. Reads
    report files of this folder only."""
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
        return []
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
    return [{**a, "status": "interrupted"} if a["status"] == "started" else a for a in attempts]  # killed, no traceback


def _selection(f: Path, now: dict, command: str) -> dict:
    """The selection file f, if every key of `now` has that value in it. Otherwise exits and names what differs."""
    again = f"run `{command}` with this --config/--preset first"
    if not f.exists():
        raise SystemExit(f"{f} not found: the final model list is fixed before the test split is read; {again}. "
                         "The test split was not read.")
    sel = json.loads(f.read_text())
    for key, value in now.items():
        if sel.get(key) != value:
            inner = [k for k in value if (sel.get(key) or {}).get(k) != value[k]] if isinstance(value, dict) else []
            raise SystemExit(f"{f} was made with a different {key}" + (f" (differs in: {', '.join(inner)})" if inner else "")
                             + ": the config, split.csv or the development data (rows, labels, quality labels, eyes, "
                             "image folder or extension, fp16/fp32) changed since the selection. Restore them, or "
                             f"{again}. The test split was not read.")
    return sel


def load_selections(cfg, rows, Q, eye) -> dict:
    """What the holdout must follow: the final model list of stage 4 and the preprocessing check. Exits unless they
    belong to this config, split.csv and development data and name the models this command evaluates. Reads no
    test-split row: the hashes use the development rows only."""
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
                         "K2 = F1 only. The test split was not read.")
    if pre["selected"] != "crop" or s4["backbone"] != VARIANTS["crop"]:
        raise SystemExit(f"preproc_selection.json selected `{pre['selected']}` and stage 4 ran on `{s4['backbone']}`; "
                         f"this command evaluates the crop input (`{VARIANTS['crop']}`) only. The test split was not read.")
    names = ("stage4_selection.json", "preproc_selection.json", "fm_selection.json")
    files = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in names if (out / n).exists()}
    stage3 = json.loads((out / "fm_selection.json").read_text())["selected"] if "fm_selection.json" in files else None
    return {"stage4": s4, "preproc": pre, "stage3_selected": stage3, "files_sha256": files}


def patient_scores(p: dict, pid) -> dict:
    """F1 / F0 / F1-CNN from the image probabilities p: one score per patient 0..n-1 (pid: patient index per image)."""
    return {name: _agg(p[src], pid, how) for name, (src, how) in FUSION.items() if src in p}


def _patients(g) -> np.ndarray:
    """Patient index 0..n-1 of every row, in np.unique order."""
    return np.unique(np.asarray(g), return_inverse=True)[1]


def fit_models(rows, emb, cfg, work: Path) -> dict:
    """Everything that is fixed before the test split is read. rows: the development rows only; emb: backbone ->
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
        p["CNN"] = np.asarray(r["p"])
        cnn = {"ckpt": work / f"fold0_lr{best}.pt", "lrs": cfg["cnn_cv"]["lrs"],
               **{k: r[k] for k in ("lr", "inner_auroc", "epochs", "seconds", "peak_gpu_mb")}}
        chosen["CNN"] = {"lr": r["lr"], "val_a_auroc": r["inner_auroc"], "epochs": r["epochs"]}
    pid = _patients(g[vb])
    thr = {n: youden(y[vb], s) for n, s in p.items()}
    thr.update({n: youden(stage4.patient_labels(y[vb], pid, pid.max() + 1), s) for n, s in patient_scores(p, pid).items()})
    return {"fitted": fitted, "cnn": cnn, "val_b": p, "thresholds": thr, "chosen": chosen}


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
                         "would not match the embeddings the models are fitted on. The test split was not read.")
    return cos


def new_lock(earlier: list, sel: dict, fixed: dict, cosines: dict, cfg) -> dict:
    """The content of holdout_lock.json for this attempt: what the run depends on and what it fixed on the development
    data, after the earlier attempts. Hashes and aggregates only."""
    s4, pre = sel["stage4"], sel["preproc"]
    attempt = {"attempt": len(earlier) + 1, "status": "started", "started_utc": _now(), "git_commit": probe._git_commit(),
               "inputs": {"stage4_selection": {k: s4[k] for k in ("config_hash", "split_sha256", "dev_inputs",
                                                                  "git_commit", "created_utc")},
                          "preproc_selection": {k: pre.get(k) for k in ("selected", "backbone", "role", "config_hash",
                                                                        "git_commit", "created_utc")},
                          "stage3_selected": sel["stage3_selected"], "selection_files_sha256": sel["files_sha256"]},
               "fixed_before_test": {"hyperparameters": fixed["chosen"], "thresholds_val_b": fixed["thresholds"],
                                     "backbone_recheck_min_cosine": cosines}}
    return {"note": LOCK_NOTE, "cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}",
            "models": model_list(cfg), "attempts": [*earlier, attempt]}


def save_lock(out: Path, lock: dict, new=False):
    """new: the first attempt creates the file and fails if it exists (two runs started together). Otherwise the
    file is replaced: a further attempt, or the final status of the current one."""
    text = json.dumps(lock, indent=2)
    if new:
        try:
            with open(out / LOCK, "x", encoding="utf-8") as fh:
                fh.write(text)
        except FileExistsError:
            raise SystemExit(f"{out / LOCK} appeared while this run was fitting its models: another holdout run of "
                             "this folder got there first. The test split was not read by this run.") from None
        return
    tmp = out / (LOCK + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out / LOCK)


def open_test(rows, emb, fixed, cfg, work: Path) -> tuple[pd.DataFrame, dict, dict, dict, dict]:
    """The only place the test split is read; called once holdout_lock.json is on disk. Loads all rows as
    run._with_split gives them, extracts the test embeddings and applies the models of fit_models. Returns the test
    rows, model -> image probabilities, the extraction facts per backbone, the split checks and the split counts."""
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
        p["CNN"] = cnn_cv.predict_rows(test, cfg, fixed["cnn"]["ckpt"]).astype(float)  # as the val_b probabilities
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


def plots(units, res, cfg, out: Path):
    """roc.png and calibration.png of the primary model: Q0 per image and F1 per patient. Calibration bins with fewer
    than eval.min_cell cases are not drawn (report._calibration's rule)."""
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
    ax_r.set(xlabel="1 - specificity", ylabel="sensitivity", title="Test split, evaluated once: ROC of the primary model")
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
    stage3 = h["selection"]["stage3_selected"]
    lines = [f"# Final holdout (test split, evaluated once): cohort `{h['cohort']}`, target `{h['target']}`", "",
             "Primary analysis (diabetes cohort)." if h["analysis"] == "primary" else
             "Second analysis. The primary analysis is the whole diabetes cohort.", "",
             "The test split was read once, after `holdout_lock.json` was written. The model list, every "
             "hyperparameter and every threshold were fixed on the development data before that. The numbers are "
             "reported as they came out; nothing here selects or changes a model.", ""]
    if h["subset_patients"]:
        lines += [f"SUBSET RUN ({h['subset_patients']} patients): checks the pipeline; not a result to claim.", ""]
    if len(attempts) > 1:
        lines += [f"**NOTE: this is attempt {len(attempts)}.** {len(attempts) - 1} earlier attempt(s) stopped after the "
                  "lock was written, so the test split may have been read before this run. See \"Lock and attempts\".", ""]
    lines += ["| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {n['images']} | {n['patients']} | {n['positives']} |" for s, n in c["splits"].items()]
    lines += ["", f"Test patients: {c['test_patients']} ({c['test_patients_referable']} referable: any image with the "
              f"target). `suppressed` = the count, or one it would reveal by subtraction, is under {h['min_cell']}.", "",
              "## Models", "",
              "| model | role | unit | what | fixed before the test split was read | threshold (Youden on val_b) |",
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
              "owner's decision of 2026-11-23, diabetes cohort only).",
              "- `stage4_selection.json` and `preproc_selection.json` were checked against the current config, "
              "`split.csv` and development data (hashes) before the lock was written."]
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
              "extraction).", "",
              "## Lock and attempts", "", lock["note"], "",
              "| attempt | started (UTC) | finished (UTC) | status | git commit |", "|---|---|---|---|---|"]
    lines += [f"| {a['attempt']} | {a['started_utc']} | {a.get('finished_utc', 'n/a')} | {a['status']}"
              + (f" ({a['error']})" if a.get("error") else "") + f" | `{a['git_commit'][:12]}` |" for a in attempts]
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
    res = {"header": head, **core, "cnn": fixed["cnn"] and {k: v for k, v in fixed["cnn"].items() if k != "ckpt"},
           "lock": lock}
    return res, results_md(res)


def rehearse(rows, emb, sel, fixed, lock, cfg, work: Path):
    """Dry run of what follows the lock, on val_b in place of the test split and with few resamples: evaluation,
    plots, both report files as text. A failure here happens before the test split is read. Nothing is kept."""
    vb, min_cell = rows[rows["split"] == "val_b"].reset_index(drop=True), cfg["eval"]["min_cell"]
    small = {**cfg, "eval": {**cfg["eval"], "n_bootstrap": 20}}
    core, units = evaluate_test(vb, fixed["val_b"], fixed["thresholds"], small)
    with tempfile.TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as tmp:
        plots(units, core, small, Path(tmp))
    res, _ = build(core, small, sel, fixed, lock, embedding_facts(emb, emb, min_cell), {},
                   split_counts(rows, "val_b", min_cell), {"before_lock": 0, "after_lock": 0})
    json.dumps(res)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.holdout",
                                 description="Final holdout: the test split is evaluated ONCE per patient group.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml (primary) or fm_all_full.yaml")
    ap.add_argument("--resume-after-failure", action="store_true",
                    help="only after a run that wrote holdout_lock.json and did not finish: run again, recorded as a "
                         "further attempt in the lock and in the report. Refused after a completed run")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    t0, out = time.perf_counter(), probe._out(cfg)
    earlier = prior_attempts(out, a.resume_after_failure)  # refuses a second holdout before anything is read
    rows = _with_split(cfg, DEV)  # test patients' raw rows are dropped before the schema check and the targets
    check_split(rows, DEV)
    Q, eye = stage4.extras(rows, cfg)
    sel = load_selections(cfg, rows, Q, eye)  # refuses before a test row, image or embedding is read
    work = Path(cfg["paths"]["run_dir"]) / "holdout"  # checkpoints and per-image probabilities: local only
    work.mkdir(parents=True, exist_ok=True)
    emb = {b: extract(b, rows["image_id"], cfg) for b in (cfg["stage4"]["backbone"], RFG)}  # development images only
    cosines = {b: recheck(b, rows, E, cfg, work) for b, (E, _) in emb.items()}
    fixed = fit_models(rows, {b: E for b, (E, _) in emb.items()}, cfg, work)
    lock = new_lock(earlier, sel, fixed, cosines, cfg)
    rehearse(rows, emb, sel, fixed, lock, cfg, work)
    save_lock(out, lock, new=not earlier)  # on disk before the test split is read
    attempt, t1 = lock["attempts"][-1], time.perf_counter()
    try:  # from here on every failure, a failing print included, is recorded in the lock
        print(f"{out / LOCK} written (attempt {attempt['attempt']}); the test split is read from here on", flush=True)
        test, p, meta, checks, counts = open_test(rows, emb, fixed, cfg, work)
        core, units = evaluate_test(test, p, fixed["thresholds"], cfg)
        plots(units, core, cfg, out)
        attempt.update(status="completed", finished_utc=_now())
        seconds = {"before_lock": round(t1 - t0), "after_lock": round(time.perf_counter() - t1)}
        res, md = build(core, cfg, sel, fixed, lock, meta, checks, counts, seconds)
        (out / "final_holdout.json").write_text(json.dumps(res, indent=2))
        (out / "final_holdout.md").write_text(md, encoding="utf-8")
    except BaseException as err:  # Ctrl+C included: the attempt stays in the lock, with the kind of error only
        attempt.update(status="failed", finished_utc=_now(), error=type(err).__name__)
        save_lock(out, lock)
        print(f"FAILED after the lock was written: {out / LOCK} keeps this attempt. A further run needs "
              "--resume-after-failure and is reported as a further attempt.", flush=True)
        raise
    save_lock(out, lock)
    print(f"final_holdout.json / .md, roc.png, calibration.png and {LOCK} written to {out}")
    print("The holdout of this run is done. Do not run it again; send back the report folder only.")


if __name__ == "__main__":
    main()
