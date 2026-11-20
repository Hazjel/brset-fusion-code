"""Replication of Araújo & Navaux 2026 (SBCAS): MobileNet, referable DR, BRSET diabetes patients.

    python -m brset_fusion.replicate.araujo labels    --config config.local.yaml
    python -m brset_fusion.replicate.araujo tfrecords --config config.local.yaml [--runs 1 2 3]
    python -m brset_fusion.replicate.araujo train     --config config.local.yaml [--runs 1 2 3]
    python -m brset_fusion.replicate.araujo aggregate --config config.local.yaml

--preset defaults to configs/replicate_araujo.yaml; pass configs/replicate_araujo_smoke.yaml for the bug check.
Training is done by the unmodified upstream script (third_party/sbac-pad2025), started through araujo_shim.py.
Per-image and per-patient files stay in runs/<run>/; reports/<run>/ gets aggregate numbers only.
"""
import argparse
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps
from scipy.stats import t as student_t
from sklearn.metrics import auc
from sklearn.model_selection import train_test_split

from ..config import _merge, load_config
from ..data import _binary, _numeric, read_labels, schema_report
from ..run import _counts
from .araujo_shim import RANDOM_INIT_ENV

ROOT = Path(__file__).resolve().parents[3]
PRESET = ROOT / "configs" / "replicate_araujo.yaml"
VENDORED = ROOT / "third_party" / "sbac-pad2025" / "diabetic_retinopathy.py"
UPSTREAM_VAL_AUC = VENDORED.with_name("experiment_2_mobilenet_val_auc.json")  # per-epoch val_AUC of upstream's 10 logs
SHIM = Path(__file__).with_name("araujo_shim.py")
DATASET = "unifesp"  # upstream's --dataset value in experiment_2/collect_power_and_run.sh; only names output files

UPSTREAM = {"repo": "https://github.com/tsilvaaraujo/sbac-pad2025", "commit": "8597843db4500c86921184cdb62699c65922e7c1",
            "script_git_blob": "50efaae91e99c57e747d4bd03520b87b358ab6d3"}
# Paper section 3.1, and what the 10 MobileNet logs of experiment_2 in the upstream repo show.
PAPER = {"images": 2579, "patients": 1252, "positives": 550}
UPSTREAM_RESULT = {"mean_auc": 0.9229, "sd_auc": 0.0075, "n_runs": 10, "epochs": 200, "mean_seconds_per_run": 3665,
                   "train_images": 1804, "train_positives": 385, "test_images": 775, "test_positives": 165}
# Experiment 2's arguments. replicate.stop_epoch is not listed: the target follows it (upstream_target).
RECIPE = {"model": "MobileNet", "epochs": 200, "batch_size": 576, "image_size": 299, "pretrained": True}
PROTOCOL = {"cohort": "diabetes", "test_fraction": 0.30, "subset_patients": None}  # data side of the same rule
UNVALIDATED = "unvalidated: cohort/label counts differ from the paper"

LABELS = {  # name -> (columns read, rule as text, rule)
    "icdr2": (("DR_ICDR",), "DR_ICDR >= 2", lambda d: d["DR_ICDR"] >= 2),
    "sdrg2": (("DR_SDRG",), "DR_SDRG >= 2", lambda d: d["DR_SDRG"] >= 2),
    "dr_flag": (("diabetic_retinopathy",), "diabetic_retinopathy == 1", lambda d: d["diabetic_retinopathy"] == 1),
    "icdr2_or_edema": (("DR_ICDR", "macular_edema"), "DR_ICDR >= 2 or macular_edema == 1",
                       lambda d: (d["DR_ICDR"] >= 2) | (d["macular_edema"] == 1)),
}
LABEL_COLS = sorted({c for cols, _, _ in LABELS.values() for c in cols})

DEVIATIONS = [  # upstream code vs paper text; the code is what we run
    "Fine-tuning: the paper describes a first stage with frozen layers. The code freezes the base layers and then "
    "sets every layer trainable before compile(), so the whole network trains from epoch 0.",
    "Augmentation: the paper states random rotations and horizontal flips. The code applies none; training data "
    "is only shuffled and batched.",
    "Input scaling: images enter the network as raw 0-255 floats; the code never calls preprocess_input.",
    "Evaluation: the test split is also the validation data of fit(). The checkpoint callback monitors val_loss, "
    "but the reported AUC comes from the last-epoch model, not from the best checkpoint.",
    "Reported number: experiment_2/results.csv (mean 0.9229, SD 0.0075) is built by extract_results.py from the "
    "last-epoch `val_AUC` column of each run log, i.e. the Keras AUC metric (200 thresholds), not the sklearn "
    "roc_curve/auc value the script also computes and plots. Figure 1 shows 0.92; the paper text says 0.93.",
    "Optimizer: Adam with epsilon 0.1. Learning rate 0.01 for 10 epochs, then multiplied each epoch by "
    "1/(1 + decay*epoch) with decay = lr/epochs (compounding: 0.00372 at epoch 200 in the upstream logs).",
    "Split: all 10 upstream runs read one fixed TFRecord folder; every run log shows the same 1,804 training and "
    "775 test images (385 and 165 positive). Their SD of 0.0075 is therefore training noise on one split.",
]
ASSUMPTIONS = [  # ours, where neither paper nor repo decides; split_note() is put in front of these
    "Split unit and stratification: by patient, stratified on the patient's maximum label; the fraction is taken "
    "of patients (upstream: 775 of 2,579 images = 30.05% in test).",
    "Image preparation: the TFRecord builder is not in the upstream repo. We crop the centre square, resize to "
    "299 x 299 (bilinear, Pillow) and store JPEG quality 95.",
    "Environment: upstream ran TF 2.13.0 (its singularity.def) on ARM CPUs; this run uses the versions listed "
    "under environment, on x86. The learning-rate series and log columns of a 200-epoch synthetic run on "
    "TF 2.21 match the upstream logs (max difference 5e-10).",
]
SHIM_PATCHES = [  # araujo_shim.py; the vendored script itself is byte-identical to upstream; + the stop patch
    "`layer.trainable = True` always runs the Keras setter, as in TF 2.13. Without it Keras 3 leaves the base "
    "network frozen (1,025 trainable weights instead of 3,208,001); the run stops if any layer is frozen at compile().",
    "Only the requested model is built; upstream builds all 38 keras.applications networks (and downloads their "
    "ImageNet weights) before selecting one.",
]


def _ratio(test_fraction: float) -> str:
    return f"{round(100 * (1 - test_fraction))}/{round(100 * test_fraction)}"


def protocol_failures(recipe: dict, settings: dict) -> list[str]:
    """Every way a run differs from the replication protocol. Empty = a pass/fail verdict may be given."""
    same = lambda a, b: abs(a - b) < 1e-9 if isinstance(a, float) and isinstance(b, (int, float)) else a == b  # noqa: E731
    return ([f"{k} is {settings[k]!r}, not {v!r}" for k, v in PROTOCOL.items() if not same(v, settings[k])]
            + [f"{k} is {recipe[k]!r}, not {v!r}" for k, v in RECIPE.items() if recipe[k] != v])


def split_note(seed, test_fraction=0.30) -> str:
    """The split paragraph of the report. seed = replicate.split_seed: a number (one split) or None (one per run)."""
    ratio = _ratio(test_fraction)
    if seed is None:
        return (f"Split: a new {ratio} patient split per run (seed = run id; replicate.split_seed is null). Upstream "
                "used one fixed split, so our SD also contains split-to-split variation and is expected to be "
                "larger than the upstream 0.0075.")
    return (f"Split: one fixed {ratio} patient split (replicate.split_seed = {seed}) is used by every run, as upstream "
            "does. The run id only numbers the repetition: runs differ in training randomness alone (initial weights "
            "of the last layer, shuffling). Upstream sets no random seed, so neither do we, and a run cannot be "
            "repeated bit for bit. The split is our own draw: upstream's patient lists are not public, so our test "
            "images are not theirs.")


def stop_note(recipe: dict) -> str | None:
    """The early-stop paragraph of the report, or None for a full-length run."""
    n, e = recipe["stop_epoch"], recipe["epochs"]
    if n >= e:
        return None
    return (f"Early stop: training ends after epoch {n} of {e} (owner's decision, to save time; upstream trains {e}). "
            f"Upstream still gets --epochs {e}, so the learning-rate decay is lr/{e} as in the full run, and a shim "
            f"callback sets model.stop_training once epoch {n} is over. Both AUCs describe the model after epoch {n}. "
            f"The target is upstream's own value at that point: row index {n - 1} (`epoch` column {n - 1}, Keras "
            f"counts from 0) of its 10 public MobileNet logs, not the published {e}-epoch number.")


def upstream_target(n_epochs: int) -> dict:
    """Upstream's val_AUC after n_epochs epochs, over its 10 public MobileNet logs: list position n_epochs-1, which
    is the log row whose `epoch` column reads n_epochs-1 (Keras counts epochs from 0)."""
    values = [v[n_epochs - 1] for v in json.loads(UPSTREAM_VAL_AUC.read_text())["val_auc"].values()]
    s = summarize(values)
    return {"epoch": n_epochs, "log_row_index": n_epochs - 1, "n_runs": s["n"], "mean": s["mean"], "sd": s["sd"],
            "min": min(values), "max": max(values)}


def load(config, preset=None) -> dict:
    """default.yaml <- replicate_araujo.yaml (the one place that holds the label and the recipe) <- preset <- config."""
    cfg = load_config(config, preset=preset or PRESET)
    cfg["replicate"] = _merge(yaml.safe_load(PRESET.read_text())["replicate"], cfg.get("replicate") or {})
    return cfg


def cohort_frame(cfg) -> pd.DataFrame:
    """ids + the label columns of the cohort. No other column is copied."""
    raw = read_labels(cfg["paths"]["labels_csv"], cfg)
    _, errors = schema_report(raw, cfg)
    if errors:
        raise SystemExit("Schema check failed; run `python -m brset_fusion.run --stage schema` for details:\n  - "
                         + "\n  - ".join(errors))
    df = pd.DataFrame({"image_id": raw["image_id"].str.strip(), "patient_id": raw["patient_id"].str.strip(),
                       **{c: _numeric(raw[c], cfg) for c in LABEL_COLS}})
    if cfg["cohort"] == "diabetes":
        df = df[_binary(raw["diabetes"], cfg["schema"]["diabetes"], "positive", "negative") == 1]
    return df.reset_index(drop=True)


def labelled(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rows with a known label under definition `name`, plus y. Rows with a missing source column are dropped."""
    if name not in LABELS:
        raise SystemExit(f"replicate.label is {name!r}; run the `labels` stage, then set it to one of {list(LABELS)}")
    cols, _, rule = LABELS[name]
    d = df[df[list(cols)].notna().all(axis=1)]
    return d.assign(y=rule(d).astype(int)).reset_index(drop=True)


def _cell(d: pd.DataFrame, min_cell: int) -> dict:
    n, pos, pat = len(d), int(d["y"].sum()), int(d["patient_id"].nunique())
    show = lambda v, hidden=False: "suppressed" if hidden or v < min_cell else v  # noqa: E731
    return {"images": show(n), "patients": show(pat), "positives": show(pos, min(pos, n - pos) < min_cell)}


def _subset(df: pd.DataFrame, cfg) -> pd.DataFrame:
    n, pats = cfg.get("subset_patients"), np.sort(df["patient_id"].unique())
    if n and n < len(pats):
        keep = np.random.default_rng(cfg["split"]["seed"]).choice(pats, n, replace=False)
        df = df[df["patient_id"].isin(keep)].reset_index(drop=True)
    return df


def _dirs(cfg) -> tuple[Path, Path]:
    run, rep = Path(cfg["paths"]["run_dir"]), Path(cfg["paths"]["reports_dir"])
    run.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    return run, rep


def stage_labels(cfg):
    """Counts per candidate definition of 'referable'. Aggregates only: no id is printed or written."""
    df, min_cell = _subset(cohort_frame(cfg), cfg), cfg["eval"]["min_cell"]
    out = {"cohort": cfg["cohort"], "subset_patients": cfg.get("subset_patients"), "paper": PAPER, "definitions": {}}
    print(f"cohort `{cfg['cohort']}`: {len(df)} images, {df['patient_id'].nunique()} patients")
    print(f"{'definition':<16}{'rule':<38}{'images':>8}{'patients':>10}{'positives':>11}{'missing':>9}")
    for name, (_, rule, _) in LABELS.items():
        d = labelled(df, name)
        c = _cell(d, min_cell)
        out["definitions"][name] = {"rule": rule, **c, "n_missing_label": len(df) - len(d),
                                    "matches_paper": c == PAPER}
        print(f"{name:<16}{rule:<38}{c['images']:>8}{c['patients']:>10}{c['positives']:>11}{len(df) - len(d):>9}"
              + ("   <- matches the paper" if c == PAPER else ""))
    print(f"{'paper (3.1)':<54}{PAPER['images']:>8}{PAPER['patients']:>10}{PAPER['positives']:>11}")
    _, rep = _dirs(cfg)
    (rep / "araujo_labels.json").write_text(json.dumps(out, indent=2))
    print(f"written to {rep / 'araujo_labels.json'}. Set replicate.label in {PRESET.name} to the chosen definition.")


def split_patients_70_30(df: pd.DataFrame, seed: int, test_fraction=0.30) -> pd.Series:
    """patient_id -> 'train' | 'test', stratified on the patient's maximum label."""
    pat = df.groupby("patient_id")["y"].max()
    ids = pat.index.to_numpy(dtype=object)  # plain array: sklearn cannot index pandas' arrow-backed strings
    try:
        train, test = train_test_split(ids, test_size=test_fraction, stratify=pat.values, random_state=seed)
    except ValueError as err:
        raise SystemExit(f"Cannot make a stratified train/test split ({int(pat.sum())} positive, "
                         f"{int((pat == 0).sum())} negative patients); use more patients. sklearn: {err}") from None
    s = pd.Series({**dict.fromkeys(train, "train"), **dict.fromkeys(test, "test")}, name="split").sort_index()
    s.index.name = "patient_id"
    return s


def write_tfrecord(path: Path, image_ids, labels, cfg) -> list[str]:
    """One Example per image with the keys the upstream reader expects: `imagem` (JPEG bytes of the centre-cropped,
    resized image) and `retinopatia` (int64). Returns the ids that could not be decoded (nothing is written for them)."""
    import tensorflow as tf  # only this stage needs it in this process

    p, r, bad = cfg["paths"], cfg["replicate"], []
    size = (r["image_size"], r["image_size"])
    with tf.io.TFRecordWriter(str(path)) as w:
        for iid, y in zip(image_ids, labels):
            try:
                with Image.open(Path(p["image_dir"]) / f"{iid}{p['image_ext']}") as im:
                    img = ImageOps.fit(im.convert("RGB"), size, Image.Resampling.BILINEAR)  # centre crop, then resize
            except Exception:  # truncated or corrupt file
                bad.append(iid)
                continue
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=r["jpeg_quality"])
            feature = {"imagem": tf.train.Feature(bytes_list=tf.train.BytesList(value=[buf.getvalue()])),
                       "retinopatia": tf.train.Feature(int64_list=tf.train.Int64List(value=[int(y)]))}
            w.write(tf.train.Example(features=tf.train.Features(feature=feature)).SerializeToString())
    return bad


def _run_dir(cfg, run_id: int) -> Path:
    return Path(cfg["paths"]["run_dir"]) / f"run_{run_id:02d}"


def _data_settings(cfg, run_id: int) -> dict:
    r = cfg["replicate"]
    return {"cohort": cfg["cohort"], "label": r["label"], "subset_patients": cfg.get("subset_patients"),
            "split_seed": run_id if r["split_seed"] is None else r["split_seed"], "test_fraction": r["test_fraction"],
            "image_size": r["image_size"], "jpeg_quality": r["jpeg_quality"]}


def stage_tfrecords(cfg, runs):
    """runs/<run>/run_NN/{split.csv, tfrec/train-<n>.tfrec, tfrec/test-<n>.tfrec, data.json}. Local only."""
    if not cfg["paths"].get("image_dir"):
        raise SystemExit("paths.image_dir is not set")
    df = _subset(labelled(cohort_frame(cfg), cfg["replicate"]["label"]), cfg)
    _dirs(cfg)
    for run_id in runs:
        d, settings = _run_dir(cfg, run_id), _data_settings(cfg, run_id)
        if (d / "data.json").exists():  # data.json is written last, so it marks a complete folder
            if json.loads((d / "data.json").read_text())["settings"] == settings:
                print(f"run {run_id}: TFRecords already written, skipped")
                continue
            raise SystemExit(f"{d} holds TFRecords made with other settings (label, split seed, image size or "
                             "patient subset). Delete that folder to rebuild it; its training results go with it.")
        split = split_patients_70_30(df, settings["split_seed"], settings["test_fraction"])
        part = df.assign(split=df["patient_id"].map(split))
        shutil.rmtree(d / "tfrec", ignore_errors=True)  # left over from an interrupted build
        (d / "tfrec").mkdir(parents=True)
        split.to_csv(d / "split.csv")  # patient ids: run dir only
        print(f"run {run_id}: cropping and writing {len(part)} images ...", flush=True)
        # ponytail: every run decodes every source image again (a few minutes per run on the full cohort), and
        # with a fixed split the files of all runs are the same; share one folder if that ever matters.
        for name in ("train", "test"):
            rows = part[part["split"] == name]
            bad = write_tfrecord(d / "tfrec" / f"{name}-{len(rows)}.tfrec", rows["image_id"], rows["y"], cfg)
            if bad:
                (d / "unreadable_images.txt").write_text("".join(f"{i}\n" for i in bad))
                raise SystemExit(f"{len(bad)} image(s) could not be decoded; their ids are in "
                                 f"{d / 'unreadable_images.txt'} (local only). Re-download them and run again.")
        min_cell = cfg["eval"]["min_cell"]
        (d / "data.json").write_text(json.dumps({"settings": settings, "total": _cell(part, min_cell),
                                                 "counts": _counts(part, min_cell)}))
        print(f"run {run_id} (split seed {settings['split_seed']}): {json.dumps(_counts(part, min_cell))}")


def _recipe(cfg) -> dict:
    """Upstream arguments + the epoch training stops after (replicate.stop_epoch; null = all epochs)."""
    r = cfg["replicate"]
    stop = r["epochs"] if r["stop_epoch"] is None else r["stop_epoch"]
    if not 1 <= stop <= r["epochs"]:
        raise SystemExit(f"replicate.stop_epoch must lie between 1 and replicate.epochs ({r['epochs']}), got {stop}")
    return {**{k: r[k] for k in RECIPE}, "stop_epoch": stop}


def stage_train(cfg, runs):
    """One upstream training per run id, with experiment 2's arguments. A failed run stops everything: nothing is
    retried with other settings (in particular, never a smaller batch)."""
    recipe = _recipe(cfg)
    for run_id in runs:
        d = _run_dir(cfg, run_id)
        if not (d / "data.json").exists():
            raise SystemExit(f"{d / 'data.json'} not found: run the `tfrecords` stage for run {run_id} first")
        if (d / "train.json").exists() and json.loads((d / "train.json").read_text())["recipe"] == recipe:
            print(f"run {run_id}: already trained, skipped")
            continue
        results = d / "results"
        shutil.rmtree(results, ignore_errors=True)  # upstream also empties its results folder before each run
        (d / "train.json").unlink(missing_ok=True)
        results.mkdir()
        stop = ["--stop-epoch", str(recipe["stop_epoch"])] if recipe["stop_epoch"] < recipe["epochs"] else []
        cmd = [sys.executable, str(SHIM), *stop, str(VENDORED), "--tfrec_dir", (d / "tfrec").as_posix(),
               "--dataset", DATASET, "--results", results.as_posix(), "--epochs", str(recipe["epochs"]),
               "--batch_size", str(recipe["batch_size"]), "--img_sizes", str(recipe["image_size"]),
               "--exec", str(run_id), "--verbose", "2", "--model", recipe["model"]]
        env = {k: v for k, v in os.environ.items() if k != RANDOM_INIT_ENV}
        env.update(MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")  # no window; model.summary() prints box characters
        if not recipe["pretrained"]:
            env[RANDOM_INIT_ENV] = "1"
        print(f"== run {run_id}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        rc = subprocess.run(cmd, env=env).returncode
        outputs = [results / f"{recipe['model']}-{run_id}.csv", results / f"{DATASET}-{run_id}-thresholds.csv"]
        if not rc and all(f.exists() for f in outputs) and len(pd.read_csv(outputs[0])) != recipe["stop_epoch"]:
            raise SystemExit(f"run {run_id}: the log holds {len(pd.read_csv(outputs[0]))} epochs, not "
                             f"{recipe['stop_epoch']}. Stopped.")
        if rc or not all(f.exists() for f in outputs):
            raise SystemExit(f"upstream training failed for run {run_id} (exit code {rc}). Stopped; no other run "
                             f"was started. If it ran out of memory (batch {recipe['batch_size']} needed about "
                             "20 GB upstream), report that: do not lower replicate.batch_size on your own.")
        (d / "train.json").write_text(json.dumps({
            "recipe": recipe, "wall_seconds": round(time.time() - t0, 1),
            "environment": {"tensorflow": version("tensorflow"), "keras": version("keras"),
                            "python": platform.python_version(), "machine": platform.machine(),
                            "cpu_count": os.cpu_count()}}))


def summarize(values) -> dict:
    """mean, SD (n-1) and the 95% t-interval of the mean."""
    n, mean = len(values), float(np.mean(values))
    if n < 2:
        return {"n": n, "mean": mean, "sd": None, "ci95": None}
    sd = float(np.std(values, ddof=1))
    half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return {"n": n, "mean": mean, "sd": sd, "ci95": [mean - half, mean + half]}


def verdict(mean: float, target: float, tolerance: float) -> str:
    return "pass" if abs(mean - target) <= tolerance + 1e-9 else "fail"


def stage_aggregate(cfg):
    """reports/<run>/araujo_replication.{json,md}: per-run AUC and counts, never a per-image value."""
    r, runs, first = cfg["replicate"], [], None
    for f in sorted(Path(cfg["paths"]["run_dir"]).glob("run_*/train.json")):
        d, run_id = f.parent, int(f.parent.name[4:])
        data, train = json.loads((d / "data.json").read_text()), json.loads(f.read_text())
        key = (train["recipe"], {k: v for k, v in data["settings"].items() if k != "split_seed"}, train["environment"])
        first = first or key
        if key != first:
            raise SystemExit(f"{d} was made with another recipe, label or environment than the first run; "
                             "runs that differ cannot be averaged. Rebuild or remove it.")
        if data["settings"]["split_seed"] != _data_settings(cfg, run_id)["split_seed"]:
            raise SystemExit(f"{d} was split with seed {data['settings']['split_seed']}, but replicate.split_seed now "
                             f"asks for {_data_settings(cfg, run_id)['split_seed']}. Runs on a fixed split and runs "
                             "on per-run splits cannot be averaged. Rebuild or remove it.")
        if "suppressed" in data["counts"]["test"].values():  # same rule as run.disclosure_gate
            raise SystemExit(f"Disclosure gate: the test split of run {run_id} has a cell under "
                             f"{cfg['eval']['min_cell']}, so its AUC would describe a small cell. No report was "
                             "written. Use more patients (raise subset_patients).")
        log = pd.read_csv(d / "results" / f"{train['recipe']['model']}-{run_id}.csv")
        if len(log) != train["recipe"]["stop_epoch"]:
            raise SystemExit(f"{d}: the log holds {len(log)} epochs, not {train['recipe']['stop_epoch']}. Train it again.")
        roc = pd.read_csv(d / "results" / f"{DATASET}-{run_id}-thresholds.csv")
        runs.append({"run": run_id, "split_seed": data["settings"]["split_seed"], "epochs": len(log),
                     "auc_keras": float(log["val_AUC"].iloc[-1]), "auc_sklearn": float(auc(roc["fpr"], roc["tpr"])),
                     "training_seconds": round(float(log["time_elapsed"].sum()), 1), "counts": data["counts"],
                     "split_percent": _split_percent(data["counts"]), "total": data["total"]})
    if not runs:
        raise SystemExit("no finished run found: run the `tfrecords` and `train` stages first")
    recipe, settings, environment = first
    # A verdict needs the paper's population and protocol: another cohort, split fraction, patient subset, batch
    # size, epoch schedule or random weights is never a result, and each such difference is named.
    failures = protocol_failures(recipe, settings)
    full = not failures
    k, s = summarize([x["auc_keras"] for x in runs]), summarize([x["auc_sklearn"] for x in runs])
    up = upstream_target(recipe["stop_epoch"])  # the same epoch of upstream's own logs
    target, tol = round(up["mean"], 4), r["tolerance"]
    # The same patients and labels as the paper? Counted on the whole cohort (the same for every run).
    ours, note = runs[0]["total"], r.get("count_mismatch_note")
    counts_match = ours == PAPER
    validity = ("not_applicable" if failures else "valid" if counts_match
                else f"counts differ, justified: {note}" if note else UNVALIDATED)
    res = {
        "paper": "Araujo & Navaux 2026, SBCAS, https://doi.org/10.5753/sbcas_estendido.2026.21203",
        "verdict": verdict(k["mean"], target, tol) if full else "not_applicable",
        "reason": "; ".join(failures) or None,  # why the verdict is not_applicable
        "validity": validity, "counts_match": counts_match, "counts": {"ours": ours, "paper": PAPER},
        "count_mismatch_note": None if counts_match else note,
        "upstream": UPSTREAM, "upstream_result": UPSTREAM_RESULT,
        "cohort": settings["cohort"], "label": {"name": settings["label"], "rule": LABELS[settings["label"]][1]},
        "split": {"mode": "per_run" if r["split_seed"] is None else "fixed", "seed": r["split_seed"]},
        "data_settings": settings, "recipe": recipe, "full_recipe": full, "environment": environment,
        "target": {"auc": target, "tolerance": tol, "band": [round(target - tol, 6), round(target + tol, 6)],
                   "metric": "auc_keras", "upstream_at_same_epoch": up},
        "n_runs_done": len(runs), "n_runs_planned": r["n_runs"], "complete": len(runs) >= r["n_runs"],
        "runs": runs, "auc_keras": k, "auc_sklearn": s,
        "mean_training_seconds": float(np.mean([x["training_seconds"] for x in runs])),
        "sklearn_in_band": verdict(s["mean"], target, tol) == "pass" if full else None,
        "deviations_code_vs_paper": DEVIATIONS, "assumptions": [n for n in (stop_note(recipe), split_note(r["split_seed"], settings["test_fraction"]),
                                    *ASSUMPTIONS) if n],
        "shim_patches": SHIM_PATCHES + (["Training is stopped by a callback after epoch "
                                         f"{recipe['stop_epoch']} (--stop-epoch); upstream's arguments are unchanged."]
                                        if stop_note(recipe) else []),
    }
    _, rep = _dirs(cfg)
    (rep / "araujo_replication.json").write_text(json.dumps(res, indent=2))
    (rep / "araujo_replication.md").write_text(report_md(res), encoding="utf-8")
    print(f"{len(runs)} run(s): Keras val_AUC {_pm(k, '+/-')}, sklearn AUC {_pm(s, '+/-')}, verdict {res['verdict']}"
          + (f" ({res['reason']})" if failures else f", validity: {validity}"))
    print(f"aggregate report written to {rep}")


def _split_percent(counts: dict) -> dict:
    """Share of each side in images, patients and positives, in percent (None where a count is suppressed)."""
    out = {"train": {}, "test": {}}
    for key in ("images", "patients", "positives"):
        a, b = counts["train"][key], counts["test"][key]
        known = isinstance(a, int) and isinstance(b, int) and a + b > 0
        out["train"][key] = round(100 * a / (a + b), 2) if known else None
        out["test"][key] = round(100 * b / (a + b), 2) if known else None
    return out


def _pm(s: dict, pm="±") -> str:  # the console gets "+/-": not every Windows code page has the sign
    return f"{s['mean']:.4f}" + (f" {pm} {s['sd']:.4f}" if s["sd"] is not None else "")


def _yes(flag: bool) -> str:
    return "yes" if flag else "NO"


def report_md(res: dict) -> str:
    t, k, s, rec = res["target"], res["auc_keras"], res["auc_sklearn"], res["recipe"]
    up, u, early = t["upstream_at_same_epoch"], res["upstream_result"], rec["stop_epoch"] < rec["epochs"]
    ratio = _ratio(res["data_settings"]["test_fraction"])
    ci = lambda x: "n/a (one run)" if x["ci95"] is None else f"[{x['ci95'][0]:.4f}; {x['ci95'][1]:.4f}]"  # noqa: E731
    status = {"pass": "PASS", "fail": "FAIL", "not_applicable": "NOT A RESULT"}
    ours, p, valid = res["counts"]["ours"], res["counts"]["paper"], res["validity"]
    flag = ("NOT A RESULT: " if res["verdict"] == "not_applicable" else "" if res["counts_match"] else
            "UNVALIDATED (cohort/label counts differ from the paper): " if valid == UNVALIDATED else
            "COUNTS DIFFER FROM THE PAPER (justified by the owner): ")
    lines = [
        f"# {flag}Replication: Araújo & Navaux 2026 (MobileNet, referable DR, BRSET diabetes patients)", "",
        f"Upstream code: {res['upstream']['repo']} @ `{res['upstream']['commit'][:7]}`, `diabetic_retinopathy.py` "
        "run unmodified (byte-identical; started through `araujo_shim.py`).", "",
        f"**Verdict: {status[res['verdict']]}**"
        + ("" if res["complete"] else f" (interim: {res['n_runs_done']} of {res['n_runs_planned']} runs)")
        + (f". Not the replication protocol: {res['reason']}." if res["reason"] else ""), "",
        f"**Validity: {valid}**" + ("" if res["counts_match"] else
                                    ". The numbers below are not those of the paper's cohort and label, so the "
                                    "verdict compares another population with the paper's result."), "",
        "| | images | patients | positives |", "|---|---|---|---|",
        f"| this run: cohort `{res['cohort']}`, label `{res['label']['name']}` ({res['label']['rule']}) | "
        f"{ours['images']} | {ours['patients']} | {ours['positives']} |",
        f"| paper, section 3.1 | {p['images']} | {p['patients']} | {p['positives']} |",
        f"| equal | {_yes(ours['images'] == p['images'])} | {_yes(ours['patients'] == p['patients'])} | "
        f"{_yes(ours['positives'] == p['positives'])} |", "",
        *([f"Owner's note on the difference (replicate.count_mismatch_note): {res['count_mismatch_note']}", ""]
          if res["count_mismatch_note"] else []),
        f"Target: mean AUC {t['auc']} ± {t['tolerance']}, i.e. {t['band'][0]}–{t['band'][1]}. The compared number is "
        f"the Keras `val_AUC` after epoch {up['epoch']}, where training {'stops' if early else 'ends'}. Upstream's 10 "
        f"public MobileNet logs give {up['mean']:.4f} ± {up['sd']:.4f} at that epoch (row index {up['log_row_index']}; "
        f"the `epoch` column counts from 0 and reads {up['log_row_index']})."
        + (f" Upstream's published result, after {u['epochs']} epochs, is {u['mean_auc']} ± {u['sd_auc']} "
           "(`results.csv`); that is not the number compared here." if early else
           " This is the number upstream's `results.csv` averages.")
        + (f" With one run, the mean is that run's value; upstream's single runs at this epoch lie between "
           f"{up['min']:.4f} and {up['max']:.4f}." if k["n"] == 1 else ""), "",
        "| metric | runs | mean ± SD | 95% CI of the mean | in band |", "|---|---|---|---|---|",
        f"| Keras `val_AUC` after epoch {up['epoch']} (compared) | {k['n']} | {_pm(k)} | {ci(k)} | "
        f"{ {'pass': 'yes', 'fail': 'no'}.get(res['verdict'], 'n/a')} |",
        f"| sklearn roc_curve/auc, same model | {s['n']} | {_pm(s)} | {ci(s)} | "
        f"{ {True: 'yes', False: 'no'}.get(res['sklearn_in_band'], 'n/a')} |", "",
        f"Cohort `{res['cohort']}`, label `{res['label']['name']}` ({res['label']['rule']}). Recipe: {rec['model']}, "
        f"{rec['stop_epoch']} epochs trained (learning-rate schedule of {rec['epochs']}), batch {rec['batch_size']}, {rec['image_size']} px, ImageNet weights: "
        f"{'yes' if rec['pretrained'] else 'NO'}. Patient subset: {res['data_settings']['subset_patients'] or 'none'}. "
        + (f"One fixed {ratio} patient split for all runs (split seed {res['split']['seed']}). "
           if res["split"]["mode"] == "fixed" else f"A new {ratio} patient split per run (split seed = run id). ") +
        f"Mean training time {res['mean_training_seconds']:.0f} s per run "
        f"(upstream {u['mean_seconds_per_run']} s for {u['epochs']} epochs).", "",
        "Environment: " + ", ".join(f"{a} {b}" for a, b in res["environment"].items()) + ".", "",
        "## Runs", "",
        "| run | split seed | epochs | Keras val_AUC | sklearn AUC | train images / patients / positives | "
        "test images / patients / positives | training (s) |", "|---|---|---|---|---|---|---|---|",
    ]

    def cell(x, side):  # count (share of train + test) per column
        pct = x["split_percent"][side]
        return " / ".join(f"{x['counts'][side][c]}" + ("" if pct[c] is None else f" ({pct[c]:.2f}%)")
                          for c in ("images", "patients", "positives"))

    for x in res["runs"]:
        lines.append(f"| {x['run']} | {x['split_seed']} | {x['epochs']} | {x['auc_keras']:.4f} | {x['auc_sklearn']:.4f} "
                     f"| {cell(x, 'train')} | {cell(x, 'test')} | {x['training_seconds']:.0f} |")
    lines += ["", f"Percentages are each side's share of train + test; the split asks for {ratio} of patients. "
              f"Upstream's split: {u['train_images']} training ({u['train_positives']} positive) and "
              f"{u['test_images']} test images ({u['test_positives']} positive), i.e. 69.95% / 30.05% of images and "
              "70.00% / 30.00% of positives.",
              "", "This split exists for the replication only. Its results are never used to select or tune "
              "our own models, which keep the 70/15/15 split and the holdout protocol."]
    for title, items in (("Differences between the upstream code and the paper (the code is followed)",
                          res["deviations_code_vs_paper"]), ("Our assumptions", res["assumptions"]),
                         ("Changes made by the shim (the vendored script is not edited)", res["shim_patches"])):
        lines += ["", f"## {title}", "", *(f"- {i}" for i in items)]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.replicate.araujo")
    ap.add_argument("stage", choices=["labels", "tfrecords", "train", "aggregate"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", help="default configs/replicate_araujo.yaml; configs/replicate_araujo_smoke.yaml "
                                     "for the bug check (own run/report folders)")
    ap.add_argument("--runs", type=int, nargs="+", help="run ids for tfrecords/train (default 1..replicate.n_runs)")
    a = ap.parse_args(argv)
    cfg = load(a.config, a.preset)
    runs = a.runs or list(range(1, cfg["replicate"]["n_runs"] + 1))
    print(f"== {a.stage} ==", flush=True)
    if a.stage == "labels":
        stage_labels(cfg)
    elif a.stage == "aggregate":
        stage_aggregate(cfg)
    else:
        {"tfrecords": stage_tfrecords, "train": stage_train}[a.stage](cfg, runs)


if __name__ == "__main__":
    main()
