"""External validation: the locked models of the final holdout, applied unchanged to mBRSET.

    python -m brset_fusion.external --config config.local.yaml --preset configs/fm_diabetes_full.yaml \
        --dataset mbrset --data-dir <folder> --dry-run     # column names and rounded counts only; writes nothing
    python -m brset_fusion.external --config config.local.yaml --preset configs/fm_diabetes_full.yaml \
        --dataset mbrset --data-dir <folder>               # ONCE

The protocol is docs/external/mbrset-protocol.md, written before the data were opened; its sha256 goes into the lock.
Nothing is fitted, tuned or recalibrated here. The order of main() is the protocol:

1. prior: stops when external_mbrset_lock.json lists a completed run, or an unfinished one without
   --resume-after-failure. Not for --dry-run, which writes nothing.
2. preflight, before any mBRSET label is read: holdout_lock.json is completed; frozen.joblib and the CNN checkpoint
   have the sha256 of that lock; the embedding precision is the one of the holdout; the data folder, the label file
   and the image folder exist.
3. A real run only, still before any mBRSET label: locked. holdout.thaw takes the snapshot as it is (and stops when
   the config, split.csv or the development data differ from it), holdout.verify applies the frozen models to the
   BRSET val_b images and requires their stored val_b probabilities. The BRSET test split is not read.
4. load: the label file is read (READ, and OPTIONAL when present), mapped as the protocol says (map_labels) and
   counted. --dry-run prints the schema and the rounded counts and ends here.
5. The lock is written: hashes of the label file, protocol, snapshot, checkpoint and holdout lock, the thresholds
   (Youden on val_b from the snapshot; sensitivity >= 0.90 on val_b, sens_thresholds) and the margin.
6. Only then the models see mBRSET images (predict), the metrics are taken (evaluate) and external_mbrset.md / .json
   are written; the lock is then set to `completed`.

Aggregates and hashes only in the report folder: no patient id, image id or file name. Descriptive counts follow the
small-cell rule of the EDA report (eda.merge_groups, then multiples of 5). Per-image output (embeddings,
predictions.csv) stays in run_dir/external_mbrset/."""
import argparse
import json
import math
import time
import uuid
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

from . import cnn_cv, holdout, probe, stage4
from .config import load_config
from .data import _missing, _norm, unreadable_images
from .data import _show as _values
from .eda import _round, merge_groups
from .embed import check_ids, extract, precision
from .evaluate import age_band
from .holdout import FROZEN, RFG, _sha, _write
from .inference import Fold, paired_patient_bootstrap
from .probe import DEV, check_split
from .run import _with_split, disclosure_gate

LABELS, IMAGES = "labels_mbrset.csv", "images"  # in --data-dir, unless --labels / --image-dir say otherwise
LOCK = "external_mbrset_lock.json"
OWN = ("external_mbrset.json", "external_mbrset.md")
PROTOCOL = Path(__file__).resolve().parents[2] / "docs" / "external" / "mbrset-protocol.md"
READ = ("patient", "file", "final_icdr", "final_quality")  # required; with OPTIONAL the only columns that are read
# secondary analyses (protocol, section 10a): a column the file does not have leaves its analysis out
OPTIONAL = ("final_edema", "sex", "age")
GRADES = ("0", "1", "2", "3", "4")
QUALITY = {"yes": "adequate", "1": "adequate", "no": "inadequate", "0": "inadequate"}
EDEMA = {"yes": 1.0, "1": 1.0, "no": 0.0, "0": 0.0}  # any other value counts as empty: no reference from this column
SEX = {"0": "female", "1": "male", "female": "female", "male": "male"}  # as documented for mBRSET; else `missing`
BANDS = ("<50", "50-64", ">=65")  # evaluate.age_band, the bands of the EDA report
MISSING, MIXED = "missing", "inconsistent"  # a patient value that is absent, or differs between the patient's rows
SUBGROUP_MODEL = "F1"  # subgroups are given for the primary patient model, as in the holdout report
EXTENSIONS = (".jpg", ".jpeg", ".png")
MARGIN = 0.02  # non-inferiority margin of H-ext2, in AUROC (protocol, section 10)
SENSITIVITY = 0.90  # the secondary, sensitivity-anchored threshold on val_b (protocol, section 7)
NO_GRADE, NO_REFERENCE = "no grade", "no reference standard"
CONTRASTS = (("F1-CNN", "F1"), ("CNN", "Q0"), (RFG, "Q0"))  # a - b on the same patients or images; the first is H-ext2
UNREAD = "No mBRSET label was read and no mBRSET image was opened."
CNN_INPUT = {True: "every 512 px crop re-encoded as the holdout's image cache stores it (JPEG quality 95), in memory; no "
                   "cache file was written",
             False: "the 512 px crop as decoded; the holdout ran without the image cache"}
LOCK_NOTE = ("Written after the locked models were verified and the mBRSET labels were mapped and counted, and before "
             "any model saw an mBRSET image. The models, thresholds, label mapping and margin were fixed before the "
             "label file was read (hashes below; the protocol is in git). From the first attempt on, mBRSET counts as "
             "used: the command refuses to run again, and after a failed run only --resume-after-failure continues, "
             "with the same label file, protocol, snapshot, checkpoint and thresholds, as a further attempt listed "
             "here. This file is committed, so every attempt is in the git history.")
NOTES = [
    "No model was fitted, tuned or recalibrated on mBRSET. The models, hyperparameters and Youden thresholds are those "
    "of the completed holdout (frozen.joblib and the CNN checkpoint, checked by sha256). Before any mBRSET label was "
    "read, the frozen models reproduced their stored BRSET val_b probabilities.",
    "Preprocessing is the code path and the settings of the holdout; only the image folder differs. mBRSET photos are "
    "close to square, so the centre crop cuts little of them and the retina fills less of the input than in BRSET. "
    "This is part of the shift under test and is not corrected.",
    "Reference standard: final_icdr >= 2. Images without a grade have no reference standard: they are predicted and "
    "counted, enter the all-images patient scores and the referral rates, and enter no accuracy metric. They are "
    "probably not missing at random, so accuracy on graded images is an upper bound on performance in use.",
    "95% CI: percentile interval of the patient bootstrap (whole patients resampled; per patient every patient is one "
    "unit). The sensitivity-anchored threshold rests on the few referable patients of val_b and is unstable. "
    "Sensitivity at 90% specificity is read off the mBRSET ROC curve and is a data-chosen point.",
    "Calibration slope and intercept describe probabilities that were not calibrated for this use: Q0 may be fitted "
    "with balanced class weights, the CNN uses class-weighted BCE, and the patient scores are aggregates of image "
    "probabilities. Nothing is corrected.",
    "H-ext1 compares two independent samples with a normal approximation built from the two bootstrap intervals; it is "
    "rough near AUROC = 1. A difference between the two data sets mixes the change of camera with the change of case "
    "mix (prevalence and severity of retinopathy, image quality, graders) and cannot be assigned to the camera alone. "
    "Only H-ext2 is a confirmatory test; every other number is descriptive.",
    "mBRSET comes from the group that released BRSET and follows the same labelling protocol (two graders with "
    "adjudication). It is external in camera, site, time and graders, not in institution. Grade 4 includes post-laser "
    "status. The CNN is one network (one training seed).",
    "The label counts were seen before the lock (a --dry-run prints them). They cannot change a model, a threshold, "
    "the mapping or the margin, which are fixed by hashes and by the protocol.",
]


def prior(out: Path, resume: bool) -> list[dict]:
    """The attempts already in the lock ([] for a first run). Exits unless this run may use mBRSET. Reads report
    files of this folder only."""
    f = out / LOCK
    if not f.exists():
        if resume:
            raise SystemExit(f"--resume-after-failure was given, but {f} does not exist: no external run has started "
                             "here, so there is nothing to resume. Run the command without the flag.")
        left = [n for n in OWN if (out / n).exists()]
        if left:
            raise SystemExit(f"{out} holds {', '.join(left)} but no {LOCK}: these files may come from an earlier "
                             f"external run, and they would be overwritten. {UNREAD}")
        return []
    attempts = json.loads(f.read_text())["attempts"]
    last = attempts[-1]
    if last["status"] == "completed":
        raise SystemExit(f"{f}: the external validation on mBRSET was completed on {last['finished_utc']} (attempt "
                         f"{last['attempt']}). mBRSET is evaluated once. {UNREAD}"
                         + (" --resume-after-failure applies only after a failed run." if resume else ""))
    if not resume:
        raise SystemExit(f"{f}: attempt {last['attempt']} started on {last['started_utc']} and did not finish (status "
                         f"`{last['status']}`), so mBRSET images may have been scored. {UNREAD} To run again, add "
                         "--resume-after-failure: the new run is recorded as a further attempt.")
    # ponytail: no mutex; do not start two runs at once. holdout.mutex if that ever happens
    return [{**a, "status": "interrupted"} if a["status"] == "started" else a for a in attempts]


def preflight(cfg, out: Path, work_h: Path, labels: Path, images: Path) -> dict:
    """Before any mBRSET label is read: the completed holdout and its locked files, by sha256, and the data folders.
    Returns the attempts of holdout_lock.json and the hashes that go into the external lock."""
    def stop(why):
        raise SystemExit(f"External validation refused: {why} {UNREAD}")

    if cfg["cohort"] != "diabetes":
        stop("the CNN was trained for the diabetes cohort only, and every mBRSET patient has diabetes; use "
             "--preset configs/fm_diabetes_full.yaml.")
    f = out / holdout.LOCK
    attempts = json.loads(f.read_text())["attempts"] if f.exists() else []
    if not attempts or attempts[-1]["status"] != "completed" or not (out / "final_holdout.json").is_file():
        stop(f"{f} does not list a completed holdout (or final_holdout.json is missing). The models are locked by the "
             "final holdout; run that first.")
    last = attempts[-1]
    fixed, snap = last["fixed_before_test"], work_h / FROZEN
    if not snap.is_file() or _sha(snap) != fixed.get("snapshot_sha256"):
        stop(f"{snap} is missing or is not the snapshot recorded in {f.name} (sha256).")
    cnn = joblib.load(snap)["cnn"]  # the file the lock vouches for
    ckpt = cnn and work_h / cnn["ckpt"]
    if not cnn or not ckpt.is_file() or _sha(ckpt) != fixed.get("cnn_checkpoint_sha256"):
        stop(f"the CNN checkpoint in {work_h} is missing or is not the one recorded in {f.name} (sha256).")
    was = last["inputs"]["stage4_selection"]["dev_inputs"]["precision"]
    if precision(cfg) != was:
        stop(f"the holdout made its embeddings in {was} and this run would use {precision(cfg)} (fp16 = CUDA, fp32 = "
             "CPU). Run on the machine and device of the holdout.")
    if not PROTOCOL.is_file():
        stop(f"{PROTOCOL} not found: the protocol is hashed into the lock.")
    for path, what, flag in ((labels, "label file", "--labels"), (images, "image folder", "--image-dir")):
        if not (path.is_file() if flag == "--labels" else path.is_dir()):
            stop(f"the mBRSET {what} {path} was not found; pass {flag} (see --data-dir).")
    return {"attempts": attempts,
            "hashes": {"protocol_sha256": _sha(PROTOCOL), "snapshot_sha256": fixed["snapshot_sha256"],
                       "cnn_checkpoint_sha256": fixed["cnn_checkpoint_sha256"], "holdout_lock_sha256": _sha(f)}}


def locked(cfg, attempts: list, work_h: Path) -> tuple[dict, object, pd.DataFrame, dict]:
    """The locked models, loaded and checked the way a resumed holdout loads them, before any mBRSET label is read.
    Development rows of BRSET only (the test split stays unread). holdout.thaw fits nothing and stops when the
    config, split.csv, the development data, the model list or the CNN recipe differ from the snapshot;
    holdout.verify loads the CNN checkpoint and requires the stored val_b probabilities. Returns the frozen models
    and thresholds, the loaded network, the development rows and the largest val_b difference per model."""
    try:
        rows = _with_split(cfg, DEV)
        check_split(rows, DEV)
        Q, eye = stage4.extras(rows, cfg)
        sel = holdout.load_selections(cfg, rows, Q, eye)
        E = {b: extract(b, rows["image_id"], cfg)[0] for b in (cfg["stage4"]["backbone"], RFG)}
        fixed = holdout.thaw(attempts, holdout.lock_inputs(sel), rows, cfg, work_h)
        net, diff = holdout.verify(fixed, rows, E, cfg)
    except SystemExit as err:
        raise SystemExit(f"External validation refused: the locked models could not be verified. {UNREAD} Cause: "
                         f"{err}") from None
    if fixed["thresholds"] != attempts[-1]["fixed_before_test"]["thresholds_val_b"]:
        raise SystemExit(f"External validation refused: the thresholds of the snapshot are not those of "
                         f"{holdout.LOCK}. {UNREAD}")
    return fixed, net, rows, diff


def sens_threshold(y, p, target=SENSITIVITY) -> float:
    """The highest threshold t at which `p >= t` has a sensitivity of at least `target`."""
    pos = np.sort(np.asarray(p, float)[np.asarray(y) == 1])[::-1]
    return float(pos[math.ceil(target * len(pos) - 1e-9) - 1])


def sens_thresholds(fixed: dict, rows) -> dict:
    """The secondary threshold of every model, from val_b alone: the stored val_b probabilities of the snapshot and
    the val_b labels, per image for the image models and per patient for F0 / F1 / F1-CNN (as holdout.fit_models
    takes the Youden thresholds)."""
    vb = (rows["split"] == "val_b").to_numpy()
    y, pid = rows["y"].to_numpy()[vb], holdout._patients(rows["patient_id"].to_numpy()[vb])
    thr = {n: sens_threshold(y, s) for n, s in fixed["val_b"].items()}
    yp = stage4.patient_labels(y, pid, pid.max() + 1)
    thr.update({n: sens_threshold(yp, s) for n, s in holdout.patient_scores(fixed["val_b"], pid).items()})
    return thr


def read_labels(path: Path, cfg) -> tuple[pd.DataFrame, dict]:
    """The columns of READ and those of OPTIONAL that the file has, as text, and the schema facts: every column name
    of the file and the distinct values of the label columns and of `sex` (single ages are not printed). The other
    columns are not loaded. Stops when a column of READ is missing. Never returns an id or a file name in the
    facts."""
    columns = list(pd.read_csv(path, nrows=0).columns)  # the header line only
    absent = [c for c in READ if c not in columns]
    if absent:
        raise SystemExit(f"the label file has no column {absent}; its columns are {columns}. Nothing was written.")
    use = [*READ, *(c for c in OPTIONAL if c in columns)]
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=use)
    k = cfg["schema"]["low_cardinality_max"]
    return raw, {"columns": columns, "columns_read": use,
                 "values": {c: _values(set(_norm(raw[c])), k) for c in use if c.startswith("final_") or c == "sex"}}


def map_labels(raw: pd.DataFrame, cfg) -> tuple[pd.DataFrame, str]:
    """The label mapping of the protocol (section 3). One row per image: image_id (the file name without its
    extension), patient_id, grade ("0".."4" or NO_GRADE), y (1 = final_icdr >= target_threshold, 0, NaN without a
    grade) and quality (adequate / inadequate / unknown). Also returns the image extension. A value the protocol
    does not name stops the run; no rule is invented here.

    For the secondary analyses, when the file has the column: y_dme (referable including macular oedema:
    final_icdr >= 2 OR final_edema = yes; an empty or unknown final_edema is treated like an empty final_icdr, so
    the label is 1 when either column says so, 0 when both say no, and NaN otherwise), sex (female / male /
    missing) and age_band (evaluate.age_band). None of these stops the run."""
    def stop(why):
        raise SystemExit(f"mBRSET labels: {why} The protocol names no rule for this, so nothing was mapped, locked or "
                         "predicted. Amend docs/external/mbrset-protocol.md in git first.")

    k = cfg["schema"]["low_cardinality_max"]
    file, patient = raw["file"].str.strip(), raw["patient"].str.strip()
    if _missing(file, cfg).any() or _missing(patient, cfg).any() or file.duplicated().any():
        stop("`file` or `patient` has empty values, or `file` is not unique.")
    ext = file.map(lambda f: Path(f).suffix if Path(f).suffix.lower() in EXTENSIONS else "")
    if ext.str.lower().nunique() != 1:
        stop(f"`file` mixes extensions {sorted(set(ext.str.lower()))}.")
    ids = pd.Series([f[:len(f) - len(e)] for f, e in zip(file, ext)], index=raw.index)
    grade, no_grade = _norm(raw["final_icdr"]), _missing(raw["final_icdr"], cfg)
    if not grade[~no_grade].isin(GRADES).all():
        stop(f"`final_icdr` has values outside 0-4: {_values(set(grade[~no_grade]) - set(GRADES), k)}.")
    q, no_q = _norm(raw["final_quality"]), _missing(raw["final_quality"], cfg)
    if not q[~no_q].isin(list(QUALITY)).all():
        stop(f"`final_quality` has values other than yes/no: {_values(set(q[~no_q]) - set(QUALITY), k)}.")
    y = (pd.to_numeric(grade.where(~no_grade)) >= cfg["target_threshold"]).astype(float).where(~no_grade)
    d = pd.DataFrame({"image_id": ids, "patient_id": patient, "grade": grade.where(~no_grade, NO_GRADE), "y": y,
                      "quality": q.map(QUALITY).where(~no_q, "unknown")})
    if "final_edema" in raw:
        edema = _norm(raw["final_edema"]).map(EDEMA)  # NaN: empty or not a documented value
        d["edema"] = edema.map({1.0: "yes", 0.0: "no"}).fillna("empty or unknown")
        d["y_dme"] = np.where((y == 1) | (edema == 1), 1.0, np.where((y == 0) & (edema == 0), 0.0, np.nan))
    if "sex" in raw:
        d["sex"] = _norm(raw["sex"]).map(SEX).fillna(MISSING)
    if "age" in raw:
        d["age_band"] = age_band(pd.to_numeric(_norm(raw["age"]), errors="coerce"))
    return d.reset_index(drop=True), ext.iloc[0] or ".jpg"


def data_cfg(cfg, images: Path, ext: str, work: Path) -> dict:
    """cfg with the image source swapped and nothing else: what shapes a model input (fm.image_size,
    train.image_size, the backbone entries) stays that of the holdout. The embeddings get a cache folder of their
    own. The pre-resize image cache of the CNN, whose files are named by image id alone, gets no file from another
    data set; when the holdout ran with it (paths.cache_dir of this config, which holdout.thaw checks against the
    snapshot), the network was trained and thresholded on crops stored as JPEG, so every external crop goes through
    the same encoding in memory (data.from_cache, the function of the cache itself)."""
    return {**cfg, "paths": {**cfg["paths"], "labels_csv": None, "image_dir": str(images), "image_ext": ext,
                             "embed_cache": str(work / "embeddings"), "cache_dir": None,
                             "cache_in_memory": bool(cfg["paths"].get("cache_dir"))}}


def load(labels: Path, images: Path, cfg, work: Path) -> tuple[pd.DataFrame, dict, dict]:
    """Reads and maps the label file and drops the images no model can score (file missing or not decodable).
    Returns the rows, the config of this image source and the facts for the report (schema, file counts)."""
    raw, found = read_labels(labels, cfg)
    facts = {"schema": found}
    d, ext = map_labels(raw, cfg)
    check_ids(d["image_id"])
    xcfg = data_cfg(cfg, images, ext, work)
    there = np.array([(images / f"{i}{ext}").is_file() for i in d["image_id"]])
    if not there.any():
        raise SystemExit(f"none of the {len(d)} image files was found in {images} with the extension `{ext}` (name: "
                         "the `file` column). Pass --image-dir. Nothing was written.")
    print("decoding the image files to find unreadable ones ...", flush=True)
    bad = set(unreadable_images(d.loc[there, "image_id"], xcfg))
    # a property of the download, not of a patient: printed as it is (as schema_report does for BRSET)
    facts["files"] = {"extension": ext, "n_missing": int((~there).sum()), "n_unreadable": len(bad)}
    return d[there & ~d["image_id"].isin(bad)].reset_index(drop=True), xcfg, facts


def table(cat, pat, names, min_cell, ordered=(), blocks=(), images=True) -> dict:
    """One descriptive table under the small-cell rule of the EDA report: categories are merged until every row
    stands for at least min_cell patients (eda.merge_groups), then every count is rounded to a multiple of 5. Not
    printed when a small cell is left with everything merged, or when one row is left."""
    cat, pat = np.asarray(cat), np.asarray(pat)
    names = [c for c in names if (cat == c).any()]

    def patients(group):
        return len(set(pat[np.isin(cat, group)]))

    groups = merge_groups(names, lambda g: [patients(g)], patients, min_cell, ordered, blocks) if names else None
    if groups is None or len(groups) < 2:
        return {"not_printed": f"a cell under {min_cell} patients is left with all categories merged" if groups is None
                else "one category is left after merging"}
    return {"rows": {" or ".join(g): {**({"images": _round(int(np.isin(cat, g).sum()))} if images else {}),
                                      "patients": _round(patients(g))} for g in groups}}


def per_patient(values, pat) -> pd.Series:
    """One value per patient, in np.unique order of the patient ids: the value of the patient's rows, or MIXED when
    they differ."""
    return pd.Series(np.asarray(values)).groupby(np.asarray(pat)).agg(lambda v: v.iloc[0] if v.nunique() == 1 else MIXED)


def describe(d: pd.DataFrame, min_cell) -> dict:
    """Rounded counts of the mapped labels: what --dry-run prints and what the report opens with. The tables of the
    secondary analyses are there when the file has their columns."""
    pat = d["patient_id"].to_numpy()
    by = d.groupby("patient_id")
    target, words = ["referable", "not referable", NO_REFERENCE], {1.0: "referable", 0.0: "not referable"}
    referable = by["y"].max().map(words).fillna(NO_REFERENCE)
    n_img = by.size().clip(upper=5).astype(str).replace("5", "5 or more")
    graded = np.where(d["grade"] == NO_GRADE, NO_GRADE, "graded")
    both = [f"{g}, {q}" for g in ("graded", NO_GRADE) for q in ("adequate", "inadequate", "unknown")]
    res = {"images": _round(len(d)), "patients": _round(len(by)), "min_cell": min_cell,
           "final_icdr": table(d["grade"], pat, [*GRADES, NO_GRADE], min_cell, GRADES, (GRADES[:2], GRADES[2:])),
           "target_per_image": table(d["y"].map(words).fillna(NO_REFERENCE), pat, target, min_cell),
           "final_quality": table(d["quality"], pat, ["adequate", "inadequate", "unknown"], min_cell),
           "grade_by_quality": table(pd.Series(graded) + ", " + d["quality"], pat, both, min_cell),
           "target_per_patient": table(referable, referable.index, target, min_cell, images=False),
           "images_per_patient": table(n_img, n_img.index, ["1", "2", "3", "4", "5 or more"], min_cell,
                                       ["1", "2", "3", "4", "5 or more"], images=False)}
    if "y_dme" in d:
        dme = by["y_dme"].max().map(words).fillna(NO_REFERENCE)
        res.update(final_edema=table(d["edema"], pat, ["yes", "no", "empty or unknown"], min_cell),
                   target_dme_per_image=table(d["y_dme"].map(words).fillna(NO_REFERENCE), pat, target, min_cell),
                   target_dme_per_patient=table(dme, dme.index, target, min_cell, images=False))
    for col, names, ordered in (("sex", ["female", "male", MISSING, MIXED], ()), ("age_band", [*BANDS, MISSING, MIXED], BANDS)):
        if col in d:
            one = per_patient(d[col], pat)
            res[col] = table(one, one.index, names, min_cell, ordered, images=False)
    return res


def predict(d: pd.DataFrame, fixed: dict, net, xcfg) -> tuple[dict, dict]:
    """Image probabilities of the locked models for every row of d, as holdout.open_test makes them for the test
    split: embed.extract with the holdout settings, the frozen pipelines as they are, the loaded CNN. Nothing is
    fitted. Returns model -> probabilities and the extraction facts per backbone."""
    te = {b: extract(b, d["image_id"], xcfg) for b in dict.fromkeys(b for _, b in fixed["fitted"].values())}
    p = {n: m.predict_proba(te[b][0])[:, 1] for n, (m, b) in fixed["fitted"].items()}
    p["CNN"] = cnn_cv.predict_net(net, d.assign(y=d["y"].fillna(0).astype(int)), xcfg).astype(float)  # y: unused
    keep = ("dim", "image_size", "device", "fp16", "extract_seconds", "peak_gpu_mb")
    return p, {b: {**{k: m[k] for k in keep}, "n_extracted": _round(m["n_extracted"])} for b, (_, m) in te.items()}


def calibration(y, p) -> tuple[float, float]:
    """Calibration slope (b of logit P(y) = a + b * logit(p)) and calibration-in-the-large (a with b fixed at 1), by
    Newton steps on the two small likelihoods. NaN when a fit does not converge (separated classes)."""
    y, x = np.asarray(y, float), logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))

    def fit(X, offset):
        b = np.zeros(X.shape[1])
        for _ in range(50):
            mu = expit(X @ b + offset)
            try:
                step = np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]), X.T @ (y - mu))
            except np.linalg.LinAlgError:
                break
            b += step
            if not np.isfinite(b).all() or np.abs(b).max() > 1e3:
                break
            if np.abs(step).max() < 1e-8:
                return b
        return np.full(X.shape[1], np.nan)

    one = np.ones((len(y), 1))
    return float(fit(np.column_stack([one, x]), 0.0)[1]), float(fit(one, x)[0])


def rates(y, flag) -> dict:
    """Sensitivity and specificity of a referral flag."""
    return {"sensitivity": float(flag[y == 1].mean()), "specificity": float((~flag[y == 0]).mean())}


def boot(y, groups, fn, n_boot, seed) -> tuple[dict, int, dict]:
    """95% percentile interval of every value of fn(rows), whole patients resampled with replacement: the
    resamples of evaluate.paired_bootstrap_delta (same generator, same draws; a resample with one class is
    skipped). A value that is NaN in a resample (a calibration fit that did not converge) is left out of its
    interval. Returns the intervals, the number of skipped resamples and, per value that has any, the number of
    NaN resamples."""
    y = np.asarray(y)
    codes, uniq = pd.factorize(np.asarray(groups))
    rows_of = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        rows = np.concatenate([rows_of[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if y[rows].min() != y[rows].max():
            draws.append(fn(rows))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a value that is NaN in every resample: its interval is NaN
        ci = {k: [float(v) for v in np.nanpercentile([d[k] for d in draws], [2.5, 97.5])] for k in draws[0]}
    lost = {k: int(np.isnan([d[k] for d in draws]).sum()) for k in draws[0]}
    return ci, n_boot - len(draws), {k: n for k, n in lost.items() if n}


def row(y, p, thr, thr90, groups, cfg) -> dict:
    """One model on one analysis set: holdout.score (the metrics and the AUROC interval of the holdout report), the
    calibration slope and intercept, sensitivity and specificity at the sensitivity-anchored threshold, and the
    bootstrap interval of each."""
    e, y, p = cfg["eval"], np.asarray(y, int), np.asarray(p, float)

    def point(r):
        yy, pp = y[r], p[r]
        slope, intercept = calibration(yy, pp)
        return {"auprc": float(average_precision_score(yy, pp)), "brier": float(np.mean((pp - yy) ** 2)),
                "cal_slope": slope, "cal_intercept": intercept, **rates(yy, pp >= thr),
                **{f"{k}_sens90": v for k, v in rates(yy, pp >= thr90).items()}}

    ci, skipped, lost = boot(y, groups, point, e["n_bootstrap"], e["bootstrap_seed"])
    return {**point(np.arange(len(y))), **holdout.score(y, p, thr, groups, cfg), "threshold_sens90": float(thr90),
            "ci95": ci, "bootstrap_skipped": skipped, "bootstrap_nan": lost}


def policy(y, flag, groups, referred, e) -> dict:
    """Sensitivity and specificity of a referral flag with their intervals, and the share referred among all units
    (those without a reference standard included)."""
    ci, _, _ = boot(y, groups, lambda r: rates(y[r], flag[r]), e["n_bootstrap"], e["bootstrap_seed"])
    return {**rates(y, flag), "ci95": ci, "referred": float(np.mean(referred))}


def contrast(y, a, b, patient, n_patients, e) -> dict:
    """AUROC(a) - AUROC(b) on the same units with the paired patient bootstrap of the CV stages."""
    bi = paired_patient_bootstrap([Fold(np.asarray(y), np.asarray(a), np.asarray(b), np.asarray(patient))], n_patients,
                                  e["n_bootstrap"], e["bootstrap_seed"])
    return {"delta": bi.point, "ci95": [bi.lower, bi.upper], "n_skipped": bi.n_skipped, "flagged": bi.flagged}


def non_inferiority(ci, margin=MARGIN) -> str:
    """H-ext2, on the 95% interval of D = AUROC(F1-CNN) - AUROC(F1): positive D favours the CNN."""
    lo, hi = ci
    return ("non-inferior" if hi < margin else "inferior by more than the margin" if lo > margin
            else "non-inferiority not shown")


def shift(ext: dict, internal: dict) -> dict:
    """H-ext1 for one model: external minus internal AUROC, two independent samples. Each standard error is the
    width of the model's 95% bootstrap interval over 2 * 1.96; normal approximation."""
    se = math.hypot(*((m["auroc_ci95"][1] - m["auroc_ci95"][0]) / 3.92 for m in (ext, internal)))
    d = ext["auroc"] - internal["auroc"]
    lo, hi = d - 1.96 * se, d + 1.96 * se
    return {"internal_auroc": internal["auroc"], "delta": d, "ci95": [lo, hi],
            "reading": "supported" if hi < 0 else "contradicted" if lo > 0 else "not shown"}


def analysis_sets(label, pat, p) -> tuple[np.ndarray, dict, dict]:
    """The two analysis sets of a reference label (NaN = no reference standard): the images that have it, and the
    patients with such an image, scored on those images and referable when any of them is (as the holdout).
    Returns the image mask, model -> scores (image models and F0 / F1 / F1-CNN) and unit -> (labels, bootstrap
    groups, patient index of every unit)."""
    g = ~np.isnan(label)
    y, pid = label[g].astype(int), holdout._patients(pat[g])
    n = int(pid.max()) + 1
    img = {k: v[g] for k, v in p.items()}
    one = np.arange(n)
    return g, {**img, **holdout.patient_scores(img, pid)}, {"image": (y, pat[g], pid),
                                                           "patient": (stage4.patient_labels(y, pid, n), one, one)}


def other_label(label, pat, p, thr, thr90, cfg) -> dict:
    """Secondary: the metrics of the primary analysis against another reference label, with the same models and
    thresholds. Not printed when a class has fewer than eval.min_cell images or patients."""
    k = cfg["eval"]["min_cell"]
    if not np.isfinite(label).any():
        return {"not_printed": "no image has this reference label"}
    _, sc, units = analysis_sets(label, pat, p)
    if min(min(int(y.sum()), int(len(y) - y.sum())) for y, _, _ in units.values()) < k:
        return {"not_printed": f"a class has fewer than {k} images or patients"}
    return {"n": {u: _round(len(y)) for u, (y, _, _) in units.items()},
            "models": {m["name"]: row(units[m["unit"]][0], sc[m["name"]], thr[m["name"]], thr90[m["name"]],
                                      units[m["unit"]][1], cfg) for m in holdout.model_list(cfg)}}


def subgroup(cat, names, ordered, y, score, e) -> dict:
    """Descriptive: the AUROC of a patient score within the categories of one patient variable, with its bootstrap
    interval. Small-cell rule: categories are merged (eda.merge_groups; neighbours on an ordered scale, the others
    pooled) until every group has at least eval.min_cell referable and eval.min_cell other patients; not printed
    when that cannot be done or one group is left. Counts are rounded to multiples of 5."""
    cat, names = np.asarray(cat), [c for c in names if (np.asarray(cat) == c).any()]

    def classes(group):
        pos = int(y[np.isin(cat, group)].sum())
        return [pos, int(np.isin(cat, group).sum()) - pos]

    groups = merge_groups(names, classes, lambda g: sum(classes(g)), e["min_cell"], ordered) if names else None
    if groups is None or len(groups) < 2:
        return {"not_printed": f"a group with fewer than {e['min_cell']} patients of one class is left with all "
                               "categories merged" if groups is None else "one group is left after merging"}
    rows = {}
    for group in groups:
        m = np.isin(cat, group)
        yy, ss = y[m], score[m]
        ci, _, _ = boot(yy, np.arange(len(yy)), lambda r: {"auroc": float(roc_auc_score(yy[r], ss[r]))}, e["n_bootstrap"],
                     e["bootstrap_seed"])
        rows[" or ".join(group)] = {"patients": _round(len(yy)), "referable": _round(int(yy.sum())),
                                    "auroc": float(roc_auc_score(yy, ss)), "ci95": ci["auroc"]}
    return {"rows": rows}


def evaluate(d: pd.DataFrame, p: dict, thr: dict, thr90: dict, cfg, internal: dict) -> dict:
    """d: the scorable rows (image_id, patient_id, y with NaN = no grade, quality, and for the secondary analyses
    y_dme, sex, age_band when the file has their columns); p: image model -> probabilities for those rows; thr /
    thr90: the two locked thresholds per model; internal: the `models` of final_holdout.json.
    Primary sets: graded images; patients with a graded image, scored on their graded images (as the holdout)."""
    e, models = cfg["eval"], holdout.model_list(cfg)
    pat, bad = d["patient_id"].to_numpy(), (d["quality"] == "inadequate").to_numpy()
    g, sc, units = analysis_sets(d["y"].to_numpy(float), pat, p)
    (y, _, _), (yp, one, _) = units["image"], units["patient"]
    n = len(yp)
    unit = {m["name"]: m["unit"] for m in models}
    res = {"n": {"images": _round(len(y)), "patients": _round(n)},
           "models": {k: row(units[u][0], sc[k], thr[k], thr90[k], units[u][1], cfg) for k, u in unit.items()}}
    res["contrasts"] = {f"{a} - {b}": {"unit": unit[a], **contrast(units[unit[a]][0], sc[a], sc[b], units[unit[a]][2], n, e)}
                        for a, b in CONTRASTS}
    h2 = res["contrasts"]["F1-CNN - F1"]
    res["h_ext2"] = {"contrast": "F1-CNN - F1", "margin": MARGIN, "reading": non_inferiority(h2["ci95"]),
                     "interval_excludes_0": bool(h2["ci95"][0] > 0 or h2["ci95"][1] < 0)}
    res["h_ext1"] = {k: shift(res["models"][k], internal[k]) for k in ("F1", "Q0", "F1-CNN", "CNN")}
    # all images of the patients with a reference standard: np.unique order, the order of pid
    keep = np.isin(pat, pat[g])
    full = {k: stage4._agg(p[src][keep], pat[keep], how) for k, (src, how) in holdout.FUSION.items()}
    any_bad = stage4._agg(bad[keep].astype(float), pat[keep], "max") > 0
    everyone = {k: stage4._agg(p[src], pat, how) for k, (src, how) in holdout.FUSION.items()}
    every_bad = stage4._agg(bad.astype(float), pat, "max") > 0
    res["all_images"] = {k: row(yp, s, thr[k], thr90[k], one, cfg) for k, s in full.items()}
    res["refer_ungradable"] = {}
    for k, u in unit.items():
        for name, t in (("youden", thr[k]), ("sens90", thr90[k])):
            if u == "image":
                rows = {"ungradable_refer": policy(y, (sc[k] >= t) | bad[g], pat[g], (p[k] >= t) | bad, e)}
            else:
                rows = {"threshold_only": policy(yp, full[k] >= t, one, everyone[k] >= t, e),
                        "ungradable_refer": policy(yp, (full[k] >= t) | any_bad, one, (everyone[k] >= t) | every_bad, e)}
            res["refer_ungradable"].setdefault(k, {})[name] = rows
    # secondary, fixed in the protocol (section 10a); the numbers above do not depend on them
    absent = {"not_printed": "the label file has no such column"}
    res["referable_dme"] = other_label(d["y_dme"].to_numpy(float), pat, p, thr, thr90, cfg) if "y_dme" in d else absent
    res["subgroups"] = {"model": SUBGROUP_MODEL}  # the primary patient set: np.unique order of the patients
    for name, col, names, ordered in (("sex", "sex", ["female", "male", MISSING, MIXED], ()),
                                      ("age_band", "age_band", [*BANDS, MISSING, MIXED], BANDS)):
        # the patient's value from all rows of the patient, graded or not, as describe() takes it
        res["subgroups"][name] = (subgroup(per_patient(d[col], pat).reindex(np.unique(pat[g])).to_numpy(), names, ordered,
                                           yp, sc[SUBGROUP_MODEL], e) if col in d else absent)
    return res


def _f(x, sign=False) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.3f}" if sign else f"{x:.3f}"


def _ci(r, k) -> str:
    return f"{_f(r[k])} [{_f(r['ci95'][k][0])}, {_f(r['ci95'][k][1])}]"


def _table_md(title, t, total) -> list[str]:
    if "not_printed" in t:
        return ["", f"{title}: not printed ({t['not_printed']})."]
    keys = list(next(iter(t["rows"].values())))
    lines = ["", f"| {title} | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    return lines + [f"| {name} | " + " | ".join(f"{c[k]} ({100 * c[k] / total[k]:.1f}%)" for k in keys) + " |"
                    for name, c in t["rows"].items()]


def _models_md(rows: dict, models: list, level: str) -> list[str]:
    """The result tables of one reference label, per image and per patient."""
    lines = []
    for unit in ("image", "patient"):
        names = [m["name"] for m in models if m["unit"] == unit]
        lines += ["", f"{level} Per {unit}", "", "| model | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | "
                  "sens. at 90% spec. (mBRSET ROC) | Brier | ECE | calibration slope | calibration intercept |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in names:
            r = rows[k]
            lines.append(f"| {k} | {_f(r['auroc'])} [{_f(r['auroc_ci95'][0])}, {_f(r['auroc_ci95'][1])}] | "
                         f"{_ci(r, 'auprc')} | {_ci(r, 'sensitivity')} | {_ci(r, 'specificity')} | {_f(r['ppv'])} | "
                         f"{_f(r['npv'])} | {_f(r['sens_at_spec90'])} | {_ci(r, 'brier')} | {_f(r['ece'])} | "
                         f"{_ci(r, 'cal_slope')} | {_ci(r, 'cal_intercept')} |")
        lines += ["", f"At the sensitivity-anchored threshold (secondary, fixed on BRSET val_b), per {unit}:", "",
                  "| model | sensitivity | specificity |", "|---|---|---|"]
        lines += [f"| {k} | {_ci(rows[k], 'sensitivity_sens90')} | {_ci(rows[k], 'specificity_sens90')} |" for k in names]
    lost = [f"`{k}` {name} {n}" for k in rows for name, n in rows[k]["bootstrap_nan"].items()]
    lines += ["", "Resamples left out of an interval because the value could not be computed (a calibration fit that "
              "did not converge), per model and value: " + (", ".join(lost) if lost else "none") + "."]
    return lines


def _secondary_md(res, h) -> list[str]:
    """The two secondary analyses of the protocol (section 10a)."""
    dme, sub = res["referable_dme"], res["subgroups"]
    lines = ["", "## Secondary analyses", "", "Fixed in the protocol before the data were opened. Same models and "
             "thresholds; nothing above depends on them, and no hypothesis is tested here.", "",
             "### Referable including macular oedema", "",
             "Reference label: `final_icdr` >= 2 or `final_edema` = yes. An empty or unknown `final_edema` is treated "
             "like an empty `final_icdr`: the label is referable when either column says so, not referable when both "
             "say no, and without a reference standard otherwise."]
    if "not_printed" in dme:
        lines += ["", f"Not printed: {dme['not_printed']}."]
    else:
        lines += ["", f"Measured on {dme['n']['image']} images of {dme['n']['patient']} patients."]
        lines += _models_md(dme["models"], h["models"], "####")
    lines += ["", f"### Subgroups of `{sub['model']}`, per patient (descriptive)", "",
              "The primary patient set and label. Categories are merged until every group has at least "
              f"{res['counts']['min_cell']} referable and {res['counts']['min_cell']} other patients; counts are rounded "
              "to multiples of 5. A patient whose rows disagree is `inconsistent`. No test between groups.", "",
              "| variable | group | patients | referable | AUROC [95% CI] |", "|---|---|---|---|---|"]
    notes = []
    for var in ("sex", "age_band"):
        if "not_printed" in sub[var]:
            notes.append(f"`{var}`: not printed ({sub[var]['not_printed']}).")
        lines += [f"| {var} | {g} | {r['patients']} | {r['referable']} | {_f(r['auroc'])} [{_f(r['ci95'][0])}, "
                  f"{_f(r['ci95'][1])}] |" for g, r in sub[var].get("rows", {}).items()]
    return lines + ([""] + notes if notes else [])


def results_md(res) -> str:
    h, lock, c = res["header"], res["lock"], res["counts"]
    attempts, fixed = lock["attempts"], lock["attempts"][-1]["fixed"]
    n, total = len(attempts), {"images": c["images"], "patients": c["patients"]}
    lines = ["# External validation on mBRSET: the locked models of the final holdout, unchanged", "",
             f"Target `{h['target']}` (mBRSET `final_icdr`), models of cohort `{h['cohort']}`. Protocol: "
             f"`docs/external/mbrset-protocol.md` (sha256 `{fixed['hashes']['protocol_sha256'][:12]}`), written before "
             "the data were opened. " + ("mBRSET was evaluated once." if n == 1 else
                                         f"**Evaluation completed at attempt {n}**; see \"Lock and attempts\"."), "",
             "## Data", "",
             f"{c['images']} images of {c['patients']} patients could be scored (counts rounded to multiples of 5; "
             f"categories merged until a row stands for at least {c['min_cell']} patients). `patients` in an image "
             "table: patients with at least one such image, so its rows overlap. Image files missing: "
             f"{h['files']['n_missing']}; not decodable: {h['files']['n_unreadable']}; both are left out."]
    for title, key in (("final_icdr", "final_icdr"), ("target, per image", "target_per_image"),
                       ("final_quality", "final_quality"), ("grade and quality", "grade_by_quality"),
                       ("target, per patient", "target_per_patient"), ("images per patient", "images_per_patient"),
                       ("final_edema", "final_edema"), ("target with macular oedema, per image", "target_dme_per_image"),
                       ("target with macular oedema, per patient", "target_dme_per_patient"), ("sex", "sex"),
                       ("age band", "age_band")):
        if key in c:
            lines += _table_md(title, c[key], total)
    lines += ["", f"Accuracy is measured on {res['n']['images']} graded images of {res['n']['patients']} patients. "
              "Images without a grade have no reference standard; they are predicted and enter the all-images scores "
              "and the referral rates.", "", "## Models and thresholds", "",
              "| model | role | unit | threshold (Youden on BRSET val_b, locked) | threshold (sensitivity ≥ "
              f"{SENSITIVITY:.2f} on BRSET val_b) |", "|---|---|---|---|---|"]
    lines += [f"| {m['name']} | {m['role']} | {m['unit']} | {fixed['thresholds_val_b'][m['name']]:.4f} | "
              f"{fixed['thresholds_sens90_val_b'][m['name']]:.4f} |" for m in h["models"]]
    lines += ["", "Before any mBRSET label was read, the frozen models reproduced their stored BRSET val_b "
              "probabilities: largest absolute difference "
              + ", ".join(f"`{k}` {v:.1e}" for k, v in fixed["val_b_reproduced_max_abs_diff"].items()) + ".", "",
              "## Results", "", f"95% CI: patient bootstrap, {h['n_bootstrap']} resamples."]
    lines += _models_md(res["models"], h["models"], "###")
    lines += ["", "### Per patient, score over all images (sensitivity analysis)", "",
              "Same patients and labels; the score also uses the patient's images without a grade.", "",
              "| model | AUROC [95% CI] | sensitivity | specificity |", "|---|---|---|---|"]
    lines += [f"| {k} | {_f(r['auroc'])} [{_f(r['auroc_ci95'][0])}, {_f(r['auroc_ci95'][1])}] | {_ci(r, 'sensitivity')} | "
              f"{_ci(r, 'specificity')} |" for k, r in res["all_images"].items()]
    lines += ["", "## Hypotheses", "", "### H-ext1: the external AUROC is lower than on the BRSET test split", "",
              "| model | BRSET test | mBRSET | difference [95% CI] | reading |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {_f(v['internal_auroc'])} | {_f(res['models'][k]['auroc'])} | {_f(v['delta'], True)} "
              f"[{_f(v['ci95'][0], True)}, {_f(v['ci95'][1], True)}] | {v['reading']} |" for k, v in res["h_ext1"].items()]
    h2, d = res["h_ext2"], res["contrasts"]["F1-CNN - F1"]
    lines += ["", "`F1` is the primary row; the others are secondary. Independent samples, normal approximation.", "",
              "### H-ext2: per patient, the frozen model is non-inferior to the fine-tuned CNN", "",
              f"D = AUROC(F1-CNN) − AUROC(F1) = **{stage4._d(d)}**, margin {h2['margin']:.2f}. Reading, fixed in the "
              f"protocol: the frozen model is **{h2['reading']}**. The interval "
              + ("excludes" if h2["interval_excludes_0"] else "includes") + " 0 (descriptive).", "",
              "| a − b | unit | ΔAUROC [95% CI] |", "|---|---|---|"]
    lines += [f"| {k.replace(' - ', ' − ')} | {v['unit']} | {stage4._d(v)} |" for k, v in res["contrasts"].items()]
    lines += ["", "## Ungradable images referred", "",
              "An image is ungradable when `final_quality = no`. Per image: referred when the score is at or above the "
              "threshold or the image is ungradable. Per patient: the score over all images, and referred when it is at "
              "or above the threshold or any image of the patient is ungradable. `referred`: the share of all images "
              "or patients, those without a reference standard included.", "",
              "| model | threshold | policy | sensitivity | specificity | referred |", "|---|---|---|---|---|---|"]
    for k, per in res["refer_ungradable"].items():
        for name, rows in per.items():
            lines += [f"| {k} | {name} | {what.replace('_', ' ')} | {_ci(r, 'sensitivity')} | {_ci(r, 'specificity')} | "
                      f"{100 * r['referred']:.1f}% |" for what, r in rows.items()]
    lines += _secondary_md(res, h)
    lines += ["", "## Embeddings", "", "| backbone | dim | input (px) | extracted | extraction (s) | device |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {b} | {m['dim']} | {m['image_size']} | {m['n_extracted']} | {m['extract_seconds']} | {m['device']} |"
              for b, m in h["embeddings"].items()]
    lines += ["", f"CNN input: {h['cnn_input']}.", "", "## Lock and attempts", "", lock["note"], "",
              "| attempt | id | started (UTC) | finished (UTC) | status | git commit |", "|---|---|---|---|---|---|"]
    lines += [f"| {a['attempt']} | `{a['id'][:12]}` | {a['started_utc']} | {a.get('finished_utc', 'n/a')} | {a['status']}"
              + (f" ({a['error']})" if a.get("error") else "") + f" | `{a['git_commit'][:12]}` |" for a in attempts]
    lines += ["", "Fixed before the first attempt (sha256): " + ", ".join(
        f"{k.removesuffix('_sha256').replace('_', ' ')} `{v[:12]}`" for k, v in fixed["hashes"].items()) + ".",
              f"Run time: {h['seconds']['before_lock']} s before the lock, {h['seconds']['after_lock']} s after it.",
              "", "## Notes", "", *(f"- {s}" for s in h["notes"])]
    return "\n".join(lines) + "\n"


def run(cfg, a, out: Path, run_dir: Path):
    t0 = time.perf_counter()
    data = Path(a.data_dir)
    labels, images = Path(a.labels or data / LABELS), Path(a.image_dir or data / IMAGES)
    work, work_h, e = run_dir / f"external_{a.dataset}", run_dir / "holdout", cfg["eval"]
    earlier = [] if a.dry_run else prior(out, a.resume_after_failure)  # refuses a second run before anything is read
    held = preflight(cfg, out, work_h, labels, images)
    if a.dry_run:
        d, _, facts = load(labels, images, cfg, work)
        print(json.dumps({**facts, "counts": describe(d, e["min_cell"])}, indent=2))
        print("Dry run: nothing was written and no image was scored. Check the mapping "
              "(docs/external/mbrset-protocol.md, section 3) before the real run.")
        return
    fixed, net, rows, diff = locked(cfg, held["attempts"], work_h)
    d, xcfg, facts = load(labels, images, cfg, work)
    counts, graded = describe(d, e["min_cell"]), d[d["y"].notna()]
    disclosure_gate(graded["y"], e["min_cell"], "mBRSET (graded images)")
    disclosure_gate(graded.groupby("patient_id")["y"].max(), e["min_cell"], "mBRSET (patients)")
    internal = json.loads((out / "final_holdout.json").read_text())["models"]
    now = {"hashes": {"labels_sha256": _sha(labels), **held["hashes"]}, "thresholds_val_b": fixed["thresholds"],
           "thresholds_sens90_val_b": sens_thresholds(fixed, rows), "margin": MARGIN,
           "val_b_reproduced_max_abs_diff": diff}
    if earlier:
        changed = [k for k in ("hashes", "thresholds_val_b", "thresholds_sens90_val_b", "margin")
                   if earlier[0]["fixed"][k] != now[k]]
        if changed:
            raise SystemExit(f"This run differs from attempt 1 in: {', '.join(changed)}. Continuing would be a protocol "
                             "deviation, not a resume: restore the label file, the protocol and the locked models of "
                             "the first attempt. No mBRSET image was scored by this run.")
    attempt = {"attempt": len(earlier) + 1, "id": uuid.uuid4().hex, "status": "started", "started_utc": holdout._now(),
               "git_commit": probe._git_commit(), "fixed": now}
    lock = {"note": LOCK_NOTE, "dataset": a.dataset, "target": f"final_icdr >= {cfg['target_threshold']}",
            "attempts": [*earlier, attempt]}
    work.mkdir(parents=True, exist_ok=True)
    if earlier:
        _write(out / LOCK, json.dumps(lock, indent=2))
    else:
        with open(out / LOCK, "x", encoding="utf-8") as fh:  # fails when another run got there first
            fh.write(json.dumps(lock, indent=2))
    t1 = time.perf_counter()
    try:  # from here on every failure is recorded in the lock
        print(f"{out / LOCK} written (attempt {attempt['attempt']}); mBRSET images are scored from here on", flush=True)
        p, meta = predict(d, fixed, net, xcfg)
        d.assign(**p).to_csv(work / "predictions.csv", index=False)  # per image: run dir only
        core = evaluate(d, p, now["thresholds_val_b"], now["thresholds_sens90_val_b"], cfg, internal)
        attempt.update(status="completed", finished_utc=holdout._now())
        head = {"dataset": a.dataset, "cohort": cfg["cohort"], "target": lock["target"],
                "models": holdout.model_list(cfg), "n_bootstrap": e["n_bootstrap"], "ece_bins": e["ece_bins"],
                "schema": facts["schema"], "files": facts["files"], "embeddings": meta, "notes": NOTES,
                "cnn_input": CNN_INPUT[xcfg["paths"]["cache_in_memory"]],
                "seconds": {"before_lock": round(t1 - t0), "after_lock": round(time.perf_counter() - t1)}}
        res = {"header": head, "counts": counts, **core, "lock": lock}
        _write(out / OWN[1], results_md(res))
        _write(out / OWN[0], json.dumps(res, indent=2))
    except BaseException as err:  # Ctrl+C included: the attempt stays in the lock, with the kind of error only
        attempt.update(status="failed", finished_utc=holdout._now(), error=type(err).__name__)
        _write(out / LOCK, json.dumps(lock, indent=2))
        print(f"FAILED after the lock was written: {out / LOCK} keeps this attempt. A further run needs "
              "--resume-after-failure and is reported as a further attempt.", flush=True)
        raise
    # ponytail: a crash right here leaves complete reports and a lock that says `started`; --resume-after-failure
    # then scores again (same models, same result, one more attempt). holdout.finish shows how to avoid that
    _write(out / LOCK, json.dumps(lock, indent=2))
    print(f"{' / '.join(OWN)} and {LOCK} written to {out}")
    print("The external validation is done. Do not run it again; send back the report folder only.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.external",
                                 description="External validation of the locked models: mBRSET is evaluated ONCE.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml")
    ap.add_argument("--dataset", required=True, choices=["mbrset"])
    ap.add_argument("--data-dir", required=True, help=f"the mBRSET folder: {LABELS} and {IMAGES}/")
    ap.add_argument("--labels", help=f"label file, if it is not <data-dir>/{LABELS}")
    ap.add_argument("--image-dir", help=f"image folder, if it is not <data-dir>/{IMAGES}")
    ap.add_argument("--dry-run", "--schema", action="store_true",
                    help="print the column names and the rounded counts after the mapping, then stop: nothing is "
                         "written and no image is scored. Can be repeated")
    ap.add_argument("--resume-after-failure", action="store_true",
                    help="only after a run that wrote the lock and did not finish: score again with the same label "
                         "file, protocol and locked models, recorded as a further attempt")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    run(cfg, a, probe._out(cfg), Path(cfg["paths"]["run_dir"]))


if __name__ == "__main__":
    main()
