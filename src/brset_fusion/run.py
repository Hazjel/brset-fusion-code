"""python -m brset_fusion.run --config config.local.yaml [--stage schema|split|train|eval|all] [--smoke]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import load_config
from .data import EXCLUDED, FundusDataset, MetaFeatures, prepare, read_labels, schema_report, unreadable_images
from .evaluate import evaluate, gradcam, model_columns, suppress, suppress_margins
from .models import logistic
from .report import write_reports
from .split import split_patients
from .train import build, train_net

SPLITS = ("train", "val_a", "val_b", "test")
EVAL_COLS = ["image_id", "patient_id", "split", "y", "camera", "age", "female"]


def _dirs(cfg) -> tuple[Path, Path]:
    run, rep = Path(cfg["paths"]["run_dir"]), Path(cfg["paths"]["reports_dir"])
    run.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    return run, rep


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def stage_schema(cfg):
    raw = read_labels(cfg["paths"]["labels_csv"], cfg)
    report, errors = schema_report(raw, cfg)
    run, rep = _dirs(cfg)
    if "images" in report and not errors:  # full decode pass (minutes for 16k images); not a schema error
        print(f"decoding {len(raw)} images to find unreadable files ...", flush=True)
        bad = unreadable_images(raw["image_id"].str.strip(), cfg)
        report["images"]["n_unreadable"] = len(bad)  # count only; the ids stay in run_dir
        (run / "unreadable_images.txt").write_text("".join(f"{i}\n" for i in bad))
    for d in (run, rep):
        (d / "schema_report.json").write_text(json.dumps({**report, "errors": errors}, indent=2))
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit("Schema check failed:\n  - " + "\n  - ".join(errors))
    print("Schema OK")


def _cohort(cfg, patients=None) -> pd.DataFrame:
    """patients (probe): keep only these patients' raw rows, before any value is checked or any target is built."""
    raw = read_labels(cfg["paths"]["labels_csv"], cfg)
    if patients is not None:
        if "patient_id" not in raw.columns:
            raise SystemExit("the label file has no patient_id column: run --stage schema")
        raw = raw[raw["patient_id"].str.strip().isin(patients)]
    _, errors = schema_report(raw, cfg)
    if errors:
        raise SystemExit("Schema check failed; run --stage schema for details:\n  - " + "\n  - ".join(errors))
    df = prepare(raw, cfg)
    unreadable = Path(cfg["paths"]["run_dir"]) / "unreadable_images.txt"  # written by --stage schema
    if unreadable.exists():
        n0 = len(df)
        df = df[~df["image_id"].isin(unreadable.read_text().split())].reset_index(drop=True)
        print(f"dropped {n0 - len(df)} unreadable image(s) listed in {unreadable}")
    elif cfg["paths"].get("image_dir"):  # the list is per run_dir: a different cohort/threshold/smoke has its own
        print(f"note: {unreadable} not found, so no unreadable-image check applies to this run; run --stage schema "
              "with the same --cohort/--target-threshold/--smoke flags first to exclude undecodable images")
    n, pats = cfg.get("subset_patients"), np.sort(df["patient_id"].unique())
    if patients is None and n and n < len(pats):  # a patient list from split.csv is already the subset
        keep = np.random.default_rng(cfg["split"]["seed"]).choice(pats, n, replace=False)
        df = df[df["patient_id"].isin(keep)].reset_index(drop=True)
    return df


def stage_split(cfg):
    df = _cohort(cfg)
    s = split_patients(df, cfg["split"]["seed"], cfg["split"]["fractions"], cfg["split"]["val_b_fraction"])
    run, _ = _dirs(cfg)
    s.to_csv(run / "split.csv")  # patient ids: run dir only
    for name in SPLITS:
        d = df[df["patient_id"].map(s) == name]
        print(f"{name}: {len(d)} images, {d['patient_id'].nunique()} patients, prevalence {d['y'].mean():.3f}")


def _with_split(cfg, splits=None) -> pd.DataFrame:
    """splits (probe, before holdout): only the rows of patients that split.csv puts in these splits. The other
    patients' rows are dropped from the raw label file first, so none of their values is checked or made a target."""
    path = Path(cfg["paths"]["run_dir"]) / "split.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run --stage split first")
    s = pd.read_csv(path, dtype=str).set_index("patient_id")["split"]
    want = None if splits is None else set(s.index[s.isin(splits)])
    df = _cohort(cfg, want)
    df["split"] = df["patient_id"].map(s)
    if df["split"].isna().any():
        raise SystemExit("split.csv does not match this cohort/config: re-run --stage split")
    return df


def _counts(df, min_cell) -> dict:
    """Per-split images / patients / positives with the same small-cell rule as the subgroup tables."""
    g = df.groupby("split", sort=False)
    n, pos, pat = g.size().to_dict(), g["y"].sum().to_dict(), g["patient_id"].nunique().to_dict()
    hide_n, hide_pos = suppress_margins(n, pos, min_cell)
    hide_pat = suppress(pat, min_cell, hide_n)
    show = lambda v, hidden: "suppressed" if hidden else int(v)  # noqa: E731
    return {s: {"images": show(n[s], s in hide_n), "patients": show(pat[s], s in hide_pat),
                "positives": show(pos[s], s in hide_pos)} for s in sorted(n, key=SPLITS.index)}


def stage_train(cfg):
    df, (run, _) = _with_split(cfg), _dirs(cfg)
    (run / "checkpoints").mkdir(exist_ok=True)
    (run / "counts.json").write_text(json.dumps(_counts(df, cfg["eval"]["min_cell"])))
    tr = (df["split"] == "train").to_numpy()
    X = MetaFeatures().fit(df[tr]).transform(df)  # imputer/scaler fitted on train only
    preds = df.loc[~tr, EVAL_COLS].reset_index(drop=True)
    sp = preds["split"].to_numpy()
    val_a = sp == "val_a"
    Xe, ye = X[~tr], preds["y"].to_numpy()

    preds["meta_lr"] = logistic().fit(X[tr], df["y"][tr]).predict_proba(Xe)[:, 1]
    for seed in cfg["train"]["seeds"]:
        for kind, col in (("image", "image"), ("fusion", "inter")):
            out = train_net(kind, df, X, cfg, seed, run / "checkpoints" / f"{kind}_s{seed}.pt")
            logit = np.empty(len(preds))
            for s, v in out.items():
                logit[sp == s] = v
            preds[f"{col}_s{seed}"] = _sigmoid(logit)
            if kind == "image":  # late fusion: LR on [image logit, metadata], fitted on val_a
                Z = np.column_stack([logit, Xe])
                preds[f"late_s{seed}"] = logistic().fit(Z[val_a], ye[val_a]).predict_proba(Z)[:, 1]
    preds.to_csv(run / "predictions.csv", index=False)  # per-image: run dir only
    print(f"predictions written to {run / 'predictions.csv'}")


def _notes(cfg) -> list[str]:
    notes = [
        "Validation is split by patient (stratified, seeded) into val_a and val_b. val_a: early stopping, "
        "checkpoint selection and the late-fusion LR fit. val_b: the decision threshold (Youden) of every model, "
        "so no threshold is chosen on data used to fit or select that model.",
        "Image and intermediate-fusion networks use class-weighted BCE, so their probabilities are shifted "
        "upward relative to prevalence; Brier/ECE reflect this.",
        "Camera is not a model input; it is used for subgroup analysis only.",
        f"Excluded from all features: {', '.join(EXCLUDED)}, patient_id, image_id.",
    ]
    if cfg["cohort"] == "all":
        notes.append("Full cohort: diabetes status is not a feature, but missing diabetes_time / insulin_use "
                     "indicators may act as a proxy for it.")
    return notes


def disclosure_gate(y, min_cell, where="the test split"):
    y = np.asarray(y)
    for name, k in (("positives", int(y.sum())), ("negatives", int(len(y) - y.sum()))):
        if k < min_cell:
            raise SystemExit(f"Disclosure gate: {where} has fewer than {min_cell} {name}, so overall "
                             "test metrics would reveal a small cell. No aggregate reports were written. "
                             "Use more patients (for --smoke, raise subset_patients).")


def stage_eval(cfg):
    run, e, seeds = Path(cfg["paths"]["run_dir"]), cfg["eval"], cfg["train"]["seeds"]
    preds = pd.read_csv(run / "predictions.csv", dtype={"image_id": str, "patient_id": str, "camera": str})
    # Disclosure gate: overall test sensitivity/specificity reveal the class sizes, so a small test class
    # would be recoverable from the published metrics. Refuse the whole export, before writing anything.
    disclosure_gate(preds.loc[preds["split"] == "test", "y"], e["min_cell"])
    run, rep = _dirs(cfg)
    header = {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}", "smoke": cfg["smoke_run"],
              "seeds": seeds, "n_bootstrap": e["n_bootstrap"], "ece_bins": e["ece_bins"], "min_cell": e["min_cell"],
              "counts": json.loads((run / "counts.json").read_text()), "features": MetaFeatures.names,
              "notes": _notes(cfg)}
    res = {"header": header, **evaluate(preds, cfg)}
    cols = model_columns(seeds)
    write_reports(res, preds[preds["split"] == "test"], cols, cfg, rep)
    print(f"aggregate reports written to {rep}")
    _gradcam_local(cfg, preds, run)


def _gradcam_local(cfg, preds, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n, seed = cfg["eval"]["gradcam_n"], cfg["train"]["seeds"][0]
    if not n:
        return
    model = build("image", 0, pretrained=False)
    model.load_state_dict(torch.load(run / "checkpoints" / f"image_s{seed}.pt", map_location="cpu", weights_only=True))
    test = preds[preds["split"] == "test"].nlargest(n, f"image_s{seed}")
    ds = FundusDataset(test["image_id"], np.zeros((len(test), 1)), test["y"], cfg, train=False)
    out = run / "gradcam_LOCAL_ONLY"
    out.mkdir(exist_ok=True)
    (out / "README.txt").write_text("LOCAL ONLY. Derived from BRSET images (PhysioNet credentialed licence).\n"
                                    "Do not share, upload, or commit anything in this folder.\n")
    for rank in range(len(ds)):
        cam = gradcam(model, ds[rank][0][None])
        fig, ax = plt.subplots(1, 2, figsize=(6, 3))
        for a in ax:
            a.imshow(ds.load(rank))
            a.axis("off")
        ax[1].imshow(cam, cmap="jet", alpha=0.4)
        fig.suptitle(f"LOCAL ONLY - top-{rank + 1} image-only probability, label {int(ds.y[rank])}", fontsize=8)
        fig.savefig(out / f"{rank + 1:02d}_{ds.ids[rank]}.png", dpi=120)
        plt.close(fig)
    print(f"Grad-CAM (local only) written to {out}")


STAGES = {"schema": stage_schema, "split": stage_split, "train": stage_train, "eval": stage_eval}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.run")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, patient subset, small images")
    ap.add_argument("--cohort", choices=["diabetes", "all"])
    ap.add_argument("--target-threshold", type=int, choices=[1, 2])
    ap.add_argument("--preset", help="config merged between configs/default.yaml and --config, "
                                     "e.g. configs/fm_pilot.yaml (own run/report folders)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, smoke=a.smoke, cohort=a.cohort, threshold=a.target_threshold, preset=a.preset)
    for stage in (STAGES if a.stage == "all" else [a.stage]):
        print(f"== {stage} ==", flush=True)
        STAGES[stage](cfg)


if __name__ == "__main__":
    main()
