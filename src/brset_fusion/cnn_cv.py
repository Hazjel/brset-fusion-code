"""Fine-tuned CNN baseline: EfficientNet-B0 (ImageNet weights, every layer trained) on the CV folds of stage 3,
against the frozen stage4.backbone embedding + the stage-3 logistic-regression probe (called Q0 here).

    python -m brset_fusion.cnn_cv --config config.local.yaml --preset configs/fm_diabetes_full.yaml

Descriptive only: no selection rule, and the final model list (stage4_selection.json) does not change.

Data: development rows only (train + val_a + val_b), loaded as probe's default stage loads them, so the label rows,
    images and cached embeddings of test-split patients are not read. `run --stage train` is not used: it predicts
    the test split.
Folds: probe.cv's (StratifiedGroupKFold by patient, split.seed, same rows and order).
CNN: models.ImageModel with the `train:` recipe (image size, batch size, AdamW, class-weighted BCE, AMP, epochs,
    patience) and the training seed cnn_cv.seed. Inside every fold the training patients are split again by patient
    (cnn_cv.inner_val_frac, stratified, split.seed) into fit and inner-val rows. One network per learning rate of
    cnn_cv.lrs is trained on the fit rows with early stopping on the inner-val AUROC; the learning rate with the best
    inner-val AUROC is kept, and only that network predicts the fold's test rows, once.
Q0: probe.fit_predict on the same folds; must reproduce the stage4.backbone row of fm_cv.json. Its embeddings must be
    in the cache (stage4.require_cache); none is extracted.
Every image gets one out-of-fold (OOF) probability per model. AUROC is taken on the pooled OOF probabilities and per
fold; CNN - Q0 is taken on the same images with a patient bootstrap CI (evaluate.paired_bootstrap_delta). Per patient:
F1 (mean of the patient's image probabilities, stage 4) of each model, and their difference.

Resumable: every finished fold is saved to run_dir/cnn_cv/ (checkpoints and OOF probabilities, local only), and a
later run trains the missing folds only; saved folds made with other settings or rows stop the run (fold_key).
Writes cnn_cv.json / .md next to the other reports, which are read at most (fm_cv.json) and never written.
Aggregates only."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from . import k3, probe
from .config import load_config
from .embed import extract, source_id
from .models import ImageModel
from .probe import DEV, check_split
from .run import _counts, _sigmoid, _with_split, disclosure_gate
from .stage4 import _agg, _d, _show, patient_labels, require_cache
from .train import _loader, device_of, fit, predict, set_seed

RECIPE = ("image_size", "batch_size", "epochs", "patience", "weight_decay", "pretrained", "amp")  # train: keys used
WHAT = {"CNN": "EfficientNet-B0, ImageNet weights, every layer fine-tuned",
        "Q0": "frozen embedding + logistic regression with the stage-3 procedure (probe.fit_predict)"}
NOTE = ("Descriptive comparison of a fine-tuned CNN with the frozen foundation-model probe, on the same images, folds "
        "and target. It is not a selection rule: the final model list stays as stage 4 fixed it "
        "(`stage4_selection.json`). A difference in favour of the CNN is to be discussed with the data owner before "
        "the holdout; nothing changes automatically.")
LIMITATIONS = [
    "One training seed per fold and learning rate. The SD over folds is given; the variation between seeds is not "
    "measured.",
    "The CNN is trained on the fit rows of a fold (its training patients minus the inner validation patients, which "
    "early stopping and the choice of the learning rate need); Q0 is fitted on all training rows of the fold and "
    "picks C by inner CV on them. Neither sees the fold's test rows before the final prediction.",
    "Only the learning rate is tuned, over the grid of `cnn_cv.lrs`; the rest of the recipe (`train:`) is fixed. "
    "Other architectures, more seeds and metadata fusion are not covered.",
    "The pooled AUROC puts the probabilities of the fold models on one scale; the mean over folds is given next to "
    "it. The CNN uses class-weighted BCE, so its probabilities are shifted upward; AUROC does not depend on that.",
    "Planned for the diabetes cohort only (primary analysis); all patients would take about six times as long.",
    "Q0 here is the stage-3 probe (row S3 of `stage4_cv.md`). Stage 4 gives the name Q0 to the same model tuned with "
    "its wider grid; `Q0 - S3` in that report is the difference between the two.",
]


def inner_split(y, g, tr, frac, seed) -> tuple[np.ndarray, np.ndarray]:
    """The rows tr -> (fit rows, inner-val rows): whole patients, about `frac` of them in inner-val, stratified on the
    patient label (any image positive), as split.py does."""
    pat = pd.Series(y[tr]).groupby(g[tr]).max()
    _, val = train_test_split(pat.index.to_numpy(dtype=object), test_size=frac, stratify=pat.to_numpy(),
                              random_state=seed)
    is_val = np.isin(g[tr], val)
    return tr[~is_val], tr[is_val]


def _dl(rows, cfg, train):
    """Image loader for these rows only. ImageModel takes no metadata: a zero column stands in for it."""
    return _loader(rows, np.zeros((len(rows), 1), np.float32), cfg, train, device_of(cfg), cfg["cnn_cv"]["seed"])


def train_one(rows_fit, rows_val, cfg, lr, ckpt, tag) -> tuple[float, int]:
    """One network: trained on rows_fit, early stopping on the AUROC of rows_val, best weights saved to ckpt.
    Returns that AUROC and the epochs run."""
    set_seed(cfg["cnn_cv"]["seed"])
    model = ImageModel(cfg["train"]["pretrained"]).to(device_of(cfg))
    return fit(model, _dl(rows_fit, cfg, True), _dl(rows_val, cfg, False), rows_fit["y"].to_numpy(),
               rows_val["y"].to_numpy(), cfg, ckpt, tag, "inner-val", lr)


def load_net(cfg, ckpt) -> ImageModel:
    """The network saved in ckpt, on the device of this run."""
    device = device_of(cfg)
    model = ImageModel(False).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return model


def predict_net(model, rows, cfg) -> np.ndarray:
    """Probabilities of a loaded network for these rows."""
    device = device_of(cfg)
    return _sigmoid(predict(model, _dl(rows, cfg, False), device, cfg["train"]["amp"] and device.type == "cuda"))


def predict_rows(rows, cfg, ckpt) -> np.ndarray:
    """Probabilities of the network saved in ckpt for these rows."""
    return predict_net(load_net(cfg, ckpt), rows, cfg)


def fold_key(k, d, parts, cfg) -> dict:
    """Everything a saved fold depends on, by name, so that a mismatch can say what changed: the recipe, the
    effective device and AMP, the loader workers (they seed the augmentation), the pixels the network is fed (image
    folder and extension, image cache folder) and the ids and labels of the fold's fit, inner-val and test rows.
    train.lr and train.seeds are left out: cnn_cv does not use them. A saved fold with another key is never reused."""
    t, p, device = cfg["train"], cfg["paths"], device_of(cfg)
    ids, y = d["image_id"].tolist(), d["y"].tolist()
    rows = json.dumps([[[ids[i], y[i]] for i in part] for part in parts])
    cache = str(Path(p["cache_dir"]).resolve() / str(t["image_size"])) if p.get("cache_dir") else None  # FundusDataset
    return {"fold": k, **{f"train.{r}": t[r] for r in RECIPE}, "train.num_workers": t["num_workers"],
            "device": str(device), "amp in use": bool(t["amp"] and device.type == "cuda"),
            **{f"cnn_cv.{a}": v for a, v in cfg["cnn_cv"].items()},
            "paths.image_dir / paths.image_ext": source_id(cfg), "paths.cache_dir (image cache folder)": cache,
            "development rows of the fold (ids, labels)": hashlib.sha256(rows.encode()).hexdigest()}


def run_fold(k, d, fit_rows, val, te, cfg, out) -> dict:
    """One CV fold of the CNN. A finished fold is read back from out/fold<k>.json. Otherwise: one network per learning
    rate, the best inner-val AUROC wins (a tie goes to the earlier grid entry), and only then the fold's test rows
    are predicted, by that network alone. Per-image output: run dir only."""
    f, key, lrs = out / f"fold{k}.json", fold_key(k, d, (fit_rows, val, te), cfg), cfg["cnn_cv"]["lrs"]
    if f.exists():
        r = json.loads(f.read_text())
        if r["key"] != key:
            saved = r["key"] if isinstance(r["key"], dict) else {}  # a fold file of the first version: all changed
            changed = ", ".join(n if len(str(v)) == 64 else f"{n} ({saved.get(n, 'not recorded')} -> {v})"
                                for n, v in key.items() if n not in saved or saved[n] != v)
            raise SystemExit(f"{f} was made with other settings or data, so it cannot be resumed: folds trained "
                             f"differently are never mixed, and nothing is retrained over a saved fold. Changed: "
                             f"{changed}. Restore these settings, or delete {out} to start over.")
        print(f"fold {k + 1}: already done, read from {f}", flush=True)
        return r
    cuda = device_of(cfg).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    runs = [train_one(d.iloc[fit_rows], d.iloc[val], cfg, lr, out / f"fold{k}_lr{j}.pt", f"fold {k + 1} lr {lr:g}")
            for j, lr in enumerate(lrs)]
    best = max(range(len(lrs)), key=lambda j: runs[j][0])
    p = predict_rows(d.iloc[te], cfg, out / f"fold{k}_lr{best}.pt")
    r = {"key": key, "lr": lrs[best], "inner_auroc": [a for a, _ in runs], "epochs": [n for _, n in runs],
         "seconds": round(time.perf_counter() - t0),
         "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None, "p": p.tolist()}
    tmp = out / f"fold{k}.tmp"  # a fold counts as finished only once its file is complete
    tmp.write_text(json.dumps(r))
    os.replace(tmp, f)
    print(f"fold {k + 1}: lr {lrs[best]:g} chosen, done in {r['seconds']} s", flush=True)
    return r


def cv(df, E, cfg, out) -> dict:
    """df may hold test rows (they are not used); E in the row order of df; out: run_dir/cnn_cv."""
    fm, e, c, seed = cfg["fm"], cfg["eval"], cfg["cnn_cv"], cfg["split"]["seed"]
    dev = df["split"].isin(DEV).to_numpy()
    d, X = df[dev].reset_index(drop=True), E[dev]
    y, g = d["y"].to_numpy(), d["patient_id"].to_numpy()
    folds = k3.folds_of("P", y, g, fm["n_folds"], seed)  # probe.cv's folds
    k3.check_folds(folds, y, g, cfg, grouped=True)
    pidx = pd.factorize(g)[0]
    yp = patient_labels(y, pidx, int(pidx.max()) + 1)
    pfolds = [(None, np.unique(pidx[te])) for _, te in folds]
    if fm["export"]:
        for _, pte in pfolds:
            disclosure_gate(yp[pte], e["min_cell"], "a CV test fold (patients)")
    p = {"CNN": np.full(len(y), np.nan), "Q0": k3.oof(lambda tr: X, y, g, folds, fm, seed)}
    print("Q0 (frozen embedding + stage-3 probe): CV done", flush=True)
    info = []
    for k, (tr, te) in enumerate(folds):
        fit_rows, val = inner_split(y, g, tr, c["inner_val_frac"], seed)
        if len(set(y[val])) < 2:
            raise SystemExit("an inner validation set lacks one class: use more patients or a larger inner_val_frac")
        if fm["export"]:  # its AUROC is reported per fold
            disclosure_gate(y[val], e["min_cell"], "an inner validation set")
        r = run_fold(k, d, fit_rows, val, te, cfg, out)
        p["CNN"][te] = r["p"]
        info.append({k: v for k, v in r.items() if k not in ("key", "p")})
    if not np.isfinite(p["CNN"]).all():
        raise SystemExit("an image has no out-of-fold CNN prediction: the folds do not cover every development image")
    fp = {f"F1-{n}": _agg(s, pidx, "mean") for n, s in p.items()}  # one score per patient 0..n-1
    return {"n_folds": fm["n_folds"], "note": NOTE,
            "image": {"estimand": "AUROC(CNN) - AUROC(Q0) on the pooled OOF probabilities of the same images",
                      "models": {n: {"what": WHAT[n], **k3.summary(s, y, folds)} for n, s in p.items()},
                      "delta": k3.delta(y, p["CNN"], p["Q0"], g, e)},
            "patient": {"estimand": "AUROC(F1-CNN) - AUROC(F1-Q0); F1 = mean of the patient's image probabilities, "
                                    "patient referable when any image is",
                        "n": len(yp), "positives": _show(int(yp.sum()), len(yp), e["min_cell"]),
                        "models": {n: k3.summary(s, yp, pfolds) for n, s in fp.items()},
                        "delta": k3.delta(yp, fp["F1-CNN"], fp["F1-Q0"], np.arange(len(yp)), e)},
            "folds": info, "train_seconds": sum(r["seconds"] for r in info)}


def results_md(res) -> str:
    h, im, pa = res["header"], res["image"], res["patient"]
    t, c = h["train"], h["cnn_cv"]
    lines = [f"# Fine-tuned CNN baseline (CV): EfficientNet-B0 against frozen `{h['backbone']}`, cohort `{h['cohort']}`, "
             f"target `{h['target']}`", "", res["note"], "", "| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {n['images']} | {n['patients']} | {n['positives']} |" for s, n in h["counts"].items()]
    lines += ["", "The test split is not read. Development data only (train + val_a + val_b), "
              f"{res['n_folds']}-fold CV grouped by patient, the folds of stage 3. Every image gets one out-of-fold "
              "probability per model; `pooled` is taken on all of them together, differences are on the same images "
              f"(or patients), 95% CI from {h['n_bootstrap']} patient resamples.", "",
              f"- **CNN**: {WHAT['CNN']}. {t['image_size']} px, batch {t['batch_size']}, AdamW (weight decay "
              f"{t['weight_decay']}), class-weighted BCE, at most {t['epochs']} epochs, patience {t['patience']}, "
              f"training seed {c['seed']}, {h['device']}. Inside every fold about {c['inner_val_frac']:.0%} of the "
              "training patients are set aside (inner-val, stratified, by patient) for early stopping and for the "
              f"choice of the learning rate among {c['lrs']}; the fold's test rows are predicted once, by the chosen "
              "network.",
              f"- **Q0**: `{h['backbone']}`, {WHAT['Q0']}; {h['embeddings']['n_reused']} embeddings reused from the "
              f"cache, {h['embeddings']['n_extracted']} extracted.", "",
              "## Per image", "",
              "| model | AUROC pooled | AUROC over folds | AUPRC pooled | AUPRC over folds |", "|---|---|---|---|---|"]
    row = lambda n, v: (f"| {n} | {v['auroc_oof']:.4f} | {k3._pm(v, 'auroc')} | {v['auprc_oof']:.3f} | "  # noqa: E731
                        f"{k3._pm(v, 'auprc')} |")
    lines += [row(n, v) for n, v in im["models"].items()]
    lines += ["", f"**ΔAUROC CNN − Q0 = {_d(im['delta'])}** (pooled, same images).", ""]
    if h["stage3_auroc_mean"] is None:
        lines += [f"No stage-3 row (`fm_cv.json`) for `{h['backbone']}` is available to compare Q0 with."]
    else:
        lines += [f"Stage-3 CV AUROC of `{h['backbone']}` in `fm_cv.json`: {h['stage3_auroc_mean']:.6f}; Q0, mean over "
                  f"folds: {im['models']['Q0']['auroc_mean']:.6f} ("
                  + ("reproduced" if h["q0_reproduces_stage3"] else "NOT reproduced: check the config, split and cache")
                  + ")."]
    lines += ["", "## Per patient (F1: mean of the patient's image probabilities)", "",
              f"Patients: {pa['n']} ({pa['positives']} referable: any image with the target).", "",
              "| model | AUROC pooled | AUROC over folds | AUPRC pooled | AUPRC over folds |", "|---|---|---|---|---|"]
    lines += [row(n, v) for n, v in pa["models"].items()]
    lines += ["", f"**ΔAUROC F1-CNN − F1-Q0 = {_d(pa['delta'])}** (pooled, same patients).", "",
              "## CNN training per fold", "",
              "| fold | learning rate chosen | inner-val AUROC per learning rate | epochs run | time (s) | peak GPU (MB) |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {k + 1} | {r['lr']:g} | " + ", ".join(f"{a:.4f}" for a in r["inner_auroc"]) + " | "
              + ", ".join(map(str, r["epochs"])) + f" | {r['seconds']} | {r['peak_gpu_mb'] or 'n/a'} |"
              for k, r in enumerate(res["folds"])]
    lines += ["", f"Learning rates in the order {c['lrs']}. Training time of all folds: {res['train_seconds']} s (one "
              "network per learning rate and the prediction of the fold's test rows; folds read back from an earlier, "
              f"interrupted run count with the time they took then). This run: {h['seconds']} s.", "",
              "## Limitations", "", *(f"- {s}" for s in h["limitations"])]
    if h["fm_holdout_report_existed"]:
        lines += ["", "NOTE: a stage-3 holdout report (`fm_holdout.json`) exists in this folder, so the test split has "
                  "been read before this analysis (it is not read here)."]
    lines += ["", "## Checks", "", f"- {json.dumps(h['checks'])}"]
    return "\n".join(lines) + "\n"


def write(res, df, meta, cfg, checks, seconds):
    """cnn_cv.json / .md: aggregates only, no id. fm_cv.json is read for the comparison; nothing else is touched."""
    out, e, name = probe._out(cfg), cfg["eval"], cfg["stage4"]["backbone"]
    f = out / "fm_cv.json"
    stage3 = json.loads(f.read_text())["models"].get(name) if f.exists() else None
    stage3 = stage3 and stage3["auroc_mean"]
    same = None if stage3 is None else abs(res["image"]["models"]["Q0"]["auroc_mean"] - stage3) < 1e-6
    if same is False:
        print(f"WARNING: Q0 does not reproduce the `{name}` row of {f}; the report says so")
    header = {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}", "backbone": name,
              "subset_patients": cfg["subset_patients"], "n_bootstrap": e["n_bootstrap"], "min_cell": e["min_cell"],
              "train": {k: cfg["train"][k] for k in RECIPE}, "cnn_cv": cfg["cnn_cv"], "split_seed": cfg["split"]["seed"],
              "inner_folds": cfg["fm"]["inner_folds"], "Cs": cfg["fm"]["Cs"], "device": str(device_of(cfg)),
              "counts": _counts(df, e["min_cell"]), "stage3_auroc_mean": stage3, "q0_reproduces_stage3": same,
              "embeddings": {k: meta[k] for k in ("dim", "image_size", "device", "fp16", "n_reused", "n_extracted")},
              "fm_holdout_report_existed": (out / "fm_holdout.json").exists(), "git_commit": probe._git_commit(),
              "seconds": round(seconds), "checks": checks, "limitations": LIMITATIONS}
    res = {"header": header, **res}
    (out / "cnn_cv.json").write_text(json.dumps(res, indent=2))
    (out / "cnn_cv.md").write_text(results_md(res), encoding="utf-8")
    print(f"cnn_cv.json / .md written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.cnn_cv")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    t0, name = time.perf_counter(), cfg["stage4"]["backbone"]
    rows = _with_split(cfg, DEV)  # test patients' raw rows are dropped before the schema check and the targets
    checks = check_split(rows, DEV)
    require_cache(name, rows["image_id"], cfg)  # refuses before a backbone or image is loaded, or a network trained
    E, meta = extract(name, rows["image_id"], cfg)  # development images only, all from the cache
    out = Path(cfg["paths"]["run_dir"]) / "cnn_cv"  # checkpoints and per-image probabilities: local only
    out.mkdir(parents=True, exist_ok=True)
    write(cv(rows, E, cfg, out), rows, meta, cfg, checks, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
