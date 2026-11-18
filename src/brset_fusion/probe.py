"""Logistic-regression probes on frozen embeddings for referable DR, on the existing patient split.

    python -m brset_fusion.probe --config config.local.yaml --preset configs/fm_pilot.yaml [--stage embed|cv|holdout|all]

cv (model selection): grouped (patient) stratified k-fold CV on train + val_a + val_b; the test split is never read.
    Every backbone uses the same folds; pairs are compared with the paired patient bootstrap of the mean fold
    ΔAUROC (inference.paired_patient_bootstrap) and `select` applies the pre-specified rule.
holdout: fit on train, Youden threshold on val_b, evaluated once on test (evaluate.metrics, paired_bootstrap_delta).
    Includes the EfficientNet-B0 image-only baseline when `brset_fusion.run --stage train` ran with the same preset.
In both, C is chosen by grouped inner CV on the fitting rows only."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import load_config
from .embed import BACKBONES, extract
from .evaluate import metrics, paired_bootstrap_delta, youden
from .inference import Fold, auroc, paired_patient_bootstrap
from .run import SPLITS, _counts, _dirs, _with_split, disclosure_gate

DEV = ("train", "val_a", "val_b")
SELECTION_RULE = ("Fixed before any result: the highest mean CV AUROC wins, unless the paired 95% CI of its ΔAUROC "
                  "against another backbone includes 0; among the tied backbones the lightest is chosen "
                  "(DINOv2-S / RETFound-Green before DINOv2-B; equal size: higher mean CV AUROC).")


def check_split(df, tol=0.10) -> dict:
    """Hard failures exit. Per-split counts are printed locally; the report gets suppressed counts via _counts."""
    if df.groupby("patient_id")["split"].nunique().max() > 1:
        raise SystemExit("a patient_id appears in more than one split")
    overall, warnings = df["y"].mean(), []
    for s in SPLITS:
        d = df[df["split"] == s]
        print(f"{s}: {len(d)} images, {d['patient_id'].nunique()} patients, {int(d['y'].sum())} positives, "
              f"prevalence {d['y'].mean():.3f}")
        if d["y"].nunique() < 2:
            raise SystemExit(f"split {s} does not contain both classes")
        if abs(d["y"].mean() - overall) > tol:
            warnings.append(f"{s}: prevalence differs from the cohort by more than {tol:.2f}")
    if not 0.01 <= overall <= 0.60:
        warnings.append("cohort prevalence outside 1-60%")
    for w in warnings:
        print(f"WARNING: {w}")
    return {"patients_disjoint_across_splits": True, "both_classes_in_every_split": True,
            "prevalence_warnings": warnings}


def fit_predict(X, y, groups, X_out, fm, seed) -> np.ndarray:
    """Standardise + L2 logistic regression; C picked by AUROC over grouped inner folds of the fitting rows."""
    inner = list(StratifiedGroupKFold(fm["inner_folds"], shuffle=True, random_state=seed).split(X, y, groups))
    clf = make_pipeline(StandardScaler(),
                        LogisticRegressionCV(Cs=fm["Cs"], l1_ratios=(0.0,), cv=inner, scoring="roc_auc",
                                             max_iter=5000, use_legacy_attributes=False))
    return clf.fit(X, y).predict_proba(X_out)[:, 1]


def select(models: dict, pairs: dict) -> tuple[str, list[str]]:
    """SELECTION_RULE. pairs: '<a> - <b>' -> {'ci95': [lo, hi]} of AUROC(a) - AUROC(b)."""
    auc = {m: v["auroc_mean"] for m, v in models.items()}
    best = max(auc, key=auc.get)

    def lower(m):  # lower 95% limit of AUROC(best) - AUROC(m)
        p = pairs.get(f"{best} - {m}")
        return p["ci95"][0] if p else -pairs[f"{m} - {best}"]["ci95"][1]

    tied = [best] + [m for m in auc if m != best and lower(m) <= 0]
    return min(tied, key=lambda m: (BACKBONES[m]["params_m"], -auc[m])), tied


def cv(df, emb, cfg) -> dict:
    fm, e, seed = cfg["fm"], cfg["eval"], cfg["split"]["seed"]
    dev = np.flatnonzero(df["split"].isin(DEV).to_numpy())
    y, g = df["y"].to_numpy()[dev], df["patient_id"].to_numpy()[dev]
    pidx = pd.factorize(g)[0]
    folds = list(StratifiedGroupKFold(fm["n_folds"], shuffle=True, random_state=seed).split(dev, y, g))
    for tr, te in folds:
        if set(g[tr]) & set(g[te]):
            raise SystemExit("a CV fold shares a patient between its fitting and test rows")
        if len(set(y[te])) < 2:
            raise SystemExit("a CV test fold lacks one class: use more patients or fewer folds")
        if fm["export"]:
            disclosure_gate(y[te], e["min_cell"], "a CV test fold")
    scores = {}
    for name, (E, _) in emb.items():
        X = E[dev]
        scores[name] = [fit_predict(X[tr], y[tr], g[tr], X[te], fm, seed) for tr, te in folds]
        print(f"{name}: CV done", flush=True)
    res = {"n_folds": fm["n_folds"], "models": {}, "pairs": {}}
    for name, s in scores.items():
        au = [auroc(p, y[te]) for p, (_, te) in zip(s, folds)]
        ap = [float(average_precision_score(y[te], p)) for p, (_, te) in zip(s, folds)]
        res["models"][name] = {"auroc_folds": au, "auroc_mean": float(np.mean(au)), "auroc_sd": float(np.std(au, ddof=1)),
                               "auprc_mean": float(np.mean(ap)), "auprc_sd": float(np.std(ap, ddof=1))}
    for a, b in combinations(scores, 2):
        fl = [Fold(y[te], scores[a][k], scores[b][k], pidx[te]) for k, (_, te) in enumerate(folds)]
        bi = paired_patient_bootstrap(fl, int(pidx.max()) + 1, e["n_bootstrap"], e["bootstrap_seed"])
        res["pairs"][f"{a} - {b}"] = {"delta": bi.point, "ci95": [bi.lower, bi.upper],
                                      "n_skipped": bi.n_skipped, "flagged": bi.flagged}
    res["selected"], res["tied_with_best"] = select(res["models"], res["pairs"])
    res["selection_rule"] = SELECTION_RULE
    return res


def _efficientnet(df, cfg) -> dict:
    """Image-only EfficientNet-B0 (first seed) from run_dir/predictions.csv, aligned to df rows, if present."""
    f = Path(cfg["paths"]["run_dir"]) / "predictions.csv"
    if not f.exists():
        print(f"{f} not found: EfficientNet-B0 baseline left out (run brset_fusion.run --stage train with this preset)")
        return {}
    p = pd.read_csv(f, dtype={"image_id": str}).set_index("image_id")[f"image_s{cfg['train']['seeds'][0]}"]
    out = df["image_id"].map(p).to_numpy(float)
    if np.isnan(out[df["split"].isin(["val_b", "test"]).to_numpy()]).any():
        raise SystemExit(f"{f} does not cover this split's val_b/test images: re-run --stage train")
    return {"efficientnet_b0": out}


def holdout(df, emb, cfg) -> dict:
    fm, e, seed = cfg["fm"], cfg["eval"], cfg["split"]["seed"]
    sp, y, g = df["split"].to_numpy(), df["y"].to_numpy(), df["patient_id"].to_numpy()
    tr, vb, te = sp == "train", sp == "val_b", sp == "test"
    if fm["export"]:
        disclosure_gate(y[te], e["min_cell"])
    prob = {name: fit_predict(E[tr], y[tr], g[tr], E, fm, seed) for name, (E, _) in emb.items()}
    prob.update(_efficientnet(df, cfg))
    res = {"models": {n: metrics(y[te], p[te], youden(y[vb], p[vb]), e["ece_bins"]) for n, p in prob.items()},
           "pairs": {}}
    for a, b in combinations(prob, 2):
        d, lo, hi = paired_bootstrap_delta(y[te], prob[a][te], prob[b][te], g[te], e["n_bootstrap"],
                                           e["bootstrap_seed"])
        res["pairs"][f"{a} - {b}"] = {"delta": d, "ci95": [lo, hi]}
    return res


def _f(x):
    return "n/a" if x is None else f"{x:.3f}"


def results_md(mode, res) -> str:
    h = res["header"]
    lines = [f"# Frozen-embedding probes ({mode}): cohort `{h['cohort']}`, target `{h['target']}`", "",
             "PILOT: checks the pipeline and drops backbones that lag far behind; not a result to claim.", "",
             "| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {c['images']} | {c['patients']} | {c['positives']} |" for s, c in h["counts"].items()]
    lines += ["", f"Input {h['image_size']} px. Bootstrap {h['n_bootstrap']} patient resamples.", "",
              "| backbone | dim | params (M) | extraction (s) | peak GPU (MB) | device |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {b['dim']} | {b['params_m']} | {b['extract_seconds']} | {b['peak_gpu_mb'] or 'n/a'} | {b['device']} |"
              for n, b in h["backbones"].items()]
    if mode == "cv":
        lines += ["", f"## {res['n_folds']}-fold CV on train + validation, grouped by patient (test not used)", "",
                  "| backbone | AUROC mean ± SD over folds | AUPRC mean ± SD |", "|---|---|---|"]
        lines += [f"| {n} | {m['auroc_mean']:.3f} ± {m['auroc_sd']:.3f} | {m['auprc_mean']:.3f} ± {m['auprc_sd']:.3f} |"
                  for n, m in res["models"].items()]
        head = "| pair (a - b) | mean fold ΔAUROC | 95% CI | skipped resamples |"
        rows = [f"| {k} | {p['delta']:+.3f} | [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | {p['n_skipped']} |"
                for k, p in res["pairs"].items()]
    else:
        lines += ["", "## Test split, evaluated once (threshold: Youden on val_b)", "",
                  "| model | AUROC | AUPRC | sensitivity | specificity | Brier |", "|---|---|---|---|---|---|"]
        lines += [f"| {n} | " + " | ".join(_f(m[k]) for k in ("auroc", "auprc", "sensitivity", "specificity", "brier"))
                  + " |" for n, m in res["models"].items()]
        head = "| pair (a - b) | ΔAUROC | 95% CI |"
        rows = [f"| {k} | {p['delta']:+.3f} | [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] |" for k, p in res["pairs"].items()]
    lines += ["", "## Paired patient bootstrap", "", head, "|" + "---|" * (head.count("|") - 1), *rows]
    if mode == "cv":
        lines += ["", f"**Selected: {res['selected']}** (tied with the best: {', '.join(res['tied_with_best'])}).", "",
                  res["selection_rule"]]
    lines += ["", "## Checks", "", f"- {json.dumps(h['checks'])}"]
    return "\n".join(lines) + "\n"


def write(mode, res, df, emb, cfg, checks) -> Path:
    run, rep = _dirs(cfg)
    out = rep if cfg["fm"]["export"] else run  # smoke: small cells, kept local
    keep = ("dim", "params_m", "image_size", "device", "fp16", "batch_size", "extract_seconds", "peak_gpu_mb")
    res = {"header": {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}",
                      "subset_patients": cfg["subset_patients"], "image_size": cfg["fm"]["image_size"],
                      "n_bootstrap": cfg["eval"]["n_bootstrap"], "Cs": cfg["fm"]["Cs"],
                      "counts": _counts(df, cfg["eval"]["min_cell"]), "checks": checks,
                      "backbones": {n: {k: m[k] for k in keep} for n, (_, m) in emb.items()}}, **res}
    (out / f"fm_{mode}.json").write_text(json.dumps(res, indent=2))
    (out / f"fm_{mode}.md").write_text(results_md(mode, res), encoding="utf-8")
    print(f"fm_{mode}.json / .md written to {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.probe")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_smoke.yaml or configs/fm_pilot.yaml")
    ap.add_argument("--stage", choices=["embed", "cv", "holdout", "all"], default="all")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    df = _with_split(cfg)
    checks = check_split(df)
    emb = {name: extract(name, df["image_id"], cfg) for name in cfg["fm"]["backbones"]}
    for mode, fn in (("cv", cv), ("holdout", holdout)):
        if a.stage in (mode, "all"):
            print(f"== {mode} ==", flush=True)
            write(mode, fn(df, emb, cfg), df, emb, cfg, checks)


if __name__ == "__main__":
    main()
