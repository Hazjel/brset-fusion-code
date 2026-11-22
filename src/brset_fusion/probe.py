"""Logistic-regression probes on frozen embeddings for referable DR, on the existing patient split.

    python -m brset_fusion.probe --config config.local.yaml --preset configs/fm_pilot.yaml                  # embed + cv
    python -m brset_fusion.probe --config config.local.yaml --preset configs/fm_pilot.yaml --stage holdout  # afterwards

cv (model selection, the default): grouped (patient) stratified k-fold CV on train + val_a + val_b. The rows of
    test-split patients (split.csv) are dropped from the raw label file before the schema check and before any
    target is built; their images and cached embeddings are not read either. Every backbone uses the same folds; pairs
    are compared with the paired patient bootstrap of the mean fold ΔAUROC (inference.paired_patient_bootstrap),
    `select` applies the pre-specified rule, and the choice is written to fm_selection.json.
holdout: only with an fm_selection.json made by cv with the same config, split, development rows (ids, patients,
    labels), image source and fp16/fp32; this is checked on the development rows before the test rows are loaded.
    Then validates the test rows and checks the test split's counts and classes. Fit on train, Youden threshold on
    val_b, evaluated once on test (evaluate.metrics, paired_bootstrap_delta). The selected backbone is the primary
    result; the other backbones, and the EfficientNet-B0 image-only baseline when `brset_fusion.run --stage train`
    ran with the same preset, are secondary rows that played no part in the selection.
In both, C is chosen by grouped inner CV on the fitting rows only."""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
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
from .embed import BACKBONES, PREPROC_VERSION, extract, precision, source_id
from .evaluate import metrics, paired_bootstrap_delta, youden
from .inference import Fold, auroc, paired_patient_bootstrap
from .run import SPLITS, _counts, _dirs, _with_split, disclosure_gate

DEV = ("train", "val_a", "val_b")
SELECTION_RULE = ("Fixed before any result: the highest mean CV AUROC wins, unless the paired 95% CI of its ΔAUROC "
                  "against another backbone includes 0; among the tied backbones the lightest is chosen "
                  "(DINOv2-S / RETFound-Green before DINOv2-B; equal size: higher mean CV AUROC).")


def check_split(df, splits=SPLITS, tol=0.10) -> dict:
    """Hard failures exit. Per-split counts are printed locally; the report gets suppressed counts via _counts.
    Labels are read for `splits` only. Before holdout df holds the development rows only (split.csv lists each
    patient once, so the test patients are disjoint from them by construction)."""
    if df.groupby("patient_id")["split"].nunique().max() > 1:
        raise SystemExit("a patient_id appears in more than one split")
    overall, warnings = df.loc[df["split"].isin(splits), "y"].mean(), []
    for s in splits:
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
            "splits_checked": list(splits), "prevalence_warnings": warnings}


def fit_probe(X, y, groups, fm, seed):
    """Standardise + L2 logistic regression; C picked by AUROC over grouped inner folds of the fitting rows."""
    inner = list(StratifiedGroupKFold(fm["inner_folds"], shuffle=True, random_state=seed).split(X, y, groups))
    clf = make_pipeline(StandardScaler(),
                        LogisticRegressionCV(Cs=fm["Cs"], l1_ratios=(0.0,), cv=inner, scoring="roc_auc",
                                             max_iter=5000, use_legacy_attributes=False))
    return clf.fit(X, y)


def fit_predict(X, y, groups, X_out, fm, seed) -> np.ndarray:
    """fit_probe on (X, y), probabilities for X_out."""
    return fit_probe(X, y, groups, fm, seed).predict_proba(X_out)[:, 1]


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


def _out(cfg) -> Path:
    run, rep = _dirs(cfg)
    return rep if cfg["fm"]["export"] else run  # smoke: small cells, kept local


def selection_inputs(cfg) -> dict:
    """The config keys that can change the CV selection. Paths, batch size, workers, `export`, `eval.min_cell` and
    the training keys cannot, so changing them does not invalidate a selection."""
    fm, e = cfg["fm"], cfg["eval"]
    return {"cohort": cfg["cohort"], "target_threshold": cfg["target_threshold"],
            "subset_patients": cfg["subset_patients"], "split": cfg["split"],
            "fm": {k: fm[k] for k in ("backbones", "image_size", "Cs", "inner_folds", "n_folds")},
            "eval": {k: e[k] for k in ("n_bootstrap", "bootstrap_seed")}, "preproc_version": PREPROC_VERSION}


def config_hash(cfg) -> str:
    return hashlib.sha256(json.dumps(selection_inputs(cfg), sort_keys=True).encode()).hexdigest()


def _split_hash(cfg) -> str:
    return hashlib.sha256((Path(cfg["paths"]["run_dir"]) / "split.csv").read_bytes()).hexdigest()


def dev_inputs(df, cfg) -> dict:
    """What the CV saw besides the config: the development rows (ids, patients, splits, labels), the image files
    and the embedding precision. Hashes only, because fm_selection.json sits in the report folder."""
    d = df.loc[df["split"].isin(DEV), ["image_id", "patient_id", "split", "y"]].sort_values("image_id")
    return {"rows_sha256": hashlib.sha256(d.to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
            "image_source_sha256": source_id(cfg), "precision": precision(cfg)}


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_selection(res, cfg, df):
    """Fixes the CV choice on disk, with what it depends on, so holdout can check it before reading the test split."""
    out = _out(cfg)
    sel = {"selected": res["selected"], "tied_with_best": res["tied_with_best"], "selection_rule": SELECTION_RULE,
           "config_hash": config_hash(cfg), "config": selection_inputs(cfg), "split_sha256": _split_hash(cfg),
           "dev_inputs": dev_inputs(df, cfg), "git_commit": _git_commit(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "holdout_report_existed": (out / "fm_holdout.json").exists()}
    if sel["holdout_report_existed"]:
        print(f"WARNING: {out / 'fm_holdout.json'} already exists, so this selection was made after a test-split "
              "evaluation in this folder; fm_selection.json and the next holdout report say so")
    (out / "fm_selection.json").write_text(json.dumps(sel, indent=2))
    print(f"selected {sel['selected']}; fm_selection.json written to {out}")


def load_selection(cfg, df) -> dict:
    """The selection holdout must follow. Exits when there is none, or when it belongs to another config, split or
    development data. Reads no test label: dev_inputs uses the development rows of df only."""
    f = _out(cfg) / "fm_selection.json"
    again = "run `python -m brset_fusion.probe` with this --config/--preset and no --stage"
    if not f.exists():
        raise SystemExit(f"{f} not found: the backbone must be selected by CV before the test split is read. "
                         f"First {again}.")
    sel = json.loads(f.read_text())
    if sel["config_hash"] != config_hash(cfg):
        now = selection_inputs(cfg)
        diff = ", ".join(k for k in now if sel.get("config", {}).get(k) != now[k])
        raise SystemExit(f"{f} was produced with a different config (differs in: {diff}), so it does not select a "
                         f"backbone for this run. Restore the config used for the selection, or {again}.")
    if sel["split_sha256"] != _split_hash(cfg):
        raise SystemExit(f"{f} was produced with a different split.csv (--stage split ran again since the "
                         f"selection). To select on the current split, {again}.")
    now = dev_inputs(df, cfg)
    if sel.get("dev_inputs") != now:
        diff = ", ".join(k for k in now if (sel.get("dev_inputs") or {}).get(k) != now[k])
        raise SystemExit(f"{f} was produced with different development data (differs in: {diff}): the train/"
                         "validation rows or their labels, the image folder or extension, or fp16/fp32 changed "
                         f"since the selection. Restore them, or {again}.")
    return sel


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


def holdout(df, emb, cfg, sel) -> dict:
    fm, e, seed = cfg["fm"], cfg["eval"], cfg["split"]["seed"]
    emb = {n: emb[n] for n in sorted(emb, key=lambda n: n != sel["selected"])}  # primary first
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
    res["primary"] = sel["selected"]
    res["secondary_not_used_for_selection"] = [n for n in prob if n != sel["selected"]]
    res["selection"] = {k: sel[k] for k in ("selected", "config_hash", "split_sha256", "dev_inputs", "git_commit",
                                            "created_utc", "holdout_report_existed")}
    res["git_commit"] = _git_commit()
    return res


def _f(x):
    return "n/a" if x is None else f"{x:.3f}"


def results_md(mode, res) -> str:
    h = res["header"]
    lines = [f"# Frozen-embedding probes ({mode}): cohort `{h['cohort']}`, target `{h['target']}`", ""]
    if h["subset_patients"]:
        lines += [f"PILOT ({h['subset_patients']} patients): checks the pipeline and drops backbones that lag far "
                  "behind; not a result to claim.", ""]
    lines += ["| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {c['images']} | {c['patients']} | {c['positives']} |" for s, c in h["counts"].items()]
    if "test" not in h["counts"]:
        lines += ["", "The test split is not read at this stage; its counts are in the holdout report."]
    lines += ["", f"Input {h['image_size']} px. Bootstrap {h['n_bootstrap']} patient resamples.", "",
              "Embeddings of this run: reused from the cache / newly extracted (time and GPU memory are for the "
              "newly extracted ones).", "",
              "| backbone | dim | params (M) | reused | extracted | extraction (s) | peak GPU (MB) | device |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {n} | {b['dim']} | {b['params_m']} | {b['n_reused']} | {b['n_extracted']} | {b['extract_seconds']} | "
              f"{b['peak_gpu_mb'] or 'n/a'} | {b['device']} |" for n, b in h["backbones"].items()]
    if mode == "cv":
        lines += ["", f"## {res['n_folds']}-fold CV on train + validation, grouped by patient (test not used)", "",
                  "| backbone | AUROC mean ± SD over folds | AUPRC mean ± SD |", "|---|---|---|"]
        lines += [f"| {n} | {m['auroc_mean']:.3f} ± {m['auroc_sd']:.3f} | {m['auprc_mean']:.3f} ± {m['auprc_sd']:.3f} |"
                  for n, m in res["models"].items()]
        head = "| pair (a - b) | mean fold ΔAUROC | 95% CI | skipped resamples |"
        rows = [f"| {k} | {p['delta']:+.3f} | [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | {p['n_skipped']} |"
                for k, p in res["pairs"].items()]
    else:
        s = res["selection"]
        lines += ["", "## Test split, evaluated once (threshold: Youden on val_b)", "",
                  f"Primary result: **{res['primary']}**, selected by CV on train + validation before the test split "
                  f"was read (`fm_selection.json`, {s['created_utc']}, config hash `{s['config_hash'][:12]}`, commit "
                  f"`{s['git_commit'][:12]}`). The secondary rows were not used for selection and are not a basis "
                  "for choosing a model.", ""]
        if s["holdout_report_existed"]:
            lines += ["NOTE: a holdout report already existed in this folder when the selection was made, so this "
                      "is not the first test-split evaluation for this run.", ""]
        lines += ["| model | role | AUROC | AUPRC | sensitivity | specificity | Brier |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {n} | {'primary (selected by CV)' if n == res['primary'] else 'secondary (not used for selection)'}"
                  f" | " + " | ".join(_f(m[k]) for k in ("auroc", "auprc", "sensitivity", "specificity", "brier"))
                  + " |" for n, m in res["models"].items()]
        head = "| pair (a - b) | ΔAUROC | 95% CI |"
        rows = [f"| {k} | {p['delta']:+.3f} | [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] |" for k, p in res["pairs"].items()]
    lines += ["", "## Paired patient bootstrap", "", head, "|" + "---|" * (head.count("|") - 1), *rows]
    if mode == "cv":
        lines += ["", f"**Selected: {res['selected']}** (tied with the best: {', '.join(res['tied_with_best'])}).", "",
                  res["selection_rule"]]
    lines += ["", "## Checks", "", f"- {json.dumps(h['checks'])}"]
    return "\n".join(lines) + "\n"


def header(df, emb, cfg, checks) -> dict:
    """Run facts shared by the reports: cohort, settings, suppressed counts, embedding reuse. Aggregates only."""
    keep = ("dim", "params_m", "image_size", "device", "fp16", "batch_size", "n_reused", "n_extracted",
            "extract_seconds", "peak_gpu_mb")
    return {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}",
            "subset_patients": cfg["subset_patients"], "image_size": cfg["fm"]["image_size"],
            "n_bootstrap": cfg["eval"]["n_bootstrap"], "Cs": cfg["fm"]["Cs"],
            "counts": _counts(df, cfg["eval"]["min_cell"]), "checks": checks,
            "backbones": {n: {k: m[k] for k in keep} for n, (_, m) in emb.items()}}


def write(mode, res, df, emb, cfg, checks) -> Path:
    out = _out(cfg)
    res = {"header": header(df, emb, cfg, checks), **res}
    (out / f"fm_{mode}.json").write_text(json.dumps(res, indent=2))
    (out / f"fm_{mode}.md").write_text(results_md(mode, res), encoding="utf-8")
    print(f"fm_{mode}.json / .md written to {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.probe")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_smoke.yaml, fm_pilot.yaml, fm_diabetes_full.yaml or "
                                                    "fm_all_full.yaml")
    ap.add_argument("--stage", choices=["embed", "cv", "holdout"], default="cv",
                    help="default cv: embed + model selection, test split not read. holdout: test split, only after "
                         "cv wrote fm_selection.json with the same config. embed: train/validation embeddings only")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    rows = _with_split(cfg, DEV)  # test patients' raw rows are dropped before the schema check and the targets
    sel = load_selection(cfg, rows) if a.stage == "holdout" else None  # refuses before a test row or image is read
    if sel:
        rows = _with_split(cfg)  # only now: test rows validated, test targets built
        if dev_inputs(rows, cfg) != sel["dev_inputs"]:
            raise SystemExit("split.csv does not match this cohort/config: re-run --stage split and the selection")
    checks = check_split(rows, SPLITS if sel else DEV)
    emb = {name: extract(name, rows["image_id"], cfg) for name in cfg["fm"]["backbones"]}
    if a.stage == "embed":
        return
    print(f"== {a.stage} ==", flush=True)
    res = holdout(rows, emb, cfg, sel) if sel else cv(rows, emb, cfg)
    write(a.stage, res, rows, emb, cfg, checks)
    if not sel:
        write_selection(res, cfg, rows)


if __name__ == "__main__":
    main()
