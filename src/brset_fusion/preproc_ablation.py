"""Preprocessing ablation for frozen DINOv2-B: do fundus-specific inputs or the native 518 px change the CV AUROC?

    python -m brset_fusion.preproc_ablation --config config.local.yaml --preset configs/fm_diabetes_full.yaml
    python -m brset_fusion.preproc_ablation --config config.local.yaml --preset configs/fm_all_full.yaml

A sensitivity analysis, run AFTER the final holdout (holdout.py, 2026-11-22), which used crop392 and stays the main
result. Cross-validation on the development data only; the test split is not read and no final model changes.

crop392 (reference): the pipeline so far, read from the stage-3 cache. retina392: crop to the retina field, pad to a
square, resize. clahe392: retina392, then CLAHE on the L channel. graham392: retina392, then Ben Graham's local-average
subtraction, grey near the black background. crop518: as crop392 at DINOv2's native 518 px. Same weights, CLS token, ImageNet normalisation and
precision; each variant is a backbone entry of embed.BACKBONES with its own cache folder, the parameters are the
`preproc_ablation` block of the config, and only missing embeddings are extracted.

Development rows only (train + val_a + val_b), loaded as probe's default stage loads them: the label rows, images and
cached embeddings of test-split patients are not read. The CV is probe.cv itself (same folds, probe.fit_predict,
paired patient bootstrap), so the crop392 row reproduces the DINOv2-B row of fm_cv.json. Writes
preproc_ablation.json / .md next to the other reports, which are read at most and never written; no selection file
is written, so nothing here can reach the holdout. Aggregates only."""
import argparse
import json
from datetime import datetime, timezone

from . import probe
from .config import load_config
from .embed import extract
from .preproc import _d, cache_counts
from .probe import DEV, check_split
from .run import _with_split

REF = "crop392"
LOCK = "holdout_lock.json"  # only looked for, never opened; holdout.py is not imported here
VARIANTS = {REF: "dinov2_b", "retina392": "dinov2_b_retina", "clahe392": "dinov2_b_clahe",
            "graham392": "dinov2_b_graham", "crop518": "dinov2_b_518"}  # reference first
WHAT = {REF: "short side to the input size, then centre square crop (the pipeline so far, used in the holdout)",
        "retina392": "crop to the bounding box of the retina field (red channel or channel mean above the threshold), "
                     "pad to a square, resize: the black margins are removed and none of the retina is cut",
        "clahe392": "retina392, then CLAHE on the L channel of LAB",
        "graham392": "retina392, then Ben Graham: 4·img − 4·GaussianBlur(img, σ = size / sigma_div) + 128, cut to "
                     "0–255; grey (128) outside the circular mask and within field_inset_sigmas σ of the black "
                     "background, so a band along the edge of the retina field is not seen by the model",
        "crop518": "as crop392 at 518 px, DINOv2's native resolution (37 × 37 patches)"}
RULE = ("Fixed before any result: this report is descriptive. A variant is called \"better\" only if the 95% CI of its "
        f"ΔAUROC against {REF} (paired patient bootstrap) in the whole diabetes cohort lies entirely above 0. The "
        "all-patients run is reported next to it and calls nothing better.")
NOTES = [f"The final holdout was already run (2026-11-22) with {REF}; its results stay the main results of the study.",
         "This report is a sensitivity analysis based on cross-validation on the development data only. The test "
         "split is not read, and no final model is replaced.",
         "A gain seen here is a CV result and must not be reported as a test-split result. Using the best variant on "
         "the test split would be a post-hoc analysis: it needs a separate decision of the owner, and this command "
         "has no option for it."]


def summarise(raw: dict, cfg) -> dict:
    """probe.cv's result keyed by variant instead of backbone entry, with RULE applied (whole diabetes cohort only)."""
    name = {b: v for v, b in VARIANTS.items()}
    deltas = {" - ".join(name[b] for b in k.split(" - ")): p for k, p in raw["pairs"].items()}
    rule = cfg["cohort"] == "diabetes" and not cfg["subset_patients"]
    variants = {v: {"backbone": b, "what": WHAT[v], **raw["models"][b]} for v, b in VARIANTS.items()}
    for v in list(VARIANTS)[1:]:
        variants[v]["better_than_reference"] = deltas[f"{v} - {REF}"]["ci95"][0] > 0 if rule else None
    return {"n_folds": raw["n_folds"], "reference": REF, "variants": variants, "deltas": deltas,
            "reporting_rule": RULE, "rule_applies": rule, "notes": NOTES}


def results_md(res) -> str:
    h, d = res["header"], res["deltas"]
    lines = [f"# Preprocessing ablation, DINOv2-B (CV only, after the holdout): cohort `{h['cohort']}`, target `{h['target']}`",
             "", *[f"- {n}" for n in res["notes"]], "",
             "| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {c['images']} | {c['patients']} | {c['positives']} |" for s, c in h["counts"].items()]
    lines += ["", "The test split is not read. Development data only (train + val_a + val_b), "
              f"{res['n_folds']}-fold CV grouped by patient with the folds and the logistic-regression probe of stage 3. "
              f"Bootstrap {h['n_bootstrap']} patient resamples. Parameters (config `preproc_ablation`, fixed before the "
              f"run, not tuned): `{json.dumps(h['parameters'])}`.", "",
              "| variant | how the photo becomes the square input | backbone entry | input (px) | reused | extracted | "
              "extraction (s) | peak GPU (MB) | device |", "|---|---|---|---|---|---|---|---|---|"]
    for v, m in res["variants"].items():
        b = h["backbones"][m["backbone"]]
        lines.append(f"| {v} | {m['what']} | {m['backbone']} | {b['image_size']} | {b['n_reused']} | {b['n_extracted']} | "
                     f"{b['extract_seconds']} | {b['peak_gpu_mb'] or 'n/a'} | {b['device']} |")
    lines += ["", f"| variant | AUROC mean ± SD over folds | AUPRC mean ± SD | ΔAUROC vs {REF} [95% CI] | skipped "
              "resamples | called better (rule below) |", "|---|---|---|---|---|---|"]
    for v, m in res["variants"].items():
        p, better = d.get(f"{v} - {REF}"), m.get("better_than_reference")
        said = "reference" if not p else "n/a (rule: whole diabetes cohort only)" if better is None else "yes" if better else "no"
        lines.append(f"| {v} | {m['auroc_mean']:.3f} ± {m['auroc_sd']:.3f} | {m['auprc_mean']:.3f} ± {m['auprc_sd']:.3f} | "
                     f"{_d(p) if p else 'reference'} | {p['n_skipped'] if p else 'n/a'} | {said} |")
    lines += ["", res["reporting_rule"], "",
              "Other pairs (a − b), descriptive: " + "; ".join(f"{k}: {_d(p)}" for k, p in d.items() if REF not in k) + ".", ""]
    if h["stage3_auroc_mean"] is None:
        lines += [f"No stage-3 DINOv2-B row (`fm_cv.json`) is in this folder to compare the {REF} row with."]
    else:
        lines += [f"Stage-3 DINOv2-B CV AUROC in `fm_cv.json`: {h['stage3_auroc_mean']:.6f}; {REF} row here: "
                  f"{res['variants'][REF]['auroc_mean']:.6f} ("
                  + ("reproduced" if h["reference_reproduces_stage3"] else "NOT reproduced: check the config, split and cache")
                  + ")."]
    lines += ["", f"`{LOCK}` in this folder when this report was written: "
              + ("present (the holdout of this run was started or completed before this analysis)."
                 if h["holdout_lock_existed"] else "absent."),
              "", "## Checks", "", f"- {json.dumps(h['checks'])}"]
    return "\n".join(lines) + "\n"


def write(res, df, emb, cfg, checks):
    """preproc_ablation.json / .md, nothing else. fm_cv.json is read for the comparison; the holdout lock is only
    looked for."""
    out = probe._out(cfg)
    f = out / "fm_cv.json"
    stage3 = json.loads(f.read_text())["models"].get(VARIANTS[REF]) if f.exists() else None
    stage3 = stage3 and stage3["auroc_mean"]
    same = None if stage3 is None else abs(res["variants"][REF]["auroc_mean"] - stage3) < 1e-6
    if same is False:
        print(f"WARNING: the {REF} row does not reproduce the DINOv2-B row of {f}; the report says so")
    h = probe.header(df, emb, cfg, checks)
    h["backbones"] = {n: cache_counts(b, cfg["eval"]["min_cell"]) for n, b in h["backbones"].items()}
    res = {"header": {**h, "parameters": cfg["preproc_ablation"], "stage3_auroc_mean": stage3,
                      "reference_reproduces_stage3": same, "holdout_lock_existed": (out / LOCK).exists(),
                      "git_commit": probe._git_commit(),
                      "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, **res}
    (out / "preproc_ablation.json").write_text(json.dumps(res, indent=2))
    (out / "preproc_ablation.md").write_text(results_md(res), encoding="utf-8")
    print(f"preproc_ablation.json / .md written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.preproc_ablation",
                                 description="CV-only sensitivity analysis; the test split is not read.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml or fm_all_full.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    rows = _with_split(cfg, DEV)  # test patients' raw rows are dropped before the schema check and the targets
    checks = check_split(rows, DEV)
    # The reference last: probe.cv then names the pairs "<variant> - crop392", the direction of the rule.
    emb = {b: extract(b, rows["image_id"], cfg) for b in reversed(VARIANTS.values())}  # development images only
    write(summarise(probe.cv(rows, emb, cfg), cfg), rows, emb, cfg, checks)


if __name__ == "__main__":
    main()
