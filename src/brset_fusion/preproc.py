"""Preprocessing check for frozen DINOv2-B: does the way a fundus photo is made square change the CV AUROC?

    python -m brset_fusion.preproc --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # primary: decides
    python -m brset_fusion.preproc --config config.local.yaml --preset configs/fm_all_full.yaml        # supporting

crop (the pipeline so far): short side to the input size, centre square crop, so the left and right edges of a BRSET
photo never reach the model. squash: the whole photo resized to a square. pad: the whole photo centred on a black
square, then resized. Same weights, CLS token, normalisation, input size and precision; each variant is a backbone
entry of embed.BACKBONES with its own cache folder, and only missing embeddings are extracted.

Development rows only (train + val_a + val_b), loaded as probe's default stage loads them: the label rows, images and
cached embeddings of test-split patients are not read. The CV is probe.cv itself (same folds, probe.fit_predict,
paired patient bootstrap), so the crop row reproduces the DINOv2-B row of fm_cv.json. probe.cv's backbone selection
is not used; DECISION_RULE (stage4.decide) applies instead. Writes preproc_cv.json / .md and preproc_selection.json
next to the stage-3 reports, which are read at most and never written. Aggregates and hashes only."""
import argparse
import json
from datetime import datetime, timezone

from . import probe
from .config import load_config
from .embed import extract
from .probe import DEV, check_split
from .run import _with_split
from .stage4 import decide

VARIANTS = {"crop": "dinov2_b", "squash": "dinov2_b_squash", "pad": "dinov2_b_pad"}  # baseline first
WHAT = {"crop": "short side to the input size, then centre square crop: the left and right edges are cut (pipeline so far)",
        "squash": "whole photo resized to a square: nothing cut, aspect ratio not kept",
        "pad": "whole photo centred on a black square, then resized: nothing cut, aspect ratio kept"}
DECISION_RULE = ("Fixed before any result: the primary analysis is the whole diabetes cohort. Of squash and pad, the "
                 "variant with the highest mean CV AUROC replaces crop only if the 95% CI of its ΔAUROC against crop "
                 "(paired patient bootstrap) lies above 0; otherwise crop stays. The all-patients run is supporting "
                 "and decides nothing.")


def summarise(raw: dict, cfg) -> dict:
    """probe.cv's result keyed by variant instead of backbone entry, with DECISION_RULE applied to this cohort."""
    name = {b: v for v, b in VARIANTS.items()}
    variants = {v: {"backbone": b, "what": WHAT[v], **raw["models"][b]} for v, b in VARIANTS.items()}
    deltas = {" - ".join(name[b] for b in k.split(" - ")): p for k, p in raw["pairs"].items()}
    selected, reason = decide({v: m["auroc_mean"] for v, m in variants.items()},
                              {v: deltas[f"{v} - crop"]["ci95"] for v in VARIANTS if v != "crop"}, "crop")
    primary = cfg["cohort"] == "diabetes" and not cfg["subset_patients"]
    return {"n_folds": raw["n_folds"], "variants": variants, "deltas": deltas, "decision_rule": DECISION_RULE,
            "selected": selected, "reason": reason, "role": "primary" if primary else "supporting"}


def cache_counts(b: dict, min_cell) -> dict:
    """One backbone's header entry with n_reused and n_extracted both hidden when either is a small cell: they add
    up to the published image total, so one would give the other away. An empty cell (0: nothing, or everything, was
    in the cache) is shown; it is the usual case and says nothing about a small group of images."""
    small = 0 < min(b["n_reused"], b["n_extracted"]) < min_cell
    return {**b, **(dict.fromkeys(("n_reused", "n_extracted"), "suppressed") if small else {})}


def _d(p) -> str:
    return f"{p['delta']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]"


def results_md(res) -> str:
    h, d = res["header"], res["deltas"]
    lines = [f"# Preprocessing check (crop vs squash vs pad), DINOv2-B: cohort `{h['cohort']}`, target `{h['target']}`", "",
             "Primary analysis: this run decides the preprocessing." if res["role"] == "primary" else
             "Supporting analysis: reported only. The preprocessing is decided on the whole diabetes cohort.", "",
             "| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {c['images']} | {c['patients']} | {c['positives']} |" for s, c in h["counts"].items()]
    lines += ["", "The test split is not read. Development data only (train + val_a + val_b), "
              f"{res['n_folds']}-fold CV grouped by patient with the folds and the logistic-regression probe of stage 3. "
              f"Input {h['image_size']} px. Bootstrap {h['n_bootstrap']} patient resamples.", "",
              "| variant | how the photo becomes the square input | backbone entry | reused | extracted | "
              "extraction (s) | peak GPU (MB) | device |", "|---|---|---|---|---|---|---|---|"]
    for v, m in res["variants"].items():
        b = h["backbones"][m["backbone"]]
        lines.append(f"| {v} | {m['what']} | {m['backbone']} | {b['n_reused']} | {b['n_extracted']} | "
                     f"{b['extract_seconds']} | {b['peak_gpu_mb'] or 'n/a'} | {b['device']} |")
    lines += ["", "| variant | AUROC mean ± SD over folds | AUPRC mean ± SD | ΔAUROC vs crop [95% CI] | skipped resamples |",
              "|---|---|---|---|---|"]
    for v, m in res["variants"].items():
        p = d.get(f"{v} - crop")
        lines.append(f"| {v} | {m['auroc_mean']:.3f} ± {m['auroc_sd']:.3f} | {m['auprc_mean']:.3f} ± {m['auprc_sd']:.3f} | "
                     f"{_d(p) if p else 'baseline'} | {p['n_skipped'] if p else 'n/a'} |")
    lines += ["", f"squash - pad: {_d(d['squash - pad'])}.", ""]
    if h["stage3_auroc_mean"] is None:
        lines += ["No stage-3 DINOv2-B row (`fm_cv.json`) is in this folder to compare the crop row with."]
    else:
        lines += [f"Stage-3 DINOv2-B CV AUROC in `fm_cv.json`: {h['stage3_auroc_mean']:.6f}; crop row here: "
                  f"{res['variants']['crop']['auroc_mean']:.6f} ("
                  + ("reproduced" if h["crop_reproduces_stage3"] else "NOT reproduced: check the config, split and cache")
                  + ")."]
    if h["fm_holdout_report_existed"]:
        lines += ["", "NOTE: a stage-3 holdout report (`fm_holdout.json`) exists in this folder, so the test split has "
                  "been read before this check."]
    lines += ["", "## Decision" if res["role"] == "primary" else "## Result of the rule in this cohort (supporting, decides nothing)",
              "", f"**{res['selected']}**: {res['reason']}.", "", res["decision_rule"], "",
              "If squash or pad replaces crop in the primary analysis, stage 4 runs again with `stage4.backbone` set to "
              "that variant's backbone entry and the final model list is updated before the holdout. If crop stays, "
              "nothing changes and this report is a sensitivity analysis.",
              "", "## Checks", "", f"- {json.dumps(h['checks'])}"]
    return "\n".join(lines) + "\n"


def write(res, df, emb, cfg, checks):
    """preproc_cv.json / .md and preproc_selection.json. fm_cv.json is read for the comparison, nothing else is touched."""
    out = probe._out(cfg)
    f = out / "fm_cv.json"
    stage3 = json.loads(f.read_text())["models"].get(VARIANTS["crop"]) if f.exists() else None
    stage3 = stage3 and stage3["auroc_mean"]
    same = None if stage3 is None else abs(res["variants"]["crop"]["auroc_mean"] - stage3) < 1e-6
    held_out = (out / "fm_holdout.json").exists()
    if same is False:
        print(f"WARNING: the crop row does not reproduce the DINOv2-B row of {f}; the report says so")
    h = probe.header(df, emb, cfg, checks)
    h["backbones"] = {n: cache_counts(b, cfg["eval"]["min_cell"]) for n, b in h["backbones"].items()}
    res = {"header": {**h, "stage3_auroc_mean": stage3, "crop_reproduces_stage3": same,
                      "fm_holdout_report_existed": held_out}, **res}
    sel = {"selected": res["selected"], "backbone": VARIANTS[res["selected"]], "reason": res["reason"],
           "role": res["role"], "decision_rule": DECISION_RULE, "config_hash": probe.config_hash(cfg),
           "config": probe.selection_inputs(cfg), "split_sha256": probe._split_hash(cfg),
           "dev_inputs": probe.dev_inputs(df, cfg), "git_commit": probe._git_commit(),
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "fm_holdout_report_existed": held_out}
    (out / "preproc_cv.json").write_text(json.dumps(res, indent=2))
    (out / "preproc_cv.md").write_text(results_md(res), encoding="utf-8")
    (out / "preproc_selection.json").write_text(json.dumps(sel, indent=2))
    print(f"preproc_cv.json / .md and preproc_selection.json written to {out}")
    print(f"{res['role']} analysis: {res['selected']}; the reason is in preproc_cv.md")  # ASCII: cp1252 consoles


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.preproc")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml (primary) or fm_all_full.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    # The backbones of this run, so the config hash covers them. crop last: probe.cv then names the pairs
    # "<variant> - crop", the direction of the rule.
    cfg["fm"]["backbones"] = [VARIANTS[v] for v in ("squash", "pad", "crop")]
    rows = _with_split(cfg, DEV)  # test patients' raw rows are dropped before the schema check and the targets
    checks = check_split(rows, DEV)
    emb = {b: extract(b, rows["image_id"], cfg) for b in cfg["fm"]["backbones"]}  # development images only
    write(summarise(probe.cv(rows, emb, cfg), cfg), rows, emb, cfg, checks)


if __name__ == "__main__":
    main()
