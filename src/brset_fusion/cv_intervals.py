"""python -m brset_fusion.cv_intervals [reports/<run> ...]

Interval (b), the corrected resampled t-interval (Nadeau & Bengio 2003; Bouckaert & Frank 2004; inference.corrected_cv_t),
for every paired cross-validation contrast of a run, next to interval (a), the paired patient bootstrap that the stage
reports already hold. Reads the committed aggregate reports only (the AUROC of every fold); no label, image, embedding
or prediction is read. Writes cv_intervals.json and cv_intervals.md into each run folder. Default: every reports/*_fm_full.

Why two intervals. (a) resamples patients over fixed out-of-fold predictions: it carries the sampling variation of the
evaluated patients, not the variation of fitting on another training set, and no model is refitted. (b) uses the spread
of the J fold differences, with the variance inflated because the training sets of the folds overlap:
SE = sqrt((1/J + n_test/n_train) * S^2), t with J - 1 degrees of freedom.

n_test/n_train is that of one fold: (1/J) / (1 - 1/J) = 1 / (J - 1), so 1/4 for 5 folds. The default of
inference.corrected_cv_t (TEST_TRAIN_RATIO = 0.20/0.60) belongs to the 60/10/10/20 partition of the archived phase-2
analysis plan and does not describe this k-fold CV. The inner CV (probe) and the inner validation patients (CNN) lie
inside the training part of a fold and are part of the fitted procedure, so they do not change the ratio.

Point estimates. (b) is always the mean of the fold differences. (a) is the same quantity for the stages that report
fold means; K3b and the CNN comparison report (a) on the pooled out-of-fold AUROC, so their two points differ.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from .inference import corrected_cv_t

FOLD_MEAN, POOLED = "mean of the fold AUROC differences", "difference of the pooled out-of-fold AUROCs"
K3A = ("the image-level and the patient-level scheme use different folds by construction, so the fold AUROCs are not "
       "paired on common test sets and the overlap correction (one train/test ratio per fold) does not apply. A (b) "
       "interval would need both schemes scored on the same test sets, which the design of K3a rules out; the report "
       "gives (a) and the range over five fold seeds instead")
# Reviewer's reanalysis (peer-review/05-opus-review-methods.md, section M5, branch
# origin/peer-review/2026-12-04-jiim-readiness): interval (b) as printed there, to 4 decimals.
REVIEW_M5 = {"diabetes": {("K2", "F1 - F0"): (-0.0013, 0.0098), ("backbone", "dinov2_s - dinov2_b"): (-0.0202, 0.0011),
                          ("ablation", "crop518 - crop392"): (-0.0061, 0.0150)},
             "all": {("K2", "F1 - F0"): (-0.0007, 0.0058), ("K1", "Q3 - Q0"): (-0.0032, 0.0008)}}


def _folds(v) -> np.ndarray:
    """Fold AUROCs of one variant. F3 has one vector per training seed on the same folds: the seeds are averaged
    within a fold, so the fold stays the resampling unit (J = n_folds, not folds x seeds)."""
    return np.mean([s["auroc_folds"] for s in v["per_seed"]], axis=0) if "per_seed" in v else np.asarray(v["auroc_folds"])


def _blocks(run: Path):
    """(group, source file, unit, estimand of (a), {"a - b": interval (a)}, {variant: its report entry}) per stage."""
    def load(name):
        f = run / f"{name}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    if d := load("fm_cv"):
        yield "backbone", "fm_cv.json", "image", FOLD_MEAN, d["pairs"], d["models"]
    if d := load("stage4_cv"):
        for k in ("K1", "K2"):
            yield k, "stage4_cv.json", d[k]["unit"], FOLD_MEAN, d[k]["deltas"], d[k]["variants"]
    for group, name in (("preprocessing check", "preproc_cv"), ("ablation", "preproc_ablation")):
        if d := load(name):
            yield group, f"{name}.json", "image", FOLD_MEAN, d["deltas"], d["variants"]
    if d := load("k3_cv"):
        yield "K3a", "k3_cv.json", "image", POOLED, {"I - P": d["K3a"]["delta"]}, None
        if d["K3b"].get("run"):
            yield "K3b", "k3_cv.json", "image", POOLED, d["K3b"]["deltas"], d["K3b"]["variants"]
    if d := load("cnn_cv"):
        for unit, (a, b) in (("image", ("CNN", "Q0")), ("patient", ("F1-CNN", "F1-Q0"))):
            yield "CNN", "cnn_cv.json", unit, POOLED, {f"{a} - {b}": d[unit]["delta"]}, d[unit]["models"]


def contrasts(run: Path) -> dict:
    """{"<group>: <a - b>": row}, in the order of the stage reports."""
    out = {}
    for group, source, unit, estimand, deltas, variants in _blocks(run):
        for name, a in deltas.items():
            row = {"group": group, "contrast": name, "source": source, "unit": unit,
                   "a": {"delta": a["delta"], "ci95": a["ci95"], "estimand": estimand}}
            if variants is None:
                row |= {"b": None, "not_computable": K3A}
            else:
                x, y = (_folds(variants[v]) for v in name.split(" - "))
                d = x - y
                b = corrected_cv_t(d, ratio=1 / (len(d) - 1))
                row["b"] = {"delta": b.point, "ci95": [b.lower, b.upper], "estimand": FOLD_MEAN, "fold_deltas": d.tolist(),
                            "sd_fold_deltas": float(d.std(ddof=1))}
            row["excludes_0"] = {k: None if row[k] is None else not row[k]["ci95"][0] <= 0 <= row[k]["ci95"][1] for k in "ab"}
            out[f"{group}: {name}"] = row
    return out


def review_check(cohort: str, rows: dict) -> list[dict]:
    out = []
    for key, theirs in REVIEW_M5.get(cohort, {}).items():
        ours = rows[f"{key[0]}: {key[1]}"]["b"]["ci95"]
        out.append({"group": key[0], "contrast": key[1], "reviewer_b": list(theirs), "ours_b": ours,
                    "agree_to_4_decimals": all(f"{o:.4f}" == f"{t:.4f}" for o, t in zip(ours, theirs))})
    return out


def rules(run: Path, rows: dict) -> dict:
    """The rules that were fixed before the results (probe.select, stage4.decide), applied once more with interval
    (b) in place of (a). Shows which outcomes depend on the interval; no decision of the study is changed by it."""
    from .probe import select  # imported here: probe pulls in torch, which the intervals do not need
    from .stage4 import K1, K2, decide

    b = {(r["group"], r["contrast"]): r["b"]["ci95"] for r in rows.values() if r["b"]}
    fm = json.loads((run / "fm_cv.json").read_text(encoding="utf-8"))
    chosen, tied = select(fm["models"], {c: {"ci95": ci} for (g, c), ci in b.items() if g == "backbone"})
    out = {"backbone": {"a": {"selected": fm["selected"], "tied_with_best": fm["tied_with_best"]},
                        "b": {"selected": chosen, "tied_with_best": tied}}}
    todo = []
    if (run / "stage4_cv.json").exists():
        s4 = json.loads((run / "stage4_cv.json").read_text(encoding="utf-8"))
        todo += [(k, k, s4[k], names) for k, names in (("K1", K1), ("K2", K2))]
    if (run / "preproc_cv.json").exists():
        todo.append(("preprocessing check", "preprocessing", json.loads((run / "preproc_cv.json").read_text(encoding="utf-8")),
                     ("crop", "squash", "pad")))
    for group, key, rep, names in todo:
        chosen, reason = decide({n: rep["variants"][n]["auroc_mean"] for n in names},
                                {n: b[(group, f"{n} - {names[0]}")] for n in names[1:]}, names[0])
        out[key] = {"a": {"selected": rep["selected"]}, "b": {"selected": chosen, "reason": reason}}
    return out


def analyse(run: Path) -> dict:
    head = json.loads((run / "fm_cv.json").read_text(encoding="utf-8"))
    j = head["n_folds"]
    rows = contrasts(run)
    assert all(len(r["b"]["fold_deltas"]) == j for r in rows.values() if r["b"]), "a fold vector does not have n_folds entries"
    return {"header": {"cohort": head["header"]["cohort"], "target": head["header"]["target"], "n_folds": j,
                       "ratio_test_train": 1 / (j - 1), "df": j - 1, "t_critical": float(student_t.ppf(0.975, j - 1)),
                       "se_factor": float(np.sqrt(1 / j + 1 / (j - 1))), "level": 0.95,
                       "interval_a": "paired patient bootstrap over fixed out-of-fold predictions, copied from the "
                                     "stage reports (2.5th and 97.5th percentiles)",
                       "interval_b": "corrected resampled t-interval (inference.corrected_cv_t): mean of the fold "
                                     "differences ± t * sqrt((1/J + n_test/n_train) * S^2), n_test/n_train = 1/(J - 1)",
                       "reads": "aggregate reports of this folder only (fold AUROCs)"},
            "contrasts": rows, "rules": rules(run, rows), "review_m5": review_check(head["header"]["cohort"], rows)}


def _ci(x, digits=4) -> str:
    return f"{x['delta']:+.{digits}f} [{x['ci95'][0]:+.{digits}f}, {x['ci95'][1]:+.{digits}f}]"


def markdown(res: dict) -> str:
    h, yes = res["header"], {True: "yes", False: "no", None: "n/a"}
    lines = [f"# CV contrasts with two intervals: cohort `{h['cohort']}`, target `{h['target']}`", "",
             f"- (a): {h['interval_a']}.", f"- (b): {h['interval_b']}. Here J = {h['n_folds']}, n_test/n_train = "
             f"{h['ratio_test_train']:g}, t({h['df']} df) = {h['t_critical']:.4f}, so the half-width is "
             f"{h['t_critical'] * h['se_factor']:.3f} × the SD of the fold differences.",
             "- (a) does not carry the variation of refitting on another training set; (b) does, from 5 fold "
             "differences only, so it is wide. A contrast is read as different from 0 for a CV-based decision only "
             "when (b) excludes 0.",
             "- K3b and CNN: (a) is on the pooled out-of-fold AUROC, (b) on the mean over folds, so the two points differ.",
             "- Computed from the committed aggregate reports; no data, embedding or prediction was read.", "",
             "| group | contrast (a − b) | source | unit | (a) Δ [95% CI] | (b) Δ [95% CI] | (a) excludes 0 | (b) excludes 0 |",
             "|---|---|---|---|---|---|---|---|"]
    rows = list(res["contrasts"].values())
    for r in rows:
        b = _ci(r["b"]) if r["b"] else "not computable"
        lines.append(f"| {r['group']} | {r['contrast']} | `{r['source']}` | {r['unit']} | {_ci(r['a'])} | {b} | "
                     f"{yes[r['excludes_0']['a']]} | {yes[r['excludes_0']['b']]} |")
    keep = [f"{r['group']} {r['contrast']}" for r in rows if r["excludes_0"]["b"]]
    lost = [f"{r['group']} {r['contrast']}" for r in rows if r["excludes_0"]["a"] and r["excludes_0"]["b"] is False]
    lines += ["", f"(b) excludes 0: {'; '.join(keep) or 'none'}.", "",
              f"(a) excludes 0 but (b) does not: {'; '.join(lost) or 'none'}."]
    for r in rows:
        if not r["b"]:
            lines += ["", f"Not computable, {r['group']} {r['contrast']}: {r['not_computable']}."]
    lines += ["", "## The pre-specified rules with interval (b) in place of (a)", "",
              "The rules are those of the stage reports (`probe.select`, `stage4.decide`). This shows which outcomes "
              "depend on the interval; it changes no decision of the study.", "",
              "| rule | outcome with (a), as run | outcome with (b) |", "|---|---|---|"]
    for key, r in res["rules"].items():
        tie = lambda x: f" (tied with the best: {', '.join(x['tied_with_best'])})" if "tied_with_best" in x else ""  # noqa: E731
        lines.append(f"| {key} | {r['a']['selected']}{tie(r['a'])} | {r['b']['selected']}{tie(r['b'])}"
                     f"{': ' + r['b']['reason'] if 'reason' in r['b'] else ''} |")
    if res["review_m5"]:
        lines += ["", "## Check against the reviewer's reanalysis (peer-review/05, section M5)", "",
                  "| contrast | reviewer (b) | this report (b) | same to 4 decimals |", "|---|---|---|---|"]
        lines += [f"| {r['group']} {r['contrast']} | [{r['reviewer_b'][0]:+.4f}, {r['reviewer_b'][1]:+.4f}] | "
                  f"[{r['ours_b'][0]:+.4f}, {r['ours_b'][1]:+.4f}] | {yes[r['agree_to_4_decimals']]} |" for r in res["review_m5"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("runs", nargs="*", type=Path, help="report folders; default: every reports/*_fm_full")
    runs = ap.parse_args(argv).runs or sorted(p for p in Path("reports").glob("*_fm_full") if (p / "fm_cv.json").exists())
    if not runs:
        raise SystemExit("no report folder given and no reports/*_fm_full with fm_cv.json under the current folder")
    for run in runs:
        res = analyse(run)
        (run / "cv_intervals.json").write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
        (run / "cv_intervals.md").write_text(markdown(res), encoding="utf-8", newline="\n")
        print(f"wrote {run / 'cv_intervals.json'} and .md ({len(res['contrasts'])} contrasts)")


if __name__ == "__main__":
    main()
