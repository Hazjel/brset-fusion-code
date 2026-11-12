"""Aggregate-only outputs for reports/: metrics.json, results.md, roc.png, calibration.png, subgroups.png."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

LABELS = {"metadata_lr": "Metadata LR", "image_only": "Image only", "late_fusion": "Late fusion",
          "intermediate_fusion": "Intermediate fusion"}


def _f(x, sd=None):
    if x is None:
        return "n/a"
    return f"{x:.3f}" if sd is None else f"{x:.3f} ± {sd:.3f}"


def results_md(res: dict) -> str:
    h = res["header"]
    lines = [f"# Results: cohort `{h['cohort']}`, target `{h['target']}`" + (" (SMOKE RUN: not a result)" if h["smoke"] else ""),
             "", f"Test set evaluated once. Seeds {h['seeds']}; mean ± SD over seeds. "
             f"Threshold per model and seed = Youden on validation. ECE {h['ece_bins']} bins.", "",
             "| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {c['images']} | {c['patients']} | {c['positives']} |" for s, c in h["counts"].items()]
    lines += ["", "| model | AUROC | AUPRC | sensitivity | specificity | Brier | ECE |", "|---|---|---|---|---|---|---|"]
    for name, m in res["models"].items():
        sd = m["sd"] or {}
        lines.append(f"| {LABELS[name]} | " + " | ".join(_f(m["mean"][k], sd.get(k)) for k in
                     ("auroc", "auprc", "sensitivity", "specificity", "brier", "ece")) + " |")
    lines += ["", f"## ΔAUROC vs image only (paired patient-level bootstrap, {h['n_bootstrap']} resamples)", "",
              "| model | mean ± SD over seeds | per-seed Δ [95% CI] |", "|---|---|---|"]
    for name, d in res["delta_auroc_vs_image_only"].items():
        per = "; ".join(f"{r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]" for r in d["per_seed"])
        lines.append(f"| {LABELS[name]} | {_f(d['mean'], d['sd'])} | {per} |")
    lines += ["", f"## Subgroup AUROC (mean over seeds; cells with n < {h['min_cell']} suppressed)", "",
              "| variable | group | n | positives | " + " | ".join(LABELS.values()) + " |",
              "|---|---|---|---|" + "---|" * len(LABELS)]
    for var, groups in res["subgroups"].items():
        for g, c in groups.items():
            ms = c["models"]
            vals = ["suppressed"] * len(LABELS) if ms == "suppressed" else [_f(ms[k]["auroc"]) for k in LABELS]
            lines.append(f"| {var} | {g} | {c['n']} | {c['n_pos']} | " + " | ".join(vals) + " |")
    lines += ["", "## Notes", ""] + [f"- {n}" for n in h["notes"]]
    return "\n".join(lines) + "\n"


def _roc(test, cols, res, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, cs in cols.items():
        fpr, tpr, _ = roc_curve(test["y"], test[cs[0]])
        m, sd = res["models"][name]["mean"]["auroc"], (res["models"][name]["sd"] or {}).get("auroc")
        ax.plot(fpr, tpr, label=f"{LABELS[name]} (AUROC {_f(m, sd)})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="1 - specificity", ylabel="sensitivity", title="Test ROC (first seed)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _calibration(test, cols, n_bins, min_cell, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    y = test["y"].to_numpy()
    for name, cs in cols.items():
        p = test[cs[0]].to_numpy()
        b = np.minimum((p * n_bins).astype(int), n_bins - 1)
        keep = [k for k in range(n_bins) if (b == k).sum() >= min_cell]  # small bins not drawn
        ax.plot([p[b == k].mean() for k in keep], [y[b == k].mean() for k in keep], "o-", ms=3, label=LABELS[name])
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="mean predicted probability", ylabel="observed fraction positive", xlim=(0, 1), ylim=(0, 1),
           title=f"Calibration (first seed, {n_bins} bins, bins n < {min_cell} hidden)")
    ax.title.set_fontsize(8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _subgroups(res, path):
    sub = res["subgroups"]
    fig, axes = plt.subplots(1, len(sub), figsize=(4 * len(sub), 4), squeeze=False)
    width = 0.8 / len(LABELS)
    for ax, (var, groups) in zip(axes[0], sub.items()):
        names = list(groups)
        for j, model in enumerate(LABELS):
            vals = [np.nan if groups[g]["models"] == "suppressed" else groups[g]["models"][model]["auroc"] for g in names]
            ax.bar(np.arange(len(names)) + j * width, vals, width, label=LABELS[model])
        ax.set_xticks(np.arange(len(names)) + 0.4 - width / 2,
                      [g if groups[g]["models"] != "suppressed" else f"{g}\n(suppressed)" for g in names], fontsize=7)
        ax.set(ylim=(0.5, 1), title=var, ylabel="AUROC")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=len(LABELS), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_reports(res: dict, test, cols, cfg, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    (out / "results.md").write_text(results_md(res), encoding="utf-8")
    _roc(test, cols, res, out / "roc.png")
    _calibration(test, cols, cfg["eval"]["ece_bins"], cfg["eval"]["min_cell"], out / "calibration.png")
    _subgroups(res, out / "subgroups.png")
