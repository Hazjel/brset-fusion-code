"""python -m brset_fusion.eda_figures [--root .] [--out figures/eda] [--lang id|en]

The EDA figures for the paper, as PNG (300 dpi) and PDF, drawn from aggregate files only: reports/*/eda.json
(python -m brset_fusion.eda), docs/literature/eda_literature.json (python -m brset_fusion.eda_literature) and, for
our own AUROC, reports/*/final_holdout.json (read, never recomputed). No label file, image or run folder is opened.
The report has no hidden cell: small categories are merged there and every count is rounded to a multiple of 5;
the figures draw its rows and percentages as they are, under the labels of the report. A table that the report
prints without class columns ("versi total saja") is drawn as one grey bar per row: the share in total.
--lang en writes the same figures with English text as en_<name>.png and .pdf (for the paper); the default,
Indonesian, is for the notebook. The English figures of the manuscript are drawn at its text width (PRINT_WIDTH),
with one panel below the other, and are placed there unscaled: their text prints at 6 pt or more."""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .eda_literature import FLAG, LIT, MIN_COMPARABLE, NA, NR, OUT, UNCLEAR  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NONREF, REF, IMAGE, PATIENT, OURS = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eb6834"  # validated palette slots
TOTAL = "#8f8d86"  # a table without class columns: one bar for both classes together
TOTAL_ONLY = "total (tabel ini tidak dibagi per kelas:\nsatu kelas terlalu kecil)"  # two lines: one line is cut off in a narrow figure
GROUP_COLOR = {"ya": "#2a78d6", FLAG: "#1baf7a", "tidak": "#eb6834", NR: "#c9c7c0", NA: "#e4e3df", UNCLEAR: "#8f8d86"}
COHORT = {"diabetes": "Pasien diabetes", "all": "Semua pasien"}
COHORT_EN = {"diabetes": "Diabetes cohort", "all": "All patients"}
REPORTED = {"ci_reported": "Interval kepercayaan (CI)", "calibration": "Kalibrasi", "subgroup_fairness": "Analisis subgrup",
            "explainability": "Explainability", "external_validation": "Validasi eksternal", "code_weights": "Kode atau bobot model"}
COUNTED = {"year": "Tahun", "venue_type": "Jenis publikasi", "brset_version": "Versi BRSET yang disebut", "topic_group": "Topik"}
NOTE = "Kategori kecil digabung; hitungan dibulatkan ke kelipatan 5; – = tidak dirinci"
CAVEAT = ("Angka paper lain memakai split dan kelompok pasien yang berbeda,\nsehingga tidak bisa dibandingkan langsung "
          "dengan penelitian ini.")

EN = False  # set by figures(lang=...): English text
PRINT_WIDTH = 5.1  # inches; the text of the manuscript (sn-jnl) is 31 pc = 5.17 in wide


def _size(width, height, print_height=None):
    """Figure size: as given, or at the print width for an English figure."""
    return (PRINT_WIDTH, print_height or height) if EN else (width, height)
# Labels that come from the reports (keys of the JSON files) and the names above, phrase by phrase.
LABEL_EN = {"usia": "age", "jenis kelamin": "sex", "perempuan": "female", "laki-laki": "male", "tidak konsisten": "inconsistent",
            "kosong": "missing", "atau": "or", "kurang": "inadequate", "memadai": "adequate", "ya": "yes", "tidak": "no",
            "tidak dilaporkan": "not reported", "tidak berlaku": "not applicable", "tidak jelas": "unclear",
            "tidak disebut": "not stated", FLAG: "mentioned only (not confirmed)", "per pasien": "split by patient",
            "per gambar atau tidak dikelompokkan": "split by image or not grouped",
            "Interval kepercayaan (CI)": "Confidence interval (CI)", "Kalibrasi": "Calibration",
            "Analisis subgrup": "Subgroup analysis", "Validasi eksternal": "External validation",
            "Kode atau bobot model": "Code or model weights", "Tahun": "Year", "Jenis publikasi": "Type of publication",
            "Versi BRSET yang disebut": "Stated BRSET version", "Topik": "Topic"}


def _t(indonesian: str, english: str) -> str:
    return english if EN else indonesian


def _label(s) -> str:
    """A label of the reports in the language of the figure: known phrases are replaced, the longest first."""
    s = str(s)
    for k in sorted(LABEL_EN, key=len, reverse=True) if EN else ():
        s = re.sub(rf"(?<![\w-]){re.escape(k)}(?![\w-])", LABEL_EN[k], s)
    return s


def _style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7)


def _bars(ax, labels, series: dict, ylabel, total=()):
    """Grouped vertical bars. series: name -> (values, colour or one colour per bar). A value the report does not
    give (None: its categories were merged, or it has no class columns) is drawn as – without a bar.
    total: per label, the share in total where the table has no class columns (else None): one grey bar there, in
    place of the bars of the series."""
    w = 0.8 / len(series)
    total = list(total) or [None] * len(labels)
    for j, (name, (vals, color)) in enumerate(series.items()):
        for i, v in enumerate(vals):
            if total[i] is None:
                x = i - 0.4 + (j + 0.5) * w
                ax.bar(x, v or 0, w * 0.9, color=color[i] if isinstance(color, list) else color)
                ax.text(x, v or 0, "–" if v is None else f"{v:.1f}", ha="center", va="bottom", fontsize=6, color=INK)
    for i, v in enumerate(total):
        if v is not None:
            ax.bar(i, v, 0.72, color=TOTAL)
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(range(len(labels)), [_label(k).replace(" (", "\n(").replace(" atau ", "\natau ").replace(" or ", "\nor ")
                                       for k in labels])
    ax.set_ylabel(ylabel, fontsize=7, color=MUTED)
    ax.margins(y=0.15)
    if not labels:
        ax.text(0.5, 0.5, _t("tabel ini tidak diterbitkan\n(sel terlalu kecil)", "this table is not published\n(cells too small)"),
                ha="center", va="center", fontsize=7,
                color=MUTED, transform=ax.transAxes)
    _style(ax)


def _panels(eda: dict, width=3.6):
    """One panel per patient group: side by side, or one below the other at the print width (English)."""
    if EN:
        return plt.subplots(len(eda), 1, figsize=(PRINT_WIDTH, 2.5 * len(eda)), squeeze=False)
    return plt.subplots(1, len(eda), figsize=(width * len(eda), 2.8), squeeze=False)


def _finish(fig, eda, legend=None, total_only=False):
    """The legend below the panels and the note below it. With the entry for a table without class columns the
    legend has two rows (the two classes in one column, that entry next to them), so it also fits a figure of one
    patient group, and the panels leave more room for it."""
    if legend:
        legend = legend + [Patch(color=TOTAL, label=_t(TOTAL_ONLY, "total (this table is not split by class:\n"
                                                                   "one class is too small)"))] * total_only
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=2 if total_only else len(legend),
                   fontsize=7, frameon=False)
    fig.text(0.01, 0.005, _t(NOTE, "Small categories are merged; counts are rounded to a multiple of 5; – = not broken down"),
             ha="left", va="bottom", fontsize=6, color=MUTED)
    fig.tight_layout(rect=(0, max(0.13, 0.55 / fig.get_figheight()) if total_only else 0.13, 1, 1))
    return fig


def _no_classes(t: dict) -> bool:
    """The report prints this table without class columns ("versi total saja")."""
    return "classes" in t["note"]


def _members(t: dict, label: str) -> list:
    """The categories of one development row: itself, or what was merged into it."""
    return t["merged"].get("dev", {}).get(label, [label])


def fig_icdr(eda: dict):
    """Share of the development images per ICDR grade (or merged grades), one panel per patient group."""
    fig, axes = _panels(eda)
    for ax, (title, r) in zip(axes.flat, eda.items()):
        t, thr = r["images"]["ICDR"], int(r["header"]["target"].split(">= ")[1])
        part = t["dev"] or {}
        kinds = [{int(g) >= thr for g in _members(t, k)} for k in part]  # a merged row can hold both classes
        _bars(ax, [f"ICDR {k}" for k in part], {"": ([c["pct"] for c in part.values()],
                                                    [MUTED if len(k) > 1 else REF if True in k else NONREF for k in kinds])},
              _t("% gambar (data pengembangan)", "% of images (development data)"))
        ax.set_title(f"{title} (n = {r['counts']['images']['dev']} {_t('gambar', 'images')})", fontsize=8, color=INK)
    return _finish(fig, eda, [Patch(color=NONREF, label=_t("tidak referable", "not referable")),
                              Patch(color=REF, label=_t("referable (perlu dirujuk)", "referable (needs referral)"))])


def fig_referable_split(eda: dict):
    """Referable share per split, per image and per patient: the splits are balanced."""
    fig, axes = _panels(eda)
    for ax, (title, r) in zip(axes.flat, eda.items()):
        s = r["splits"]
        _bars(ax, list(s), {"per gambar": ([v.get("pct_referable_images") for v in s.values()], IMAGE),
                            "per pasien": ([v.get("pct_referable_patients") for v in s.values()], PATIENT)}, "% referable")
        ax.set_title(title, fontsize=8, color=INK)
    return _finish(fig, eda, [Patch(color=IMAGE, label=_t("per gambar", "per image")),
                              Patch(color=PATIENT, label=_t("per pasien", "per patient"))])


def _inadequate(t: dict, key: str):
    """% of a class (key `pct_ref` / `pct_nonref`), or of all images (`pct`), with a not-adequate value: the `ya`
    row, or the sum over the rows whose values are all `(kurang)`. None when the table does not tell them apart
    (merged with adequate values, no class columns, or not printed)."""
    part = t["dev"] or {}
    if not part or key not in next(iter(part.values())):
        return None
    if set(part) <= {"ya", "tidak"}:
        return float(part["ya"][key]) if "ya" in part else 0.0
    kinds = {k: {m.endswith("(kurang)") for m in _members(t, k)} for k in part}
    return None if any(len(v) > 1 for v in kinds.values()) else float(sum(part[k][key] for k, v in kinds.items() if True in v))


def fig_quality(eda: dict):
    """Share of images with a not-adequate quality label, among non-referable and referable images. A label whose
    table has no class columns: one grey bar, the share among all images."""
    fig, axes = _panels(eda, width=4.6)
    for ax, (title, r) in zip(axes.flat, eda.items()):
        q = r["quality"]
        _bars(ax, [k.replace("minimal satu label kurang", _t("minimal\nsatu label", "at least\none label")) for k in q],
              {"tidak referable": ([_inadequate(t, "pct_nonref") for t in q.values()], NONREF),
               "referable": ([_inadequate(t, "pct_ref") for t in q.values()], REF)},
              _t("% gambar dengan label kurang", "% of images with an inadequate label"),
              total=[_inadequate(t, "pct") if _no_classes(t) else None for t in q.values()])
        ax.set_title(title, fontsize=8, color=INK)
    return _finish(fig, eda, [Patch(color=NONREF, label=_t("tidak referable", "not referable")), Patch(color=REF, label="referable")],
                   any(_no_classes(t) for r in eda.values() for t in r["quality"].values()))


def fig_age_sex(eda: dict):
    """Age band and sex of the development patients, as shares within each class (a patient is referable when any
    image is); one row per patient group. A table without class columns: grey bars, the shares among all patients."""
    fig, axes = plt.subplots(len(eda), 2, figsize=_size(7.2, 2.6 * len(eda)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.7, 1] if EN else [1, 1]})  # age has more bars than sex
    for row, (title, r) in zip(axes, eda.items()):
        for ax, key in zip(row, ("usia", "jenis kelamin")):
            t = r["patients"][key]["dev"] or {}
            _bars(ax, list(t),
                  {"tidak referable": ([c.get("pct_nonref") for c in t.values()], NONREF),
                   "referable": ([c.get("pct_ref") for c in t.values()], REF)},
                  _t("% pasien di kelas itu", "% of the patients of that class"),
                  total=[c["pct"] if _no_classes(r["patients"][key]) else None for c in t.values()])
            ax.set_title(f"{title}: {_label(key)}{_t(' (per pasien)', '')}", fontsize=8, color=INK)  # English: narrow panel
    return _finish(fig, eda, [Patch(color=NONREF, label=_t("pasien tidak referable", "non-referable patients")),
                              Patch(color=REF, label=_t("pasien referable", "referable patients"))],
                   any(_no_classes(r["patients"][key]) for r in eda.values() for key in ("usia", "jenis kelamin")))


def _hbars(ax, counts: dict, title):
    names = list(counts)[::-1]
    ax.barh(names, [counts[k] for k in names], color=NONREF, height=0.7)
    for k in names:
        ax.text(counts[k], k, f" {counts[k]}", va="center", fontsize=6, color=INK)
    ax.set_title(title, fontsize=8, color=INK)
    ax.margins(x=0.12)
    _style(ax, "x")


def fig_lit_overview(lit: dict):
    """Number of studies per year, publication type, stated BRSET version and topic."""
    fig, axes = plt.subplots(2, 2, figsize=_size(7.2, 5.4, 6.2), gridspec_kw={"height_ratios": [1, 1.6]})
    for ax, (key, title) in zip(axes.flat, COUNTED.items()):
        c = lit["counts"][key]
        if key == "topic_group":  # 59 topics: those with at least 2 studies, the rest in one bar
            once = sum(v == 1 for v in c.values())
            c = {**dict(sorted(((k, v) for k, v in c.items() if v > 1), key=lambda kv: -kv[1])),
                 _t("topik lain (masing-masing 1 studi)", "other topics (1 study each)"): once}
        elif key == "venue_type":
            c = dict(sorted(c.items(), key=lambda kv: -kv[1]))
        _hbars(ax, {_label("tidak disebut" if k == "nr" else k): v for k, v in c.items()}, _label(title))
    fig.suptitle(f"{_t('Studi yang memakai BRSET', 'Studies that use BRSET')} (n = {lit['n_studies']})", fontsize=9, color=INK)
    fig.tight_layout()
    return fig


def fig_lit_split(lit: dict):
    """How the studies split their data."""
    fig, ax = plt.subplots(figsize=_size(5.2, 2.4))
    n = lit["n_studies"]
    _hbars(ax, {_label(k): v["n"] for k, v in lit["split_strategy"].items()},
           _t(f"Cara membagi data di {n} studi BRSET", f"How the {n} BRSET studies split their data"))
    ax.set_xlabel(_t("jumlah studi", "number of studies"), fontsize=7, color=MUTED)
    fig.tight_layout()
    return fig


def fig_lit_reporting(lit: dict):
    """What the studies report: one stacked bar per item, one segment per group."""
    fig, ax = plt.subplots(figsize=_size(7.2, 3.2))
    rows = list(REPORTED)[::-1]
    for g, color in GROUP_COLOR.items():
        left = [sum(v["n"] for k, v in lit["reporting"][c].items() if list(GROUP_COLOR).index(k) < list(GROUP_COLOR).index(g))
                for c in rows]
        n = [lit["reporting"][c].get(g, {"n": 0})["n"] for c in rows]
        ax.barh([_label(REPORTED[c]) for c in rows], n, left=left, color=color, edgecolor="white", linewidth=1, height=0.7,
                label=_label(g))
        for y, (x0, k) in enumerate(zip(left, n)):
            if k >= 4:
                ax.text(x0 + k / 2, y, str(k), ha="center", va="center", fontsize=6, color=INK)
    ax.set_xlim(0, lit["n_studies"])
    ax.set_xlabel(f"{_t('jumlah studi', 'number of studies')} (n = {lit['n_studies']})", fontsize=7, color=MUTED)
    ax.set_title(_t("Apa yang dilaporkan studi BRSET", "What the BRSET studies report"), fontsize=8, color=INK)
    _style(ax, "x")
    fig.legend(loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


def our_results(root: Path) -> list[dict]:
    """AUROC and 95% CI of the primary models, as written in reports/*/final_holdout.json."""
    out = []
    for f in sorted((root / "reports").glob("*/final_holdout.json")):
        h = json.loads(f.read_text(encoding="utf-8"))
        for m in h["lock"]["models"]:
            if m["role"] == "primary":
                v = h["models"][m["name"]]
                out.append({"run": f.parent.name, "cohort": h["header"]["cohort"], "model": m["name"], "unit": m["unit"],
                            "auroc": v["auroc"], "ci95": v["auroc_ci95"]})
    return sorted(out, key=lambda r: r["cohort"] != "diabetes")


def fig_lit_auroc(lit: dict, ours: list[dict]):
    """AUROC for referable DR on BRSET in the comparable studies (endpoint ICDR >= 2 confirmed and an AUROC on BRSET
    in the CSV of studies), with our test-split results marked. With fewer than MIN_COMPARABLE such studies a table
    is drawn instead and says why; it also lists the candidates that are not comparable."""
    rows = sorted(lit["auroc_referable"]["rows"], key=lambda r: r["auroc"])
    unit = {"image": _t("per gambar", "per image"), "patient": _t("per pasien", "per patient")}
    cohort, caveat = (COHORT_EN if EN else COHORT), _t(CAVEAT, "The values of other papers use different splits and cohorts,\n"
                                                              "so they cannot be compared directly with this study.")
    mine = [(f"{_t('Penelitian ini', 'This study')}: {cohort[r['cohort']].lower()}, {unit[r['unit']]} ({r['model']})", r)
            for r in ours]
    if len(rows) < MIN_COMPARABLE:
        other = [c for c in lit["auroc_referable"]["candidates"] if not c["comparable"]]
        yes = _label("ya")
        cells = [[r["study"], f"{r['auroc']:.3f}", yes, _t("sebanding", "comparable")] for r in rows]
        cells += [[name, f"{r['auroc']:.3f} [{r['ci95'][0]:.3f}; {r['ci95'][1]:.3f}]", yes,
                   _t("penelitian ini, data uji", "this study, test split")] for name, r in mine]
        cells += [[c["study"], _t("tidak ada di CSV", "not in the CSV") if c["auroc"] is None else f"{c['auroc']:.3f}",
                   yes if c["icdr2_confirmed"] else _t("belum terkonfirmasi", "not confirmed"),
                   _t("tidak sebanding", "not comparable")] for c in other]
        fig, ax = plt.subplots(figsize=(7.2, 1.1 + 0.22 * len(cells)))
        ax.axis("off")
        t = ax.table(cells, colLabels=[_t("Studi", "Study"), _t("AUROC referable DR pada BRSET", "AUROC, referable DR on BRSET"),
                                       "Endpoint ICDR >= 2", "Status"],
                     bbox=[0, 0, 1, 1], cellLoc="left", colWidths=[0.4, 0.22, 0.17, 0.21])
        t.auto_set_font_size(False)
        t.set_fontsize(6)
        ax.set_title(_t(f"Hanya {len(rows)} studi yang sebanding (kurang dari {MIN_COMPARABLE}), jadi ditampilkan sebagai "
                        "tabel, bukan grafik.\nSebanding = endpoint ICDR >= 2 terkonfirmasi dan AUROC pada BRSET tercatat di "
                        "CSV literatur.",
                        f"Only {len(rows)} comparable studies (fewer than {MIN_COMPARABLE}), so a table is shown, not a chart.\n"
                        "Comparable = endpoint ICDR >= 2 confirmed and an AUROC on BRSET recorded in the literature CSV.")
                     + f"\n{caveat}", fontsize=7, color=INK)
        fig.tight_layout()
        return fig
    fig, ax = plt.subplots(figsize=(7.2, 0.8 + 0.36 * (len(rows) + len(mine))))
    names = [f"{r['study']}\nsplit: {_label(r['split_group'])}" for r in rows] + [n for n, _ in mine]
    ax.plot([r["auroc"] for r in rows], range(len(rows)), "o", color=NONREF, ms=6,
            label=_t("paper lain (angka yang dilaporkan)", "other papers (values as reported)"))
    for y, (_, r) in enumerate(mine, len(rows)):
        lo, hi = r["ci95"]
        ax.errorbar(r["auroc"], y, xerr=[[r["auroc"] - lo], [hi - r["auroc"]]], fmt="D", color=OURS, ms=6, capsize=3,
                    label=_t("penelitian ini, data uji (CI 95%)", "this study, test split (95% CI)") if y == len(rows) else None)
    for y, v in enumerate([r["auroc"] for r in rows] + [r["auroc"] for _, r in mine]):
        ax.text(v, y + 0.28, f"{v:.3f}", ha="center", fontsize=6, color=INK)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.set_ylim(-0.6, len(names) - 0.2)
    ax.set_xlabel(_t("AUROC referable DR pada BRSET", "AUROC, referable DR on BRSET"), fontsize=7, color=MUTED)
    _style(ax, "x")
    fig.legend(fontsize=6, frameon=False, loc="lower right")
    fig.text(0.01, 0.01, caveat, fontsize=6, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def load_eda(root: Path) -> dict:
    """{panel title: eda.json} of every run that has one; the diabetes cohort first."""
    found = [(f.parent.name, json.loads(f.read_text(encoding="utf-8"))) for f in sorted((root / "reports").glob("*/eda.json"))]
    found.sort(key=lambda fr: fr[1]["header"]["cohort"] != "diabetes")
    same = len({r["header"]["cohort"] for _, r in found}) < len(found)  # two runs of one cohort: name the folder
    cohort = COHORT_EN if EN else COHORT
    return {cohort[r["header"]["cohort"]] + (f" ({name})" if same else ""): r for name, r in found}


def figures(root=".", out="figures/eda", lang="id") -> list[Path]:
    """Every figure as <out>/<name>.png (300 dpi) and .pdf. Without any eda.json only the literature figures.
    lang "en": English text, written as en_<name>."""
    global EN
    EN, prefix = lang == "en", "en_" if lang == "en" else ""
    root, out = Path(root), Path(out)
    lit = json.loads((root / LIT / OUT).read_text(encoding="utf-8"))
    eda = load_eda(root)
    figs = {"lit_overview": fig_lit_overview(lit), "lit_split": fig_lit_split(lit), "lit_reporting": fig_lit_reporting(lit),
            "lit_auroc": fig_lit_auroc(lit, our_results(root))}
    if eda:
        figs.update(eda_icdr=fig_icdr(eda), eda_referable_split=fig_referable_split(eda), eda_quality=fig_quality(eda),
                    eda_age_sex=fig_age_sex(eda))
    else:
        print("no reports/*/eda.json found: only the literature figures are written (run python -m brset_fusion.eda first)")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fig in figs.items():
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{prefix}{name}.{ext}", dpi=300)
            written.append(out / f"{prefix}{name}.{ext}")
        plt.close(fig)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.eda_figures")
    ap.add_argument("--root", default=".", help="the repository (reports/ and docs/literature/ are read below it)")
    ap.add_argument("--out", default="figures/eda")
    ap.add_argument("--lang", choices=("id", "en"), default="id", help="en: English text, files named en_<name> (for the paper)")
    a = ap.parse_args(argv)
    print("\n".join(str(f) for f in figures(a.root, a.out, a.lang)))


if __name__ == "__main__":
    main()
