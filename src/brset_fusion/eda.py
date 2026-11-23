"""python -m brset_fusion.eda --config config.local.yaml --preset configs/<preset>.yaml

Descriptive statistics of the patient group of one preset (Table 1), written as aggregates only to
reports/<run>/eda.json and eda.md. Run it after `--stage split` and after the holdout of that preset. No model is
fitted and no existing report is read for its numbers or changed.

- Every table has a development part (train + val_a + val_b) and a part "semua" that also counts the test split.
  The development part is made from the development rows alone: its categories, counts and hidden cells do not
  depend on any row of the test split. One more table gives images, patients and referable share per split, the
  test split included (owner decision 2026-11-23). The rows of the test split are read only once holdout_lock.json
  says the holdout is completed.
- Small cells: a count under eval.min_cell is written `<10` and its percentages are left out. More cells are written
  `tersembunyi` wherever a hidden count would otherwise follow from published numbers: the total of its column, the
  two classes of a row, "semua" minus development (the test count), the split totals, and the weighted link between
  images and patients (see `table`, `linked`). A small class in a split hides cells; it does not stop the run.
- Nothing row-level: no ids, file names, dates or single ages (age: bands, and median / min / max in whole years)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import read_labels, _norm
from .evaluate import age_band, suppress, suppress_margins
from .probe import DEV
from .run import SPLITS, _with_split
from .samples import QUALITY
from .stage4 import eyes, quality_flags

LOCK = "holdout_lock.json"  # read, never written
HIDDEN = "tersembunyi"
MIXED = "tidak konsisten"  # a patient whose images disagree on a demographic value
AGE = {"<50": "< 50", "50-64": "50–64", ">=65": "≥ 65", "missing": "kosong"}  # evaluate.age_band -> label
NOTE_TEST = ("Angka split test dibaca setelah holdout selesai ({lock}: attempt terakhir `completed`, {when}). Angka itu "
             "deskriptif saja dan tidak dipakai untuk memilih model, threshold atau pengaturan apa pun.")


def holdout_completed(rep: Path) -> str:
    """When the holdout of this run finished. Stops the run otherwise: the test split is described only afterwards."""
    f = rep / LOCK
    attempts = json.loads(f.read_text())["attempts"] if f.exists() else []
    if not attempts or attempts[-1]["status"] != "completed":
        raise SystemExit(f"{f}: no completed holdout attempt. This command also counts the rows of the test split, "
                         "which is allowed only after the holdout of this preset is completed. Nothing was read.")
    return attempts[-1].get("finished_utc") or attempts[-1]["started_utc"]


def _shown(n, total, hidden, min_cell, neutral=False) -> tuple:
    """(count, percentage) of one cell; a hidden one is (`<10` or `tersembunyi`, None)."""
    if hidden:
        return HIDDEN if neutral or n >= min_cell else f"<{min_cell}", None
    return n, round(100 * n / total, 1) if total else None


def table(cat, dev, y, min_cell, unit, order=None, blocks=None, linked=False, test_published=False) -> dict:
    """One variable as {"unit", "dev": {category: cells}, "all": {category: cells}}. cat: the category of every unit
    (image or patient), test split included; dev: which units are development data; y: their 0/1 class, or None for
    a table without class columns.

    "dev" (n, pct, and with y: n_ref / n_nonref with their column shares and ref_rate, the share of the category
    that is referable) uses the development units only: which categories are listed, every count and every hidden
    cell. "all" (n, pct) counts every unit. A category without a unit in a part is not listed there.
    Hidden in "dev": evaluate.suppress_margins (small cells, and complements against the column totals and against
    the two classes of a row). Hidden in "all": small cells with complements, and a cell whose test count
    (all - dev) would be a small cell while its development count is visible, with complements, so no per-category
    count of the test split can be computed.

    blocks: groups of categories whose subtotals are published elsewhere (ICDR grades below / from the referable
    threshold); complements are then chosen inside each block.
    test_published: the test count of every category is itself published (totals and referable counts, in the
    per-split table), so a hidden development cell also hides the "all" cell.
    linked: the counts are tied to two published totals at once (patients by number of images: their sum is the
    number of patients and their weighted sum the number of images), so two hidden cells can still be solved for.
    If any count must be hidden, every category of `order` is listed, zero ones too, and the whole column is
    written `tersembunyi` (never `<10`, which would bound the solution); a hidden development column hides "all"."""
    cat, dev = np.asarray(cat, dtype=object), np.asarray(dev, bool)
    names = list(order) if order else sorted(set(cat))

    def count(mask) -> dict:
        return {c: int((mask & (cat == c)).sum()) for c in names}

    T, A = count(dev), count(np.ones(len(cat), bool))
    R = None if y is None else count(dev & (np.asarray(y) == 1))
    hide_t, hide_c, hide_a = set(), set(), set()
    for block in blocks or [names]:
        t = {c: T[c] for c in block if T[c]}
        h, k = (suppress(t, min_cell),) * 2 if R is None else suppress_margins(t, {c: R[c] for c in t}, min_cell)
        a = {c: A[c] for c in block if A[c]}
        test = {c: A[c] - T[c] for c in a}
        x = suppress(a, min_cell, h if test_published else ())
        # a test count cannot be computed when the dev or the all cell is hidden; where it must not be and the dev
        # cell is visible, the all cell is hidden
        while (new := suppress(a, min_cell, x | (suppress(test, min_cell, x | h) - h))) != x:
            x = new
        hide_t, hide_c, hide_a = hide_t | h, hide_c | k, hide_a | x
    listed = {"dev": [c for c in names if T[c]], "all": [c for c in names if A[c]]}
    if linked and hide_t:
        hide_t, hide_c, listed["dev"] = set(names), set(names), names
    if linked and (hide_t or hide_a):
        hide_a, listed["all"] = set(names), names

    nT, nA, nR = sum(T.values()), sum(A.values()), sum((R or {}).values())
    out = {"unit": unit, "dev": {}, "all": {}}
    for c in listed["dev"]:
        n, pct = _shown(T[c], nT, c in hide_t, min_cell, linked)
        out["dev"][c] = {"n": n, "pct": pct}
        if R is not None:
            h, one = c in hide_c, linked and bool(hide_t)  # a hidden linked column: one marker for its classes too
            (n_ref, pct_ref), (n_non, pct_non) = (_shown(v, tot, h, min_cell, one) for v, tot in ((R[c], nR), (T[c] - R[c], nT - nR)))
            out["dev"][c].update(n_ref=n_ref, pct_ref=pct_ref, n_nonref=n_non, pct_nonref=pct_non,
                                 ref_rate=_shown(R[c], T[c], h, min_cell)[1])
    for c in listed["all"]:
        out["all"][c] = dict(zip(("n", "pct"), _shown(A[c], nA, c in hide_a, min_cell, linked)))
    return out


def _hidden(part: dict) -> bool:
    return any(isinstance(c["n"], str) for c in part.values())


def _hide_column(t: dict, part: str):
    """Every count of one column, where its total is hidden: the visible cells would add up to it."""
    for c in t[part].values():
        if not isinstance(c["n"], str):
            c.update(n=HIDDEN, pct=None)


def split_table(split, y, min_cell) -> dict:
    """{split: (units, referable units, % referable)}. A split with a small class has its referable count and
    percentage hidden (units minus referable is the other class), and among the development splits a second one,
    because their totals are in the other tables. The test split stands alone: its totals are "all" minus
    development, which `table(test_published=True)` protects."""
    N = {s: int((split == s).sum()) for s in SPLITS}
    R = {s: int(y[split == s].sum()) for s in SPLITS}
    hide_n, hide_c = suppress_margins({s: N[s] for s in DEV}, {s: R[s] for s in DEV}, min_cell)
    t = next(s for s in SPLITS if s not in DEV)
    hide_n |= {t} if N[t] < min_cell else set()
    hide_c |= {t} if min(N[t], R[t], N[t] - R[t]) < min_cell else set()
    return {s: (_shown(N[s], 0, s in hide_n, min_cell)[0], *_shown(R[s], N[s], s in hide_c or s in hide_n, min_cell))
            for s in SPLITS}


def _few(values, cfg, what) -> np.ndarray:
    """Category labels are printed, so a column with many distinct values (free text, an id) stops the run."""
    if len(set(values)) > cfg["schema"]["low_cardinality_max"]:
        raise SystemExit(f"{what} has more than schema.low_cardinality_max distinct values: not tabulated, nothing written")
    return np.asarray(values, dtype=object)


def _one(values) -> str:
    """A patient's value from their images: the one recorded value, `kosong` when none is recorded, `tidak
    konsisten` when the images disagree. An image without the value does not make the patient inconsistent."""
    v = set(values) - {"kosong"}
    return "kosong" if not v else v.pop() if len(v) == 1 else MIXED


def summarise(df: pd.DataFrame, raw: pd.DataFrame, cfg, when: str) -> dict:
    """df: run._with_split (every split); raw: the label rows of df, in its order (quality labels and eye)."""
    mc, thr = cfg["eval"]["min_cell"], cfg["target_threshold"]
    Q = quality_flags(raw, cfg)  # the definition of "not adequate" of stage 4, per label
    df = df.reset_index(drop=True).assign(
        eye=np.where(eyes(raw, cfg) == 1, "kiri", "kanan"), band=age_band(df["age"]).map(AGE).to_numpy(),
        sex=df["female"].map({1.0: "perempuan", 0.0: "laki-laki"}).fillna("kosong").to_numpy())
    y, dev = df["y"].to_numpy(), df["split"].isin(DEV).to_numpy()
    g = df.groupby("patient_id", sort=False)
    pat = pd.DataFrame({  # a patient is referable when any image is (split.py)
        "images": g.size(), "y": g["y"].max(), "grade": g["dr_icdr"].max(), "eyes": g["eye"].nunique(),
        "split": g["split"].first(), "band": g["band"].agg(_one), "sex": g["sex"].agg(_one), "age": g["age"].median()})
    py, pdev = pat["y"].to_numpy(), pat["split"].isin(DEV).to_numpy()

    def per_image(cat, with_class=True, **kw):
        return table(cat, dev, y if with_class else None, mc, "gambar", **kw)

    def per_patient(cat, with_class=True, **kw):
        return table(cat, pdev, py if with_class else None, mc, "pasien", **kw)

    grades = [str(k) for k in range(5)]
    blocks = [[k for k in grades if int(k) < thr], [k for k in grades if int(k) >= thr]]
    ref = {1: "referable", 0: "tidak referable"}
    bands, sexes = list(AGE.values()), ["perempuan", "laki-laki", "kosong"]
    total = {"images": per_image(np.full(len(df), "jumlah"), False, test_published=True),
             "patients": per_patient(np.full(len(pat), "jumlah"), False, test_published=True)}
    res = {
        "patients": {
            "gambar per pasien": per_patient(np.select([pat["images"] == 1, pat["images"] == 2], ["1", "2"], "lebih dari 2"),
                                             order=["1", "2", "lebih dari 2"], linked=True),
            "kedua mata difoto": per_patient(np.where(pat["eyes"] == 2, "ya", "tidak"), order=["ya", "tidak"], linked=True),
            "ICDR tertinggi": per_patient(pat["grade"].astype(int).astype(str), False, order=grades, blocks=blocks),
            "referable": per_patient(pat["y"].map(ref), False, order=list(ref.values()), test_published=True),
            "usia": per_patient(pat["band"], order=[*bands, MIXED]),
            "jenis kelamin": per_patient(pat["sex"], order=[*sexes, MIXED]),
        },
        "images": {
            "ICDR": per_image(df["dr_icdr"].astype(int).astype(str), False, order=grades, blocks=blocks),
            "referable": per_image(df["y"].map(ref), False, order=list(ref.values()), test_published=True),
            "usia": per_image(df["band"], order=bands),
            "jenis kelamin": per_image(df["sex"], order=sexes),
            "kamera": per_image(_few(df["camera"], cfg, "camera")),
            "mata": per_image(df["eye"], order=["kanan", "kiri"]),
        },
        "quality": {c: per_image(_few([f"{v or 'kosong'} ({'kurang' if bad else 'memadai'})"
                                       for v, bad in zip(_norm(raw[c]), Q[:, j])], cfg, c)) for j, c in enumerate(QUALITY)},
        "missing": {"diabetes_time": per_image(np.where(df["diabetes_time"].isna(), "kosong", "terisi")),
                    "insulin_use": per_image(np.where(df["insulin"].isna(), "kosong", "terisi"))},
    }
    res["quality"]["minimal satu label kurang"] = per_image(
        np.where(Q[:, :len(QUALITY)].any(axis=1), "ya", "tidak"), order=["ya", "tidak"])
    for key, icdr in (("patients", "ICDR tertinggi"), ("images", "ICDR")):
        for part in ("dev", "all"):
            # the grades of a class add up to its count: with that count hidden, every grade is
            if _hidden(res[key]["referable"][part]):
                _hide_column(res[key][icdr], part)
            # and with the number of units itself hidden (a split with fewer than min_cell units), every count is
            if isinstance(total[key][part]["jumlah"]["n"], str):
                for t in (res[key] if key == "patients" else {**res["images"], **res["quality"], **res["missing"]}).values():
                    _hide_column(t, part)
    ages = pat.loc[pdev, "age"].dropna()
    si, sp = split_table(df["split"].to_numpy(), y, mc), split_table(pat["split"].to_numpy(), py, mc)
    return {
        "header": {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {thr}", "min_cell": mc,
                   "development_splits": list(DEV), "holdout_completed_utc": when,
                   "notes": [
                       NOTE_TEST.format(lock=LOCK, when=when),
                       "Tiap tabel menulis unitnya (`unit`: pasien atau gambar) dan punya dua bagian: `dev` = data "
                       "pengembangan (train + val_a + val_b) dan `all` (\"semua\") = data pengembangan + split test. "
                       "Bagian `dev` dihitung dari baris pengembangan saja: kategori, jumlah dan sel yang "
                       "disembunyikan tidak bergantung pada baris split test. Hanya `splits.test` dan bagian `all` "
                       "yang memakai baris split test.",
                       f"Sel dengan jumlah di bawah {mc} ditulis `<{mc}` tanpa persentase. Sel lain ditulis "
                       f"`{HIDDEN}` kalau sel kecil itu bisa dihitung balik: dari total kolomnya, dari kelas "
                       "pasangannya, dari selisih \"semua\" dan pengembangan, atau dari total per split.",
                       "Tabel \"gambar per pasien\" dan \"kedua mata difoto\" terikat pada dua total sekaligus (jumlah "
                       "pasien dan jumlah gambar). Kalau satu selnya harus disembunyikan, seluruh kolomnya ditulis "
                       f"`{HIDDEN}` dan semua kategorinya ditampilkan, termasuk yang kosong.",
                       f"`<{mc}` sendiri adalah batas yang diterbitkan. Bersama sebuah total, batas itu menyempitkan "
                       "nilai sel pasangannya ke paling banyak 10 kemungkinan; yang dicegah adalah hitung balik "
                       "yang tepat.",
                       "Pasien referable = pasien dengan minimal satu gambar referable. ICDR per pasien = derajat "
                       "tertinggi di antara gambar pasien itu.",
                       "Usia dan jenis kelamin dihitung per pasien dan per gambar; kamera, mata dan label kualitas "
                       "per gambar. Nilai pasien = nilai yang tercatat pada gambarnya; gambar tanpa nilai "
                       f"diabaikan, `kosong` = tidak ada gambar yang mencatatnya, `{MIXED}` = gambar pasien itu "
                       "mencatat nilai berbeda (untuk usia: rentang berbeda). Kategori tanpa anggota tidak "
                       "ditampilkan.",
                       "Label kualitas \"memadai\" = nilai di schema.quality_adequate (definisi tahap 4, "
                       "stage4.quality_flags); nilai lain, termasuk kosong, dihitung \"kurang\".",
                   ]},
        "counts": {key: {part: total[key][part]["jumlah"]["n"] for part in ("dev", "all")} for key in total},
        **res,
        # whole years, per patient (the median of the ages recorded on the patient's images), development data
        "age_years": {"unit": "pasien", **{k: int(round(v)) for k, v in
                                           (("median", ages.median()), ("min", ages.min()), ("max", ages.max()))}}
        if len(ages) >= mc else None,
        "splits": {s: {"images": si[s][0], "patients": sp[s][0],
                       "referable_images": si[s][1], "pct_referable_images": si[s][2],
                       "referable_patients": sp[s][1], "pct_referable_patients": sp[s][2]} for s in SPLITS},
    }


def _cell(n, pct) -> str:
    return str(n) if pct is None else f"{n} ({pct:.1f}%)"


def _rows(title, t: dict) -> list[str]:
    """One table: a title row with its unit, then one row per category of either part."""
    out = [f"| **{title}** (per {t['unit']}) | | | | |"]
    for c in [*t["dev"], *(c for c in t["all"] if c not in t["dev"])]:
        d, a = t["dev"].get(c), t["all"].get(c)
        cls = [_cell(d["n_nonref"], d["pct_nonref"]), _cell(d["n_ref"], d["pct_ref"])] if d and "n_ref" in d else ["–", "–"]
        out.append(f"| {c} | {_cell(d['n'], d['pct']) if d else '–'} | {cls[0]} | {cls[1]} | "
                   f"{_cell(a['n'], a['pct']) if a else '–'} |")
    return out


def results_md(res: dict) -> str:
    h = res["header"]
    head = ["| Karakteristik | Total | Tidak referable | Referable | Semua (dengan test) |", "|---|---|---|---|---|"]

    def block(unit, key):
        r = res[key]["referable"]["dev"]
        n = [r[k]["n"] if k in r else "–" for k in ("tidak referable", "referable")]
        return f"| **Jumlah {unit}** | {res['counts'][key]['dev']} | {n[0]} | {n[1]} | {res['counts'][key]['all']} |"

    lines = [f"# EDA: karakteristik data, kelompok pasien `{h['cohort']}`, target `{h['target']}`", "",
             "Dibuat oleh `python -m brset_fusion.eda`; jangan diedit manual. Agregat saja: tidak ada id, nama file, "
             "tanggal atau usia per orang.", "", *[f"- {n}" for n in h["notes"]], "",
             "## Tabel 1. Karakteristik data pengembangan (train + val_a + val_b)", "",
             "Isi sel: jumlah (persen dari jumlah di kolom itu). Kolom \"Tidak referable\" dan \"Referable\" membagi "
             "kolom \"Total\". Kolom \"Semua\" = data pengembangan + split test. \"–\" = kategori itu tidak ada di "
             "bagian tersebut, atau tabelnya tidak dibagi per kelas.", "",
             "### Per pasien (kelas pasien: referable kalau ada satu gambar referable)", "", *head, block("pasien", "patients"),
             *_rows("Usia (tahun)", res["patients"]["usia"]),
             *_rows("Jenis kelamin", res["patients"]["jenis kelamin"]),
             *_rows("Gambar per pasien", res["patients"]["gambar per pasien"]),
             *_rows("Kedua mata difoto", res["patients"]["kedua mata difoto"]),
             *_rows("Derajat ICDR tertinggi", res["patients"]["ICDR tertinggi"]), "",
             "### Per gambar (kelas gambar: derajat ICDR gambar itu)", "", *head, block("gambar", "images"),
             *_rows("Derajat ICDR", res["images"]["ICDR"]),
             *_rows("Usia (tahun)", res["images"]["usia"]),
             *_rows("Jenis kelamin", res["images"]["jenis kelamin"]),
             *_rows("Kamera", res["images"]["kamera"]),
             *_rows("Mata", res["images"]["mata"]),
             *[x for k, t in res["quality"].items() for x in _rows(f"Kualitas: {k}", t)],
             *[x for k, t in res["missing"].items() for x in _rows(f"Data kosong: {k}", t)], ""]
    a = res["age_years"]
    lines += ["Data kosong untuk usia: baris \"kosong\" pada Usia. "
              + (f"Usia per pasien (median usia yang tercatat pada gambar pasien itu), data pengembangan: median "
                 f"{a['median']}, terkecil {a['min']}, terbesar {a['max']} tahun (dibulatkan ke tahun)."
                 if a else "Ringkasan usia disembunyikan (sel kecil)."), "",
              "## Proporsi referable DR", "",
              "| Unit | Referable (pengembangan) | Tidak referable (pengembangan) | Referable (semua, dengan test) |",
              "|---|---|---|---|"]
    for unit, key in (("Per gambar", "images"), ("Per pasien", "patients")):
        d, a = res[key]["referable"]["dev"], res[key]["referable"]["all"]
        show = lambda part, k: _cell(part[k]["n"], part[k]["pct"]) if k in part else "–"  # noqa: E731
        lines.append(f"| {unit} | {show(d, 'referable')} | {show(d, 'tidak referable')} | {show(a, 'referable')} |")
    lines += ["", "## Per split", "",
              "Split dibuat per pasien dan distratifikasi menurut status referable pasien, jadi proporsi referable "
              "seharusnya hampir sama di semua split. " + h["notes"][0], "",
              "| Split | Gambar | Pasien | Gambar referable | Pasien referable |", "|---|---|---|---|---|"]
    lines += [f"| {s} | {v['images']} | {v['patients']} | {_cell(v['referable_images'], v['pct_referable_images'])} | "
              f"{_cell(v['referable_patients'], v['pct_referable_patients'])} |" for s, v in res["splits"].items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.eda", description="Aggregate descriptive statistics.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml or fm_all_full.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    out = Path(cfg["paths"]["reports_dir"])
    when = holdout_completed(out)  # before any label row is read
    df = _with_split(cfg)
    raw = read_labels(cfg["paths"]["labels_csv"], cfg)
    raw = raw.set_index(raw["image_id"].str.strip()).loc[df["image_id"]]  # only the rows of this patient group
    res = summarise(df, raw, cfg, when)
    (out / "eda.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "eda.md").write_text(results_md(res), encoding="utf-8")
    print(f"eda.json / eda.md written to {out}")


if __name__ == "__main__":
    main()
