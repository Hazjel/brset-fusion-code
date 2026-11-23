"""python -m brset_fusion.eda --config config.local.yaml --preset configs/<preset>.yaml

Descriptive statistics of the patient group of one preset (Table 1), written as aggregates only to
reports/<run>/eda.json and eda.md. Run it after `--stage split` and after the holdout of that preset. No model is
fitted and no existing report is read for its numbers or changed.

- Every table has a development part (train + val_a + val_b) and a part "semua" that also counts the test split.
  The development part is made from the development rows alone: its categories and counts do not depend on any row
  of the test split. One more table gives images, patients and referable share per split, the test split included
  (owner decision 2026-11-23). The rows of the test split are read only once holdout_lock.json says the holdout is
  completed.
- Small cells (Manager decision after review round 2): no cell is hidden and there is no `<10` marker. Categories
  are merged until every number a reader can get from the report stands for at least eval.min_cell (10) patients:
  the development cell, each of its two classes, the test cell ("semua" minus development) and the "semua" cell.
  `merge_groups` is the one function that does it, for every table and for the splits. A table that still has a
  small cell with all categories merged is not printed, and one sentence says so.
- Nothing row-level: no ids, file names, dates or single ages (age: bands, and median / min / max in whole years)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import read_labels, _norm
from .evaluate import age_band
from .probe import DEV
from .run import SPLITS, _with_split
from .samples import QUALITY
from .stage4 import eyes, quality_flags

LOCK = "holdout_lock.json"  # read, never written
MIXED = "tidak konsisten"  # a patient whose images disagree on a demographic value
OTHER, EVERY = "lainnya", "semua kategori"  # merged categories without an order; all of them merged
AGE = {"<50": "< 50", "50-64": "50–64", ">=65": "≥ 65", "missing": "kosong"}  # evaluate.age_band -> label
BANDS = list(AGE.values())[:3]
IMAGES = {"1": 1, "2": 2, "lebih dari 2": 3}  # patients by number of images: category -> its smallest number
NOTE_TEST = ("Angka split test dibaca setelah holdout selesai ({lock}: attempt terakhir `completed`, {when}). Angka itu "
             "deskriptif saja dan tidak dipakai untuk memilih model, threshold atau pengaturan apa pun.")
NOT_PRINTED = "tidak diterbitkan: dengan semua kategori digabung pun masih ada sel di bawah {n} pasien"


def holdout_completed(rep: Path) -> str:
    """When the holdout of this run finished. Stops the run otherwise: the test split is described only afterwards."""
    f = rep / LOCK
    attempts = json.loads(f.read_text())["attempts"] if f.exists() else []
    if not attempts or attempts[-1]["status"] != "completed":
        raise SystemExit(f"{f}: no completed holdout attempt. This command also counts the rows of the test split, "
                         "which is allowed only after the holdout of this preset is completed. Nothing was read.")
    return attempts[-1].get("finished_utc") or attempts[-1]["started_utc"]


def merge_groups(names, cells, weight, min_cell, ordered=(), blocks=(), extra=None, start=None):
    """The one small-cell rule of this report: merge categories until no number is small.

    names: the categories, in display order. cells(group) -> the counts a reader can get for that group of
    categories (each must be at least min_cell). weight(group) -> its size, to choose the smaller neighbour.
    ordered: the categories that form a scale (age bands, ICDR grades, number of images); a failing group of those
    is merged with a neighbour on the scale, inside its block first (blocks: runs of the scale whose totals are
    published elsewhere, the ICDR grades below / from the referable threshold). Every other failing category goes
    into one pooled group (`lainnya`), which takes the smallest remaining category while it is itself too small.
    extra(groups) -> False while a number that follows from the whole table is small; then the top of the scale is
    merged (or the two smallest groups). start: groups to begin from instead of single categories.
    Returns the groups, or None when even one group of everything fails."""
    names, ordered = list(names), set(ordered)
    groups = [list(g) for g in (start if start is not None else [[c] for c in names])]
    pool = next((g for g in groups if len(g) > 1 and not set(g) <= ordered), None)

    def block(g):
        return next((k for k, b in enumerate(blocks) if set(g) <= set(b)), None)

    while True:
        failing = [g for g in groups if any(v < min_cell for v in cells(g))]
        if not failing and (extra is None or extra(groups)):
            return groups
        if len(groups) == 1:
            return None
        scale = [g for g in groups if set(g) <= ordered]
        g = failing[0] if failing else scale[-1] if len(scale) > 1 else min(groups, key=weight)
        if len(scale) > 1 and any(h is g for h in scale):
            i = next(k for k, h in enumerate(scale) if h is g)
            near = [scale[k] for k in (i - 1, i + 1) if 0 <= k < len(scale)]
            partner = min([h for h in near if block(g) is not None and block(h) == block(g)] or near, key=weight)
        else:
            rest = [h for h in groups if h is not g]
            loose = [h for h in rest if not any(h is s for s in scale)]
            partner = pool if pool is not None and pool is not g else min(loose or rest, key=weight)
        i, j = sorted(next(k for k, h in enumerate(groups) if h is x) for x in (g, partner))
        merged = sorted(groups[i] + groups[j], key=names.index)
        groups[i:i + 1], pool = [merged], pool if set(merged) <= ordered else merged
        del groups[j]


def _label(group, name) -> str:
    """What a group of categories is called: its own name, a range for a scale, `lainnya` for pooled categories."""
    if len(group) == 1:
        return group[0]
    if set(group) <= set(BANDS):
        lo, hi = BANDS.index(group[0]), BANDS.index(group[-1])
        return "semua rentang usia" if (lo, hi) == (0, 2) else "< 65" if lo == 0 else "≥ 50"
    if set(group) <= set(IMAGES):
        return "1 atau lebih" if group[0] == "1" and group[-1] == "lebih dari 2" else "1 atau 2" if group[0] == "1" else "2 atau lebih"
    if name.startswith("ICDR") and all(c.isdigit() for c in group):
        return f"{group[0]}–{group[-1]}"
    # a step of a scale merged with something else (an age band with `kosong`) is named by what it holds
    return " atau ".join(group) if set(group) & (set(BANDS) | set(IMAGES)) else OTHER


def _labels(groups, name) -> dict:
    """{label: its categories}, in order. One group that holds every category of an unordered variable is named so."""
    out = {_label(g, name): g for g in groups}
    return {EVERY: groups[0]} if list(out) == [OTHER] else out


def _patients(view, mask) -> int:
    """How many patients stand behind a cell: for a table of images, the patients those images belong to."""
    return len(np.unique(view["pid"][mask]))


def tables(name, views, min_cell, ordered=(), blocks=(), order=None, extra=None, open_top=False, paired=False) -> dict:
    """One variable as {unit: table} for its views (unit "pasien" and / or "gambar": the same variable counted per
    patient and per image shares one set of merged categories). A view is {"pid", "cat", "dev", "y"}: patient,
    category, development mask and 0/1 class (or None: no class columns) of every unit.

    table = {"unit", "dev": {label: cells} or None, "all": {label: cells} or None, "merged": {part: {label: its
    categories}}, "note": {part: why it is not printed}}. "dev" cells: n, pct, and with classes n_ref / n_nonref,
    their column shares and ref_rate; made from the development units only. "all" cells: n, pct. The "all"
    categories are the development ones, merged further where needed, so "all" minus development is a number for
    every "all" category and nothing finer. extra(part, groups) -> False while a number that follows from the whole
    table (and others) is small. open_top: a merged group that holds the highest category in use is named and
    listed as open-ended (`1 atau lebih`), so the table does not say that no unit lies above it. paired: the
    categories mean the same per patient and per image, so images minus patients of a category is a number too
    (the images beyond one per patient): it must be none or at least min_cell."""
    cats = {c for v in views.values() for c in v["cat"]}
    names = [c for c in (order or sorted(cats)) if c in cats] + sorted(cats - set(order or cats))

    def cells(part):
        def of(group):
            out = []
            for v in views.values():
                m = np.isin(v["cat"], group)
                if part == "dev" and (m & v["dev"]).any():  # the cell and its two classes
                    out += [_patients(v, m & v["dev"])] + ([] if v["y"] is None else
                                                           [_patients(v, m & v["dev"] & (v["y"] == k)) for k in (1, 0)])
                elif part == "all" and m.any():  # what "semua" adds: the test cell, next to the development one
                    out += [_patients(v, m & v["dev"]), _patients(v, m & ~v["dev"])]
            if paired and len(views) == 2:
                for test in ([False] if part == "dev" else [False, True]):
                    n = [int((np.isin(v["cat"], group) & (v["dev"] != test)).sum()) for v in (views["gambar"], views["pasien"])]
                    out += [_some(n[0] - n[1], min_cell)] if all(n) and n[0] >= n[1] else []
            return out
        return of

    def weight(group):
        return sum(int(np.isin(v["cat"], group).sum()) for v in views.values())

    in_dev = [c for c in names if any((v["dev"] & (v["cat"] == c)).any() for v in views.values())]
    kw = dict(ordered=ordered, blocks=blocks)
    dev = merge_groups(in_dev, cells("dev"), weight, min_cell, extra=extra and (lambda g: extra("dev", g)), **kw)
    start = None if dev is None else sorted(dev + [[c] for c in names if c not in in_dev], key=lambda g: names.index(g[0]))
    every = merge_groups(names, cells("all"), weight, min_cell, extra=extra and (lambda g: extra("all", g)), start=start, **kw)

    def named(groups):
        if groups and open_top:
            used = [c for c in names if any(c in g for g in groups)]
            groups = [g + order[order.index(used[-1]) + 1:] if len(g) > 1 and used[-1] in g else g for g in groups]
        return groups and _labels(groups, name)

    groups = {"dev": named(dev), "all": named(every)}

    out = {}
    for unit, v in views.items():
        t = {"unit": unit, "dev": None, "all": None, "merged": {}, "note": {}}
        for part, scope in (("dev", v["dev"]), ("all", np.ones(len(v["cat"]), bool))):
            if groups[part] is None:
                t["note"][part] = NOT_PRINTED.format(n=min_cell)
                continue
            total, pos = int(scope.sum()), None if v["y"] is None else int((scope & (v["y"] == 1)).sum())
            t[part], t["merged"][part] = {}, {k: g for k, g in groups[part].items() if len(g) > 1}
            for label, group in groups[part].items():
                m = scope & np.isin(v["cat"], group)
                if not m.any():
                    continue
                n = int(m.sum())
                t[part][label] = {"n": n, "pct": round(100 * n / total, 1)}
                if part == "dev" and v["y"] is not None:
                    ref = int((m & (v["y"] == 1)).sum())
                    t[part][label].update(n_ref=ref, pct_ref=round(100 * ref / pos, 1), n_nonref=n - ref,
                                          pct_nonref=round(100 * (n - ref) / (total - pos), 1), ref_rate=round(100 * ref / n, 1))
        out[unit] = t
    out["groups"] = {"dev": dev, "all": every}
    return out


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


def _free(n, min_cell) -> bool:
    """A number that follows from several published ones may be 0 (nobody) or stand for at least min_cell."""
    return n == 0 or n >= min_cell


def _some(n, min_cell) -> int:
    """The same for a list of cells that must each be at least min_cell: 0 counts as fine."""
    return n or min_cell


def split_rows(pat: pd.DataFrame, df: pd.DataFrame, classes: bool, test_classes: bool, min_cell) -> dict:
    """{row: cells} of the per-split table, by the same rule: val_a and val_b are one row `validasi` when either has
    a small cell, and the development splits one row when that is still small. The cells of a row: its patients,
    its two classes of patients, and images minus patients (in all and per class), which follows from the row.
    The test split is a row when it has at least min_cell patients; its referable counts are printed when "semua"
    keeps the two classes apart (test_classes), since they are "semua" minus development."""
    ps, py, s, y = pat["split"].to_numpy(), pat["y"].to_numpy(), df["split"].to_numpy(), df["y"].to_numpy()

    def cells(group):
        m, pm = np.isin(s, group), np.isin(ps, group)
        out = [int(pm.sum()), _some(int(m.sum()) - int(pm.sum()), min_cell)]
        for c in (1, 0) if classes else ():
            out += [int((pm & (py == c)).sum()), _some(int((m & (y == c)).sum()) - int((pm & (py == c)).sum()), min_cell)]
        return out

    groups = merge_groups(list(DEV), cells, lambda g: int(np.isin(ps, g).sum()), min_cell, ordered=DEV) or []
    names = {("val_a", "val_b"): "validasi (val_a + val_b)", DEV: "pengembangan (train + val_a + val_b)"}
    rows = [(names.get(tuple(g), " + ".join(g)), g, classes) for g in groups]
    test = [c for c in SPLITS if c not in DEV]
    if int(np.isin(ps, test).sum()) >= min_cell:
        rows.append((test[0], test, test_classes))
    out = {}
    for label, g, with_class in rows:
        m, pm = np.isin(s, g), np.isin(ps, g)
        out[label] = {"images": int(m.sum()), "patients": int(pm.sum())}
        if with_class:
            out[label].update(referable_images=int(y[m].sum()), pct_referable_images=round(100 * y[m].mean(), 1),
                              referable_patients=int(py[pm].sum()), pct_referable_patients=round(100 * py[pm].mean(), 1))
    return out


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
    py, pdev, k = pat["y"].to_numpy(), pat["split"].isin(DEV).to_numpy(), pat["images"].to_numpy()
    pid = pat.index.get_indexer(df["patient_id"])
    # Images minus patients is printed twice over (both totals, per split too): it is the images beyond one per
    # patient, and a small number of them would fix how many patients have two images (765 patients and 766 images:
    # exactly one). No merging of categories can take that back, so such data stops the run. (A test split of fewer
    # than min_cell patients is not printed at all, so it cannot do that.)
    for where, m in (("the development data", pdev), ("the test split", ~pdev)):
        if m.sum() >= mc and 0 < int((m & (k >= 2)).sum()) < mc:
            raise SystemExit(f"{where} has between 1 and {mc - 1} patients with two or more images. The number of images "
                             "minus the number of patients would give that group away, and both are part of every EDA "
                             "report. Nothing was written. BRSET has close to two images per patient, so this is not "
                             "expected there: check the label file and the split.")
    classes = False  # set below, from the referable table

    def image(cat, with_class=True):
        return {"pid": pid, "cat": np.asarray(cat, dtype=object), "dev": dev, "y": y if with_class and classes else None}

    def patient(cat, with_class=True):
        return {"pid": np.arange(len(pat)), "cat": np.asarray(cat, dtype=object), "dev": pdev,
                "y": py if with_class and classes else None}

    def both(name, pcat, icat, with_class=True, **kw):
        return tables(name, {"pasien": patient(pcat, with_class), "gambar": image(icat, with_class)}, mc, **kw)

    def per_image(name, cat, **kw):
        return tables(name, {"gambar": image(cat)}, mc, **kw)

    grades = [str(c) for c in range(5)]
    scale = dict(ordered=grades, order=grades, blocks=[[c for c in grades if int(c) < thr], [c for c in grades if int(c) >= thr]])
    ref = {1: "referable", 0: "tidak referable"}
    sexes = ["perempuan", "laki-laki", "kosong", MIXED]
    icdr = both("ICDR", pat["grade"].astype(int).astype(str), df["dr_icdr"].astype(int).astype(str), False, **scale)
    referable = both("referable", pat["y"].map(ref), df["y"].map(ref), False, order=list(ref.values()), paired=True)
    # class columns, in every table: only when both classes of patients, and their images minus patients, are no
    # small cell in the development data. The same under "semua" decides whether the test split shows its classes.
    classes, test_classes = (len(referable["groups"][part] or []) == 2 for part in ("dev", "all"))
    usia = both("usia", pat["band"], df["band"], ordered=BANDS, order=[*AGE.values(), MIXED], paired=True)
    sex = both("jenis kelamin", pat["sex"], df["sex"], order=sexes, paired=True)
    total = both("jumlah", np.full(len(pat), "jumlah"), np.full(len(df), "jumlah"), False)

    # Patients by number of images. Their counts add up to the patients, and weighted by their images to the images,
    # which are both printed: the images above the smallest number of each category follow from the table. They
    # must be none, or stand for at least min_cell; else the top categories are merged.
    def scopes(part):
        return [pdev] if part == "dev" else [pdev, ~pdev, np.ones(len(pat), bool)]

    count = np.select([k == 1, k == 2], ["1", "2"], "lebih dari 2")

    def spare_images(part, groups):
        return all(_free(int(k[m].sum()) - sum(min(IMAGES[c] for c in grp) * int((m & np.isin(count, grp)).sum()) for grp in groups), mc)
                   for m in scopes(part))

    n_images = tables("gambar per pasien", {"pasien": patient(count)}, mc, ordered=list(IMAGES), order=list(IMAGES),
                      extra=spare_images, open_top=True)

    # Both eyes photographed. Two numbers follow from it: images that repeat an eye (images - patients - patients
    # with both eyes), and patients with several images of one eye only (one eye only - one image only, when the
    # table above prints "1"). Each must be none or at least min_cell, per class too; else yes / no are merged.
    two = np.where(pat["eyes"] == 2, "ya", "tidak")

    def spare_eyes(part, groups):
        if groups != [["ya"], ["tidak"]]:
            return True
        ms = scopes(part) + ([pdev & (py == c) for c in (1, 0)] if part == "dev" and classes else [])
        ok = all(_free(int(k[m].sum()) - int(m.sum()) - int((m & (two == "ya")).sum()), mc) for m in scopes(part))
        if ["1"] in (n_images["groups"][part] or []):
            ok = ok and all(_free(int((m & (two == "tidak")).sum()) - int((m & (k == 1)).sum()), mc) for m in ms)
        return ok

    both_eyes = tables("kedua mata difoto", {"pasien": patient(two)}, mc, order=["ya", "tidak"], extra=spare_eyes)

    quality = {c: per_image(c, _few([f"{v or 'kosong'} ({'kurang' if bad else 'memadai'})"
                                     for v, bad in zip(_norm(raw[c]), Q[:, j])], cfg, c)) for j, c in enumerate(QUALITY)}
    # At least one inadequate label. Minus the inadequate images of one label, where its table tells them apart,
    # this is the images that are inadequate on other labels only: none, or at least min_cell patients.
    any_bad = Q[:, :len(QUALITY)].any(axis=1)

    def spare_quality(part, groups):
        if groups != [["ya"], ["tidak"]]:
            return True
        view, ok = image(any_bad), True
        ms = [dev] + ([dev & (y == c) for c in (1, 0)] if classes else []) if part == "dev" else [dev, ~dev]
        for j, c in enumerate(QUALITY):
            told = quality[c]["groups"][part]
            if told and all(len({m.endswith("(kurang)") for m in grp}) == 1 for grp in told):
                ok = ok and all(_free(_patients(view, m & any_bad & (Q[:, j] == 0)), mc) for m in ms)
        return ok

    quality["minimal satu label kurang"] = per_image("minimal satu label kurang", np.where(any_bad, "ya", "tidak"),
                                                     order=["ya", "tidak"], extra=spare_quality)
    res = {
        "patients": {"usia": usia["pasien"], "jenis kelamin": sex["pasien"], "gambar per pasien": n_images["pasien"],
                     "kedua mata difoto": both_eyes["pasien"], "ICDR tertinggi": icdr["pasien"], "referable": referable["pasien"]},
        "images": {"ICDR": icdr["gambar"], "referable": referable["gambar"], "usia": usia["gambar"],
                   "jenis kelamin": sex["gambar"], "kamera": per_image("kamera", _few(df["camera"], cfg, "camera"))["gambar"],
                   "mata": per_image("mata", df["eye"], order=["kanan", "kiri"])["gambar"]},
        "quality": {c: t["gambar"] for c, t in quality.items()},
        "missing": {"diabetes_time": per_image("diabetes_time", np.where(df["diabetes_time"].isna(), "kosong", "terisi"))["gambar"],
                    "insulin_use": per_image("insulin_use", np.where(df["insulin"].isna(), "kosong", "terisi"))["gambar"]},
    }
    ages = pat.loc[pdev, "age"].dropna()
    return {
        "header": {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {thr}", "min_cell": mc,
                   "development_splits": list(DEV), "holdout_completed_utc": when, "class_columns": bool(classes),
                   "notes": [
                       NOTE_TEST.format(lock=LOCK, when=when),
                       "Tiap tabel menulis unitnya (`unit`: pasien atau gambar) dan punya dua bagian: `dev` = data "
                       "pengembangan (train + val_a + val_b) dan `all` (\"semua\") = data pengembangan + split test. "
                       "Bagian `dev` dihitung dari baris pengembangan saja: kategori dan jumlahnya tidak bergantung "
                       "pada baris split test. Hanya baris `test` di tabel per split dan bagian `all` yang memakai "
                       "baris split test.",
                       f"Aturan sel kecil: tidak ada angka yang disembunyikan. Kategori digabung sampai setiap angka "
                       f"yang bisa dibaca atau dihitung dari laporan mewakili minimal {mc} pasien: sel pengembangan, "
                       "tiap kelasnya (referable dan tidak referable), sel test (\"semua\" dikurangi pengembangan), "
                       "sel \"semua\", dan jumlah gambar dikurangi jumlah pasien. Rentang usia, derajat ICDR dan "
                       "jumlah gambar digabung dengan tetangganya; "
                       f"kategori lain digabung menjadi `{OTHER}`. `merged` menulis isi tiap gabungan.",
                       "Usia, jenis kelamin, ICDR dan referable dihitung per pasien dan per gambar dengan kategori "
                       f"gabungan yang sama. Pada tabel per gambar, sel dihitung dalam pasien: minimal {mc} pasien "
                       "pemilik gambar di sel itu.",
                       "Bagian `all` memakai kategori bagian `dev`, digabung lebih jauh kalau sel test-nya kecil, jadi "
                       "kategorinya bisa lebih sedikit.",
                       f"Kalau dengan semua kategori digabung pun masih ada sel di bawah {mc} pasien, tabel (atau "
                       "bagian) itu tidak diterbitkan dan `note` menulis alasannya. Itu satu-satunya penghilangan. "
                       "`class_columns` = false berarti salah satu kelas pasien di data pengembangan di bawah "
                       f"{mc}, sehingga tidak ada kolom per kelas.",
                       "Pasien referable = pasien dengan minimal satu gambar referable. ICDR per pasien = derajat "
                       "tertinggi di antara gambar pasien itu. Nilai usia dan jenis kelamin pasien = nilai yang "
                       f"tercatat pada gambarnya; gambar tanpa nilai diabaikan, `kosong` = tidak ada gambar yang "
                       f"mencatatnya, `{MIXED}` = gambar pasien itu mencatat nilai berbeda (untuk usia: rentang "
                       "berbeda). Kategori tanpa anggota tidak ditampilkan.",
                       "Label kualitas \"memadai\" = nilai di schema.quality_adequate (definisi tahap 4, "
                       "stage4.quality_flags); nilai lain, termasuk kosong, dihitung \"kurang\".",
                   ]},
        "counts": {key: {part: t[part] and t[part]["jumlah"]["n"] for part in ("dev", "all")}
                   for key, t in (("images", total["gambar"]), ("patients", total["pasien"]))},
        **res,
        # whole years, per patient (the median of the ages recorded on the patient's images), development data
        "age_years": {"unit": "pasien", **{name: int(round(v)) for name, v in
                                           (("median", ages.median()), ("min", ages.min()), ("max", ages.max()))}}
        if len(ages) >= mc else None,
        "splits": split_rows(pat, df, classes, test_classes, mc),
    }


def _cell(c, key="n", pct="pct") -> str:
    return f"{c[key]} ({c[pct]:.1f}%)"


def _rows(title, t: dict) -> list[str]:
    """One table: a title row with its unit, one row per development category, then the "semua" categories that
    are not development categories (merged further)."""
    out = [f"| **{title}** (per {t['unit']}) | | | | |"]
    dev, every = t["dev"] or {}, t["all"] or {}
    for part, why in t["note"].items():
        out.append(f"| *{'data pengembangan' if part == 'dev' else 'semua (dengan test)'}: {why}* | | | | |")
    for label, c in dev.items():
        cls = [_cell(c, "n_nonref", "pct_nonref"), _cell(c, "n_ref", "pct_ref")] if "n_ref" in c else ["–", "–"]
        out.append(f"| {label} | {_cell(c)} | {cls[0]} | {cls[1]} | {_cell(every[label]) if label in every else '–'} |")
    out += [f"| {label} | – | – | – | {_cell(c)} |" for label, c in every.items() if label not in dev]
    return out


def _merged(named: list) -> list[str]:
    """What every merged category holds, per table and part."""
    out = []
    for title, t in named:
        for part, groups in t["merged"].items():
            out += [f"- {title} (per {t['unit']}, {'pengembangan' if part == 'dev' else 'semua'}): `{label}` = "
                    + ", ".join(members) for label, members in groups.items()]
    return out


def results_md(res: dict) -> str:
    h, mc = res["header"], res["header"]["min_cell"]
    head = ["| Karakteristik | Total | Tidak referable | Referable | Semua (dengan test) |", "|---|---|---|---|---|"]
    named = [*res["patients"].items(), *res["images"].items(), *((f"kualitas: {k}", t) for k, t in res["quality"].items()),
             *((f"data kosong: {k}", t) for k, t in res["missing"].items())]

    def block(unit, key):
        r, n = res[key]["referable"]["dev"] or {}, res["counts"][key]
        cls = [r[c]["n"] if c in r and h["class_columns"] else "–" for c in ("tidak referable", "referable")]
        return f"| **Jumlah {unit}** | {n['dev'] or '–'} | {cls[0]} | {cls[1]} | {n['all'] or '–'} |"

    lines = [f"# EDA: karakteristik data, kelompok pasien `{h['cohort']}`, target `{h['target']}`", "",
             "Dibuat oleh `python -m brset_fusion.eda`; jangan diedit manual. Agregat saja: tidak ada id, nama file, "
             "tanggal atau usia per orang.", "",
             "## Aturan sel kecil", "",
             f"Tidak ada angka yang disembunyikan di laporan ini. Sebagai gantinya, **kategori digabung** sampai setiap "
             f"angka mewakili minimal {mc} pasien. Itu berlaku untuk angka yang tertulis dan untuk angka yang bisa "
             "dihitung dari laporan: jumlah di data pengembangan, tiap kelasnya (referable dan tidak referable), "
             "jumlah di split test (kolom \"Semua\" dikurangi kolom \"Total\") dan kolom \"Semua\" sendiri.", "",
             "- Rentang usia, derajat ICDR dan jumlah gambar per pasien digabung dengan tetangganya (misalnya `< 50` "
             f"dan `50–64` menjadi `< 65`). Kategori lain digabung menjadi `{OTHER}`.",
             "- Tabel per gambar memakai kategori gabungan yang sama dengan tabel per pasien, dan tiap selnya berasal "
             f"dari minimal {mc} pasien.",
             "- Kolom \"Semua\" memakai kategori kolom \"Total\", digabung lebih jauh kalau jumlah test-nya kecil.",
             "- Split `val_a` dan `val_b` ditulis sebagai satu baris `validasi` kalau salah satunya punya sel kecil.",
             f"- Kalau dengan semua kategori digabung pun masih ada sel di bawah {mc} pasien, tabel itu tidak "
             "diterbitkan dan diganti satu kalimat. Itu satu-satunya penghilangan.",
             "- Angka yang muncul dari beberapa tabel sekaligus ikut aturan ini, misalnya jumlah gambar dikurangi "
             f"jumlah pasien (gambar kedua dan seterusnya): harus nol atau mewakili minimal {mc} pasien.",
             "- Persentase dihitung dari sel yang sudah digabung.", "",
             "## Catatan", "", *[f"- {n}" for n in h["notes"]], "",
             "## Tabel 1. Karakteristik data pengembangan (train + val_a + val_b)", "",
             "Isi sel: jumlah (persen dari jumlah di kolom itu). Kolom \"Tidak referable\" dan \"Referable\" membagi "
             "kolom \"Total\". Kolom \"Semua\" = data pengembangan + split test. \"–\" = tabel itu tidak dibagi per "
             "kelas, atau kategori itu digabung dengan kategori lain di kolom tersebut.", "",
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
             *[x for k, t in res["missing"].items() for x in _rows(f"Data kosong: {k}", t)], "",
             "### Isi kategori gabungan", "", *(_merged(named) or ["Tidak ada kategori yang digabung."]), ""]
    a = res["age_years"]
    lines += ["Data kosong untuk usia: baris \"kosong\" pada Usia (atau gabungannya). "
              + (f"Usia per pasien (median usia yang tercatat pada gambar pasien itu), data pengembangan: median "
                 f"{a['median']}, terkecil {a['min']}, terbesar {a['max']} tahun (dibulatkan ke tahun)."
                 if a else "Ringkasan usia tidak diterbitkan (terlalu sedikit pasien)."), "",
              "## Per split", "",
              "Split dibuat per pasien dan distratifikasi menurut status referable pasien, jadi proporsi referable "
              "seharusnya hampir sama di semua split. " + h["notes"][0], "",
              "| Split | Gambar | Pasien | Gambar referable | Pasien referable |", "|---|---|---|---|---|"]
    for s, v in res["splits"].items():
        cls = [_cell(v, f"referable_{u}", f"pct_referable_{u}") if f"referable_{u}" in v else "–" for u in ("images", "patients")]
        lines.append(f"| {s} | {v['images']} | {v['patients']} | {cls[0]} | {cls[1]} |")
    if not any(s in res["splits"] for s in SPLITS if s not in DEV):
        lines += ["", f"Baris test tidak diterbitkan: split test punya kurang dari {mc} pasien."]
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
