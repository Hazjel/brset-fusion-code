"""python -m brset_fusion.eda --config config.local.yaml --preset configs/<preset>.yaml

Descriptive statistics of the patient group of one preset (Table 1), written as aggregates only to
reports/<run>/eda.json and eda.md. Run it after `--stage split` and after the holdout of that preset. No model is
fitted and no existing report is read for its numbers or changed.

- Every table has a development part (train + val_a + val_b) and a part "semua" that also counts the test split.
  The development part is made from the development rows alone: its categories and counts do not depend on any row
  of the test split. One more table gives images, patients and referable share per split, the test split included
  (owner decision 2026-11-23). The rows of the test split are read only once holdout_lock.json says the holdout is
  completed.
- Small cells (Manager decision after review round 2, owner decision after round 3). Nothing is hidden and there is
  no `<10` marker. Two steps, in this order:
  1. Categories are merged until every cell stands for at least eval.min_cell (10) patients: the development cell,
     each of its two classes, the test cell ("semua" minus development) and the "semua" cell. `merge_groups` is the
     one function that does it, for every table and for the splits. A merged row is named by what it holds
     (`laki-laki atau tidak konsisten`, `kurang (0 atau 2)`), so rows with other contents are other rows. A table
     that cannot be printed with its class columns (a small cell with all categories merged, or one category
     left) is tried once more without them ("versi total saja": the two classes of a cell are not counted and
     not printed). A table that fails that way too is not printed, and one sentence says so. The top category of
     a count (images per patient) is always written open-ended (`≥ 2`): the report never says what the largest
     number is.
  2. Every count that leaves is rounded to the nearest multiple of 5, each on its own (`rounded`, the one place
     where numbers leave), and every percentage is computed from the rounded counts. So no difference or sum of
     printed numbers gives an exact count, and rows need not add up to their total.
  Merging and rounding lower the risk that a small number can be worked out; they are no absolute guarantee against
  every combination of printed numbers.
- Before anything is written, `pinned_small` works out what the printed numbers say together (owner decision
  2026-11-24): rows that must add up to their total can leave one true value only, and then the difference between
  the two patient groups (the patients with diabetes are among all patients) can be an exact count of 1 to 9. The
  report of this patient group is checked alone and, when the report of the other group is there, together with
  it. If such a count is found, the command stops and writes nothing.
- Nothing row-level: no ids, file names, dates or single ages (age: bands, and the median in whole years)."""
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
LISTED = 3  # a merged row names up to this many categories; a longer one is shortened, and `merged` lists it
AGE = {"<50": "< 50", "50-64": "50–64", ">=65": "≥ 65", "missing": "kosong"}  # evaluate.age_band -> label
BANDS = list(AGE.values())[:3]
IMAGES = ["1", "2", "3 atau lebih"]  # patients by number of images; the top one in use is printed as `≥ k`
ROUND = 5  # every count that is printed is a multiple of this
NOTE_TEST = ("Angka split test dibaca setelah holdout selesai ({lock}: attempt terakhir `completed`, {when}). Angka itu "
             "deskriptif saja dan tidak dipakai untuk memilih model, threshold atau pengaturan apa pun.")
NOT_PRINTED = "tidak diterbitkan: dengan semua kategori digabung pun masih ada sel di bawah {n} pasien"
ONE_ROW = "tidak diterbitkan: setelah penggabungan tinggal satu kategori"
NO_CLASSES = "tidak dibagi per kelas karena satu kelas terlalu kecil"  # the table is printed without class columns
PART = {"dev": "data pengembangan", "all": "semua (dengan test)", "classes": "kolom kelas"}  # what a note is about
BIG = 10 ** 9  # no known upper limit
TEST = next(c for c in SPLITS if c not in DEV)
UNITS = {"pasien": "patients", "gambar": "images"}  # unit -> its key in the sections, the totals and the split rows
TITLE = {"patients": "", "images": "", "quality": "kualitas: ", "missing": "data kosong: "}  # section -> before a table name
WORD = {"dev": "pengembangan", "all": "semua", "test": "test"}
CLASS = {"n": "", "n_ref": ", referable", "n_nonref": ", tidak referable"}
OTHER_GROUP = {"diabetes": "all", "all": "diabetes"}  # the patients of `diabetes` are among those of `all`
CHECKED = ("Sebelum laporan ini ditulis, perintahnya memeriksa dengan aritmetika interval apakah angka-angka yang terbit, "
           "sendiri atau bersama laporan kelompok pasien satunya, hanya cocok dengan satu hitungan dari 1 sampai 9 (dari "
           "baris dan totalnya, selisih test, atau selisih antar-kelompok); kalau ada, laporan tidak ditulis.")
LIMIT = ("Keterbatasan: penggabungan kategori dan pembulatan mengurangi kemungkinan angka kecil dihitung balik, tetapi "
         "tidak menjamin mutlak terhadap semua kombinasi angka yang terbit.")


def holdout_completed(rep: Path) -> str:
    """When the holdout of this run finished. Stops the run otherwise: the test split is described only afterwards."""
    f = rep / LOCK
    attempts = json.loads(f.read_text())["attempts"] if f.exists() else []
    if not attempts or attempts[-1]["status"] != "completed":
        raise SystemExit(f"{f}: no completed holdout attempt. This command also counts the rows of the test split, "
                         "which is allowed only after the holdout of this preset is completed. Nothing was read.")
    return attempts[-1].get("finished_utc") or attempts[-1]["started_utc"]


def merge_groups(names, cells, weight, min_cell, ordered=(), blocks=(), start=None):
    """The one small-cell rule of this report: merge categories until no number is small.

    names: the categories, in display order. cells(group) -> the counts a reader can get for that group of
    categories (each must be at least min_cell). weight(group) -> its size, to choose the smaller neighbour.
    ordered: the categories that form a scale (age bands, ICDR grades, number of images); a failing group of those
    is merged with a neighbour on the scale, inside its block first (blocks: runs of the scale whose totals are
    published elsewhere, the ICDR grades below / from the referable threshold). Every other failing category goes
    into one pooled group, which takes the smallest remaining category while it is itself too small.
    start: groups to begin from instead of single categories.
    Returns the groups, or None when even one group of everything fails."""
    names, ordered = list(names), set(ordered)
    groups = [list(g) for g in (start if start is not None else [[c] for c in names])]
    pool = next((g for g in groups if len(g) > 1 and not set(g) <= ordered), None)

    def block(g):
        return next((k for k, b in enumerate(blocks) if set(g) <= set(b)), None)

    while True:
        failing = [g for g in groups if any(v < min_cell for v in cells(g))]
        if not failing:
            return groups
        if len(groups) == 1:
            return None
        scale, g = [g for g in groups if set(g) <= ordered], failing[0]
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
    """What a group of categories is called: its own name, a range for a scale, and otherwise what it holds
    (`laki-laki atau tidak konsisten`; quality values of one kind as `kurang (0 atau 2)`). A group of more than
    LISTED categories is shortened to its first one and how many more; `merged` lists them all. Groups of one part
    share no category, so no two of them get the same label."""
    if len(group) == 1:
        return group[0]
    if set(group) <= set(BANDS):
        lo, hi = BANDS.index(group[0]), BANDS.index(group[-1])
        return "semua rentang usia" if (lo, hi) == (0, 2) else "< 65" if lo == 0 else "≥ 50"
    if name.startswith("ICDR") and all(c.isdigit() for c in group):
        return f"{group[0]}–{group[-1]}"
    if len(group) > LISTED:
        return f"{group[0]} atau {len(group) - 1} kategori lain"
    value, _, kind = zip(*(c.rpartition(" (") for c in group))  # `0 (kurang)` -> `0`, `kurang)`
    if all(value) and len(set(kind)) == 1:
        return f"{kind[0][:-1]} ({' atau '.join(value)})"
    return " atau ".join(group)


def _patients(view, mask) -> int:
    """How many patients stand behind a cell: for a table of images, the patients those images belong to."""
    return len(np.unique(view["pid"][mask]))


def tables(name, views, min_cell, ordered=(), blocks=(), order=None, open_top=False, one_row=False) -> dict:
    """One variable as {unit: table} for its views (unit "pasien" and / or "gambar": the same variable counted per
    patient and per image shares one set of merged categories). A view is {"pid", "cat", "dev", "y"}: patient,
    category, development mask and 0/1 class (or None: no class columns) of every unit.

    table = {"unit", "dev": {label: cells} or None, "all": {label: cells} or None, "total": {part: the column
    totals}, "merged": {part: {label: its categories}}, "note": {part: why it is not printed}}. "dev" cells: n, and
    with classes n_ref / n_nonref; made from the development units only, and so are the development categories
    (which neighbour a small category joins is decided by development counts). "all" cells: n. The "all" categories
    are the development ones, merged further where a test cell is small, so "all" minus development is a number for
    every "all" category and nothing finer. Counts are exact here; `rounded` rounds them and adds the percentages.

    open_top (a count: images per patient): the group that holds the highest category in use is named `≥ k` and
    listed up to the open end of the scale, merged or not, so that no part says what the largest number is.
    A part that is left with one category is not printed either (unless one_row: the totals): its one row would
    only repeat the total and say what the data does not contain.

    Total only: when the development part cannot be printed with its class columns (no group left, or one), the
    categories are merged once more without the two classes of a cell. That part then has cells of n alone, and
    note["classes"] says why. The cell itself, the test cell and the "semua" cell still stand for min_cell
    patients each."""
    cats = {c for v in views.values() for c in v["cat"]}
    names = [c for c in (order or sorted(cats)) if c in cats] + sorted(cats - set(order or cats))

    def cells(part, classes=True):
        def of(group):
            out = []
            for v in views.values():
                m = np.isin(v["cat"], group)
                if part == "dev" and (m & v["dev"]).any():  # the cell and its two classes
                    out += [_patients(v, m & v["dev"])] + ([] if v["y"] is None or not classes else
                                                           [_patients(v, m & v["dev"] & (v["y"] == k)) for k in (1, 0)])
                elif part == "all" and m.any():  # what "semua" adds: the test cell, next to the development one
                    out += [_patients(v, m & v["dev"]), _patients(v, m & ~v["dev"])]
            return out
        return of

    def weight(part):  # the size of a group, among the units of that part only
        return lambda group: sum(int((np.isin(v["cat"], group) & (v["dev"] | (part == "all"))).sum()) for v in views.values())

    in_dev = [c for c in names if any((v["dev"] & (v["cat"] == c)).any() for v in views.values())]
    kw = dict(ordered=ordered, blocks=blocks)
    dev = merge_groups(in_dev, cells("dev"), weight("dev"), min_cell, **kw)
    total_only = not one_row and any(v["y"] is not None for v in views.values()) and (dev is None or len(dev) == 1)
    if total_only:  # once more, without the class columns
        dev = merge_groups(in_dev, cells("dev", classes=False), weight("dev"), min_cell, **kw)
    start = None if dev is None else sorted(dev + [[c] for c in names if c not in in_dev], key=lambda g: names.index(g[0]))
    every = merge_groups(names, cells("all"), weight("all"), min_cell, start=start, **kw)

    def named(groups):
        if groups is None:
            return None
        labels = {_label(g, name): g for g in groups}
        assert len(labels) == len(groups), (name, groups)  # two rows with one label would be one row
        if open_top:
            used = [c for c in order if any(c in g for g in groups)]
            top = next(g for g in groups if used[-1] in g)
            labels = {**{k: g for k, g in labels.items() if g is not top},
                      f"≥ {top[0].split()[0]}": top + order[order.index(used[-1]) + 1:]}
        return labels

    groups = {"dev": named(dev), "all": named(every)}

    out = {}
    for unit, v in views.items():
        t = {"unit": unit, "dev": None, "all": None, "total": {}, "merged": {}, "note": {}}
        for part, scope in (("dev", v["dev"]), ("all", np.ones(len(v["cat"]), bool))):
            if groups[part] is None or (len(groups[part]) == 1 and not one_row):
                t["note"][part] = NOT_PRINTED.format(n=min_cell) if groups[part] is None else ONE_ROW
                continue
            classes = part == "dev" and v["y"] is not None and not total_only
            if part == "dev" and v["y"] is not None and total_only:
                t["note"]["classes"] = NO_CLASSES

            def count(m):
                n = {"n": int(m.sum())}
                return {**n, "n_ref": int((m & (v["y"] == 1)).sum()), "n_nonref": int((m & (v["y"] == 0)).sum())} if classes else n

            t["total"][part], t["merged"][part] = count(scope), {k: g for k, g in groups[part].items() if g != [k]}
            t[part] = {label: count(scope & np.isin(v["cat"], group)) for label, group in groups[part].items()
                       if (scope & np.isin(v["cat"], group)).any()}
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


def split_rows(pat: pd.DataFrame, df: pd.DataFrame, classes: bool, test_classes: bool, min_cell) -> dict:
    """{row: cells} of the per-split table, by the same rule: val_a and val_b are one row `validasi` when either has
    a small cell (its patients, or one of its two classes of patients), and the development splits one row when that
    is still small. The test split is a row when it has at least min_cell patients; its referable counts are printed
    when "semua" keeps the two classes apart (test_classes), since they are "semua" minus development."""
    ps, py, s, y = pat["split"].to_numpy(), pat["y"].to_numpy(), df["split"].to_numpy(), df["y"].to_numpy()

    def cells(group):
        pm = np.isin(ps, group)
        return [int(pm.sum())] + ([int((pm & (py == c)).sum()) for c in (1, 0)] if classes else [])

    groups = merge_groups(list(DEV), cells, lambda g: cells(g)[0], min_cell, ordered=DEV) or []
    names = {("val_a", "val_b"): "validasi (val_a + val_b)", DEV: "pengembangan (train + val_a + val_b)"}
    rows = [(names.get(tuple(g), " + ".join(g)), g, classes) for g in groups]
    test = [c for c in SPLITS if c not in DEV]
    if cells(test)[0] >= min_cell:
        rows.append((test[0], test, test_classes))
    out = {}
    for label, g, with_class in rows:
        m, pm = np.isin(s, g), np.isin(ps, g)
        out[label] = {"images": int(m.sum()), "patients": int(pm.sum())}
        if with_class:
            out[label].update(referable_images=int(y[m].sum()), referable_patients=int(py[pm].sum()))
    return out


def _round(n: int) -> int:
    """A count to the nearest multiple of ROUND."""
    return ROUND * ((n + ROUND // 2) // ROUND)


def _pct(n, total) -> float:
    return round(100 * n / total, 1)


def rounded(res: dict) -> dict:
    """The one place where numbers leave the command. Every count of the report (cells, column totals, numbers of
    patients and images, the per-split rows) is rounded to the nearest multiple of ROUND, each on its own: rounded
    rows are not made to add up to a rounded total. Every percentage is computed here, from the rounded counts.
    A difference or a sum of printed counts is then some multiple of 5 next to the true one, so it fits more than
    one true value."""
    for section in ("patients", "images", "quality", "missing"):
        for t in res[section].values():
            for part in ("dev", "all"):
                if t[part] is None:
                    continue
                total = t["total"][part] = {k: _round(v) for k, v in t["total"][part].items()}
                for c in t[part].values():
                    c.update({k: _round(v) for k, v in c.items()})
                    c["pct"] = _pct(c["n"], total["n"])
                    if "n_ref" in c:
                        c.update(pct_ref=_pct(c["n_ref"], total["n_ref"]), pct_nonref=_pct(c["n_nonref"], total["n_nonref"]),
                                 ref_rate=_pct(c["n_ref"], c["n"]))
    res["counts"] = {key: {part: n and _round(n) for part, n in v.items()} for key, v in res["counts"].items()}
    for row in res["splits"].values():
        row.update({k: _round(v) for k, v in row.items()})
        for unit in ("images", "patients"):
            if f"referable_{unit}" in row:
                row[f"pct_referable_{unit}"] = _pct(row[f"referable_{unit}"], row[unit])
    return res


def _held(t: dict, part: str, label: str) -> list:
    """The categories of one printed row."""
    return t["merged"][part].get(label, [label])


def _report_counts(res: dict, box: dict, sums: list, names: dict):
    """What one report says about its true counts, added to box, sums and names.

    box: {key: [lowest, highest]} per true count. A printed count r is a true count from r - 2 to r + 2 and, like
    every printed count, stands for at least min_cell patients. A count that is not printed (a test cell, the
    images beyond one per patient) starts without an upper limit.
    sums: (left, right), two lists of keys whose true counts add up to the same number: the rows of a part and its
    total, per class too; the two classes of a cell; the rows of the referable table and the class totals; the
    development rows inside a "semua" row plus its test cell, and that row; the split rows and the totals; patients
    plus images beyond one per patient, and images.
    names: {key: what it is called in a message}: patient group, table, part and category, never a number."""
    who, mc, half = res["header"]["cohort"], res["header"]["min_cell"], ROUND // 2

    def var(key, what, n=None, lo=0):
        key = (who, *key)
        b = box.setdefault(key, [0, BIG])
        b[0], names[key] = max(b[0], lo), f"kelompok `{who}`: {what}"
        if n is not None:
            b[0], b[1] = max(b[0], n - half, mc), min(b[1], n + half)
        return key

    def total(unit, part, k="n", n=None):  # one true number for every table of a unit
        return var(("total", unit, part, k), f"jumlah {unit} ({WORD[part]}){CLASS[k]}", n, mc if part == "test" else 0)

    for section in TITLE:
        for name, t in res[section].items():
            unit = t["unit"]

            def cell(part, label, k="n", n=None, lo=0):
                return var((section, name, part, label, k),
                           f"{TITLE[section]}{name} (per {unit}, {WORD[part]}): `{label}`{CLASS[k]}", n, lo)

            for part in ("dev", "all"):
                if t[part] is None:
                    continue
                for k, n in t["total"][part].items():
                    sums.append(([total(unit, part, k, n)], [cell(part, label, k, c[k]) for label, c in t[part].items()]))
                if "n_ref" in t["total"][part]:
                    sums.append(([total(unit, part)], [total(unit, part, "n_ref"), total(unit, part, "n_nonref")]))
                    sums += [([cell(part, label)], [cell(part, label, "n_ref"), cell(part, label, "n_nonref")]) for label in t[part]]
                if name == "referable":  # its two rows are the class totals of the other tables
                    sums += [([total(unit, part, k)], [cell(part, label)])
                             for label, k in (("referable", "n_ref"), ("tidak referable", "n_nonref")) if label in t[part]]
            if t["dev"] and t["all"]:  # "semua" minus development: the test cell of every "semua" row
                for label in t["all"]:
                    inside = [d for d in t["dev"] if set(_held(t, "dev", d)) <= set(_held(t, "all", label))]
                    sums.append(([cell("all", label)], [cell("dev", d) for d in inside] + [cell("test", label, lo=mc)]))
    rows = res["splits"]

    def row(label, k):
        return var(("split", label, k), f"baris split `{label}`: {k}", rows[label][k])

    for unit, key in UNITS.items():
        n, dev_rows = res["counts"][key], [label for label in rows if label != TEST]
        for part in ("dev", "all"):
            if n[part]:
                total(unit, part, "n", n[part])
        if n["dev"] and n["all"]:
            sums.append(([total(unit, "all")], [total(unit, "dev"), total(unit, "test")]))
        if n["dev"] and dev_rows:
            sums.append(([total(unit, "dev")], [row(label, key) for label in dev_rows]))
            if all(f"referable_{key}" in rows[label] for label in dev_rows):
                sums.append(([total(unit, "dev", "n_ref")], [row(label, f"referable_{key}") for label in dev_rows]))
        if TEST in rows:
            sums.append(([total(unit, "test")], [row(TEST, key)]))
            if f"referable_{key}" in rows[TEST]:  # the test cell of the row `referable` of the referable table
                sums.append(([var((key, "referable", "test", "referable", "n"), f"referable (per {unit}, test)", lo=mc)],
                             [row(TEST, f"referable_{key}")]))
    # every patient has at least one image: images = patients + the images beyond one per patient
    for part in WORD:
        if all((who, "total", unit, part, "n") in box for unit in UNITS):
            sums.append(([total("gambar", part)], [total("pasien", part), var(("more", part), f"gambar di luar satu gambar per pasien ({WORD[part]})")]))
    for label in rows:
        sums.append(([row(label, "images")], [row(label, "patients"), var(("more", "split", label), f"gambar di luar satu gambar per pasien, baris split `{label}`")]))


def _between(a: dict, d: dict, box: dict, sums: list, names: dict):
    """The reports of two patient groups, the patients of d being among those of a (`all` and `diabetes`).

    Part "semua" of a table counts every unit of its group, so there a minus d is a number of people: the units of a
    that are not in d. Rows are matched by the categories they hold. Where the two reports merged differently, the
    smallest sets of rows that hold the same categories in both are compared. Each such difference is added to box
    and sums, at 0 or more.
    The development parts and the split rows are left out: each group has its own stored split (a patient with
    diabetes can be in the test split of one and the development data of the other), so a minus d is no count of
    people there. Checked all the same, such a difference stopped a usual synthetic run for no reason."""
    A, D = a["header"]["cohort"], d["header"]["cohort"]

    def minus(what, left, right, key):
        key = ("between", *key)
        box[key], names[key] = [0, BIG], f"selisih antar-kelompok (`{A}` dikurangi `{D}`): {what}"
        sums.append((left, right + [key]))

    for section in TITLE:
        for name, ta in a[section].items():
            td = d[section].get(name)
            if not td:
                continue
            title = f"{TITLE[section]}{name} (per {ta['unit']}, "
            if ta["all"] and td["all"]:
                groups = [([k], [], set(_held(ta, "all", k))) for k in ta["all"]]  # rows of a, rows of d, their categories
                for k in td["all"]:
                    held = set(_held(td, "all", k))
                    hit = [g for g in groups if g[2] & held]
                    groups = [g for g in groups if not g[2] & held] + [(
                        [r for g in hit for r in g[0]], [r for g in hit for r in g[1]] + [k], held.union(*(g[2] for g in hit)))]
                for rows_a, rows_d, _ in groups:
                    if rows_a and rows_d:
                        minus(title + "semua): " + ", ".join(f"`{k}`" for k in rows_a),
                              [(A, section, name, "all", k, "n") for k in rows_a], [(D, section, name, "all", k, "n") for k in rows_d],
                              (section, name, *rows_a))
    for unit, key in UNITS.items():
        if a["counts"][key]["all"] and d["counts"][key]["all"]:
            minus(f"jumlah {unit} (semua)", [(A, "total", unit, "all", "n")], [(D, "total", unit, "all", "n")], ("total", unit))


def _tighten(box: dict, sums: list):
    """Interval arithmetic: every count of a sum is narrowed to what the other counts of that sum leave for it, again
    and again until nothing changes. For rows and their total: a row is at least the lowest total minus the highest
    of the other rows, and at most the highest total minus the lowest of the others. Returns None, or the key of a
    count for which nothing is left: the counts contradict each other, so they are not what _report_counts says."""
    changed = True
    while changed:
        changed = False
        for left, right in sums:
            for side, other in ((left, right), (right, left)):
                lo, hi = sum(box[k][0] for k in other), sum(box[k][1] for k in other)
                side_lo, side_hi = sum(box[k][0] for k in side), sum(box[k][1] for k in side)
                for k in side:
                    b = box[k]
                    new = [max(b[0], lo - (side_hi - b[1])), min(b[1], hi - (side_lo - b[0]))]
                    if new[0] > new[1]:
                        return k
                    if new != b:
                        side_lo, side_hi, box[k], changed = side_lo - b[0] + new[0], side_hi - b[1] + new[1], new, True


def pinned_small(res: dict, other: dict | None = None) -> list[str]:
    """The detector that runs on the report itself, before it is written (owner decision 2026-11-24 after QA: four
    age rows printed as 80 next to a total of 330 are 82 each, the same rows of the other patient group, 75 next to
    310, are 77 each, and 82 - 77 = 5 patients without diabetes in every row).

    Rounding lets a printed count stand for five true counts. The counts of a report are tied to each other,
    though (_report_counts), and tightening (_tighten) can leave one true value. That alone is allowed for a count
    of 10 or more. Returned are the names of the counts that are left with one value from 1 to 9: a cell, a test
    cell ("semua" minus development), the images beyond one per patient, and, with the report of the other patient
    group (`other`), all patients minus the patients with diabetes in part "semua" (_between). Names only: table,
    part, category.
    An empty list means that none was found by this arithmetic; it is no proof that no combination exists.
    ValueError: the counts contradict each other (two reports that are not of the same label file)."""
    box, sums, names = {}, [], {}
    _report_counts(res, box, sums, names)
    if other is not None and OTHER_GROUP.get(res["header"]["cohort"]) == other["header"]["cohort"]:
        _report_counts(other, box, sums, names)
        _between(*sorted((res, other), key=lambda r: r["header"]["cohort"] != "all"), box, sums, names)
    wrong = _tighten(box, sums)
    if wrong is not None:
        raise ValueError(names[wrong])
    return sorted(names[k] for k, (lo, hi) in box.items() if lo == hi and 1 <= lo <= 9)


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
    referable = both("referable", pat["y"].map(ref), df["y"].map(ref), False, order=list(ref.values()))
    # class columns, in every table: only when neither class of patients is a small cell in the development data.
    # The same under "semua" decides whether the test split shows its classes.
    classes, test_classes = (len(referable["groups"][part] or []) == 2 for part in ("dev", "all"))
    usia = both("usia", pat["band"], df["band"], ordered=BANDS, order=[*AGE.values(), MIXED])
    sex = both("jenis kelamin", pat["sex"], df["sex"], order=sexes)
    total = both("jumlah", np.full(len(pat), "jumlah"), np.full(len(df), "jumlah"), False, one_row=True)

    count = np.select([k == 1, k == 2], IMAGES[:2], IMAGES[2])
    n_images = tables("gambar per pasien", {"pasien": patient(count)}, mc, ordered=IMAGES, order=IMAGES, open_top=True)
    both_eyes = tables("kedua mata difoto", {"pasien": patient(np.where(pat["eyes"] == 2, "ya", "tidak"))}, mc, order=["ya", "tidak"])
    quality = {c: per_image(c, _few([f"{v or 'kosong'} ({'kurang' if bad else 'memadai'})"
                                     for v, bad in zip(_norm(raw[c]), Q[:, j])], cfg, c)) for j, c in enumerate(QUALITY)}
    quality["minimal satu label kurang"] = per_image(
        "minimal satu label kurang", np.where(Q[:, :len(QUALITY)].any(axis=1), "ya", "tidak"), order=["ya", "tidak"])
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
    return rounded({
        "header": {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {thr}", "min_cell": mc,
                   "development_splits": list(DEV), "holdout_completed_utc": when, "class_columns": bool(classes),
                   "notes": [
                       NOTE_TEST.format(lock=LOCK, when=when),
                       "Tiap tabel menulis unitnya (`unit`: pasien atau gambar) dan punya dua bagian: `dev` = data "
                       "pengembangan (train + val_a + val_b) dan `all` (\"semua\") = data pengembangan + split test. "
                       "Bagian `dev` dihitung dari baris pengembangan saja: kategori dan jumlahnya tidak bergantung "
                       "pada baris split test. Hanya baris `test` di tabel per split dan bagian `all` yang memakai "
                       "baris split test.",
                       f"Aturan sel kecil, langkah 1: tidak ada angka yang disembunyikan. Kategori digabung sampai "
                       f"setiap sel mewakili minimal {mc} pasien: sel pengembangan, tiap kelasnya (referable dan tidak "
                       "referable), sel test (\"semua\" dikurangi pengembangan) dan sel \"semua\". Rentang usia, "
                       "derajat ICDR dan jumlah gambar digabung dengan tetangganya; kategori lain digabung dengan "
                       "kategori kecil lain atau dengan kategori terkecil. Label gabungan menyebut isinya "
                       "(`laki-laki atau tidak konsisten`, `kurang (0 atau 2)`); gabungan lebih dari "
                       f"{LISTED} kategori dipendekkan. `merged` menulis isi tiap gabungan.",
                       f"Aturan sel kecil, langkah 2: semua angka hitungan dibulatkan ke kelipatan {ROUND} terdekat, "
                       "masing-masing sendiri (sel, total kolom, jumlah pasien, jumlah gambar, baris per split), "
                       "supaya tidak ada angka kecil yang bisa dihitung balik dari selisih atau jumlah angka lain. "
                       "Karena itu jumlah baris bisa berbeda sedikit dari totalnya. Persentase dihitung dari angka "
                       "yang sudah dibulatkan.",
                       "Usia, jenis kelamin, ICDR dan referable dihitung per pasien dan per gambar dengan kategori "
                       f"gabungan yang sama. Pada tabel per gambar, sel dihitung dalam pasien: minimal {mc} pasien "
                       f"pemilik gambar di sel itu. `{MIXED}` adalah nilai per pasien: di tabel per gambar, gabungan "
                       "yang menyebutnya tidak berisi gambar dari kategori itu.",
                       "Versi total saja: kalau sebuah tabel tidak bisa diterbitkan dengan kolom per kelas (satu "
                       "kelas terlalu kecil, sehingga semua kategorinya harus digabung), tabel itu dicoba sekali "
                       "lagi tanpa kolom per kelas. Penggabungan lalu hanya memakai sel total, sel test dan sel "
                       f"\"semua\" (masing-masing minimal {mc} pasien). Selnya hanya berisi `n`, dan "
                       f"`note.classes` menulis \"{NO_CLASSES}\".",
                       "Bagian `all` memakai kategori bagian `dev`, digabung lebih jauh kalau sel test-nya kecil, jadi "
                       "kategorinya bisa lebih sedikit.",
                       f"Kalau versi total saja pun gagal (dengan semua kategori digabung masih ada sel di bawah {mc} "
                       "pasien, atau setelah penggabungan tinggal satu kategori), tabel (atau bagian) itu tidak diterbitkan dan "
                       "`note` menulis alasannya. Kategori teratas jumlah gambar per pasien selalu ditulis terbuka "
                       "(`≥ 2`), jadi laporan tidak menyebut jumlah gambar terbanyak. "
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
        # whole years, per patient (the median of the ages recorded on the patient's images), development data. No
        # smallest or largest age: each is the age of one person.
        "age_years": {"unit": "pasien", "median": int(round(ages.median()))} if len(ages) >= mc else None,
        "splits": split_rows(pat, df, classes, test_classes, mc),
    })


def _cell(c, key="n", pct="pct") -> str:
    return f"{c[key]} ({c[pct]:.1f}%)"


def _rows(title, t: dict) -> list[str]:
    """One table: a title row with its unit, one row per development category, then the "semua" categories that
    are not development categories (merged further)."""
    out = [f"| **{title}** (per {t['unit']}) | | | | |"]
    dev, every = t["dev"] or {}, t["all"] or {}
    out += [f"| *{PART[part]}: {why}* | | | | |" for part, why in t["note"].items()]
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
             "Tidak ada angka yang disembunyikan di laporan ini. Sebagai gantinya ada dua langkah:", "",
             f"1. **Kategori digabung** sampai setiap sel mewakili minimal {mc} pasien: jumlah di data pengembangan, "
             "tiap kelasnya (referable dan tidak referable), jumlah di split test (kolom \"Semua\" dikurangi kolom "
             "\"Total\") dan kolom \"Semua\" sendiri.",
             f"2. **Semua angka hitungan dibulatkan ke kelipatan {ROUND} terdekat**, supaya tidak ada angka kecil yang "
             "bisa dihitung balik dari selisih atau jumlah angka lain. Tiap angka dibulatkan sendiri, jadi jumlah "
             "baris bisa berbeda sedikit dari totalnya. Persentase dihitung dari angka yang sudah dibulatkan.", "",
             "Rincian langkah 1:", "",
             "- Rentang usia, derajat ICDR dan jumlah gambar per pasien digabung dengan tetangganya (misalnya `< 50` "
             "dan `50–64` menjadi `< 65`). Kategori lain digabung dengan kategori kecil lain atau dengan kategori "
             "terkecil.",
             "- Label gabungan menyebut isinya, misalnya `laki-laki atau tidak konsisten` atau `kurang (0 atau 2)`. "
             f"Gabungan lebih dari {LISTED} kategori dipendekkan (`A atau 3 kategori lain`). Isi lengkap tiap gabungan "
             "ada di \"Isi kategori gabungan\".",
             "- Tabel per gambar memakai kategori gabungan yang sama dengan tabel per pasien, dan tiap selnya berasal "
             f"dari minimal {mc} pasien.",
             "- Kolom \"Semua\" memakai kategori kolom \"Total\", digabung lebih jauh kalau jumlah test-nya kecil.",
             "- Split `val_a` dan `val_b` ditulis sebagai satu baris `validasi` kalau salah satunya punya sel kecil.",
             "- **Versi total saja.** Kalau sebuah tabel tidak bisa diterbitkan dengan kolom per kelas (satu kelas "
             "terlalu kecil, sehingga semua kategorinya harus digabung), tabel itu dicoba sekali lagi tanpa kolom per "
             "kelas: penggabungan hanya memakai kolom \"Total\", jumlah test dan kolom \"Semua\". Kolom kelasnya "
             f"ditulis \"–\", dengan catatan \"{NO_CLASSES}\".",
             f"- Kalau versi itu pun gagal (dengan semua kategori digabung masih ada sel di bawah {mc} pasien, atau "
             "setelah penggabungan tinggal satu kategori), tabel itu tidak diterbitkan dan diganti satu kalimat.",
             "- Kategori teratas jumlah gambar per pasien selalu ditulis terbuka (misalnya `≥ 2`), jadi laporan "
             "tidak menyebut jumlah gambar terbanyak per pasien.", "", CHECKED, "", LIMIT, "",
             "## Catatan", "", *[f"- {n}" for n in h["notes"]], "",
             "## Tabel 1. Karakteristik data pengembangan (train + val_a + val_b)", "",
             f"Isi sel: jumlah, dibulatkan ke kelipatan {ROUND} (persen dari jumlah di kolom itu). Kolom \"Tidak referable\" dan \"Referable\" membagi "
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
              + (f"Median usia pasien di data pengembangan (dari usia yang tercatat pada gambar pasien itu): "
                 f"{a['median']} tahun (dibulatkan ke tahun). Usia terkecil dan terbesar tidak ditulis, karena "
                 "masing-masing adalah usia satu orang."
                 if a else "Median usia tidak diterbitkan (terlalu sedikit pasien)."), "",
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


def refuse_pinned(res: dict, out: Path):
    """Stops the command when the report gives away a count of 1 to 9 (pinned_small): alone, or together with the
    report of the other patient group when that one is in the folder next to `out` (the same name with the other
    group in front). Nothing is written, changed or deleted; the message names tables and categories, no numbers."""
    cohort = res["header"]["cohort"]
    sibling = out.parent / (OTHER_GROUP[cohort] + out.name[len(cohort):]) / "eda.json"
    found, with_other = pinned_small(res), False
    if not found and out.name.startswith(cohort) and sibling.exists():
        try:
            found, with_other = pinned_small(res, json.loads(sibling.read_text(encoding="utf-8"))), True
        except ValueError as err:
            raise SystemExit(f"eda.json dan eda.md TIDAK ditulis ke {out}: laporan kelompok pasien satunya ({sibling}) tidak cocok "
                             f"dengan laporan ini (pada: {err}), jadi bukan dari file label yang sama. Tidak ada file yang "
                             "ditulis, diubah atau dihapus. Pindahkan laporan lama itu atau hubungi Manager.") from None
    if found:
        raise SystemExit(
            f"eda.json dan eda.md TIDAK ditulis ke {out}: angka-angka yang akan terbit"
            + (f", bersama laporan kelompok pasien satunya ({sibling})," if with_other else "")
            + " hanya cocok dengan satu hitungan kecil (di bawah sepuluh) untuk:\n"
            + "\n".join(f"- {name}" for name in found)
            + "\nTidak ada file yang ditulis, diubah atau dihapus"
            + (f"; laporan kelompok pasien satunya tetap ada di {sibling.parent}" if with_other else "")
            + ". Jangan mengirim laporan EDA dulu, dan hubungi Manager dengan pesan ini.")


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
    refuse_pinned(res, out)  # stops before anything is written
    (out / "eda.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "eda.md").write_text(results_md(res), encoding="utf-8")
    print(f"eda.json / eda.md written to {out}")


if __name__ == "__main__":
    main()
