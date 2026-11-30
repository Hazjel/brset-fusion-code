"""EDA (eda.py, eda_literature.py, eda_figures.py): synthetic labels and the public literature CSV only."""
import hashlib
import itertools
import json
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib.colors
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from brset_fusion import eda, eda_figures, eda_literature
from brset_fusion.data import COLUMNS
from brset_fusion.run import main as run_main
from synth import make_labels

ROOT = Path(__file__).resolve().parents[1]
DEV = ("train", "val_a", "val_b")
QUALITY = ["focus", "illumination", "image_field", "artifacts"]
FOLDER = {"diabetes": "diabetes_icdr2_fm_full", "all": "all_icdr2_fm_full"}


def lock(rep: Path, *statuses):
    rep.mkdir(parents=True, exist_ok=True)
    (rep / eda.LOCK).write_text(json.dumps({"attempts": [
        {"attempt": k + 1, "status": s, "started_utc": "2026-11-22T14:00:00+00:00",
         **({"finished_utc": "2026-11-22T15:00:00+00:00"} if s != "started" else {})} for k, s in enumerate(statuses)]}))


def synthetic_run(tmp: Path, cohort="all", n=900, seed=1, labels=None):
    """Synthetic labels, the patient split of `cohort` and a completed holdout lock. Ages carry `.37`, so a single
    age that reached a report would be seen. Returns an object with run() = the EDA command, read() = its JSON."""
    tmp.mkdir(parents=True, exist_ok=True)
    labels = make_labels(n, seed=seed) if labels is None else labels.copy()
    labels.loc[labels["patient_age"] != "", "patient_age"] += ".37"
    labels.to_csv(tmp / "labels.csv", index=False)
    conf, preset = tmp / "config.yaml", tmp / "preset.yaml"
    conf.write_text(yaml.safe_dump({"paths": {"labels_csv": str(tmp / "labels.csv"), "run_dir": str(tmp / "runs" / "{tag}"),
                                              "reports_dir": str(tmp / "reports" / "{tag}")}}))
    preset.write_text(yaml.safe_dump({"cohort": cohort}))
    args = ["--config", str(conf), "--preset", str(preset)]
    run_main([*args, "--stage", "split"])
    rep = tmp / "reports" / f"{cohort}_icdr2"
    lock(rep, "completed")
    split = pd.read_csv(tmp / "runs" / f"{cohort}_icdr2" / "split.csv", dtype=str).set_index("patient_id")["split"]
    return type("Run", (), dict(tmp=tmp, rep=rep, labels=labels, split=split, cohort=cohort,
                                run=staticmethod(lambda: eda.main(args)),
                                read=staticmethod(lambda: json.loads((rep / "eda.json").read_text(encoding="utf-8")))))


def write_synthetic_eda(root: Path, tmp: Path):
    """reports/<run>/eda.json for both patient groups below `root`, made from synthetic labels (for the notebook and
    figure tests). Only the JSON is copied."""
    for cohort, folder in FOLDER.items():
        r = synthetic_run(tmp / f"eda-{cohort}", cohort)
        r.run()
        (root / "reports" / folder).mkdir(parents=True, exist_ok=True)
        shutil.copy(r.rep / "eda.json", root / "reports" / folder)


def manual(r) -> pd.DataFrame:
    """The label rows of the patient group, with split, grade and class: counted here with pandas only."""
    raw = pd.read_csv(r.tmp / "labels.csv", dtype=str, keep_default_na=False)
    if r.cohort == "diabetes":
        raw = raw[raw["diabetes"] == "yes"]
    age = pd.to_numeric(raw["patient_age"].replace("", np.nan))
    return raw.assign(
        split=raw["patient_id"].map(r.split), g=raw["DR_ICDR"].astype(int), y=raw["DR_ICDR"].astype(int) >= 2, age=age,
        usia=np.select([age.isna(), age < 50, age < 65], ["kosong", "< 50", "50–64"], "≥ 65"),
        kelamin=raw["patient_sex"].map({"2": "perempuan", "1": "laki-laki"}),
        mata=raw["exam_eye"].map({"1": "kanan", "2": "kiri"}),
        any_bad=np.where((raw[QUALITY] != "1").any(axis=1), "ya", "tidak"),
        **{f"q_{c}": raw[c] + np.where(raw[c] == "1", " (memadai)", " (kurang)") for c in QUALITY})


def uniform(n_patients, per_patient, referable, seed=7) -> pd.DataFrame:
    """Made-up labels with exactly `per_patient` images for every patient (eyes 1, 2, 1, ...) and the first
    `referable` patients referable on every image; the other columns as tests/synth.py draws them."""
    base = make_labels(n_patients, seed=seed).drop_duplicates("patient_id").reset_index(drop=True)
    rows = pd.concat([base.assign(exam_eye=str(1 + j % 2), image_id=[f"img{j}{p:05d}" for p in range(len(base))])
                      for j in range(per_patient)], ignore_index=True)
    grade = np.where(rows["patient_id"].isin(base["patient_id"][:referable]), "2", "0")
    return rows.assign(DR_ICDR=grade, DR_SDRG=grade, diabetic_retinopathy=(grade != "0").astype(int).astype(str))


def pct(n, total):
    return round(100 * n / total, 1)


def r5(n) -> int:
    """A count as the report prints it: the nearest multiple of 5."""
    return 5 * ((int(n) + 2) // 5)


def originals(printed: int) -> range:
    """Every true count that the report would print as `printed` (no printed count is under 10)."""
    return range(max(10, printed - 2), printed + 3)


def possible(of, *printed, valid=lambda *v: True) -> set:
    """Every value of `of(true counts)` that fits the printed counts: what a reader can say about a number that
    follows from several printed ones."""
    return {of(*v) for v in itertools.product(*map(originals, printed)) if valid(*v)}


def members(t: dict, part: str, label: str) -> list:
    """The categories of one printed row: itself, or what was merged into it."""
    return t["merged"].get(part, {}).get(label, [label])


def same(t: dict, unit, cat: pd.Series, dev: pd.Series, y: pd.Series | None):
    """Both parts of table `t` equal the counts made here, for the (merged) categories the table prints: the rows
    are a partition of the categories in use; every count is the manual one rounded to a multiple of 5, each on its
    own; every percentage is computed from the rounded counts."""
    cat = cat.astype(str)
    assert t["unit"] == unit and t["dev"] and t["all"] and set(t["note"]) <= {"classes"}
    for part, scope in (("dev", dev), ("all", pd.Series(True, cat.index))):
        groups = {label: members(t, part, label) for label in t[part]}
        flat = [m for g in groups.values() for m in g]
        assert len(flat) == len(set(flat)) and set(cat[scope]) <= set(flat), (part, flat)
        classes = part == "dev" and y is not None and "classes" not in t["note"]
        total = {"n": r5(scope.sum()), **({"n_ref": r5((scope & y).sum()), "n_nonref": r5((scope & ~y).sum())} if classes else {})}
        assert t["total"][part] == total, part
        for label, c in t[part].items():
            m = cat.isin(groups[label]) & scope
            want = {"n": r5(m.sum())}
            want["pct"] = pct(want["n"], total["n"])
            if classes:
                ref, non = r5((m & y).sum()), r5((m & ~y).sum())
                want.update(n_ref=ref, pct_ref=pct(ref, total["n_ref"]), n_nonref=non, pct_nonref=pct(non, total["n_nonref"]),
                            ref_rate=pct(ref, want["n"]))
            assert c == want, (part, label)


def per_patient(d: pd.DataFrame, col: str) -> pd.Series:
    """A patient's value: the one value recorded on their images, `kosong` if none, `tidak konsisten` if several."""
    def one(v):
        v = set(v) - {"kosong"}
        return "kosong" if not v else v.pop() if len(v) == 1 else "tidak konsisten"
    return d.groupby("patient_id")[col].agg(one)


def patient_frame(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("patient_id")
    return pd.DataFrame({"n": g.size(), "y": g["y"].max(), "g": g["g"].max(), "eyes": g["exam_eye"].nunique(),
                         "split": g["split"].first(), "usia": per_patient(d, "usia"), "kelamin": per_patient(d, "kelamin"),
                         "age": g["age"].median()})


def image_columns(d: pd.DataFrame) -> dict:
    """(section, table) -> the category of every image, as counted here."""
    return {("images", "ICDR"): d["g"], ("images", "referable"): d["y"].map({True: "referable", False: "tidak referable"}),
            ("images", "usia"): d["usia"], ("images", "jenis kelamin"): d["kelamin"], ("images", "kamera"): d["camera"],
            ("images", "mata"): d["mata"], **{("quality", c): d[f"q_{c}"] for c in QUALITY},
            ("quality", "minimal satu label kurang"): d["any_bad"],
            ("missing", "diabetes_time"): pd.Series(np.where(d["diabetes_time"] == "", "kosong", "terisi"), d.index),
            ("missing", "insulin_use"): pd.Series(np.where(d["insulin_use"] == "", "kosong", "terisi"), d.index)}


def counted(r):
    """The report, the label rows as counted here (sex left empty is `kosong`), and the patients."""
    d = manual(r)
    d["kelamin"] = d["kelamin"].fillna("kosong")
    return r.read(), d, patient_frame(d)


def checked(r):
    """The same, after the two checks every report must pass."""
    res, d, p = counted(r)
    check_report(res)
    patients_behind_image_cells(res, d)
    return res, d, p


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    r = synthetic_run(tmp_path_factory.mktemp("eda"))
    r.run()
    return r


def test_counts_equal_manual_counts(run):
    res, d, p = checked(run)
    dev, pdev, pat = d["split"].isin(DEV), p["split"].isin(DEV), res["patients"]
    assert res["header"]["cohort"] == "all" and res["header"]["target"] == "DR_ICDR >= 2" and res["header"]["min_cell"] == 10
    assert res["header"]["class_columns"] is True
    # the numbers of images and patients: rounded like every other count
    assert res["counts"] == {"images": {"dev": r5(dev.sum()), "all": r5(len(d))}, "patients": {"dev": r5(pdev.sum()), "all": r5(len(p))}}
    assert dev.sum() % 5 and len(d) % 5  # the true numbers are no multiples of 5 here, so rounding is seen

    # per image: ICDR, referable, age band, sex, camera, eye, quality, missing data
    for (section, name), cat in image_columns(d).items():
        same(res[section][name], "gambar", cat, dev, None if name in ("ICDR", "referable") else d["y"])
    # per patient: a patient is referable when any image is
    same(pat["gambar per pasien"], "pasien", p["n"].map(lambda k: str(k) if k <= 2 else "3 atau lebih"), pdev, p["y"])
    # the top of that scale is always open-ended, merged or not: the report does not say what the largest number is
    assert list(pat["gambar per pasien"]["dev"]) == list(pat["gambar per pasien"]["all"]) == ["1", "2", "≥ 3"]
    assert pat["gambar per pasien"]["merged"] == {"dev": {"≥ 3": ["3 atau lebih"]}, "all": {"≥ 3": ["3 atau lebih"]}}
    same(pat["kedua mata difoto"], "pasien", p["eyes"].map({2: "ya", 1: "tidak"}), pdev, p["y"])
    same(pat["referable"], "pasien", p["y"].map({True: "referable", False: "tidak referable"}), pdev, None)
    same(pat["ICDR tertinggi"], "pasien", p["g"], pdev, None)
    same(pat["jenis kelamin"], "pasien", p["kelamin"], pdev, p["y"])
    same(pat["usia"], "pasien", p["usia"], pdev, p["y"])
    # the median age per patient, in whole years; no smallest or largest age (each is one person's age)
    assert res["age_years"] == {"unit": "pasien", "median": round(p.loc[pdev, "age"].dropna().median())}

    # what was merged, and nothing else. Fewer than 10 development patients have no age on any image: they are
    # merged with the smallest age band, and the table per image uses the same merged category.
    assert (p["usia"][pdev] == "kosong").sum() < 10 and p["usia"][pdev].value_counts().drop("kosong").idxmin() == "50–64"
    age = {"50–64 atau kosong": ["50–64", "kosong"]}
    assert pat["usia"]["merged"] == res["images"]["usia"]["merged"] == {"dev": age, "all": age}
    assert list(pat["usia"]["dev"]) == list(res["images"]["usia"]["dev"]) == ["< 50", "50–64 atau kosong", "≥ 65"]
    # ICDR 4 has fewer than 10 test patients: in "semua" it is merged with grade 3, inside the referable grades
    assert d.loc[~dev & (d["g"] == 4), "patient_id"].nunique() < 10
    for t in (res["images"]["ICDR"], pat["ICDR tertinggi"]):
        assert t["merged"] == {"dev": {}, "all": {"3–4": ["3", "4"]}} and list(t["dev"]) == list("01234")
        assert list(t["all"]) == ["0", "1", "2", "3–4"]
    others = {**pat, **res["images"], **res["quality"], **res["missing"]}
    assert all(t["merged"] == {"dev": {}, "all": {}} for k, t in others.items()
               if k not in ("usia", "ICDR", "ICDR tertinggi", "gambar per pasien"))

    # per split, the test split included
    assert list(res["splits"]) == ["train", "val_a", "val_b", "test"]
    for s, v in res["splits"].items():
        m, pm = d["split"] == s, p["split"] == s
        n, np_, ref, pref = r5(m.sum()), r5(pm.sum()), r5(d["y"][m].sum()), r5(p["y"][pm].sum())
        assert v == {"images": n, "patients": np_, "referable_images": ref, "pct_referable_images": pct(ref, n),
                     "referable_patients": pref, "pct_referable_patients": pct(pref, np_)}
    md = (run.rep / "eda.md").read_text(encoding="utf-8")
    assert md.count("(per pasien)") == 5 and md.count("(per gambar)") == 12  # every table names its unit
    assert "## Aturan sel kecil" in md and "- usia (per pasien, pengembangan): `50–64 atau kosong` = 50–64, kosong" in md
    assert "Semua angka hitungan dibulatkan ke kelipatan 5 terdekat" in md and "jumlah baris bisa berbeda sedikit dari totalnya" in md
    assert "terkecil dan terbesar tidak ditulis" in md
    assert "tidak menjamin mutlak terhadap semua kombinasi" in md and "selalu ditulis terbuka" in md


def test_the_patient_group_filter_of_the_pipeline_is_used(tmp_path):
    r = synthetic_run(tmp_path, "diabetes")
    r.run()
    res, d, p = checked(r)
    assert res["header"]["cohort"] == "diabetes" and 0 < len(d) < len(r.labels)
    assert res["counts"]["images"]["all"] == r5(len(d)) and res["counts"]["patients"]["all"] == r5(len(p))
    assert [v["images"] for v in res["splits"].values()] == [r5((d["split"] == s).sum()) for s in ("train", "val_a", "val_b", "test")]


def test_patient_demographics_that_differ_between_images_are_named(tmp_path):
    """Sex and age band per patient come from the patient's images: a recorded value wins over a missing one, and
    images that disagree make the patient `tidak konsisten` instead of counting them in some band."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    first = raw.groupby("patient_id").cumcount() == 0
    two = raw["patient_id"].map(raw.groupby("patient_id").size()) >= 2
    pats = raw.loc[two, "patient_id"].unique()
    a, b, c = pats[:120], pats[120:240], pats[240:270]
    raw.loc[first & raw["patient_id"].isin(a), "patient_sex"] = raw["patient_sex"].map({"1": "2", "2": "1"})  # disagree
    raw.loc[first & raw["patient_id"].isin(b), "patient_age"] = "20.37"   # one image under 50,
    raw.loc[~first & raw["patient_id"].isin(b), "patient_age"] = "80.37"  # the others 65 or more
    raw.loc[first & raw["patient_id"].isin(c), ["patient_age", "patient_sex"]] = ""  # one image without the values
    raw.loc[~first & raw["patient_id"].isin(c), ["patient_age", "patient_sex"]] = ["55.37", "2"]
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    pdev = p["split"].isin(DEV)
    assert (p["kelamin"] == "tidak konsisten").sum() == 120 and (p["usia"] == "tidak konsisten").sum() == 120
    assert set(p.loc[c, "usia"]) == {"50–64"} and set(p.loc[c, "kelamin"]) == {"perempuan"}  # the recorded value
    for name, col in (("usia", "usia"), ("jenis kelamin", "kelamin")):
        t = res["patients"][name]
        same(t, "pasien", p[col], pdev, p["y"])
        # the table per image has no such images: its rows are rows of the table per patient
        assert "tidak konsisten" not in res["images"][name]["dev"] and set(res["images"][name]["dev"]) <= set(t["dev"])
        # the patients whose images disagree are a row of their own, or part of a merged row that names them; `same`
        # above has checked that row against the count made here
        row = [k for k in t["dev"] if "tidak konsisten" in members(t, "dev", k)]
        assert len(row) == 1 and t["dev"][row[0]]["n"] == r5((pdev & p[col].isin(members(t, "dev", row[0]))).sum()) >= 90
    # fewer than 10 patients have no age at all: they are pooled with the patients whose images disagree
    assert (pdev & (p["usia"] == "kosong")).sum() < 10
    assert res["patients"]["usia"]["merged"]["dev"] == {"kosong atau tidak konsisten": ["kosong", "tidak konsisten"]}
    assert any("tidak konsisten" in note for note in res["header"]["notes"])


# ---- step 1 of the small-cell rule: categories are merged, nothing is hidden ----

def counts(table: dict):
    """cells / weight for eda.merge_groups from {category: count, or the counts of its cells}."""
    def cells(group):
        return [int(sum(col)) for col in zip(*(np.atleast_1d(table[c]) for c in group))]
    return cells, lambda group: cells(group)[0]


def test_merge_groups():
    def merged(table, **kw):
        return eda.merge_groups(list(table), *counts(table), 10, **kw)

    assert merged({"a": 50, "b": 12, "c": 30}) == [["a"], ["b"], ["c"]]  # nothing small: nothing merged
    # a scale: a small step goes to its smaller neighbour
    assert merged({"a": 50, "b": 5, "c": 30}, ordered="abc") == [["a"], ["b", "c"]]
    assert merged({"a": 20, "b": 5, "c": 30}, ordered="abc") == [["a", "b"], ["c"]]
    assert merged({"a": 3, "b": 4, "c": 30}, ordered="abc") == [["a", "b", "c"]]
    # blocks of a scale (ICDR below / from the threshold): the neighbour inside the block, though grade 2 is smaller
    grades = {"0": 500, "1": 5, "2": 12, "3": 50, "4": 30}
    assert merged(grades, ordered="01234", blocks=["01", "234"]) == [["0", "1"], ["2"], ["3"], ["4"]]
    assert merged(grades, ordered="01234") == [["0"], ["1", "2"], ["3"], ["4"]]
    assert merged({"0": 500, "1": 12, "2": 2, "3": 5, "4": 1}, ordered="01234", blocks=["01", "234"]) == [["0"], ["1", "2", "3", "4"]]  # a block too small
    # no scale: small categories are pooled; the pool takes the smallest other category while it is too small
    assert merged({"x": 100, "y": 4, "z": 6, "w": 50}) == [["x"], ["y", "z"], ["w"]]
    assert merged({"x": 100, "y": 3, "z": 2, "w": 50}) == [["x"], ["y", "z", "w"]]
    assert merged({"x": 100, "y": 3, "z": 60, "w": 50, "v": 4}) == [["x"], ["y", "w", "v"], ["z"]]  # one pool, not two
    # several numbers per group (the cell and its two classes): each of them counts
    assert merged({"x": [100, 60, 40], "y": [30, 26, 4], "z": [50, 20, 30]}) == [["x"], ["y", "z"]]
    # a scale with loose categories next to it (age bands and `kosong`): the loose one has only the scale to go to
    assert merged({"< 50": 40, "50–64": 30, "≥ 65": 35, "kosong": 3}, ordered=["< 50", "50–64", "≥ 65"]) == [
        ["< 50"], ["50–64", "kosong"], ["≥ 65"]]
    # everything merged and still small: no table
    assert merged({"a": 3, "b": 4}) is None and merged({"a": 3, "b": 4}, ordered="ab") is None and merged({"a": 9}) is None
    # starting from groups that exist already (the "semua" categories start from the development ones)
    assert eda.merge_groups(list("abcd"), *counts({"a": 50, "b": 5, "c": 30, "d": 2}), 10, ordered="abcd",
                            start=[["a"], ["b", "c"], ["d"]]) == [["a"], ["b", "c", "d"]]


def view(dev: dict, test: dict, ref: dict | None = None, per_patient=1) -> dict:
    """A view for eda.tables from made-up units: `dev[c]` development patients of category c with `per_patient`
    units each, `ref[c]` of them referable, `test[c]` test patients."""
    cat = [c for part in (dev, test) for c, n in part.items() for _ in range(n * per_patient)]
    y = None if ref is None else np.array([int(k < ref[c] * per_patient) for c, n in dev.items() for k in range(n * per_patient)]
                                          + [0] * sum(test.values()) * per_patient)
    return {"pid": np.arange(len(cat)) // per_patient, "cat": np.array(cat, dtype=object),
            "dev": np.arange(len(cat)) < sum(dev.values()) * per_patient, "y": y}


def cells(t: dict, part: str, key: str = "n") -> list:
    return [c[key] for c in t[part].values()]


def test_tables_merge_small_cells_instead_of_hiding_them():
    """eda.tables gives the exact counts of the merged categories; `rounded` rounds them on the way out."""
    # a small category is merged with another one: both are counted, as one row
    t = eda.tables("kamera", {"gambar": view({"a": 50, "b": 5, "c": 30}, {"a": 20, "b": 20, "c": 20})}, 10)["gambar"]
    assert t["dev"] == {"a": {"n": 50}, "b atau c": {"n": 35}} and t["total"] == {"dev": {"n": 85}, "all": {"n": 145}}
    assert t["merged"] == {"dev": {"b atau c": ["b", "c"]}, "all": {"b atau c": ["b", "c"]}} and cells(t, "all") == [70, 75]
    # two categories and one small: one category would be left, and a part with one category is not printed
    made = {"gambar": view({"a": 50, "b": 5}, {"a": 20, "b": 20})}
    t = eda.tables("mata", made, 10)["gambar"]
    assert t["dev"] is None and t["all"] is None and t["note"] == {"dev": eda.ONE_ROW, "all": eda.ONE_ROW} and t["total"] == {}
    assert eda.ONE_ROW == "tidak diterbitkan: setelah penggabungan tinggal satu kategori"
    t = eda.tables("jumlah", made, 10, one_row=True)["gambar"]  # the totals are one row by nature
    assert t["dev"] == {"a atau b": {"n": 55}} and t["all"] == {"a atau b": {"n": 95}} and not t["note"]
    one = eda.tables("kamera", {"gambar": view({"a": 50}, {"a": 20})}, 10)["gambar"]  # one category from the start
    assert one["dev"] is None and one["note"]["dev"] == eda.ONE_ROW
    # the two classes of a cell count as well: 4 referable in b
    made = view({"a": 100, "b": 100, "c": 90}, {"a": 30, "b": 30, "c": 30}, {"a": 40, "b": 4, "c": 50})
    t = eda.tables("kamera", {"gambar": made}, 10)["gambar"]
    assert t["dev"] == {"a": {"n": 100, "n_ref": 40, "n_nonref": 60}, "b atau c": {"n": 190, "n_ref": 54, "n_nonref": 136}}
    assert t["total"]["dev"] == {"n": 290, "n_ref": 94, "n_nonref": 196}
    # the test cell ("semua" minus development) counts for the "semua" categories: 3 test patients in b. The
    # development part keeps its three rows; "semua" merges b with the smallest other category
    t = eda.tables("kamera", {"gambar": view({"a": 100, "b": 100, "c": 90}, {"a": 50, "b": 3, "c": 40})}, 10)["gambar"]
    assert cells(t, "dev") == [100, 100, 90] and t["all"] == {"a": {"n": 150}, "b atau c": {"n": 233}}
    assert t["merged"] == {"dev": {}, "all": {"b atau c": ["b", "c"]}}
    # a cell counts patients: 12 images of 6 patients are a small cell, 12 images of 12 patients are not
    assert eda.tables("kamera", {"gambar": view({"a": 50, "b": 6}, {"a": 20, "b": 20}, per_patient=2)}, 10)["gambar"]["dev"] is None
    assert list(eda.tables("kamera", {"gambar": view({"a": 50, "b": 12}, {"a": 20, "b": 20})}, 10)["gambar"]["dev"]) == ["a", "b"]
    # everything merged and still under 10 patients (the test split): that part is not printed, and says why
    t = eda.tables("kamera", {"gambar": view({"a": 50, "b": 30}, {"a": 4, "b": 3})}, 10)["gambar"]
    assert cells(t, "dev") == [50, 30] and t["all"] is None and t["note"] == {"all": eda.NOT_PRINTED.format(n=10)}
    t = eda.tables("kamera", {"gambar": view({"a": 5, "b": 3}, {"a": 40, "b": 30})}, 10)["gambar"]
    assert t["dev"] is None and set(t["note"]) == {"dev", "all"}


def test_the_development_part_does_not_depend_on_the_test_rows():
    """Review rounds 1 and 3: the development part comes from the development units alone. A category that only the
    test split has, a small test count, or where the test units are does not change it."""
    def table(test):
        return eda.tables("kamera", {"gambar": view({"Canon": 175, "Nikon": 60}, test, {"Canon": 80, "Nikon": 20})}, 10)["gambar"]

    before = table({"Canon": 60, "Nikon": 30})
    assert cells(before, "dev") == [175, 60] and cells(before, "all") == [235, 90]
    new = table({"Canon": 30, "Nikon": 30, "Topcon": 30})
    assert new["dev"] == before["dev"] and new["merged"]["dev"] == {} and new["total"]["dev"] == before["total"]["dev"]
    # Topcon has no development patient: "semua" minus development is a number per "semua" category, so it is
    # merged with the smallest category
    assert new["all"] == {"Canon": {"n": 205}, "Nikon atau Topcon": {"n": 120}}
    assert new["merged"]["all"] == {"Nikon atau Topcon": ["Nikon", "Topcon"]}
    small = table({"Canon": 55, "Nikon": 4})
    assert small["dev"] == before["dev"] and small["all"] is None and small["note"] == {"all": eda.ONE_ROW}

    # round 3: which neighbour a small development category joins is decided by development counts. 70 / 8 / 92
    # development patients: 8 joins the band of 70, wherever the 30 test patients are.
    def ages(test):
        return eda.tables("usia", {"pasien": view({"< 50": 70, "50–64": 8, "≥ 65": 92}, test, {"< 50": 42, "50–64": 5, "≥ 65": 55})},
                          10, ordered=eda.BANDS, order=eda.BANDS)["pasien"]

    young, old = ages({"< 50": 30}), ages({"≥ 65": 30})
    assert young["dev"] == old["dev"] == {"< 65": {"n": 78, "n_ref": 47, "n_nonref": 31}, "≥ 65": {"n": 92, "n_ref": 55, "n_nonref": 37}}
    assert young["merged"]["dev"] == old["merged"]["dev"] == {"< 65": ["< 50", "50–64"]}
    assert young["all"] is None and old["all"] is None  # "semua" has its own, coarser categories: one here, so not printed


def test_ages_of_test_patients_change_nothing_in_the_development_part(tmp_path):
    """Review round 3 (major), through the command: 70 / 8 / 92 development patients in the three age bands. With
    all 30 test patients under 50, and then all of them 65 or older, the development part of the whole report is
    the same."""
    labels = uniform(200, 1, 120)
    r = synthetic_run(tmp_path, labels=labels)
    split, grade = labels["patient_id"].map(r.split), labels["DR_ICDR"]
    ref, non = (labels.loc[split.isin(DEV) & (grade == g), "patient_id"] for g in ("2", "0"))
    age = pd.Series("70.37", labels.index)
    age[labels["patient_id"].isin([*ref[:42], *non[:28]])] = "30.37"   # 70 under 50
    age[labels["patient_id"].isin([*ref[42:47], *non[28:31]])] = "55.37"  # 8 from 50 to 64
    test = split == "test"
    reports = []
    for test_age in ("30.37", "70.37"):
        labels.assign(patient_age=age.where(~test, test_age)).to_csv(tmp_path / "labels.csv", index=False)
        r.run()
        reports.append(checked(r)[0])
    young, old = reports
    assert strip_test(young) == strip_test(old)
    for key in ("patients", "images"):
        assert list(young[key]["usia"]["dev"]) == ["< 65", "≥ 65"] and cells(young[key]["usia"], "dev") == [80, 90]  # 78 and 92
        assert young[key]["usia"]["merged"]["dev"] == {"< 65": ["< 50", "50–64"]}


# ---- step 2: every count is rounded to a multiple of 5 on the way out ----

def test_every_count_is_rounded_on_its_own_and_percentages_use_the_rounded_counts():
    assert [eda._round(n) for n in (10, 11, 12, 13, 14, 15, 102, 103, 766, 1838)] == [10, 10, 10, 15, 15, 15, 100, 105, 765, 1840]
    exact = eda.tables("kamera", {"gambar": view({"a": 103, "b": 102, "c": 28}, {"a": 31, "b": 32, "c": 33},
                                               {"a": 41, "b": 42, "c": 11})}, 10)["gambar"]
    assert cells(exact, "dev") == [103, 102, 28] and exact["total"]["dev"] == {"n": 233, "n_ref": 94, "n_nonref": 139}
    res = eda.rounded({"patients": {}, "images": {"kamera": exact}, "quality": {}, "missing": {},
                       "counts": {"images": {"dev": 233, "all": 329}, "patients": {"dev": 233, "all": None}},
                       "splits": {"train": {"images": 766, "patients": 765, "referable_images": 103, "referable_patients": 102},
                                  "test": {"images": 96, "patients": 96}}})
    t = res["images"]["kamera"]
    assert t["total"] == {"dev": {"n": 235, "n_ref": 95, "n_nonref": 140}, "all": {"n": 330}}
    # rows are not made to add up: 41 + 42 + 11 = 94 referable print as 40 + 40 + 10 next to a total of 95
    assert t["dev"] == {
        "a": {"n": 105, "pct": pct(105, 235), "n_ref": 40, "pct_ref": pct(40, 95), "n_nonref": 60, "pct_nonref": pct(60, 140), "ref_rate": pct(40, 105)},
        "b": {"n": 100, "pct": pct(100, 235), "n_ref": 40, "pct_ref": pct(40, 95), "n_nonref": 60, "pct_nonref": pct(60, 140), "ref_rate": pct(40, 100)},
        "c": {"n": 30, "pct": pct(30, 235), "n_ref": 10, "pct_ref": pct(10, 95), "n_nonref": 15, "pct_nonref": pct(15, 140), "ref_rate": pct(10, 30)}}
    assert sum(c["n_ref"] for c in t["dev"].values()) == 90 != t["total"]["dev"]["n_ref"]
    assert t["all"] == {"a": {"n": 135, "pct": pct(135, 330)}, "b": {"n": 135, "pct": pct(135, 330)}, "c": {"n": 60, "pct": pct(60, 330)}}
    assert res["counts"] == {"images": {"dev": 235, "all": 330}, "patients": {"dev": 235, "all": None}}
    assert res["splits"] == {"train": {"images": 765, "patients": 765, "referable_images": 105, "pct_referable_images": pct(105, 765),
                                       "referable_patients": 100, "pct_referable_patients": pct(100, 765)},
                             "test": {"images": 95, "patients": 95}}


# ---- the reproductions of the reviews and of QA: what follows from the printed numbers is not exact any more ----

def test_patients_by_number_of_images_cannot_be_solved_from_the_totals(tmp_path):
    """Review round 1 (blocker): 5 development patients with one image and the others with two, none with more.
    2 x patients - images gave the 5. The small category is merged, and the two totals are rounded."""
    r = synthetic_run(tmp_path)
    raw = r.labels[r.labels.groupby("patient_id").cumcount() < 2]
    size, split = raw["patient_id"].map(raw.groupby("patient_id").size()), raw["patient_id"].map(r.split)
    single_dev = raw.loc[(size == 1) & split.isin(DEV), "patient_id"]
    raw = raw[(size == 2) | raw["patient_id"].isin(single_dev[:5]) | ((size == 1) & (split == "test"))]
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    pdev = p["split"].isin(DEV)
    patients, images = int(pdev.sum()), int(d["split"].isin(DEV).sum())
    assert (p.loc[pdev, "n"] == 1).sum() == 5 == 2 * patients - images and p["n"].max() == 2
    # the 5 are merged with the patients with two images; that is the top of the scale and the only row, so the
    # table is not printed, and the 5 patients with one eye are not either
    for name in ("gambar per pasien", "kedua mata difoto"):
        assert res["patients"][name]["dev"] is None and res["patients"][name]["note"]["dev"] == eda.ONE_ROW
    single = possible(lambda pat, img: 2 * pat - img, res["counts"]["patients"]["dev"], res["counts"]["images"]["dev"])
    assert 5 in single and len(single) > 1  # 2 x patients - images fits several numbers of single-image patients


def test_two_validation_splits_of_nine_are_one_row(tmp_path):
    """Review round 2 (blocker 1): 200 patients with one image, 120 referable. val_a and val_b have 9 referable
    patients each; hidden as `<10` they still added up to the published 102 - 84 = 18, which only (9, 9) gives. They
    are one row `validasi` now."""
    r = synthetic_run(tmp_path, labels=uniform(200, 1, 120))
    r.run()
    res, d, p = checked(r)
    ref, size = p.groupby("split")["y"].sum(), p.groupby("split").size()
    assert (ref["train"], ref["val_a"], ref["val_b"], ref["test"]) == (84, 9, 9, 18) and list(size[["val_a", "val_b"]]) == [15, 15]
    s = res["splits"]
    assert list(s) == ["train", "validasi (val_a + val_b)", "test"]
    assert s["validasi (val_a + val_b)"] == {"images": 30, "patients": 30, "referable_images": 20, "pct_referable_images": pct(20, 30),
                                             "referable_patients": 20, "pct_referable_patients": pct(20, 30)}
    dev_ref = res["patients"]["referable"]["dev"]["referable"]["n"]
    assert (s["train"]["referable_patients"], dev_ref) == (85, 100)  # 84 and 102
    left = possible(lambda total, train: total - train, dev_ref, s["train"]["referable_patients"])
    assert 18 in left and len(left) > 1  # and neither validation split has a number of its own
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert "| validasi (val_a + val_b) | 30 | 30 | 20 (66.7%) | 20 (66.7%) |" in md and "val_a |" not in md


def test_an_age_band_of_nine_patients_with_two_images_each_is_merged_in_both_tables(tmp_path):
    """Review round 2 (blocker 2): every patient has two images, and 9 development patients are under 50. The table
    per image used to print 18 images under 50, which is 9 patients. The band is merged, and the table per image
    uses the merged band of the table per patient."""
    labels = uniform(200, 2, 120)
    r = synthetic_run(tmp_path, labels=labels)
    young = r.split.index[r.split.isin(DEV)][:9]
    labels["patient_age"] = np.where(labels["patient_id"].isin(young), "30.37", "70.37")
    labels.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    pdev = p["split"].isin(DEV)
    assert (p.loc[pdev, "usia"] == "< 50").sum() == 9 and (d.loc[d["split"].isin(DEV), "usia"] == "< 50").sum() == 18
    assert set(p["n"]) == {2} and set(p["usia"]) == {"< 50", "≥ 65"}
    for key, n in (("patients", 170), ("images", 340)):
        t = res[key]["usia"]  # one category would be left: the table is not printed, per patient and per image
        assert t["dev"] is None and t["note"]["dev"] == eda.ONE_ROW and res["counts"][key]["dev"] == n


def test_two_icdr_grades_of_nine_images_are_one_row(tmp_path):
    """QA round 2: only 9 development images of ICDR 2 and 9 of ICDR 3, the rest ICDR 0. Hidden as two `<10` cells
    they added up to the 18 referable images, which only (9, 9) gives. They are one row `2–3`."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    dev = raw["patient_id"].map(r.split).isin(DEV).to_numpy()
    first = (raw.groupby("patient_id").cumcount() == 0).to_numpy()
    pick = raw.index[dev & first]  # one image each of 18 development patients
    raw.loc[dev, ["DR_ICDR", "DR_SDRG"]] = "0"
    raw.loc[pick[:9], ["DR_ICDR", "DR_SDRG"]], raw.loc[pick[9:18], ["DR_ICDR", "DR_SDRG"]] = "2", "3"
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    assert d.loc[d["split"].isin(DEV), "g"].value_counts().to_dict() == {0: int(dev.sum()) - 18, 2: 9, 3: 9}
    t = res["images"]["ICDR"]
    assert list(t["dev"]) == ["0", "2–3"] and t["dev"]["2–3"]["n"] == 20 and t["merged"]["dev"] == {"2–3": ["2", "3"]}
    assert list(res["patients"]["ICDR tertinggi"]["dev"]) == ["0", "2–3"]  # the same merged grades per patient


def test_one_patient_with_two_images_is_not_given_away_by_the_totals(tmp_path):
    """QA round 2: 765 patients and 766 images said that exactly one patient has two images. Both totals are rounded
    now, each on its own: they print as 765 and 765, which fits 0 to 4 images beyond one per patient."""
    r = synthetic_run(tmp_path)
    one = r.labels[r.labels.groupby("patient_id").cumcount() == 0]
    dev = one["patient_id"].map(r.split).isin(DEV)
    extra = r.labels[(r.labels.groupby("patient_id").cumcount() == 1) & r.labels["patient_id"].isin(one.loc[dev, "patient_id"])].iloc[:1]
    pd.concat([one, extra]).to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    pdev = p["split"].isin(DEV)
    assert (int(pdev.sum()), int(d["split"].isin(DEV).sum())) == (765, 766) and (p.loc[pdev, "n"] == 2).sum() == 1
    assert res["counts"]["patients"]["dev"] == res["counts"]["images"]["dev"] == 765
    spare = possible(lambda img, pat: img - pat, 765, 765, valid=lambda img, pat: img >= pat)
    assert spare == {0, 1, 2, 3, 4}
    # the one patient with two images is no row of a table either: with one category left it is not printed
    assert res["patients"]["gambar per pasien"]["dev"] is None


def more_images(labels: pd.DataFrame, patients, **values) -> pd.DataFrame:
    """One more image (the other eye) for each of `patients`, with `values` in its columns."""
    new = labels.drop_duplicates("patient_id").set_index("patient_id").loc[list(patients)].reset_index()
    new = new.assign(image_id=[f"imgx{len(labels) + k:05d}" for k in range(len(new))], exam_eye="2", **values)
    return pd.concat([labels, new[labels.columns]], ignore_index=True)


def test_icdr_per_image_minus_per_patient_is_not_exact(tmp_path):
    """Review round 3 (blocker 1) and QA round 3: 102 development patients whose highest grade is ICDR 2, and 103
    images of ICDR 2. 103 - 102 = 1 said that exactly one patient has two such images. The two counts print as 105
    and 100."""
    labels = uniform(200, 1, 120)
    r = synthetic_run(tmp_path, labels=labels)
    split, grade = labels["patient_id"].map(r.split), labels["DR_ICDR"]
    dev_ref = labels.loc[split.isin(DEV) & (grade == "2"), "patient_id"]
    dev_non, test_non = (labels.loc[m & (grade == "0"), "patient_id"] for m in (split.isin(DEV), split == "test"))
    raw = more_images(labels, dev_ref[:1])  # a second ICDR 2 image for one patient
    raw = more_images(raw, [*dev_non[:10], *test_non[:10]])  # and a second ICDR 0 image for 10 + 10 others
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    dev, pdev = d["split"].isin(DEV), p["split"].isin(DEV)
    assert ((pdev & (p["g"] == 2)).sum(), (dev & (d["g"] == 2)).sum(), pdev.sum(), dev.sum()) == (102, 103, 170, 181)
    per_patient, per_image = res["patients"]["ICDR tertinggi"]["dev"]["2"]["n"], res["images"]["ICDR"]["dev"]["2"]["n"]
    assert (per_patient, per_image) == (100, 105)
    beyond = possible(lambda img, pat: img - pat, per_image, per_patient, valid=lambda img, pat: img >= pat)
    assert 1 in beyond and len(beyond) > 1 and beyond == set(range(1, 10))


def test_images_minus_patients_of_one_class_in_an_age_band_is_not_exact(tmp_path):
    """QA round 3: under 50, 20 referable patients and 21 referable images (40 patients and 61 images in all), so
    exactly one referable patient there has two referable images. The two counts print as 20 and 20."""
    labels = uniform(200, 1, 120)
    r = synthetic_run(tmp_path, labels=labels)
    split, grade = labels["patient_id"].map(r.split), labels["DR_ICDR"]
    ref, non = (labels.loc[split.isin(DEV) & (grade == g), "patient_id"] for g in ("2", "0"))
    young = [*ref[:20], *non[:20]]
    labels["patient_age"] = np.where(labels["patient_id"].isin(young), "30.37", "70.37")
    raw = more_images(more_images(labels, ref[:1]), non[:20])  # 1 more referable image, 20 more that are not
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    dev, pdev = d["split"].isin(DEV) & (d["usia"] == "< 50"), p["split"].isin(DEV) & (p["usia"] == "< 50")
    assert (pdev.sum(), dev.sum(), (pdev & p["y"]).sum(), (dev & d["y"]).sum()) == (40, 61, 20, 21)
    per_patient, per_image = res["patients"]["usia"]["dev"]["< 50"], res["images"]["usia"]["dev"]["< 50"]
    assert (per_patient["n"], per_image["n"], per_patient["n_ref"], per_image["n_ref"]) == (40, 60, 20, 20)
    beyond = possible(lambda img, pat: img - pat, per_image["n_ref"], per_patient["n_ref"], valid=lambda img, pat: img >= pat)
    assert 1 in beyond and len(beyond) > 1


def test_two_quality_labels_and_their_union_do_not_give_the_overlap(tmp_path):
    """Review round 3 (blocker 2): one image per patient; 40 development images with focus inadequate, 40 with
    illumination inadequate, 79 with at least one: 40 + 40 - 79 = 1 patient with both (and 20 + 20 - 39 = 1 among
    the referable). The three counts print as 40, 40 and 80."""
    labels = uniform(200, 1, 120)
    r = synthetic_run(tmp_path, labels=labels)
    split, grade = labels["patient_id"].map(r.split), labels["DR_ICDR"]
    ref, non = (labels.loc[split.isin(DEV) & (grade == g), "patient_id"] for g in ("2", "0"))
    test = labels.loc[split == "test", "patient_id"]
    labels[QUALITY] = "1"
    labels.loc[labels["patient_id"].isin([*ref[:20], *non[:20], *test[:10]]), "focus"] = "2"
    labels.loc[labels["patient_id"].isin([*ref[19:39], *non[20:40], *test[:10]]), "illumination"] = "2"  # ref[19] has both
    labels.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    dev = d["split"].isin(DEV)
    bad = {c: dev & (d[c] == "2") for c in ("focus", "illumination")}
    union = bad["focus"] | bad["illumination"]
    assert (bad["focus"].sum(), bad["illumination"].sum(), union.sum(), (bad["focus"] & bad["illumination"]).sum()) == (40, 40, 79, 1)
    assert ((bad["focus"] & d["y"]).sum(), (bad["illumination"] & d["y"]).sum(), (union & d["y"]).sum()) == (20, 20, 39)
    q = res["quality"]
    for key, exact in (("n", 1), ("n_ref", 1)):
        f, i, u = q["focus"]["dev"]["2 (kurang)"][key], q["illumination"]["dev"]["2 (kurang)"][key], q["minimal satu label kurang"]["dev"]["ya"][key]
        assert (f, i, u) == ((40, 40, 80) if key == "n" else (20, 20, 40))
        overlap = possible(lambda f, i, u: f + i - u, f, i, u, valid=lambda f, i, u: 0 <= f + i - u <= min(f, i) and u >= max(f, i))
        assert exact in overlap and len(overlap) > 1


def test_the_top_of_the_images_per_patient_scale_is_open_ended():
    """Owner decision after QA round 4: the highest category in use is written `≥ k`, merged or not, and listed up
    to the open end of the scale. A part never says what the largest number of images is."""
    def table(dev, test):
        return eda.tables("gambar per pasien", {"pasien": view(dev, test)}, 10, ordered=eda.IMAGES, order=eda.IMAGES, open_top=True)["pasien"]

    more = "3 atau lebih"
    t = table({"1": 50, "2": 85, more: 30}, {"1": 15, "2": 25, more: 12})
    assert t["dev"] == {"1": {"n": 50}, "2": {"n": 85}, "≥ 3": {"n": 30}} and t["merged"]["dev"] == {"≥ 3": [more]}
    t = table({"1": 50, "2": 85}, {"1": 15, "2": 25})  # nobody has three: "2" is the top, and it does not say so
    assert t["dev"] == {"1": {"n": 50}, "≥ 2": {"n": 85}} and t["merged"]["dev"] == {"≥ 2": ["2", more]}
    t = table({"1": 50, "2": 5, more: 30}, {"1": 15, "2": 25, more: 12})  # merged at the top
    assert t["dev"] == {"1": {"n": 50}, "≥ 2": {"n": 35}} and t["merged"]["dev"] == {"≥ 2": ["2", more]}
    t = table({"1": 5, "2": 85, more: 30}, {"1": 15, "2": 25, more: 12})  # merged below the top: closed, the top stays open
    assert t["dev"] == {"1 atau 2": {"n": 90}, "≥ 3": {"n": 30}}
    assert t["merged"]["dev"] == {"1 atau 2": ["1", "2"], "≥ 3": [more]}
    for dev in ({"1": 5, "2": 85}, {"2": 170}, {"1": 170}):  # one category left (`≥ 1`, `≥ 2`): not printed
        t = table(dev, {k: 30 for k in dev})
        assert t["dev"] is None and t["all"] is None and t["note"] == {"dev": eda.ONE_ROW, "all": eda.ONE_ROW}
    # a category that only the test split has is above the development top: "semua" is open-ended from the same k
    t = table({"1": 50, "2": 85}, {"1": 15, "2": 25, more: 12})
    assert list(t["dev"]) == ["1", "≥ 2"] and t["all"] == {"1": {"n": 65}, "≥ 2": {"n": 122}}


def old_images_table(res: dict, rows: dict) -> dict:
    """The report with an images-per-patient table as it was printed before: closed rows, one row allowed."""
    res = json.loads(json.dumps(res))
    t = res["patients"]["gambar per pasien"]
    t.update(dev={k: {"n": n, "pct": pct(n, res["counts"]["patients"]["dev"])} for k, n in rows.items()},
             total={**t["total"], "dev": {"n": res["counts"]["patients"]["dev"]}},
             merged={**t["merged"], "dev": {k: k.split(" atau ") for k in rows if " atau " in k}},
             note={k: v for k, v in t["note"].items() if k != "dev"})
    return res


def test_a_closed_top_category_with_two_rounded_totals_gave_one_single_image_patient(tmp_path):
    """QA round 4: 172 development patients with two images each but one, so 343 images. Printed: 170 patients, 345
    images, and one row `1 atau 2`. That row said that nobody has more than two images, so images <= 2 x patients:
    of 168-172 patients and 343-347 images only 172 and 343 fit, and 2 x 172 - 343 = 1 patient with one image.
    Now the top category is open-ended and a table with one category is not printed."""
    labels = uniform(203, 2, 120)
    r = synthetic_run(tmp_path, labels=labels)
    dev = r.split.index[r.split.isin(DEV)]
    drop = labels.index[(labels["patient_id"] == dev[0]) & (labels["exam_eye"] == "2")]
    labels.drop(drop).to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    pdev = p["split"].isin(DEV)
    assert (int(pdev.sum()), int(d["split"].isin(DEV).sum()), int((p.loc[pdev, "n"] == 1).sum())) == (172, 343, 1)
    assert (res["counts"]["patients"]["dev"], res["counts"]["images"]["dev"]) == (170, 345)
    t = res["patients"]["gambar per pasien"]
    assert t["dev"] is None and t["note"]["dev"] == eda.ONE_ROW and "1 atau 2" not in json.dumps(res, ensure_ascii=False)
    # the deduction, for the record: the row `1 atau 2` listed "1" and "2", so somebody has one image and nobody has
    # more than two. With that the printed totals fit one true pair only.
    assert possible(lambda pat, img: (pat, img, 2 * pat - img), 170, 345, valid=lambda pat, img: pat < img < 2 * pat) == {(172, 343, 1)}
    assert exact_small(170, 345, most=2, some_below=True) == 1
    # without that bound they fit many: 0 to 4 patients short of 345 images does not exist as a number any more
    assert len(possible(lambda pat, img: img - pat, 170, 345, valid=lambda pat, img: img >= pat)) > 1
    # check_report refuses the old table on the same numbers, and a closed top with two rows as well
    for rows in ({"1 atau 2": 170}, {"1": 15, "2": 155}):
        with pytest.raises(AssertionError):
            check_report(old_images_table(res, rows))
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert "| *data pengembangan: tidak diterbitkan: setelah penggabungan tinggal satu kategori* |" in md


def exact_small(patients: int, images: int, most: int, some_below=False):
    """With at most `most` images per patient, `most` x patients - images counts the images that are missing to that
    maximum (for most = 2: the patients with one image). some_below: the table also says that somebody has fewer
    than `most` images, so that count is at least 1. Returns the one value from 1 to 9 that fits the printed numbers
    of patients and images, or None when several values fit or the value is no small count."""
    fits = possible(lambda pat, img: most * pat - img, patients, images,
                    valid=lambda pat, img: pat <= img <= most * pat - some_below)
    return min(fits) if len(fits) == 1 and 1 <= min(fits) <= 9 else None


def test_exact_small_finds_a_small_count_that_rounded_totals_and_a_maximum_fix():
    assert exact_small(170, 345, 2, some_below=True) == 1    # 172 patients, 343 images
    assert exact_small(100, 205, 2, some_below=True) == 1    # 102 patients, 203 images
    assert exact_small(170, 345, 2) is None                  # without "somebody has one image": 0 or 1
    assert possible(lambda pat, img: 2 * pat - img, 170, 345, valid=lambda pat, img: pat <= img <= 2 * pat) == {0, 1}
    assert exact_small(170, 340, 2, True) is None and exact_small(765, 765, 2, True) is None  # several values fit
    assert exact_small(170, 345, 3, True) is None            # a higher maximum: many values fit
    assert exact_small(20, 45, 2, some_below=True) == 1      # per class or per row: 22 patients, 43 images


NO_CLASSES = "tidak dibagi per kelas karena satu kelas terlalu kecil"
RANGE = re.compile(r"\d–\d|< 65|≥ 50|semua rentang usia|≥ \d")  # a row named by the ends of a scale


def named_and_recorded(t: dict, part: str, name=""):
    """The rows of one part: no row is called `lainnya`. A row that is not in `merged` is one category under its own
    name. A row that is in `merged` holds two or more listed categories (or the open top of a scale), and its label
    is a range of a scale, or names every category it holds (`A atau B`, `kurang (0 atau 2)`), or is the first
    category and the number of the others when there are more than three. A label that both parts use stands for
    the same categories in both, so one printed row never mixes two different merged rows."""
    listed = t["merged"][part]
    for label in t[part]:
        assert "lainnya" not in label.split() and label != "semua kategori", (name, part, label)
        if label not in listed:
            assert " atau " not in label and not RANGE.fullmatch(label), (name, part, label, "a merged row that is not recorded")
            continue
        held = listed[label]
        assert len(held) == len(set(held)) and label not in held, (name, part, label)
        if RANGE.fullmatch(label):
            continue
        kinds = {m.rpartition(" (")[2] for m in held}
        plain = " atau ".join(held)
        if all(" (" in m for m in held) and len(kinds) == 1:  # quality values of one kind
            plain = f"{kinds.pop()[:-1]} ({' atau '.join(m.rpartition(' (')[0] for m in held)})"
        assert len(held) >= 2 and label == (f"{held[0]} atau {len(held) - 1} kategori lain" if len(held) > 3 else plain), (name, part, label)
        other = "all" if part == "dev" else "dev"
        if t[other] and label in t[other]:
            assert t["merged"][other].get(label) == held, (name, label, "one label, two contents")


def all_tables(res: dict) -> dict:
    return {**{("patients", k): t for k, t in res["patients"].items()}, **{("images", k): t for k, t in res["images"].items()},
            **{("quality", k): t for k, t in res["quality"].items()}, **{("missing", k): t for k, t in res["missing"].items()}}


def check_report(res: dict, mc=10):
    """What every report must be: no marker and no hidden cell; every count a multiple of 5 and at least mc (so no
    printed count is 1 to 9); every percentage computed from the printed counts; the rows of a part disjoint, and
    every development row inside one "semua" row; a merged row named by what it holds, never `lainnya`, and
    recorded in `merged` (named_and_recorded); class columns in every row of a development part or in none, and
    then with the note that says why; a variable counted per patient and per image with the same merged
    categories; no smallest or largest age; no part with one row; the top row of images per patient open-ended;
    and no count from 1 to 9 that the rounded numbers of patients and images fix together with a stated maximum of
    images per patient (in all, per class and per split row)."""
    text = json.dumps(res, ensure_ascii=False)
    assert "<10" not in text and "tersembunyi" not in text and "suppressed" not in text

    def count(v, where):
        assert type(v) is int and v % 5 == 0 and v >= mc, (where, v)
        return v

    for (section, name), t in all_tables(res).items():
        assert t["unit"] == ("pasien" if section == "patients" else "gambar")
        assert set(t["note"]) - {"classes"} == {p for p in ("dev", "all") if t[p] is None}, name
        if "classes" in t["note"]:  # total only: the note, and no class in any cell or in the total
            assert t["note"]["classes"] == NO_CLASSES and t["dev"] and set(t["total"]["dev"]) == {"n"}, name
        for part in ("dev", "all"):
            if t[part] is None:
                continue
            named_and_recorded(t, part, name)
            total = {k: count(v, (name, part, "total", k)) for k, v in t["total"][part].items()}
            for label, c in t[part].items():
                n = {k: count(c[k], (name, part, label, k)) for k in ("n", "n_ref", "n_nonref") if k in c}
                want = {**n, "pct": pct(n["n"], total["n"])}
                if "n_ref" in n:
                    want.update(pct_ref=pct(n["n_ref"], total["n_ref"]), pct_nonref=pct(n["n_nonref"], total["n_nonref"]),
                                ref_rate=pct(n["n_ref"], n["n"]))
                assert c == want and set(n) == set(total), (name, part, label)
            flat = [m for label in t[part] for m in members(t, part, label)]
            assert len(flat) == len(set(flat)), (name, part)
            assert len(t[part]) > 1, (name, part, "a part with one category is not printed")
        if t["dev"] and t["all"]:  # every development row lies in one "semua" row: "semua" is never finer
            assert sum(len([k for k in t["dev"] if set(members(t, "dev", k)) <= set(members(t, "all", label))])
                       for label in t["all"]) == len(t["dev"]), name
    for pname, iname in (("usia", "usia"), ("jenis kelamin", "jenis kelamin"), ("ICDR tertinggi", "ICDR"), ("referable", "referable")):
        tp, ti = res["patients"][pname], res["images"][iname]
        for part in ("dev", "all"):
            if tp[part] and ti[part]:
                gp, gi = ({frozenset(members(t, part, k)) for k in t[part]} for t in (tp, ti))
                assert all(a == b or not a & b for a in gp for b in gi), (pname, part)
    for key, v in res["counts"].items():
        assert v["dev"] is None or count(v["dev"], key) and (v["all"] is None or count(v["all"], key))
    # images per patient: what the table states as the largest number of images, per part. It must state none (the
    # top row open-ended); if it does, no small count may follow from it and the rounded patients / images.
    ipp, rows = res["patients"]["gambar per pasien"], res["splits"]
    for part in ("dev", "all"):
        if not ipp[part]:
            continue
        top = list(ipp[part])[-1]
        most = None if top.startswith("≥ ") else max(int(m.split()[0]) for m in members(ipp, part, top))
        below = len(ipp[part]) > 1 or len(members(ipp, part, top)) > 1  # the table lists a smaller number in use
        pairs = [(res["counts"]["patients"][part], res["counts"]["images"][part])]
        pairs += [(res["patients"]["referable"][part][c]["n"], res["images"]["referable"][part][c]["n"])
                  for c in ("referable", "tidak referable") if c in (res["patients"]["referable"][part] or {})
                  and c in (res["images"]["referable"][part] or {})]
        for label, v in rows.items():
            if (label == "test") == (part == "all"):  # the development rows with the development table
                pairs += [(v["patients"], v["images"])] + ([(v["referable_patients"], v["referable_images"])] if "referable_images" in v else [])
        if most is not None:
            for k, (patients, images) in enumerate(pairs):  # the table speaks of the whole part: the first pair
                assert exact_small(patients, images, most, some_below=below and k == 0) is None, (part, patients, images, most)
        assert most is None, (part, top, "the top row of images per patient must be open-ended")
    for label, v in res["splits"].items():
        assert set(v) in ({"images", "patients"}, {"images", "patients", "referable_images", "pct_referable_images",
                                                    "referable_patients", "pct_referable_patients"}), label
        for unit in ("images", "patients"):
            count(v[unit], (label, unit))
            if f"referable_{unit}" in v:
                assert v[f"pct_referable_{unit}"] == pct(count(v[f"referable_{unit}"], (label, unit, "referable")), v[unit])
    if "test" not in res["splits"]:
        assert all(v["all"] is None for v in res["counts"].values()) and all(t["all"] is None for t in all_tables(res).values())
    assert res["age_years"] is None or set(res["age_years"]) == {"unit", "median"}


def patients_behind_image_cells(res: dict, d: pd.DataFrame, mc=10):
    """With the label rows, step 1 of the rule before any rounding: every cell of a table per image comes from at
    least mc patients (the development cell, its two classes, and the test cell of every "semua" row)."""
    dev = d["split"].isin(DEV)
    for (section, name), cat in image_columns(d).items():
        t, cat = res[section][name], cat.astype(str)
        for label, c in (t["dev"] or {}).items():
            m = cat.isin(members(t, "dev", label)) & dev
            assert d.loc[m, "patient_id"].nunique() >= mc, (name, label)
            if "n_ref" in c:
                assert min(d.loc[m & d["y"], "patient_id"].nunique(), d.loc[m & ~d["y"], "patient_id"].nunique()) >= mc, (name, label)
        for label in t["all"] or {}:
            assert d.loc[cat.isin(members(t, "all", label)) & ~dev, "patient_id"].nunique() >= mc, (name, label)


def test_check_report_refuses_an_unrounded_count_a_small_cell_and_a_marker(run):
    """What check_report is for: a report that prints a count as it is, a count under 10, a marker (`<10`,
    `tersembunyi`), a percentage from other numbers or a single person's age is refused."""
    good = run.read()
    check_report(good)

    def broken(change):
        res = json.loads(json.dumps(good))
        change(res)
        with pytest.raises(AssertionError):
            check_report(res)

    nikon = lambda r, part="dev": r["images"]["kamera"][part]["NIKON NF5050"]  # noqa: E731
    broken(lambda r: nikon(r).update(n=nikon(r)["n"] + 1))                    # a count that is not rounded
    broken(lambda r: nikon(r).update(n_ref=nikon(r)["n_ref"] + 2))
    broken(lambda r: nikon(r, "all").update(n=nikon(r, "all")["n"] - 1))
    broken(lambda r: r["images"]["kamera"]["total"]["dev"].update(n=r["images"]["kamera"]["total"]["dev"]["n"] + 3))
    broken(lambda r: r["counts"]["images"].update(dev=r["counts"]["images"]["dev"] + 1))
    broken(lambda r: r["counts"]["patients"].update(all=r["counts"]["patients"]["all"] + 2))
    broken(lambda r: r["splits"]["val_a"].update(patients=r["splits"]["val_a"]["patients"] + 1))
    broken(lambda r: r["splits"]["test"].update(referable_images=r["splits"]["test"]["referable_images"] + 4))
    broken(lambda r: nikon(r).update(n=5, pct=pct(5, r["images"]["kamera"]["total"]["dev"]["n"])))   # a count of 1 to 9, rounded
    broken(lambda r: nikon(r).update(n="<10", pct=None))                       # the old markers
    broken(lambda r: nikon(r).update(n="tersembunyi", pct=None))
    broken(lambda r: nikon(r).update(pct=nikon(r)["pct"] + 0.1))               # a percentage that is not from the printed counts
    # a merged row that is called `lainnya`, one that is not recorded, and one whose label does not say what it holds
    rows, held = (lambda r: r["patients"]["usia"]["dev"]), (lambda r: r["patients"]["usia"]["merged"]["dev"])  # noqa: E731
    broken(lambda r: (rows(r).update(lainnya=rows(r).pop("50–64 atau kosong")), held(r).update(lainnya=held(r).pop("50–64 atau kosong"))))
    broken(lambda r: held(r).pop("50–64 atau kosong"))
    broken(lambda r: held(r).update({"50–64 atau kosong": ["50–64", "kosong", "tidak konsisten"]}))
    # class columns left out without the note, and the note next to class columns
    broken(lambda r: [c.pop(k) for c in r["images"]["kamera"]["dev"].values() for k in ("n_ref", "pct_ref", "n_nonref", "pct_nonref", "ref_rate")])
    broken(lambda r: r["images"]["kamera"]["note"].update(classes=NO_CLASSES))
    broken(lambda r: r["age_years"].update(min=20, max=89))                    # the age of one person
    broken(lambda r: r["patients"]["usia"]["merged"]["dev"].update({"< 50": ["< 50", "≥ 65"]}))    # rows that overlap
    # the tables per patient and per image of one variable must share their merged categories
    broken(lambda r: r["images"]["usia"]["merged"]["dev"].update({"50–64 atau kosong": ["50–64"], "≥ 65": ["≥ 65", "kosong"]}))
    assert "classes" not in good["images"]["kamera"]["note"] and "n_ref" in nikon(good)


def test_a_report_with_small_categories_merges_them(tmp_path):
    """A rare camera, an undocumented focus value and a few rows without sex: each is merged, none is hidden."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    raw.loc[raw.index[:6], "camera"], raw.loc[raw.index[10:14], "focus"], raw.loc[raw.index[20:23], "patient_sex"] = "Topcon", "0", ""
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    dev = d["split"].isin(DEV)
    for (section, name), cat in image_columns(d).items():
        same(res[section][name], "gambar", cat, dev, None if name in ("ICDR", "referable") else d["y"])
    assert res["images"]["kamera"]["merged"]["dev"] == {"NIKON NF5050 atau Topcon": ["NIKON NF5050", "Topcon"]}
    assert res["quality"]["focus"]["merged"]["dev"] == {"kurang (0 atau 2)": ["0 (kurang)", "2 (kurang)"]}
    # the 3 rows without sex are single images of patients whose other image has it: per patient nobody is
    # `kosong`, and per image they are merged with the smaller category. Both tables use that merged category.
    for key in ("patients", "images"):
        assert list(res[key]["jenis kelamin"]["dev"]) == ["perempuan", "laki-laki atau kosong"]
        assert res[key]["jenis kelamin"]["merged"]["dev"] == {"laki-laki atau kosong": ["laki-laki", "kosong"]}
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert "<10" not in md and "tersembunyi" not in md and "lainnya" not in md
    assert "- kamera (per gambar, pengembangan): `NIKON NF5050 atau Topcon` = NIKON NF5050, Topcon" in md
    assert "- kualitas: focus (per gambar, pengembangan): `kurang (0 atau 2)` = 0 (kurang), 2 (kurang)" in md


# ---- a merged row is named by what it holds, and every merged row is recorded (owner decision 2026-11-24) ----

def test_a_merged_row_is_named_by_what_it_holds():
    """The owner's run printed `perempuan / lainnya`, where `lainnya` was nearly all `laki-laki`. A merged row names
    its categories now, and `lainnya` is no label."""
    assert eda._label(["laki-laki", "tidak konsisten"], "jenis kelamin") == "laki-laki atau tidak konsisten"
    assert eda._label(["kosong", "tidak konsisten"], "usia") == "kosong atau tidak konsisten"
    assert eda._label(["50–64", "kosong"], "usia") == "50–64 atau kosong"
    assert eda._label(["0 (kurang)", "2 (kurang)"], "focus") == "kurang (0 atau 2)"  # quality values of one kind
    assert eda._label(["0 (kurang)", "2 (kurang)", "kosong (kurang)"], "focus") == "kurang (0 atau 2 atau kosong)"
    assert eda._label(["1 (memadai)", "2 (kurang)"], "focus") == "1 (memadai) atau 2 (kurang)"
    assert eda._label(["Canon CR", "NIKON NF5050", "Topcon"], "kamera") == "Canon CR atau NIKON NF5050 atau Topcon"
    # more than three categories: shortened, and `merged` lists them
    assert eda._label(list("bcde"), "kamera") == "b atau 3 kategori lain"
    t = eda.tables("kamera", {"gambar": view({"a": 90, "b": 2, "c": 3, "d": 2, "e": 4}, dict.fromkeys("abcde", 20))}, 10)["gambar"]
    assert t["dev"] == {"a": {"n": 90}, "b atau 3 kategori lain": {"n": 11}}
    assert t["merged"]["dev"] == {"b atau 3 kategori lain": ["b", "c", "d", "e"]}
    # the ranges of a scale and one category under its own name are as before
    assert [eda._label(g, "usia") for g in (["< 50", "50–64"], ["50–64", "≥ 65"], eda.BANDS, ["kosong"])] == [
        "< 65", "≥ 50", "semua rentang usia", "kosong"]
    assert eda._label(["2", "3", "4"], "ICDR tertinggi") == "2–4" and eda._label(["1", "2"], "gambar per pasien") == "1 atau 2"


def test_rows_with_other_contents_are_other_rows():
    """Found on the way: the development part pooled b with c, and "semua" pooled d with them. Both rows were called
    `lainnya`, so the report printed them as one row, the count of three categories next to the count of two."""
    t = eda.tables("kamera", {"gambar": view({"a": 50, "b": 5, "c": 30, "d": 40}, {"a": 30, "b": 20, "c": 20, "d": 3})}, 10)["gambar"]
    assert t["merged"] == {"dev": {"b atau c": ["b", "c"]}, "all": {"b atau c atau d": ["b", "c", "d"]}}
    assert t["dev"] == {"a": {"n": 50}, "b atau c": {"n": 35}, "d": {"n": 40}}
    assert t["all"] == {"a": {"n": 80}, "b atau c atau d": {"n": 118}}
    res = eda.rounded({"patients": {}, "images": {"kamera": t}, "quality": {}, "missing": {}, "counts": {}, "splits": {}})
    rows = eda._rows("Kamera", res["images"]["kamera"])
    assert rows[1:] == [f"| a | 50 ({pct(50, 125):.1f}%) | – | – | 80 ({pct(80, 200):.1f}%) |",
                        f"| b atau c | 35 ({pct(35, 125):.1f}%) | – | – | – |",
                        f"| d | 40 ({pct(40, 125):.1f}%) | – | – | – |",
                        f"| b atau c atau d | – | – | – | 120 ({pct(120, 200):.1f}%) |"]
    for part in ("dev", "all"):
        named_and_recorded(res["images"]["kamera"], part)


def listed(res: dict, md: str):
    """Every merged row that a table prints is in `merged` with what it holds (named_and_recorded), and the list
    "Isi kategori gabungan" of the markdown report has one line for it. Returns the number of such rows."""
    titles = {"patients": "{}", "images": "{}", "quality": "kualitas: {}", "missing": "data kosong: {}"}
    said = md.split("### Isi kategori gabungan")[1].split("## Per split")[0]
    n = 0
    for (section, name), t in all_tables(res).items():
        for part, word in (("dev", "pengembangan"), ("all", "semua")):
            if t[part] is None:
                continue
            named_and_recorded(t, part, name)
            for label in t[part]:
                if label in t["merged"][part]:
                    line = f"- {titles[section].format(name)} (per {t['unit']}, {word}): `{label}` = {', '.join(t['merged'][part][label])}\n"
                    assert said.count(line) == 1, line
                    n += 1
    return n


def test_every_merged_row_is_recorded_and_listed(tmp_path):
    """A guard, on the pattern of the owner's "semua pasien" run: a third of the patients without an age, a few
    patients whose images disagree on age band and on sex, and a rare third focus value. Every merged row of every
    table (per patient and per image, development and "semua") is in `merged` and in the list of the report."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    pats = raw["patient_id"].unique()
    raw.loc[raw["patient_id"].isin(pats[:300]), "patient_age"] = ""
    first = raw.groupby("patient_id").cumcount() == 0
    two = raw["patient_id"].map(raw.groupby("patient_id").size()) >= 2
    mixed = raw.loc[two & ~raw["patient_id"].isin(pats[:300]), "patient_id"].unique()[:6]
    raw.loc[first & raw["patient_id"].isin(mixed), "patient_age"] = "20.37"
    raw.loc[~first & raw["patient_id"].isin(mixed), "patient_age"] = "80.37"
    raw.loc[first & raw["patient_id"].isin(mixed), "patient_sex"] = raw["patient_sex"].map({"1": "2", "2": "1"})
    raw.loc[raw.index[10:16], "focus"] = "0"
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    for key in ("patients", "images"):
        assert list(res[key]["usia"]["dev"]) == ["< 50", "50–64", "≥ 65", "kosong atau tidak konsisten"]
        assert list(res[key]["jenis kelamin"]["dev"]) == ["perempuan", "laki-laki atau tidak konsisten"]
    assert list(res["quality"]["focus"]["dev"]) == ["kurang (0 atau 2)", "1 (memadai)"]
    assert listed(res, md) >= 14 and "lainnya" not in md and "lainnya" not in json.dumps(res, ensure_ascii=False)
    assert "| laki-laki atau tidak konsisten |" in md and "| kurang (0 atau 2) |" in md
    assert "- jenis kelamin (per pasien, pengembangan): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten" in md
    # a list without one of those lines is refused
    with pytest.raises(AssertionError):
        listed(res, md.replace("- usia (per pasien, semua): `kosong atau tidak konsisten` = kosong, tidak konsisten\n", ""))


def test_random_tables_record_every_merged_row():
    """The same guard on 400 made-up tables of five kinds (age, sex, a quality label, camera, ICDR), per patient and
    per image, with and without classes: every printed row is one category or a recorded merged row named by what
    it holds; the rows hold every unit of their part once; no label is `lainnya`."""
    rng = np.random.default_rng(0)
    kinds = {"usia": ([*eda.AGE.values(), eda.MIXED], dict(ordered=eda.BANDS, order=[*eda.AGE.values(), eda.MIXED])),
             "jenis kelamin": (["perempuan", "laki-laki", "kosong", eda.MIXED], dict(order=["perempuan", "laki-laki", "kosong", eda.MIXED])),
             "focus": (["0 (kurang)", "1 (memadai)", "2 (kurang)", "kosong (kurang)"], {}),
             "kamera": (list("abcde"), {}),
             "ICDR": (list("01234"), dict(ordered=list("01234"), order=list("01234"), blocks=[list("01"), list("234")]))}
    printed = merged = total_only = 0
    for k in range(400):
        name = list(kinds)[k % len(kinds)]
        names, kw = kinds[name]
        sizes = {c: int(rng.choice([0, 2, 5, 9, 12, 30, 80, 300])) for c in names}
        cat = np.array([c for c, n in sizes.items() for _ in range(n)], dtype=object)
        if len(cat) < 30:
            continue
        dev, y = rng.random(len(cat)) < 0.8, (rng.random(len(cat)) < rng.choice([0.03, 0.2, 0.5])).astype(int)
        pid = np.repeat(np.arange(len(cat)), rng.integers(1, 3, len(cat)))  # one or two images per patient
        icat = np.where(cat[pid] == eda.MIXED, names[0], cat[pid]).astype(object)  # no image is `tidak konsisten`
        with_y = rng.random() < 0.8
        views = {"pasien": {"pid": np.arange(len(cat)), "cat": cat, "dev": dev, "y": y if with_y else None},
                 "gambar": {"pid": pid, "cat": icat, "dev": dev[pid], "y": y[pid] if with_y else None}}
        out = eda.tables(name, views, 10, **kw)
        for unit, v in views.items():
            t = out[unit]
            total_only += "classes" in t["note"]
            for part, scope in (("dev", v["dev"]), ("all", np.ones(len(v["cat"]), bool))):
                if t[part] is None:
                    continue
                named_and_recorded(t, part, name)
                held = [m for label in t[part] for m in members(t, part, label)]
                assert len(held) == len(set(held)) and set(v["cat"][scope]) <= set(held), (name, sizes)
                assert set(t["merged"][part]) <= set(names) | {eda._label(g, name) for g in out["groups"][part]}
                assert sum(c["n"] for c in t[part].values()) == t["total"][part]["n"] == int(scope.sum())
                for label, c in t[part].items():  # every cell, class and test cell stands for 10 patients
                    m = np.isin(v["cat"], members(t, part, label))
                    cells_ = [m & v["dev"]] + [m & v["dev"] & (v["y"] == k) for k in (1, 0) if "n_ref" in c] + [m & ~v["dev"]] * (part == "all")
                    assert min(len(np.unique(v["pid"][x])) for x in cells_) >= 10, (name, part, label, sizes)
                    assert ("n_ref" in c) == (part == "dev" and with_y and "classes" not in t["note"])
                printed, merged = printed + 1, merged + len(t["merged"][part])
    assert printed > 300 and merged > 300 and total_only > 20  # the guard looked at something


# ---- total only: a table that cannot be printed with class columns is tried once more without them ----

def differences(t: dict) -> list:
    """What "semua" minus development gives a reader for every "semua" row: its count minus the development rows it
    holds (exact counts, before rounding)."""
    return [c["n"] - sum(d["n"] for k, d in (t["dev"] or {}).items() if set(members(t, "dev", k)) <= set(members(t, "all", label)))
            for label, c in t["all"].items()]


def test_a_table_with_a_small_class_is_printed_without_class_columns():
    """Owner decision 2026-11-24. In the owner's run camera, focus, illumination and artifacts were not printed for
    the diabetes group: 10 patients per class in every cell left one category. Such a table is tried once more with
    the total cell, the test cell and the "semua" cell only, and is printed without class columns."""
    def table(dev, test, ref, **kw):
        return eda.tables("kamera", {"gambar": view(dev, test, ref)}, 10, **kw)["gambar"]

    # 4 referable patients with the Nikon: with classes one category is left; in total both cameras are large
    t = table({"Canon": 150, "Nikon": 40}, {"Canon": 30, "Nikon": 12}, {"Canon": 60, "Nikon": 4})
    assert t["dev"] == {"Canon": {"n": 150}, "Nikon": {"n": 40}} and t["total"] == {"dev": {"n": 190}, "all": {"n": 232}}
    assert t["all"] == {"Canon": {"n": 180}, "Nikon": {"n": 52}} and t["merged"] == {"dev": {}, "all": {}}
    assert t["note"] == {"classes": "tidak dibagi per kelas karena satu kelas terlalu kecil"} == {"classes": eda.NO_CLASSES}
    # a class that is small in the whole part (8 referable): no table with classes at all, so total only
    t = table({"a": 150, "b": 40, "c": 30}, {"a": 30, "b": 12, "c": 12}, {"a": 4, "b": 3, "c": 1})
    assert cells(t, "dev") == [150, 40, 30] and t["note"] == {"classes": eda.NO_CLASSES}
    # the total version keeps the rule for its own cells: c has 9 patients and is merged with the smaller category
    t = table({"a": 150, "b": 40, "c": 9}, {"a": 30, "b": 12, "c": 12}, {"a": 60, "b": 4, "c": 1})
    assert t["dev"] == {"a": {"n": 150}, "b atau c": {"n": 49}} and t["merged"]["dev"] == {"b atau c": ["b", "c"]}
    assert t["note"] == {"classes": eda.NO_CLASSES}
    # and for the test cell: c has 4 test patients, so "semua" merges it; every difference is 10 patients or more
    t = table({"a": 150, "b": 40, "c": 30}, {"a": 30, "b": 12, "c": 4}, {"a": 60, "b": 4, "c": 1})
    assert cells(t, "dev") == [150, 40, 30] and t["all"] == {"a": {"n": 180}, "b atau c": {"n": 86}}
    assert differences(t) == [30, 16] and min(differences(t)) >= 10
    # the total version fails as well (6 patients, two categories): not printed, as before, and no note on classes
    t = table({"a": 150, "b": 6}, {"a": 30, "b": 12}, {"a": 60, "b": 2})
    assert t["dev"] is None and t["note"] == {"dev": eda.ONE_ROW, "all": eda.ONE_ROW}
    t = table({"a": 5, "b": 3}, {"a": 30, "b": 12}, {"a": 2, "b": 1})
    assert t["dev"] is None and t["note"]["dev"] == eda.NOT_PRINTED.format(n=10)
    # a table that can be printed with classes keeps them: the total version is the second try only
    t = table({"a": 100, "b": 100, "c": 90}, {"a": 30, "b": 30, "c": 30}, {"a": 40, "b": 4, "c": 50})
    assert list(t["dev"]) == ["a", "b atau c"] and "n_ref" in t["dev"]["a"] and t["note"] == {}
    # per patient and per image share the categories, so they are printed without classes together; the image cells
    # still count patients (b: 18 images of 9 patients)
    made = {"pasien": view({"a": 150, "b": 9, "c": 40}, {"a": 30, "b": 12, "c": 12}, {"a": 60, "b": 2, "c": 3}),
            "gambar": view({"a": 150, "b": 9, "c": 40}, {"a": 30, "b": 12, "c": 12}, {"a": 60, "b": 2, "c": 3}, per_patient=2)}
    both = eda.tables("jenis kelamin", made, 10)
    assert both["pasien"]["dev"] == {"a": {"n": 150}, "b atau c": {"n": 49}} and both["gambar"]["dev"] == {"a": {"n": 300}, "b atau c": {"n": 98}}
    assert both["pasien"]["note"] == both["gambar"]["note"] == {"classes": eda.NO_CLASSES}
    # rounded on the way out like every other count, with a percentage and nothing per class
    res = eda.rounded({"patients": {}, "images": {"kamera": table({"Canon": 152, "Nikon": 41}, {"Canon": 30, "Nikon": 12}, {"Canon": 60, "Nikon": 4})},
                       "quality": {}, "missing": {}, "counts": {}, "splits": {}})["images"]["kamera"]
    assert res["dev"] == {"Canon": {"n": 150, "pct": pct(150, 195)}, "Nikon": {"n": 40, "pct": pct(40, 195)}} and res["total"]["dev"] == {"n": 195}
    assert eda._rows("Kamera", res)[1:] == ["| *kolom kelas: tidak dibagi per kelas karena satu kelas terlalu kecil* | | | | |",
                                           f"| Canon | 150 ({pct(150, 195):.1f}%) | – | – | 180 ({pct(180, 235):.1f}%) |",
                                           f"| Nikon | 40 ({pct(40, 195):.1f}%) | – | – | 55 ({pct(55, 235):.1f}%) |"]


def small_class_labels(r) -> pd.DataFrame:
    """Labels on which three tables cannot be printed with class columns: no referable image was taken with the
    Nikon or has illumination 2, and no referable patient has one eye only. A third camera has 9 development
    patients (and 12 test patients), so the total version has a small cell of its own to merge."""
    raw = r.labels.copy()
    split, ref = raw["patient_id"].map(r.split), raw["DR_ICDR"].astype(int) >= 2
    ref_patient = raw["patient_id"].map(ref.groupby(raw["patient_id"]).max())
    raw.loc[ref, "camera"], raw.loc[ref, "illumination"] = "Canon CR", "1"
    raw = raw[~(ref_patient & (raw["patient_id"].map(raw.groupby("patient_id")["exam_eye"].nunique()) == 1))].copy()
    split, ref_patient = split[raw.index], ref_patient[raw.index]
    for part, n in ((split.isin(DEV), 9), (split == "test", 12)):
        raw.loc[raw["patient_id"].isin(raw.loc[part & ~ref_patient, "patient_id"].unique()[:n]), "camera"] = "Topcon"
    return raw


def test_the_report_prints_a_table_with_a_small_class_in_total_only(tmp_path):
    """Through the command. Camera, illumination and "both eyes" would not be printed with class columns. They are
    printed in total: every cell and every test difference stands for 10 patients or more (checked on the label
    rows, before rounding), every count is a multiple of 5, and the class columns are `–` with the note."""
    r = synthetic_run(tmp_path)
    small_class_labels(r).to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d, p = checked(r)  # check_report, and at least 10 patients behind every cell of a table per image
    dev, pdev = d["split"].isin(DEV), p["split"].isin(DEV)
    assert (dev & d["y"] & (d["camera"] != "Canon CR")).sum() == 0 and d.loc[dev & (d["camera"] == "Topcon"), "patient_id"].nunique() == 9
    kamera, light, eyes_ = res["images"]["kamera"], res["quality"]["illumination"], res["patients"]["kedua mata difoto"]
    for t, unit, cat, part, y in ((kamera, "gambar", d["camera"], dev, d["y"]),
                                  (eyes_, "pasien", p["eyes"].map({2: "ya", 1: "tidak"}), pdev, p["y"])):
        assert t["note"] == {"classes": eda.NO_CLASSES} and all(set(c) == {"n", "pct"} for c in t["dev"].values())
        same(t, unit, cat, part, y)  # the counts made here, rounded; no class in any cell or total
    # illumination 2 has 9 test patients: "semua" minus development would be that cell, so the development part is
    # printed in total and "semua" is not printed
    assert d.loc[~dev & (d["q_illumination"] == "2 (kurang)"), "patient_id"].nunique() == 9
    assert light["note"] == {"classes": eda.NO_CLASSES, "all": eda.ONE_ROW} and light["all"] is None
    assert light["dev"] == {k: {"n": r5((dev & (d["q_illumination"] == k)).sum()), "pct": pct(r5((dev & (d["q_illumination"] == k)).sum()), r5(dev.sum()))}
                            for k in ("1 (memadai)", "2 (kurang)")}
    # the camera of 9 development patients is merged in the total version as well, with the smaller camera
    assert list(kamera["dev"]) == ["Canon CR", "NIKON NF5050 atau Topcon"]
    assert kamera["merged"]["dev"] == {"NIKON NF5050 atau Topcon": ["NIKON NF5050", "Topcon"]}
    assert list(eyes_["dev"]) == ["ya", "tidak"]
    # per patient, on the label rows: every development cell and every test difference has 10 patients or more
    one_eye = p["eyes"] == 1
    assert min((pdev & one_eye).sum(), (pdev & ~one_eye).sum(), (~pdev & one_eye).sum(), (~pdev & ~one_eye).sum()) >= 10
    assert (pdev & one_eye & p["y"]).sum() == 0  # the class that made the table fail with class columns
    # the tables that have both classes in every cell keep their class columns
    for t in (res["images"]["mata"], res["patients"]["jenis kelamin"], res["quality"]["focus"]):
        assert "classes" not in t["note"] and all("n_ref" in c for c in t["dev"].values())
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert md.count("| *kolom kelas: tidak dibagi per kelas karena satu kelas terlalu kecil* | | | | |") == 3
    c, a = kamera["dev"]["Canon CR"], kamera["all"]["Canon CR"]
    assert f"| Canon CR | {c['n']} ({c['pct']:.1f}%) | – | – | {a['n']} ({a['pct']:.1f}%) |" in md
    assert "**Versi total saja.**" in md and any("Versi total saja" in n for n in res["header"]["notes"])
    assert listed(res, md) >= 4


def test_a_total_only_table_without_the_small_cell_check_is_refused(tmp_path, monkeypatch):
    """The mutation "total only, without the check for 10 patients": the second try gives every category a row of
    its own. On the same labels the camera of 9 development patients then gets a row (18 or so images, a multiple
    of 5 after rounding), and the check on the label rows refuses the report."""
    r = synthetic_run(tmp_path)
    small_class_labels(r).to_csv(tmp_path / "labels.csv", index=False)
    real, seen = eda.merge_groups, []

    def unchecked(names, cells, weight, min_cell, **kw):
        again = bool(seen) and seen[-1] is names and "start" not in kw  # the second try on the development categories
        seen.append(names)
        return [[c] for c in names] if again else real(names, cells, weight, min_cell, **kw)

    monkeypatch.setattr(eda, "merge_groups", unchecked)
    r.run()
    res, d, p = counted(r)
    assert list(res["images"]["kamera"]["dev"]) == ["Canon CR", "NIKON NF5050", "Topcon"]  # the mutation was applied
    with pytest.raises(AssertionError, match="kamera.*Topcon"):
        patients_behind_image_cells(res, d)


# ---- the detector: printed counts that fit one small count only (owner decision 2026-11-24, after review + QA) ----

AGES = ["< 50", "50–64", "≥ 65", "kosong"]


def tiny_report(cohort: str, rows: dict, total: int, images: tuple | None = None) -> dict:
    """A report with one table: age per patient, part "semua", with the printed counts `rows` and the printed total.
    images: (rows, total) of the same table per image."""
    def table(unit, rows, total):
        return {"unit": unit, "dev": None, "all": {k: {"n": n} for k, n in rows.items()}, "total": {"all": {"n": total}},
                "merged": {"all": {k: k.split(" atau ") for k in rows if " atau " in k}}, "note": {"dev": eda.ONE_ROW}}

    return {"header": {"cohort": cohort, "min_cell": 10}, "splits": {}, "quality": {}, "missing": {},
            "counts": {"patients": {"dev": None, "all": total}, "images": {"dev": None, "all": images and images[1]}},
            "patients": {"usia": table("pasien", rows, total)}, "images": {"usia": table("gambar", *images)} if images else {}}


def between(category: str) -> str:
    return f"selisih antar-kelompok (`all` dikurangi `diabetes`): usia (per pasien, semua): {category}"


def test_printed_rows_and_totals_that_fit_one_small_count_are_found():
    """Review + QA of df7fdc6 (blocker). Four age rows printed as 80 and a total of 330: a row is 78 to 82 and the
    total at least 328, so every row is 82. The other patient group: four rows of 75 and a total of 310, so 77 each.
    The patients with diabetes are among all patients: 82 - 77 = 5 patients without diabetes in every age row.
    The first version of the finding: 30 / 130 and 25 / 110, 32 - 27 = 5."""
    for (a, ta), (d, td) in (((80, 330), (75, 310)), ((30, 130), (25, 110))):
        every, diabetes = tiny_report("all", dict.fromkeys(AGES, a), ta), tiny_report("diabetes", dict.fromkeys(AGES, d), td)
        # the counts that fit: one solution per group, by trying every combination (what the reader does)
        fits = [{v for v in itertools.product(*(originals(n) for n in [n] * 4)) if sum(v) in originals(t)} for n, t in ((a, ta), (d, td))]
        assert fits == [{(a + 2,) * 4}, {(d + 2,) * 4}] and (a + 2) - (d + 2) == 5
        found = eda.pinned_small(every, diabetes)
        assert found == sorted(between(f"`{k}`") for k in AGES) == eda.pinned_small(diabetes, every)
        # names only: without the categories no number is left in a name
        assert not any(re.search(r"\d", re.sub(r"`[^`]*`", "", name)) for name in found)
        # each report alone gives exact counts of 82 and 77: allowed, the rule protects counts of 1 to 9
        assert eda.pinned_small(every) == eda.pinned_small(diabetes) == []
    every = tiny_report("all", dict.fromkeys(AGES, 80), 330)
    # the usual case: the rows do not add up to an end of the total's range, so several values fit
    assert eda.pinned_small(tiny_report("all", dict.fromkeys(AGES, 80), 320), tiny_report("diabetes", dict.fromkeys(AGES, 75), 300)) == []
    assert eda.pinned_small(tiny_report("all", dict.fromkeys(AGES, 80), 325), tiny_report("diabetes", dict.fromkeys(AGES, 75), 310)) == []
    # one value, but 10 or more (82 - 67 = 15), and one value of 0 (the same patients): no count of 1 to 9
    assert eda.pinned_small(every, tiny_report("diabetes", dict.fromkeys(AGES, 65), 270)) == []
    assert eda.pinned_small(every, tiny_report("diabetes", dict.fromkeys(AGES, 80), 330)) == []
    # the same patient group twice, or a report of an unknown group, is not subtracted
    assert eda.pinned_small(every, tiny_report("all", dict.fromkeys(AGES, 75), 310)) == []
    # the two reports merged their rows differently: the smallest sets of rows with the same categories are
    # compared. All patients a 82, b 82, c 82, d + e 82; diabetes a + b 157, c 77, d 37, e 37.
    every = tiny_report("all", {"a": 80, "b": 80, "c": 80, "d atau e": 80}, 330)
    diabetes = tiny_report("diabetes", {"a atau b": 155, "c": 75, "d": 35, "e": 35}, 310)
    assert eda.pinned_small(every, diabetes) == sorted(map(between, ("`a`, `b`", "`c`", "`d atau e`")))  # 7, 5 and 8
    # more patients with diabetes than patients: not two reports of one label file
    with pytest.raises(ValueError, match="usia"):
        eda.pinned_small(tiny_report("all", dict.fromkeys(AGES, 25), 110), tiny_report("diabetes", dict.fromkeys(AGES, 30), 130))


def test_a_report_alone_can_give_a_small_count_too():
    """Inside one report: 328 patients (four rows of 80 and a total of 330) and 333 images (80, 80, 80, 85 and a
    total of 335) are exactly 5 images beyond one per patient, the number that 765 patients and 766 images gave
    before the counts were rounded. With a total of 340 the images fit several values."""
    patients = dict.fromkeys(AGES, 80)
    images = {**patients, "kosong": 85}
    fits = {sum(v) for v in itertools.product(*map(originals, images.values())) if sum(v) in originals(335)}
    assert fits == {333}
    assert eda.pinned_small(tiny_report("all", patients, 330, (images, 335))) == ["kelompok `all`: gambar di luar satu gambar per pasien (semua)"]
    assert eda.pinned_small(tiny_report("all", patients, 330, (images, 330))) == []
    assert eda.pinned_small(tiny_report("all", patients, 325, (images, 335))) == []


def qa_labels() -> pd.DataFrame:
    """The labels of the review + QA finding: four age categories with 82 patients each, one image per patient; the
    first 5 patients of every category have no diabetes, the first 14 are referable. `test_all` / `test_diabetes`:
    the test split of the two patient groups, each with its own stored split."""
    rows = []
    for band, age in enumerate(["30", "55", "70", ""]):
        for j in range(82):
            rows.append({"patient_id": f"S{band}x{j}", "image_id": f"I{band}x{j}", "patient_age": age, "camera": "synthetic",
                         "patient_sex": str(1 + j % 2), "DR_ICDR": "2" if j < 14 else "0", "diabetes": "no" if j < 5 else "yes",
                         "test_all": j in (12, 13) or j >= 72 or (band == 3 and j == 71),
                         "test_diabetes": j >= 72 or j == 13 or (band == 2 and j == 71) or (band == 3 and j == 12)})
    d = pd.DataFrame(rows)
    raw = pd.DataFrame("0", index=d.index, columns=COLUMNS).assign(
        **d.drop(columns=["test_all", "test_diabetes"]), DR_SDRG=d["DR_ICDR"], insulin_use="no", diabetes_time="3",
        **dict.fromkeys(QUALITY + ["exam_eye"], "1"))
    return raw.assign(test_all=d["test_all"], test_diabetes=d["test_diabetes"])


def two_groups(tmp: Path, labels: pd.DataFrame) -> dict:
    """{patient group: (arguments of the EDA command, its report folder)} for both groups in one folder, as the
    owner has them: the reports next to each other, each group with its own stored split and a completed holdout."""
    tmp.mkdir(parents=True, exist_ok=True)
    labels[COLUMNS].to_csv(tmp / "labels.csv", index=False)
    (tmp / "config.yaml").write_text(yaml.safe_dump({"paths": {"labels_csv": str(tmp / "labels.csv"), "run_dir": str(tmp / "runs" / "{tag}"),
                                                               "reports_dir": str(tmp / "reports" / "{tag}")}}))
    out = {}
    for cohort in ("all", "diabetes"):
        (tmp / f"{cohort}.yaml").write_text(yaml.safe_dump({"cohort": cohort}))
        rows = labels if cohort == "all" else labels[labels["diabetes"] == "yes"]
        (tmp / "runs" / f"{cohort}_icdr2").mkdir(parents=True)
        pd.DataFrame({"patient_id": rows["patient_id"], "split": np.where(rows[f"test_{cohort}"], "test", "train")}).to_csv(
            tmp / "runs" / f"{cohort}_icdr2" / "split.csv", index=False)
        lock(tmp / "reports" / f"{cohort}_icdr2", "completed")
        out[cohort] = (["--config", str(tmp / "config.yaml"), "--preset", str(tmp / f"{cohort}.yaml")], tmp / "reports" / f"{cohort}_icdr2")
    return out


@pytest.mark.parametrize("first, second", [("all", "diabetes"), ("diabetes", "all")])
def test_the_command_refuses_the_report_that_gives_a_small_count_with_the_other_group(tmp_path, monkeypatch, first, second):
    """The finding of review + QA through the command, for both patient groups in one reports folder. The report of
    the first group is written. The command of the second group stops before it writes anything, names the table
    and the categories without a number, asks for the Manager, and leaves the first report as it is."""
    groups = two_groups(tmp_path, qa_labels())
    (args1, rep1), (args2, rep2) = groups[first], groups[second]
    # what the second report would be, written here without the detector: four rows of 80 and 330, or of 75 and 310
    monkeypatch.setattr(eda, "refuse_pinned", lambda res, out: None)
    eda.main(args1), eda.main(args2)
    printed = {c: json.loads((groups[c][1] / "eda.json").read_text(encoding="utf-8")) for c in groups}
    for cohort, n, total in (("all", 80, 330), ("diabetes", 75, 310)):
        t = printed[cohort]["patients"]["usia"]
        assert {k: c["n"] for k, c in t["all"].items()} == dict.fromkeys(AGES, n) and t["total"]["all"] == {"n": total}
        check_report(printed[cohort])  # every rule that held before holds: this needs the detector
        assert eda.pinned_small(printed[cohort]) == []
    assert "classes" in printed["diabetes"]["patients"]["usia"]["note"] and "classes" not in printed["all"]["patients"]["usia"]["note"]
    found = eda.pinned_small(printed[second], printed[first])
    assert set(map(between, (f"`{k}`" for k in AGES))) <= set(found)
    monkeypatch.undo()
    for rep in (rep1, rep2):
        (rep / "eda.json").unlink(), (rep / "eda.md").unlink()

    eda.main(args1)  # alone, the first report gives no small count
    before = snapshot(tmp_path)
    with pytest.raises(SystemExit) as stop:
        eda.main(args2)
    said = str(stop.value)
    assert snapshot(tmp_path) == before and (rep1 / "eda.json").exists()  # nothing written, changed or deleted
    assert not (rep2 / "eda.json").exists() and not (rep2 / "eda.md").exists()
    assert "TIDAK ditulis" in said and "hubungi Manager" in said and str(rep1 / "eda.json") in said and str(rep2) in said
    assert all(f"- {name}" in said for name in found) and all(between(f"`{k}`") in said for k in AGES)
    # no number: without the folders and the categories the message has no digit
    bare = re.sub(r"`[^`]*`", "", said.replace(str(rep1 / "eda.json"), "").replace(str(rep1), "").replace(str(rep2), ""))
    assert not re.search(r"\d", bare), bare
    assert "aritmetika interval" in (rep1 / "eda.md").read_text(encoding="utf-8")  # the report says that it was checked


def test_the_command_writes_both_reports_when_no_small_count_follows(tmp_path, monkeypatch):
    """The usual case: both patient groups of the synthetic labels in one reports folder. The second command checks
    its report together with the first one, finds nothing, and writes."""
    calls, real = [], eda.pinned_small
    monkeypatch.setattr(eda, "pinned_small", lambda res, other=None: calls.append((res["header"]["cohort"], other and other["header"]["cohort"])) or real(res, other))
    for cohort in ("diabetes", "all"):
        r = synthetic_run(tmp_path, cohort)
        r.run()
        checked(r)
    assert calls == [("diabetes", None), ("all", None), ("all", "diabetes")]
    assert all((tmp_path / "reports" / f"{c}_icdr2" / f).exists() for c in ("all", "diabetes") for f in ("eda.json", "eda.md"))
    # a report next to it that is not of the same label file (20 patients in all): refused, with the reason
    (tmp_path / "reports" / "all_icdr2" / "eda.json").write_text(json.dumps(tiny_report("all", dict.fromkeys(AGES, 10), 40)), encoding="utf-8")
    before = snapshot(tmp_path)
    with pytest.raises(SystemExit, match="tidak cocok dengan laporan ini"):
        synthetic_run(tmp_path, "diabetes").run()
    after = snapshot(tmp_path)
    assert {k: v for k, v in after.items() if "reports" in k} == {k: v for k, v in before.items() if "reports" in k}


def test_a_split_with_a_small_class_is_merged_and_the_report_is_written(tmp_path):
    """A small class in a split does not stop the run and hides nothing: the validation splits become one row, and
    the development splits one row when that is still small. A test split with a small class keeps its row without
    the class, and "semua" is merged so that the class cannot be computed."""
    r = synthetic_run(tmp_path / "200", n=200)
    r.run()
    res, d, p = checked(r)
    ref, size = p.groupby("split")["y"].sum(), p.groupby("split").size()
    assert ref["val_a"] < 10 and ref["val_b"] < 10 <= ref["val_a"] + ref["val_b"] and size.min() >= 10
    assert list(res["splits"]) == ["train", "validasi (val_a + val_b)", "test"]
    assert res["splits"]["validasi (val_a + val_b)"]["referable_patients"] == r5(ref["val_a"] + ref["val_b"])
    assert res["splits"]["train"]["referable_patients"] == r5(ref["train"])

    # smaller still: 9 patients in val_a and in val_b, and fewer than 10 referable patients in both together and
    # in the test split. One development row; the test row has no class, and no table has classes under "semua".
    r = synthetic_run(tmp_path / "120", n=120)
    r.run()
    res, d, p = checked(r)
    ref, size = p.groupby("split")["y"].sum(), p.groupby("split").size()
    assert size["val_a"] < 10 and size["val_b"] < 10 and ref["val_a"] + ref["val_b"] < 10 and ref["test"] < 10
    dev = d["split"].isin(DEV)
    n, np_, r_img, r_pat = r5(dev.sum()), r5(size[list(DEV)].sum()), r5(d.loc[dev, "y"].sum()), r5(ref[list(DEV)].sum())
    assert res["splits"] == {
        "pengembangan (train + val_a + val_b)": {"images": n, "patients": np_, "referable_images": r_img, "pct_referable_images": pct(r_img, n),
                                                 "referable_patients": r_pat, "pct_referable_patients": pct(r_pat, np_)},
        "test": {"images": r5((d["split"] == "test").sum()), "patients": r5(size["test"])}}
    for key in ("patients", "images"):
        assert list(res[key]["referable"]["dev"]) == ["referable", "tidak referable"]
        assert res[key]["referable"]["all"] is None and res[key]["referable"]["note"] == {"all": eda.ONE_ROW}
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert f"| test | {res['splits']['test']['images']} | {res['splits']['test']['patients']} | – | – |" in md


def test_a_table_that_is_small_with_everything_merged_is_not_printed(tmp_path):
    """The one omission: a test split of fewer than 10 patients. "semua" minus development would be that split, so
    no "semua" part and no test row is printed, and each table says why. The development parts are as before."""
    r = synthetic_run(tmp_path)
    r.run()
    before = r.read()
    raw = r.labels.copy()
    test = raw["patient_id"].map(r.split) == "test"
    keep = raw.loc[test, "patient_id"].unique()[:7]
    raw[~test | raw["patient_id"].isin(keep)].to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res = r.read()
    assert strip_test(res) == strip_test(before)
    assert "test" not in res["splits"] and res["counts"]["patients"] == {"dev": before["counts"]["patients"]["dev"], "all": None}
    for t in all_tables(res).values():
        assert t["all"] is None and t["note"] == {"all": "tidak diterbitkan: dengan semua kategori digabung pun masih ada sel di bawah 10 pasien"}
    check_report(res)
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert "Baris test tidak diterbitkan: split test punya kurang dari 10 pasien." in md
    assert md.count("semua (dengan test): tidak diterbitkan") == 17


def test_reports_hold_no_id_file_name_single_age_or_excluded_column(run):
    labels = run.labels
    for f in ("eda.json", "eda.md"):
        text = (run.rep / f).read_text(encoding="utf-8")
        assert not re.search(r"\bimg\d+|\bP\d{4}\b|\.jpe?g|\.png|\d\.37\b", text)  # ids, file names, a single age
        assert not any(v in text for v in set(labels["comorbidities"]) | set(labels["nationality"]) if v)
        assert "comorbidities" not in text and "nationality" not in text and str(run.tmp) not in text
        assert not re.search(r"\d{4}-\d{2}-\d{2}", text.replace("2026-11-22T15:00:00+00:00", ""))  # no date but the lock's
    res = run.read()
    assert set(res["age_years"]) == {"unit", "median"} and type(res["age_years"]["median"]) is int  # no min, no max
    ages = pd.to_numeric(labels["patient_age"].replace("", np.nan))
    md = (run.rep / "eda.md").read_text(encoding="utf-8")
    assert not re.search(rf"\b({int(ages.min())}|{int(ages.max())}) tahun", md) and "terkecil dan terbesar tidak ditulis" in md
    # nothing longer than a table: no list of per-row values anywhere
    longest = max(len(v) for v in json.dumps(res).split('"') if re.fullmatch(r"[\d., \[\]:-]+", v))
    assert longest < 20


def test_a_column_with_many_values_is_not_printed():
    with pytest.raises(SystemExit, match="camera has more than schema.low_cardinality_max distinct values"):
        eda._few([f"cam{k}" for k in range(21)], {"schema": {"low_cardinality_max": 20}}, "camera")


def strip_test(d):
    """The report without everything that may use rows of the test split: the "semua" part of every table (its
    rows, total, merged categories and note) and of the totals, and the test row of the per-split table."""
    if isinstance(d, dict):
        return {k: strip_test(v) for k, v in d.items() if k not in ("all", "test")}
    return d


def test_test_rows_reach_only_section_6_and_the_semua_column(tmp_path):
    r = synthetic_run(tmp_path)
    r.run()
    before, md = r.read(), (r.rep / "eda.md").read_text(encoding="utf-8")
    # the report says when the test rows were read
    assert "dibaca setelah holdout selesai" in md and "dibaca setelah holdout selesai" in before["header"]["notes"][0]
    assert before["header"]["holdout_completed_utc"] == "2026-11-22T15:00:00+00:00" and "2026-11-22T15:00:00+00:00" in md
    assert "all" in before["images"]["kamera"] and "test" in before["splits"]  # what strip_test takes away is there

    # other values in the rows of the test split only: camera swapped, focus inadequate, 20 images made referable
    raw = r.labels.copy()
    test = (raw["patient_id"].map(r.split) == "test").to_numpy()
    raw.loc[test, "camera"] = raw.loc[test, "camera"].map({"Canon CR": "NIKON NF5050", "NIKON NF5050": "Canon CR"})
    raw.loc[test, "focus"] = "2"
    raw.loc[raw.index[test & (raw["DR_ICDR"] == "0")][:20], ["DR_ICDR", "DR_SDRG"]] = "2"
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    after, d, p = checked(r)
    assert strip_test(after) == strip_test(before)  # every development column is the same, cell for cell
    for section, name in (("splits", "test"), ("images", "kamera"), ("images", "ICDR"), ("quality", "focus")):
        assert after[section][name] != before[section][name]
    assert after["counts"] == before["counts"]  # the same rows, with other values

    # section 6, the test split: equal to the counts made here
    m, pm = d["split"] == "test", p["split"] == "test"
    n, np_, ref, pref = r5(m.sum()), r5(pm.sum()), r5(d["y"][m].sum()), r5(p["y"][pm].sum())
    assert after["splits"]["test"] == {"images": n, "patients": np_, "referable_images": ref, "pct_referable_images": pct(ref, n),
                                       "referable_patients": pref, "pct_referable_patients": pct(pref, np_)}
    assert after["splits"]["test"]["referable_images"] == before["splits"]["test"]["referable_images"] + 20
    assert after["images"]["kamera"]["all"]["Canon CR"]["n"] == r5((d["camera"] == "Canon CR").sum())  # the swap
    # every test image now has focus 2: none with focus 1 is left there, so under "semua" one category is left
    assert after["quality"]["focus"]["all"] is None and list(after["quality"]["focus"]["dev"]) == ["1 (memadai)", "2 (kurang)"]

    # review round 1: values that only the test split has (a camera, a focus value, a sex left empty) change no
    # development cell and add no category to a development part; they are part of a "semua" row only
    raw = r.labels.copy()
    half = raw.index[test][::2]
    raw.loc[half, "camera"], raw.loc[half, "focus"] = "Topcon TRC", "3"
    raw.loc[raw.index[test][:40], "patient_sex"] = ""
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    new, d, p = checked(r)
    assert strip_test(new) == strip_test(before)
    assert list(new["images"]["kamera"]["dev"]) == ["Canon CR", "NIKON NF5050"] and new["images"]["kamera"]["merged"]["dev"] == {}
    assert new["images"]["kamera"]["merged"]["all"] == {"NIKON NF5050 atau Topcon TRC": ["NIKON NF5050", "Topcon TRC"]}
    assert new["images"]["kamera"]["all"]["NIKON NF5050 atau Topcon TRC"]["n"] == r5(d["camera"].isin(["NIKON NF5050", "Topcon TRC"]).sum())
    assert "3 (kurang)" in [m for g in new["quality"]["focus"]["merged"]["all"].values() for m in g]
    assert "3 (kurang)" not in json.dumps(new["quality"]["focus"]["merged"]["dev"]) + json.dumps(new["quality"]["focus"]["dev"])
    assert "Topcon TRC" in (r.rep / "eda.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("statuses", [(), ("started",), ("failed",), ("completed", "started")])
def test_without_a_completed_holdout_nothing_is_read_or_written(tmp_path, monkeypatch, statuses):
    r = synthetic_run(tmp_path)
    (r.rep / eda.LOCK).unlink()
    if statuses:
        lock(r.rep, *statuses)
    monkeypatch.setattr(eda, "_with_split", lambda cfg: pytest.fail("label rows were read"))
    monkeypatch.setattr(eda, "read_labels", lambda *a: pytest.fail("label rows were read"))
    with pytest.raises(SystemExit, match="no completed holdout attempt.*Nothing was read"):
        r.run()
    assert not (r.rep / "eda.json").exists() and not (r.rep / "eda.md").exists()


def snapshot(folder: Path) -> dict:
    return {f.relative_to(folder).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(folder.rglob("*")) if f.is_file()}


def test_other_reports_and_the_holdout_files_are_not_changed(tmp_path):
    r = synthetic_run(tmp_path)
    for f in ("fm_cv.json", "stage4_cv.json", "final_holdout.json", "final_holdout.md", "schema_report.json"):
        (r.rep / f).write_text(f"synthetic {f}")
    before = snapshot(tmp_path)
    r.run()
    r.run()  # a second run replaces its own two files only
    after = snapshot(tmp_path)
    new = {f"reports/{r.rep.name}/eda.json", f"reports/{r.rep.name}/eda.md"}
    assert set(after) - set(before) == new and {k: v for k, v in after.items() if k not in new} == before
    assert eda.LOCK in {Path(k).name for k in before}


# ---- literature (docs/literature/brset-papers.csv: public, read whole) ----

LIT = ROOT / eda_literature.LIT
PAPERS = pd.read_csv(LIT / eda_literature.PAPERS, dtype=str, keep_default_na=False)
TABLES = {"split_strategy": eda_literature.SPLIT, **eda_literature.REPORTING}


@pytest.mark.parametrize("col", TABLES)
def test_every_literature_text_is_grouped_by_the_explicit_table(col):
    """Text for text: every cell of the CSV is in exactly one group, and the table has no text the CSV lacks."""
    texts = [t for group in TABLES[col].values() for t in group]
    assert len(texts) == len(set(texts)) and set(texts) == set(PAPERS[col])
    res = eda_literature.summarise(LIT)
    got = res["split_strategy"] if col == "split_strategy" else res["reporting"][col]
    assert list(got) == list(TABLES[col]) and sum(v["n"] for v in got.values()) == len(PAPERS) == 90
    for name, v in got.items():
        assert v["studies"] == PAPERS.loc[PAPERS[col].isin(TABLES[col][name]), "study_id"].tolist() and v["n"] == len(v["studies"])
    assert res["mapping"][col] == TABLES[col]
    with pytest.raises(SystemExit, match="is in 0 groups"):  # a new text is never guessed
        eda_literature.group(TABLES[col], "patient-level, probably")


def test_literature_counts():
    res = eda_literature.summarise(LIT)
    assert {k: v["n"] for k, v in res["split_strategy"].items()} == {
        "per pasien": 17, "per gambar atau tidak dikelompokkan": 13, "tidak dilaporkan": 45, "tidak berlaku": 10, "tidak jelas": 5}
    assert res["split_strategy"]["tidak dilaporkan"]["n"] == int((PAPERS["split_strategy"] == "nr").sum())
    for col in eda_literature.COUNTED:
        assert res["counts"][col] == PAPERS[col].value_counts().to_dict() and sum(res["counts"][col].values()) == 90
    assert res["counts"]["year"] == {"2024": 22, "2025": 20, "2026": 48}
    # `yes (flag)` (the term appears, not confirmed for BRSET) is never counted as reported
    for col in ("ci_reported", "calibration"):
        assert "yes (flag)" in eda_literature.REPORTING[col][eda_literature.FLAG]
    assert json.loads((LIT / eda_literature.OUT).read_text(encoding="utf-8")) == res  # the committed file is current


def test_every_auroc_candidate_carries_its_endpoint_evidence():
    """Review: "referable DR" alone is not ICDR >= 2. A study is comparable only if a quote from its own
    label_definition or metrics_exact states that threshold and metrics_exact holds an AUROC on BRSET."""
    rows = pd.read_csv(LIT / eda_literature.AUROC, dtype=str, keep_default_na=False)
    assert list(rows.columns) == ["study_id", "endpoint_quote", "auroc", "quote", "split_note", "reason"]
    by_id = PAPERS.set_index("study_id")
    # one row for every study whose label names a referable-DR target, and for no other
    assert sorted(rows["study_id"]) == sorted(PAPERS.loc[PAPERS["label_definition"].isin(eda_literature.REFERABLE_LABELS), "study_id"])
    assert sorted(rows["study_id"]) == sorted(PAPERS.loc[PAPERS["label_definition"].str.contains(r"referable|rDR|ICDR\s*>=\s*2"), "study_id"])
    res = eda_literature.summarise(LIT)["auroc_referable"]
    assert [c["study_id"] for c in res["candidates"]] == list(rows["study_id"]) and len(rows) == 8
    for r, c in zip(rows.itertuples(), res["candidates"]):
        label, metrics = by_id.loc[r.study_id, "label_definition"], by_id.loc[r.study_id, "metrics_exact"]
        assert r.endpoint_quote and (r.endpoint_quote in label or r.endpoint_quote in metrics), r.study_id
        # confirmed means the quoted text itself says ICDR >= 2, checked here without the table of the module
        stated = bool(re.search(r"ICDR\s*>=\s*2", r.endpoint_quote))
        assert c["icdr2_confirmed"] == stated == bool(re.search(r"ICDR\s*>=\s*2", label + " " + metrics)), r.study_id
        if r.auroc:
            assert r.quote in metrics, r.study_id  # the quote is in the study's own cell
            assert re.search(rf"(AUC|AUROC) {re.escape(r.auroc)}(?!\d)", r.quote), r.study_id  # with the number as written
            assert c["auroc"] == float(r.auroc)
        else:
            assert not r.quote and c["auroc"] is None
        assert c["comparable"] == (stated and bool(r.auroc)) and (c["comparable"] or r.reason), r.study_id
        assert c["endpoint_quote"] == r.endpoint_quote and c["label_definition"] == label and c["reason"] == r.reason
    status = {c["study_id"]: (c["icdr2_confirmed"], c["auroc"]) for c in res["candidates"]}
    assert status == {"S014": (False, 0.97), "S015": (True, None), "S019": (True, None), "S020": (False, 0.9892),
                      "S040": (False, None), "S043": (False, 0.93), "S070": (False, None), "S072": (False, 0.994)}
    # no study has both: the comparable set is empty, which is fewer than 3, so the figure is a table
    assert res["rows"] == [c for c in res["candidates"] if c["comparable"]] == [] and res["min_comparable"] == 3
    assert all("belum terkonfirmasi" in c["reason"] for c in res["candidates"] if c["auroc"] is not None)
    assert any("tidak bisa dibandingkan langsung" in n for n in res["notes"])
    assert any("tidak dianggap sama dengan ICDR >= 2" in n for n in res["notes"])


@pytest.mark.parametrize("old,new", [
    ("0.9892,", "0.9982,"),                                         # a number that is not in the quote
    ("MobileNet AUC 0.93", "MobileNet AUC 0.95"),                   # a quote that is not in metrics_exact
    ("S014,", "S010,"),                                             # a study without a referable-DR label
    ("S014,binary referable DR", "S014,ICDR >= 2"),                 # an endpoint the study's own text does not state
    ("S020,rDR", "S020,DR_ICDR >= 2"),
    ("S040,referable endpoint; patient positive if any graded image positive,,,", "S040,,,,"),  # no endpoint quote
    ('"Kolom label tidak dinyatakan (""label column not stated in excerpt""), jadi kesamaan dengan ICDR >= 2 belum terkonfirmasi"', ""),
])
def test_a_candidate_that_does_not_match_the_csv_of_studies_is_refused(tmp_path, old, new):
    for f in (eda_literature.PAPERS, eda_literature.AUROC):
        shutil.copy(LIT / f, tmp_path)
    eda_literature.summarise(tmp_path)
    text = (tmp_path / eda_literature.AUROC).read_text(encoding="utf-8")
    assert text.count(old) == 1
    (tmp_path / eda_literature.AUROC).write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match brset-papers.csv|must have exactly one row"):
        eda_literature.summarise(tmp_path)


def test_our_results_are_read_from_the_holdout_reports():
    ours = eda_figures.our_results(ROOT)
    assert [(r["cohort"], r["model"], r["unit"]) for r in ours] == [
        ("diabetes", "Q0", "image"), ("diabetes", "F1", "patient"), ("all", "Q0", "image"), ("all", "F1", "patient")]
    for r in ours:
        m = json.loads((ROOT / "reports" / r["run"] / "final_holdout.json").read_text())["models"][r["model"]]
        assert (r["auroc"], r["ci95"]) == (m["auroc"], m["auroc_ci95"])


# ---- figures ----

@pytest.fixture
def root(tmp_path):
    """A folder with what eda_figures reads: the literature summary and the holdout reports of this checkout."""
    root = tmp_path / "repo"
    (root / eda_literature.LIT).mkdir(parents=True)
    shutil.copy(LIT / eda_literature.OUT, root / eda_literature.LIT)
    for folder in FOLDER.values():
        (root / "reports" / folder).mkdir(parents=True)
        shutil.copy(ROOT / "reports" / folder / "final_holdout.json", root / "reports" / folder)
    return root


def test_figures_are_made_from_the_aggregate_files_only(root, tmp_path, capsys):
    lit_figs = {"lit_overview", "lit_split", "lit_reporting", "lit_auroc"}
    written = eda_figures.figures(root, tmp_path / "lit-only")  # before the owner's run: no eda.json
    assert {f.stem for f in written} == lit_figs and "only the literature figures are written" in capsys.readouterr().out

    write_synthetic_eda(root, tmp_path / "gen")
    before = snapshot(root)
    written = eda_figures.figures(root, tmp_path / "out")
    assert snapshot(root) == before  # nothing below the root is written or changed
    assert sorted(f.name for f in written) == sorted(f"{n}.{e}" for e in ("png", "pdf") for n in (
        *lit_figs, "eda_icdr", "eda_referable_split", "eda_quality", "eda_age_sex"))
    for f in written:
        assert f.stat().st_size > 5000
        if f.suffix == ".png":
            with Image.open(f) as im:
                assert [round(v) for v in im.info["dpi"]] == [300, 300] and min(im.size) > 600
        else:
            assert f.read_bytes().startswith(b"%PDF")


def texts(fig) -> str:
    found = [t.get_text() for t in fig.findobj(match=lambda a: hasattr(a, "get_text"))]
    return " | ".join(t if isinstance(t, str) else t.get_text() for t in found)  # a table cell gives its Text


def test_figure_contents(root, tmp_path):
    lit = json.loads((root / eda_literature.LIT / eda_literature.OUT).read_text(encoding="utf-8"))
    ours = eda_figures.our_results(root)
    # no comparable study (fewer than 3): a table with the reason, our results, and the candidates with their status
    fig = eda_figures.fig_lit_auroc(lit, ours)
    said = texts(fig)
    assert len(fig.axes[0].tables) == 1 and not fig.axes[0].lines
    assert "Hanya 0 studi yang sebanding (kurang dari 3)" in said and "tidak bisa dibandingkan langsung" in said
    assert "Penelitian ini: pasien diabetes, per pasien (F1)" in said and f"{ours[0]['auroc']:.3f}" in said
    for c in lit["auroc_referable"]["candidates"]:
        assert c["study"] in said and ("tidak ada di CSV" if c["auroc"] is None else f"{c['auroc']:.3f}") in said
    assert said.count("belum terkonfirmasi") == 6 and said.count("tidak sebanding") == 8

    # with 3 comparable studies it is the chart: made-up rows, to show that the chart is still drawn
    rows = [{**c, "comparable": True, "icdr2_confirmed": True} for c in lit["auroc_referable"]["candidates"] if c["auroc"]][:3]
    fig = eda_figures.fig_lit_auroc({**lit, "auroc_referable": {**lit["auroc_referable"], "rows": rows}}, ours)
    said = texts(fig)
    assert not fig.axes[0].tables and fig.axes[0].lines and "tidak bisa dibandingkan langsung" in said
    assert all(r["study"] in said and f"{r['auroc']:.3f}" in said for r in rows) and "split: per pasien" in said
    assert len(eda_figures.fig_lit_auroc({**lit, "auroc_referable": {**lit["auroc_referable"], "rows": rows[:2]}}, ours).axes[0].tables) == 1

    # the data figures draw the rows of the report as they are: merged categories as one bar, no marker
    r = synthetic_run(tmp_path / "small")
    r.run()
    res = r.read()
    fig = eda_figures.fig_icdr({"Semua pasien": res})
    assert [b.get_height() for b in fig.axes[0].patches] == [c["pct"] for c in res["images"]["ICDR"]["dev"].values()]
    assert "×" not in texts(fig) and "<10" not in texts(fig) and "Kategori kecil digabung" in texts(fig)
    icdr = res["images"]["ICDR"]
    rows = icdr["dev"]
    icdr["dev"] = {"0": rows["0"], "1": rows["1"], "2–4": {"n": sum(rows[g]["n"] for g in "234"), "pct": 32.7}}
    icdr["merged"]["dev"] = {"2–4": ["2", "3", "4"]}
    fig = eda_figures.fig_icdr({"Semua pasien": res})
    assert "ICDR 2–4" in texts(fig) and [b.get_height() for b in fig.axes[0].patches] == [rows["0"]["pct"], rows["1"]["pct"], 32.7]
    assert [b.get_facecolor() == fig.axes[0].patches[2].get_facecolor() for b in fig.axes[0].patches] == [False, False, True]
    # age and sex are drawn per patient, with the merged rows of the table
    said = texts(eda_figures.fig_age_sex({"Semua pasien": res}))
    assert "usia (per pasien)" in said and "% pasien di kelas itu" in said and "pasien referable" in said
    assert "50–64\natau kosong" in said  # a long label is broken before `atau`
    # a table that is not printed, and a quality label whose values were merged into one row: no bar, and it says so
    res["patients"]["usia"].update(dev=None, note={"dev": "tidak diterbitkan"})
    focus = res["quality"]["focus"]
    focus["dev"] = {"semua kategori": {"n": 100, "pct": 100.0, "n_ref": 40, "pct_ref": 100.0, "n_nonref": 60, "pct_nonref": 100.0, "ref_rate": 40.0}}
    focus["merged"]["dev"] = {"semua kategori": ["1 (memadai)", "2 (kurang)"]}
    assert "tabel ini tidak diterbitkan" in texts(eda_figures.fig_age_sex({"Semua pasien": res}))
    fig = eda_figures.fig_quality({"Semua pasien": res})
    assert [b.get_height() for b in fig.axes[0].patches][0] == 0 and "–" in texts(fig).split(" | ")
    assert eda_figures.TOTAL_ONLY not in texts(fig)

    # a table that the report prints without class columns ("versi total saja"): one grey bar, the share in total,
    # with its legend entry. The other labels keep their two bars.
    r = synthetic_run(tmp_path / "total")
    small_class_labels(r).to_csv(r.tmp / "labels.csv", index=False)
    r.run()
    res = r.read()
    q = res["quality"]
    assert [k for k, t in q.items() if "classes" in t["note"]] == ["illumination"]
    fig = eda_figures.fig_quality({"Semua pasien": res})
    bars = fig.axes[0].patches
    grey = [b for b in bars if b.get_facecolor() == matplotlib.colors.to_rgba(eda_figures.TOTAL)]
    assert len(bars) == 2 * (len(q) - 1) + 1 and len(grey) == 1
    assert grey[0].get_height() == q["illumination"]["dev"]["2 (kurang)"]["pct"] and round(grey[0].get_x() + grey[0].get_width() / 2, 6) == 1
    assert eda_figures.TOTAL_ONLY in texts(fig) and "satu kelas terlalu kecil" in eda_figures.TOTAL_ONLY
    assert "–" not in texts(fig).split(" | ")  # the label without classes is a bar, not a gap
    # the same for age and sex per patient: grey bars of the shares among all patients
    sex = res["patients"]["jenis kelamin"]
    for c in sex["dev"].values():
        [c.pop(k) for k in ("n_ref", "pct_ref", "n_nonref", "pct_nonref", "ref_rate")]
    sex["note"]["classes"], sex["total"]["dev"] = eda.NO_CLASSES, {"n": sex["total"]["dev"]["n"]}
    check_report(res)
    fig = eda_figures.fig_age_sex({"Semua pasien": res})
    assert [b.get_height() for b in fig.axes[1].patches] == [c["pct"] for c in sex["dev"].values()]
    assert all(b.get_facecolor() == matplotlib.colors.to_rgba(eda_figures.TOTAL) for b in fig.axes[1].patches)
    assert len(fig.axes[0].patches) == 2 * len(res["patients"]["usia"]["dev"]) and eda_figures.TOTAL_ONLY in texts(fig)
    # review + QA (minor): in the figure of one patient group the legend with the grey entry was wider than the
    # canvas. It is inside the canvas and below the panels, for one group and for two.
    for groups in ({"Semua pasien": res}, {"Pasien diabetes": res, "Semua pasien": res}):
        for fig in (eda_figures.fig_quality(groups), eda_figures.fig_age_sex(groups)):
            renderer = fig.canvas.get_renderer()
            box = fig.legends[0].get_window_extent(renderer)
            assert 0 <= box.x0 < box.x1 <= fig.bbox.width and 0 <= box.y0, (len(groups), box)
            assert box.y1 <= min(ax.get_tightbbox(renderer).y0 for ax in fig.axes), (len(groups), box)


def test_english_figures_have_no_indonesian_text(root, tmp_path):
    """--lang en (for the paper): the same figures as en_<name>, with every label in English, drawn at the text
    width of the manuscript with text of 6 pt and more, and placed there unscaled."""
    write_synthetic_eda(root, tmp_path / "gen")
    written = eda_figures.figures(root, tmp_path / "en", lang="en")
    assert sorted(f.name for f in written) == sorted(f"en_{n}.{e}" for e in ("png", "pdf") for n in (
        "lit_overview", "lit_split", "lit_reporting", "lit_auroc", "eda_icdr", "eda_referable_split", "eda_quality", "eda_age_sex"))
    assert eda_figures.EN
    lit = json.loads((root / eda_literature.LIT / eda_literature.OUT).read_text(encoding="utf-8"))
    groups = eda_figures.load_eda(root)
    assert list(groups)[0] == "Diabetes cohort"
    figs = [eda_figures.fig_lit_overview(lit), eda_figures.fig_lit_split(lit), eda_figures.fig_lit_reporting(lit),
            eda_figures.fig_lit_auroc(lit, eda_figures.our_results(root)), eda_figures.fig_icdr(groups),
            eda_figures.fig_referable_split(groups), eda_figures.fig_quality(groups), eda_figures.fig_age_sex(groups)]
    for fig in figs:
        fig.canvas.draw()  # tick labels get their text when drawn
        sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]
        assert min(sizes) >= 6, min(sizes)
    assert all(fig.get_size_inches()[0] == eda_figures.PRINT_WIDTH for fig in figs[:3] + figs[4:])  # lit_auroc is not used
    main_tex = (ROOT / "paper" / "latex" / "main.tex").read_text(encoding="utf-8")
    assert eda_figures.PRINT_WIDTH * 72.27 <= 31 * 12  # the text of the class sn-jnl is 31 pc wide
    assert len(re.findall(r"\\includegraphics\{eda/en_", main_tex)) == 7 and not re.search(r"\\includegraphics\[[^\]]*\]\{eda/", main_tex)
    said = " | ".join(texts(fig) for fig in figs).lower()
    assert "this study: diabetes cohort, per patient (f1)" in said and "not reported" in said and "female" in said
    for word in ("gambar", "pasien", "tidak", "atau", "kosong", "usia", "kelamin", "studi", "penelitian", "kurang", "ya",
                 "perempuan", "laki", "tahun", "jenis", "topik", "tabel", "kalibrasi", "kode", "validasi", "sebanding",
                 "jumlah", "pengembangan", "dirujuk", "disebut", "hanya", "angka"):
        assert not re.search(rf"(?<![\w-]){word}(?![\w-])", said), word
    eda_figures.plt.close("all")
    eda_figures.figures(root, tmp_path / "id")  # the default is Indonesian again
    assert not eda_figures.EN and "Pasien diabetes" in eda_figures.load_eda(root)


def test_gitignore_lets_in_the_eda_figures_and_the_auroc_table_only():
    if not shutil.which("git"):
        pytest.skip("git not available")

    def ignored(path):
        return subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0

    for f in ("figures/eda/eda_icdr.png", "figures/eda/lit_auroc.pdf", "docs/literature/auroc_referable.csv",
              "docs/literature/eda_literature.json", "reports/all_icdr2_fm_full/eda.json", "reports/all_icdr2_fm_full/eda.md"):
        assert not ignored(f), f
    for f in ("figures/eda/sub/photo.png", "figures/eda/photo.jpg", "figures/eda/rows.csv", "docs/literature/other.csv",
              "reports/all_icdr2_fm_full/eda.csv", "reports/all_icdr2_fm_full/eda.png"):
        assert ignored(f), f
