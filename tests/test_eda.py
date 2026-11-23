"""EDA (eda.py, eda_literature.py, eda_figures.py): synthetic labels and the public literature CSV only."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from brset_fusion import eda, eda_figures, eda_literature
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


def members(t: dict, part: str, label: str) -> list:
    """The categories of one printed row: itself, or what was merged into it."""
    return t["merged"].get(part, {}).get(label, [label])


def same(t: dict, unit, cat: pd.Series, dev: pd.Series, y: pd.Series | None):
    """Both parts of table `t` equal the counts made here, for the (merged) categories the table prints: the rows
    are a partition of the categories in use, and every count, class count and percentage is the manual one."""
    cat = cat.astype(str)
    assert t["unit"] == unit and t["dev"] and t["all"] and not t["note"]
    for part, scope in (("dev", dev), ("all", pd.Series(True, cat.index))):
        groups = {label: members(t, part, label) for label in t[part]}
        flat = [m for g in groups.values() for m in g]
        assert len(flat) == len(set(flat)) and set(cat[scope]) <= set(flat), (part, flat)
        for label, c in t[part].items():
            m = cat.isin(groups[label]) & scope
            n = int(m.sum())
            assert (c["n"], c["pct"]) == (n, pct(n, scope.sum())), (part, label)
            if part == "dev" and y is not None:
                ref, pos = int((m & y).sum()), int((scope & y).sum())
                assert (c["n_ref"], c["pct_ref"], c["n_nonref"], c["pct_nonref"], c["ref_rate"]) == (
                    ref, pct(ref, pos), n - ref, pct(n - ref, scope.sum() - pos), pct(ref, n)), label
            else:
                assert set(c) == {"n", "pct"}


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


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    r = synthetic_run(tmp_path_factory.mktemp("eda"))
    r.run()
    return r


def test_counts_equal_manual_counts(run):
    res, d = run.read(), manual(run)
    d["kelamin"] = d["kelamin"].fillna("kosong")
    dev = d["split"].isin(DEV)
    assert res["header"]["cohort"] == "all" and res["header"]["target"] == "DR_ICDR >= 2" and res["header"]["min_cell"] == 10
    assert res["header"]["class_columns"] is True and res["counts"]["images"] == {"dev": int(dev.sum()), "all": len(d)}

    # per image: ICDR, referable, age band, sex, camera, eye, quality, missing data
    for (section, name), cat in image_columns(d).items():
        same(res[section][name], "gambar", cat, dev, None if name in ("ICDR", "referable") else d["y"])
    # per patient: a patient is referable when any image is
    p = patient_frame(d)
    pdev, pat = p["split"].isin(DEV), res["patients"]
    assert res["counts"]["patients"] == {"dev": int(pdev.sum()), "all": len(p)}
    same(pat["gambar per pasien"], "pasien", p["n"].map(lambda k: str(k) if k <= 2 else "lebih dari 2"), pdev, p["y"])
    same(pat["kedua mata difoto"], "pasien", p["eyes"].map({2: "ya", 1: "tidak"}), pdev, p["y"])
    same(pat["referable"], "pasien", p["y"].map({True: "referable", False: "tidak referable"}), pdev, None)
    same(pat["ICDR tertinggi"], "pasien", p["g"], pdev, None)
    same(pat["jenis kelamin"], "pasien", p["kelamin"], pdev, p["y"])
    same(pat["usia"], "pasien", p["usia"], pdev, p["y"])
    ages = p.loc[pdev, "age"].dropna()  # per patient, from the patient's own images
    assert res["age_years"] == {"unit": "pasien", "median": round(ages.median()), "min": round(ages.min()), "max": round(ages.max())}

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
    assert all(t["merged"] == {"dev": {}, "all": {}} for k, t in others.items() if k not in ("usia", "ICDR", "ICDR tertinggi"))

    # per split, the test split included
    assert list(res["splits"]) == ["train", "val_a", "val_b", "test"]
    for s, v in res["splits"].items():
        m, pm = d["split"] == s, p["split"] == s
        assert v == {"images": int(m.sum()), "patients": int(pm.sum()),
                     "referable_images": int(d["y"][m].sum()), "pct_referable_images": pct(d["y"][m].sum(), m.sum()),
                     "referable_patients": int(p["y"][pm].sum()), "pct_referable_patients": pct(p["y"][pm].sum(), pm.sum())}
    assert {s: v["patients"] for s, v in res["splits"].items()} == run.split.value_counts().to_dict()
    md = (run.rep / "eda.md").read_text(encoding="utf-8")
    assert md.count("(per pasien)") == 5 and md.count("(per gambar)") == 12  # every table names its unit
    assert "## Aturan sel kecil" in md and "kategori digabung" in md and "- usia (per pasien, pengembangan): `50–64 atau kosong` = 50–64, kosong" in md
    check_report(res)
    patients_behind_image_cells(res, d)


def test_the_patient_group_filter_of_the_pipeline_is_used(tmp_path):
    r = synthetic_run(tmp_path, "diabetes")
    r.run()
    res, d = r.read(), manual(r)
    assert res["header"]["cohort"] == "diabetes" and 0 < len(d) < len(r.labels)
    assert res["counts"]["images"]["all"] == len(d) and res["counts"]["patients"]["all"] == d["patient_id"].nunique()
    assert sum(v["images"] for v in res["splits"].values()) == len(d)
    check_report(res)
    patients_behind_image_cells(res, d)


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
    res, d = r.read(), manual(r)
    d["kelamin"] = d["kelamin"].fillna("kosong")
    p = patient_frame(d)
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
    for name, col in (("usia", "usia"), ("jenis kelamin", "kelamin")):
        t = res["patients"][name]
        row = [k for k in t["dev"] if "tidak konsisten" in members(t, "dev", k)]
        assert len(row) == 1 and t["dev"][row[0]]["n"] == int((pdev & p[col].isin(members(t, "dev", row[0]))).sum()) >= 90
    # fewer than 10 patients have no age at all: they are pooled with the patients whose images disagree
    assert (pdev & (p["usia"] == "kosong")).sum() < 10
    assert res["patients"]["usia"]["merged"]["dev"] == {"lainnya": ["kosong", "tidak konsisten"]}
    assert "tidak konsisten" in res["header"]["notes"][6]
    check_report(res)
    patients_behind_image_cells(res, d)


# ---- the one small-cell rule: categories are merged, nothing is hidden ----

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
    # blocks of a scale (ICDR below / from the threshold): the neighbour inside the block, though grade 1 is smaller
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
    # a number that follows from the whole table: the top of the scale is merged until it is fine
    assert merged({"1": 50, "2": 85, "3": 30}, ordered="123", extra=lambda g: len(g) < 3) == [["1"], ["2", "3"]]
    assert merged({"ya": 50, "tidak": 85}, extra=lambda g: len(g) < 2) == [["ya", "tidak"]]
    assert merged({"ya": 50, "tidak": 85}, extra=lambda g: False) is None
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
    # a small category is merged with another one: both numbers are printed, as one row
    t = eda.tables("kamera", {"gambar": view({"a": 50, "b": 5, "c": 30}, {"a": 20, "b": 20, "c": 20})}, 10)["gambar"]
    assert t["dev"] == {"a": {"n": 50, "pct": pct(50, 85)}, "lainnya": {"n": 35, "pct": pct(35, 85)}}
    assert t["merged"] == {"dev": {"lainnya": ["b", "c"]}, "all": {"lainnya": ["b", "c"]}} and cells(t, "all") == [70, 75]
    # two categories and one small: one row is left, and the table says what it holds
    t = eda.tables("mata", {"gambar": view({"a": 50, "b": 5}, {"a": 20, "b": 20})}, 10)["gambar"]
    assert t["dev"] == {"semua kategori": {"n": 55, "pct": 100.0}} and t["merged"]["dev"] == {"semua kategori": ["a", "b"]}
    # the two classes of a cell count as well: 4 referable in b
    made = view({"a": 100, "b": 100, "c": 90}, {"a": 30, "b": 30, "c": 30}, {"a": 40, "b": 4, "c": 50})
    t = eda.tables("kamera", {"gambar": made}, 10)["gambar"]
    assert list(t["dev"]) == ["a", "lainnya"] and t["dev"]["lainnya"] == {
        "n": 190, "pct": pct(190, 290), "n_ref": 54, "pct_ref": pct(54, 94), "n_nonref": 136, "pct_nonref": pct(136, 196),
        "ref_rate": pct(54, 190)}
    # the test cell ("semua" minus development) counts for the "semua" categories: 3 test patients in b. The
    # development part keeps its three rows; "semua" merges b with the smallest other category
    t = eda.tables("kamera", {"gambar": view({"a": 100, "b": 100, "c": 90}, {"a": 50, "b": 3, "c": 40})}, 10)["gambar"]
    assert cells(t, "dev") == [100, 100, 90] and t["all"] == {"a": {"n": 150, "pct": pct(150, 383)}, "lainnya": {"n": 233, "pct": pct(233, 383)}}
    assert t["merged"] == {"dev": {}, "all": {"lainnya": ["b", "c"]}}
    # a cell counts patients: 12 images of 6 patients are a small cell, 12 images of 12 patients are not
    assert list(eda.tables("kamera", {"gambar": view({"a": 50, "b": 6}, {"a": 20, "b": 20}, per_patient=2)}, 10)["gambar"]["dev"]) == ["semua kategori"]
    assert list(eda.tables("kamera", {"gambar": view({"a": 50, "b": 12}, {"a": 20, "b": 20})}, 10)["gambar"]["dev"]) == ["a", "b"]
    # everything merged and still under 10 patients (the test split): that part is not printed, and says why
    t = eda.tables("kamera", {"gambar": view({"a": 50, "b": 30}, {"a": 4, "b": 3})}, 10)["gambar"]
    assert cells(t, "dev") == [50, 30] and t["all"] is None and t["note"] == {"all": eda.NOT_PRINTED.format(n=10)}
    t = eda.tables("kamera", {"gambar": view({"a": 5, "b": 3}, {"a": 40, "b": 30})}, 10)["gambar"]
    assert t["dev"] is None and set(t["note"]) == {"dev", "all"}


def test_the_development_part_does_not_depend_on_the_test_rows():
    """Review round 1: the development part comes from the development units alone. A category that only the test
    split has, or a small test count, changes the "semua" part only."""
    def table(test):
        return eda.tables("kamera", {"gambar": view({"Canon": 175, "Nikon": 60}, test, {"Canon": 80, "Nikon": 20})}, 10)["gambar"]

    before = table({"Canon": 60, "Nikon": 30})
    assert cells(before, "dev") == [175, 60] and cells(before, "all") == [235, 90]
    new = table({"Canon": 30, "Nikon": 30, "Topcon": 30})
    assert new["dev"] == before["dev"] and new["merged"]["dev"] == {}
    # Topcon has no development patient: on its own it would say so, and "semua" minus development is a number per
    # "semua" category, so it is merged with the smallest category
    assert new["all"] == {"Canon": {"n": 205, "pct": pct(205, 325)}, "lainnya": {"n": 120, "pct": pct(120, 325)}}
    assert new["merged"]["all"] == {"lainnya": ["Nikon", "Topcon"]}
    small = table({"Canon": 55, "Nikon": 4})
    assert small["dev"] == before["dev"] and small["all"] == {"semua kategori": {"n": 294, "pct": 100.0}}


def solutions(patients: int, images: int) -> set:
    """Every (one image, two images, more than two) split of `patients` that `images` allows, when a patient with
    more than two images has at least three: what a reader can solve for from the two published totals."""
    return {(a, patients - a - c, c) for a in range(patients + 1) for c in range(patients - a + 1)
            if images - a - 2 * (patients - a - c) >= 3 * c and (c or images == a + 2 * (patients - a))}


def test_patients_by_number_of_images_cannot_be_solved_from_the_totals(tmp_path):
    """Review round 1 (blocker): 5 development patients with one image and the others with two, none with more.
    The two published totals give 2 x patients - images = 5 once a reader knows that nobody has more than two
    images. The small category is merged, and the merged row is open-ended (`1 atau lebih`), so the table does not
    say that."""
    r = synthetic_run(tmp_path)
    raw = r.labels[r.labels.groupby("patient_id").cumcount() < 2]
    size, split = raw["patient_id"].map(raw.groupby("patient_id").size()), raw["patient_id"].map(r.split)
    single_dev = raw.loc[(size == 1) & split.isin(DEV), "patient_id"]
    raw = raw[(size == 2) | raw["patient_id"].isin(single_dev[:5]) | ((size == 1) & (split == "test"))]
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d = r.read(), manual(r)
    dev = d["split"].isin(DEV)
    n = d[dev].groupby("patient_id").size()
    assert (n == 1).sum() == 5 and n.max() == 2 and 2 * len(n) - dev.sum() == 5  # the solution a reader must not reach
    assert solutions(len(n), int(dev.sum())) & {(a, len(n) - a, 0) for a in range(len(n) + 1)} == {(5, len(n) - 5, 0)}
    assert res["counts"]["patients"]["dev"] == len(n) and res["counts"]["images"]["dev"] == int(dev.sum())  # both totals stay
    t = res["patients"]["gambar per pasien"]
    assert list(t["dev"]) == ["1 atau lebih"] and t["dev"]["1 atau lebih"]["n"] == len(n)
    assert t["merged"]["dev"] == {"1 atau lebih": ["1", "2", "lebih dari 2"]}  # not "1 atau 2": that would say nobody has more
    assert len({a for a, _, _ in solutions(len(n), int(dev.sum()))}) > 1  # so the patients with one image are not fixed
    # the 5 patients with one eye only are merged as well
    assert list(res["patients"]["kedua mata difoto"]["dev"]) == ["semua kategori"]
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert f"| 1 atau lebih | {len(n)} (100.0%) |" in md and "- gambar per pasien (per pasien, pengembangan): `1 atau lebih` = 1, 2, lebih dari 2" in md
    check_report(res)
    patients_behind_image_cells(res, d)


def test_two_validation_splits_of_nine_are_one_row(tmp_path):
    """Review round 2 (blocker 1): 200 patients with one image, 120 referable. val_a and val_b have 9 referable
    patients each; hidden as `<10` they still added up to the published 102 - 84 = 18, which only (9, 9) gives. They
    are one row `validasi` now, with 18 referable patients in it."""
    r = synthetic_run(tmp_path, labels=uniform(200, 1, 120))
    r.run()
    res, d = r.read(), manual(r)
    p = patient_frame(d)
    ref, size = p.groupby("split")["y"].sum(), p.groupby("split").size()
    assert (ref["train"], ref["val_a"], ref["val_b"], ref["test"]) == (84, 9, 9, 18) and list(size[["val_a", "val_b"]]) == [15, 15]
    s = res["splits"]
    assert list(s) == ["train", "validasi (val_a + val_b)", "test"]
    assert s["validasi (val_a + val_b)"] == {"images": 30, "patients": 30, "referable_images": 18, "pct_referable_images": 60.0,
                                             "referable_patients": 18, "pct_referable_patients": 60.0}
    assert s["train"]["referable_patients"] == 84 and res["patients"]["referable"]["dev"]["referable"]["n"] == 102
    check_report(res)
    patients_behind_image_cells(res, d)
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert "| validasi (val_a + val_b) | 30 | 30 | 18 (60.0%) | 18 (60.0%) |" in md and "val_a |" not in md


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
    res, d = r.read(), manual(r)
    p = patient_frame(d)
    pdev = p["split"].isin(DEV)
    assert (p.loc[pdev, "usia"] == "< 50").sum() == 9 and (d.loc[d["split"].isin(DEV), "usia"] == "< 50").sum() == 18
    assert set(p["n"]) == {2} and set(p["usia"]) == {"< 50", "≥ 65"}
    for key, n in (("patients", int(pdev.sum())), ("images", 2 * int(pdev.sum()))):
        t = res[key]["usia"]
        assert t["dev"] == {"semua rentang usia": {"n": n, "pct": 100.0, "n_ref": t["dev"]["semua rentang usia"]["n_ref"],
                                                   "pct_ref": 100.0, "n_nonref": n - t["dev"]["semua rentang usia"]["n_ref"],
                                                   "pct_nonref": 100.0, "ref_rate": 60.0}}
        assert t["merged"]["dev"] == {"semua rentang usia": ["< 50", "≥ 65"]}
    numbers = re.findall(r"\d+", json.dumps(res["images"]["usia"]) + json.dumps(res["patients"]["usia"]))
    assert "18" not in numbers and "9" not in numbers
    check_report(res)
    patients_behind_image_cells(res, d)


def test_two_icdr_grades_of_nine_images_are_one_row(tmp_path):
    """QA round 2: only 9 development images of ICDR 2 and 9 of ICDR 3, the rest ICDR 0. Hidden as two `<10` cells
    they added up to the 18 referable images, which only (9, 9) gives. They are one row `2–3` with 18 images."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    dev = raw["patient_id"].map(r.split).isin(DEV).to_numpy()
    first = (raw.groupby("patient_id").cumcount() == 0).to_numpy()
    pick = raw.index[dev & first]  # one image each of 18 development patients
    raw.loc[dev, ["DR_ICDR", "DR_SDRG"]] = "0"
    raw.loc[pick[:9], ["DR_ICDR", "DR_SDRG"]], raw.loc[pick[9:18], ["DR_ICDR", "DR_SDRG"]] = "2", "3"
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d = r.read(), manual(r)
    assert d.loc[d["split"].isin(DEV), "g"].value_counts().to_dict() == {0: int(dev.sum()) - 18, 2: 9, 3: 9}
    t = res["images"]["ICDR"]
    assert t["dev"] == {"0": {"n": int(dev.sum()) - 18, "pct": pct(dev.sum() - 18, dev.sum())}, "2–3": {"n": 18, "pct": pct(18, dev.sum())}}
    assert t["merged"]["dev"] == {"2–3": ["2", "3"]} and res["images"]["referable"]["dev"]["referable"]["n"] == 18
    assert list(res["patients"]["ICDR tertinggi"]["dev"]) == ["0", "2–3"]  # the same merged grades per patient
    check_report(res)
    patients_behind_image_cells(res, d)


def test_one_patient_with_two_images_stops_the_run(tmp_path):
    """QA round 2: 765 patients and 766 images. Whatever a table hides or merges, the two totals say that exactly
    one patient has two images. Both totals are part of every report, so the command stops and writes nothing."""
    r = synthetic_run(tmp_path)
    one = r.labels[r.labels.groupby("patient_id").cumcount() == 0]
    dev = one["patient_id"].map(r.split).isin(DEV)
    extra = r.labels[(r.labels.groupby("patient_id").cumcount() == 1) & r.labels["patient_id"].isin(one.loc[dev, "patient_id"])].iloc[:1]
    raw = pd.concat([one, extra])
    assert (raw["patient_id"].map(r.split).isin(DEV)).sum() == dev.sum() + 1 == 766
    raw.to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(SystemExit, match="the development data has between 1 and 9 patients with two or more images.*Nothing was written"):
        r.run()
    assert not (r.rep / "eda.json").exists() and not (r.rep / "eda.md").exists()
    # the same in the test split, with a development split that is fine
    test = r.labels["patient_id"].map(r.split) == "test"
    second = (r.labels.groupby("patient_id").cumcount() == 1) & test
    raw = r.labels[~test | (r.labels.groupby("patient_id").cumcount() == 0) | r.labels.index.isin(r.labels.index[second][:3])]
    raw.to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(SystemExit, match="the test split has between 1 and 9 patients with two or more images"):
        r.run()
    assert not (r.rep / "eda.json").exists()
    # one image for every patient is fine: images minus patients is 0, nobody has two
    one.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res = r.read()
    assert res["counts"]["images"] == res["counts"]["patients"] and list(res["patients"]["gambar per pasien"]["dev"]) == ["1"]
    check_report(res)


def all_tables(res: dict) -> dict:
    return {**{("patients", k): t for k, t in res["patients"].items()}, **{("images", k): t for k, t in res["images"].items()},
            **{("quality", k): t for k, t in res["quality"].items()}, **{("missing", k): t for k, t in res["missing"].items()}}


def free(n, mc=10) -> bool:
    """A number that follows from several printed ones: nobody, or at least mc."""
    return n == 0 or n >= mc


def check_report(res: dict, mc=10):
    """Every number of the report, and every number that follows from its numbers, stands for at least mc:
    no marker and no hidden cell; each cell, class cell and "semua" minus development; the total minus the other
    cells (the rows of a part add up to the total, so that is a printed cell); the per-split rows; and what the
    tables give together (patients and images of one variable, the images above the smallest number of each
    images-per-patient row, repeated eyes, one eye minus one image, inadequate on other labels only)."""
    text = json.dumps(res, ensure_ascii=False)
    assert "<10" not in text and "tersembunyi" not in text and "suppressed" not in text
    count = res["counts"]
    for (section, name), t in all_tables(res).items():
        key = "patients" if section == "patients" else "images"
        assert t["unit"] == ("pasien" if section == "patients" else "gambar") and set(t["note"]) == {p for p in ("dev", "all") if t[p] is None}
        for part in ("dev", "all"):
            if t[part] is None:
                continue
            for label, c in t[part].items():
                for k in ("n", "n_ref", "n_nonref"):
                    assert k not in c or (type(c[k]) is int and c[k] >= mc), (name, part, label, k, c[k])
                assert "n_ref" not in c or c["n_ref"] + c["n_nonref"] == c["n"]
            assert sum(cells(t, part)) == count[key][part], (name, part)  # the rows are all of it: total - others is a row
            flat = [m for label in t[part] for m in members(t, part, label)]
            assert len(flat) == len(set(flat)), (name, part)
        if t["dev"] and t["all"]:  # "semua" minus development, for every "semua" row: the test count
            for label, c in t["all"].items():
                inside = [k for k in t["dev"] if set(members(t, "dev", k)) <= set(members(t, "all", label))]
                assert c["n"] - sum(t["dev"][k]["n"] for k in inside) >= mc, (name, label)
            assert sum(len([k for k in t["dev"] if set(members(t, "dev", k)) <= set(members(t, "all", label))])
                       for label in t["all"]) == len(t["dev"]), name  # every development row lies in one "semua" row
    # one variable per patient and per image: the same merged categories
    for pname, iname in (("usia", "usia"), ("jenis kelamin", "jenis kelamin"), ("ICDR tertinggi", "ICDR"), ("referable", "referable")):
        tp, ti = res["patients"][pname], res["images"][iname]
        for part in ("dev", "all"):
            if tp[part] and ti[part]:
                gp, gi = ({frozenset(members(t, part, k)) for k in t[part]} for t in (tp, ti))
                assert all(a == b or not a & b for a in gp for b in gi), (pname, part)
    # patients by number of images against the totals: the images above the smallest number of every row
    low, ipp = {"1": 1, "2": 2, "lebih dari 2": 3}, res["patients"]["gambar per pasien"]
    spare = {}
    for part in ("dev", "all"):
        if ipp[part] and count["images"][part]:
            spare[part] = count["images"][part] - sum(min(low[m] for m in members(ipp, part, k)) * c["n"] for k, c in ipp[part].items())
            assert free(spare[part], mc), (part, spare[part])
    # both eyes: images that repeat an eye, and (with a row "1") patients with several images of one eye only
    eyes = res["patients"]["kedua mata difoto"]
    for part in ("dev", "all"):
        if eyes[part] and set(eyes[part]) == {"ya", "tidak"}:
            assert free(count["images"][part] - count["patients"][part] - eyes[part]["ya"]["n"], mc), part
            if ipp[part] and "1" in ipp[part]:
                for k in ("n", "n_ref", "n_nonref"):
                    assert k not in eyes[part]["tidak"] or free(eyes[part]["tidak"][k] - ipp[part]["1"][k], mc), (part, k)
    # at least one inadequate label minus the inadequate images of one label
    some = res["quality"]["minimal satu label kurang"]
    for part in ("dev", "all"):
        if some[part] and "ya" in some[part] and "tidak" in some[part]:
            for c in QUALITY:
                t = res["quality"][c]
                kinds = {k: {m.endswith("(kurang)") for m in members(t, part, k)} for k in (t[part] or {})}
                if kinds and all(len(v) == 1 for v in kinds.values()):
                    for k in ("n", "n_ref", "n_nonref"):
                        if k in some[part]["ya"]:
                            assert free(some[part]["ya"][k] - sum(t[part][label][k] for label, v in kinds.items() if True in v), mc), (c, part, k)
    # images minus patients (the images beyond one per patient), wherever both are printed: in all, in the test
    # split, per class, and per category of a variable that is counted both ways
    for part in ("dev", "all"):
        if count["images"][part]:
            assert free(count["images"][part] - count["patients"][part], mc), part
    if count["images"]["all"]:
        assert free(count["images"]["all"] - count["images"]["dev"] - count["patients"]["all"] + count["patients"]["dev"], mc)
    for name in ("referable", "usia", "jenis kelamin"):
        tp, ti = res["patients"][name], res["images"][name]
        for part in ("dev", "all"):
            for label in set(tp[part] or {}) & set(ti[part] or {}):
                if members(tp, part, label) == members(ti, part, label):
                    spare_images = ti[part][label]["n"] - tp[part][label]["n"]
                    assert spare_images < 0 or free(spare_images, mc), (name, part, label)
    # the per-split rows: every count, both classes and their images minus patients, and they add up to the totals
    rows = res["splits"]
    for label, v in rows.items():
        for unit in ("images", "patients"):
            assert type(v[unit]) is int and v[unit] >= mc, (label, unit)
            if f"referable_{unit}" in v:
                assert min(v[f"referable_{unit}"], v[unit] - v[f"referable_{unit}"]) >= mc, (label, unit)
        assert free(v["images"] - v["patients"], mc), label
        if "referable_images" in v:
            assert free(v["referable_images"] - v["referable_patients"], mc), label
            assert free(v["images"] - v["referable_images"] - v["patients"] + v["referable_patients"], mc), label
    dev_rows = [v for label, v in rows.items() if label != "test"]
    for unit in ("images", "patients"):
        assert sum(v[unit] for v in dev_rows) == count[unit]["dev"]
        ref = res[unit]["referable"]
        if all(f"referable_{unit}" in v for v in dev_rows):
            assert sum(v[f"referable_{unit}"] for v in dev_rows) == ref["dev"]["referable"]["n"]
        if "test" in rows:
            assert count[unit]["all"] - count[unit]["dev"] == rows["test"][unit]
            # a test count per class is printed exactly when "semua" keeps the two classes apart
            assert (f"referable_{unit}" in rows["test"]) == (set(ref["all"] or {}) == {"referable", "tidak referable"})
        else:
            assert count[unit]["all"] is None and all(t["all"] is None for t in all_tables(res).values())


def patients_behind_image_cells(res: dict, d: pd.DataFrame, mc=10):
    """With the label rows: every cell of a table per image comes from at least mc patients (the development cell,
    its two classes, and the test cell of every "semua" row)."""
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


def test_check_report_refuses_a_small_cell_a_marker_and_a_small_difference(run):
    """What check_report is for: a report that goes back to hiding (`<10`, `tersembunyi`), prints a small count or
    lets one be computed is refused."""
    good = run.read()
    check_report(good)

    def broken(change):
        res = json.loads(json.dumps(good))
        change(res)
        with pytest.raises(AssertionError):
            check_report(res)

    broken(lambda r: r["images"]["kamera"]["dev"]["NIKON NF5050"].update(n="<10", pct=None))       # the old marker
    broken(lambda r: r["images"]["kamera"]["dev"]["NIKON NF5050"].update(n="tersembunyi", pct=None))
    broken(lambda r: r["images"]["kamera"]["dev"]["NIKON NF5050"].update(n=9))                      # a small cell
    broken(lambda r: r["images"]["kamera"]["dev"]["NIKON NF5050"].update(n_ref=9))                  # a small class
    broken(lambda r: r["images"]["kamera"]["all"]["NIKON NF5050"].update(n=r["images"]["kamera"]["dev"]["NIKON NF5050"]["n"] + 9))  # test = 9
    broken(lambda r: r["splits"]["val_a"].update(referable_patients=9))                             # a split class
    broken(lambda r: r["splits"]["val_a"].update(patients=r["splits"]["val_a"]["referable_patients"] + 9))
    broken(lambda r: r["splits"]["val_a"].update(images=r["splits"]["val_a"]["patients"] + 1))     # one patient with two images
    broken(lambda r: r["splits"]["val_a"].update(referable_images=r["splits"]["val_a"]["referable_patients"] + 2))
    broken(lambda r: r["patients"]["usia"]["merged"]["dev"].update({"< 50": ["< 50", "≥ 65"]}))    # rows that overlap
    broken(lambda r: r["counts"]["images"].update(dev=r["counts"]["images"]["dev"] + 3))            # total - rows = 3
    # the tables per patient and per image of one variable must share their merged categories
    broken(lambda r: r["images"]["usia"]["merged"]["dev"].update({"50–64 atau kosong": ["50–64"], "≥ 65": ["≥ 65", "kosong"]}))


def test_a_report_with_small_categories_merges_them(tmp_path):
    """A rare camera, an undocumented focus value and a few rows without sex: each is merged, none is hidden."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    raw.loc[raw.index[:6], "camera"], raw.loc[raw.index[10:14], "focus"], raw.loc[raw.index[20:23], "patient_sex"] = "Topcon", "0", ""
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d = r.read(), manual(r)
    d["kelamin"] = d["kelamin"].fillna("kosong")
    dev = d["split"].isin(DEV)
    for (section, name), cat in image_columns(d).items():
        same(res[section][name], "gambar", cat, dev, None if name in ("ICDR", "referable") else d["y"])
    assert res["images"]["kamera"]["merged"]["dev"] == {"lainnya": ["NIKON NF5050", "Topcon"]}
    assert res["quality"]["focus"]["merged"]["dev"] == {"lainnya": ["0 (kurang)", "2 (kurang)"]}
    # the 3 rows without sex are single images of patients whose other image has it: per patient nobody is
    # `kosong`, and per image they are merged with the smaller category. Both tables use that merged category.
    for key in ("patients", "images"):
        assert list(res[key]["jenis kelamin"]["dev"]) == ["perempuan", "lainnya"]
        assert res[key]["jenis kelamin"]["merged"]["dev"] == {"lainnya": ["laki-laki", "kosong"]}
    check_report(res)
    patients_behind_image_cells(res, d)
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert "<10" not in md and "tersembunyi" not in md and "- kamera (per gambar, pengembangan): `lainnya` = NIKON NF5050, Topcon" in md


def test_a_split_with_a_small_class_is_merged_and_the_report_is_written(tmp_path):
    """A small class in a split does not stop the run and hides nothing: the validation splits become one row, and
    the development splits one row when that is still small. A test split with a small class keeps its row without
    the class, and "semua" is merged so that the class cannot be computed."""
    r = synthetic_run(tmp_path / "200", n=200)
    r.run()
    res, d = r.read(), manual(r)
    p = patient_frame(d)
    ref, size = p.groupby("split")["y"].sum(), p.groupby("split").size()
    assert ref["val_a"] < 10 and ref["val_b"] < 10 <= ref["val_a"] + ref["val_b"] and size.min() >= 10
    assert list(res["splits"]) == ["train", "validasi (val_a + val_b)", "test"]
    assert res["splits"]["validasi (val_a + val_b)"]["referable_patients"] == int(ref["val_a"] + ref["val_b"])
    assert res["splits"]["train"]["referable_patients"] == int(ref["train"])
    check_report(res)
    patients_behind_image_cells(res, d)

    # smaller still: 9 patients in val_a and in val_b, and fewer than 10 referable patients in both together and
    # in the test split. One development row; the test row has no class, and no table has classes under "semua".
    r = synthetic_run(tmp_path / "120", n=120)
    r.run()
    res, d = r.read(), manual(r)
    p = patient_frame(d)
    ref, size = p.groupby("split")["y"].sum(), p.groupby("split").size()
    assert size["val_a"] < 10 and size["val_b"] < 10 and ref["val_a"] + ref["val_b"] < 10 and ref["test"] < 10
    dev_ref = int(ref[list(DEV)].sum())
    assert res["splits"] == {
        "pengembangan (train + val_a + val_b)": {
            "images": int(d["split"].isin(DEV).sum()), "patients": int(size[list(DEV)].sum()),
            "referable_images": int(d.loc[d["split"].isin(DEV), "y"].sum()), "pct_referable_images": pct(d.loc[d["split"].isin(DEV), "y"].sum(), d["split"].isin(DEV).sum()),
            "referable_patients": dev_ref, "pct_referable_patients": pct(dev_ref, size[list(DEV)].sum())},
        "test": {"images": int((d["split"] == "test").sum()), "patients": int(size["test"])}}
    for key in ("patients", "images"):
        assert list(res[key]["referable"]["dev"]) == ["referable", "tidak referable"]
        assert res[key]["referable"]["all"] == {"semua kategori": {"n": res["counts"][key]["all"], "pct": 100.0}}
    check_report(res)
    patients_behind_image_cells(res, d)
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
    assert all(isinstance(v, int) for k, v in res["age_years"].items() if k != "unit")
    # nothing longer than a table: no list of per-row values anywhere
    longest = max(len(v) for v in json.dumps(res).split('"') if re.fullmatch(r"[\d., \[\]:-]+", v))
    assert longest < 20


def test_a_column_with_many_values_is_not_printed():
    with pytest.raises(SystemExit, match="camera has more than schema.low_cardinality_max distinct values"):
        eda._few([f"cam{k}" for k in range(21)], {"schema": {"low_cardinality_max": 20}}, "camera")


def strip_test(d):
    """The report without everything that may use rows of the test split: the "semua" part of every table (its
    rows, merged categories and note) and of the totals, and the test row of the per-split table."""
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
    after = r.read()
    assert strip_test(after) == strip_test(before)  # every development column is the same, cell for cell
    for section, name in (("splits", "test"), ("images", "kamera"), ("images", "ICDR"), ("quality", "focus")):
        assert after[section][name] != before[section][name]
    assert after["counts"] == before["counts"]  # the same rows, with other values

    # section 6, the test split: equal to the counts made here
    d = manual(r)
    m = d["split"] == "test"
    pat = d[m].groupby("patient_id")["y"].max()
    assert after["splits"]["test"] == {
        "images": int(m.sum()), "patients": len(pat), "referable_images": int(d["y"][m].sum()),
        "pct_referable_images": pct(d["y"][m].sum(), m.sum()), "referable_patients": int(pat.sum()),
        "pct_referable_patients": pct(pat.sum(), len(pat))}
    assert after["splits"]["test"]["referable_images"] == before["splits"]["test"]["referable_images"] + 20
    canon, nikon = (before["images"]["kamera"][p] for p in ("dev", "all"))
    assert after["images"]["kamera"]["all"]["Canon CR"]["n"] == (
        canon["Canon CR"]["n"] + nikon["NIKON NF5050"]["n"] - canon["NIKON NF5050"]["n"])  # the swap
    # every test image now has focus 2: none with focus 1 is left there, so under "semua" the two values are one row
    assert list(after["quality"]["focus"]["all"]) == ["semua kategori"] and list(after["quality"]["focus"]["dev"]) == ["1 (memadai)", "2 (kurang)"]
    check_report(after)

    # review round 1: values that only the test split has (a camera, a focus value, a sex left empty) change no
    # development cell and add no category to a development part; they are part of a "semua" row only
    raw = r.labels.copy()
    half = raw.index[test][::2]
    raw.loc[half, "camera"], raw.loc[half, "focus"] = "Topcon TRC", "3"
    raw.loc[raw.index[test][:40], "patient_sex"] = ""
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    new = r.read()
    assert strip_test(new) == strip_test(before)
    assert list(new["images"]["kamera"]["dev"]) == ["Canon CR", "NIKON NF5050"] and new["images"]["kamera"]["merged"]["dev"] == {}
    assert new["images"]["kamera"]["merged"]["all"] == {"lainnya": ["NIKON NF5050", "Topcon TRC"]}
    nikon = new["images"]["kamera"]["dev"]["NIKON NF5050"]["n"]
    assert new["images"]["kamera"]["all"]["lainnya"]["n"] == nikon + len(half) + int((raw.loc[test, "camera"] == "NIKON NF5050").sum())
    assert "3 (kurang)" in [m for g in new["quality"]["focus"]["merged"]["all"].values() for m in g]
    assert "3 (kurang)" not in json.dumps(new["quality"]["focus"]["merged"]["dev"]) + json.dumps(new["quality"]["focus"]["dev"])
    assert "Topcon TRC" in (r.rep / "eda.md").read_text(encoding="utf-8")
    check_report(new)
    patients_behind_image_cells(new, manual(r).assign(kelamin=lambda x: x["kelamin"].fillna("kosong")))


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
    assert "50–64 atau kosong" in said
    # a table that is not printed, and a quality label whose values were merged into one row: no bar, and it says so
    res["patients"]["usia"].update(dev=None, note={"dev": "tidak diterbitkan"})
    focus = res["quality"]["focus"]
    focus["dev"] = {"semua kategori": {"n": 100, "pct": 100.0, "n_ref": 40, "pct_ref": 100.0, "n_nonref": 60, "pct_nonref": 100.0, "ref_rate": 40.0}}
    focus["merged"]["dev"] = {"semua kategori": ["1 (memadai)", "2 (kurang)"]}
    assert "tabel ini tidak diterbitkan" in texts(eda_figures.fig_age_sex({"Semua pasien": res}))
    fig = eda_figures.fig_quality({"Semua pasien": res})
    assert [b.get_height() for b in fig.axes[0].patches][0] == 0 and "–" in texts(fig).split(" | ")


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
