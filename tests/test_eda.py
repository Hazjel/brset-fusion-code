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
SMALL, HIDDEN = "<10", "tersembunyi"
FOLDER = {"diabetes": "diabetes_icdr2_fm_full", "all": "all_icdr2_fm_full"}


def lock(rep: Path, *statuses):
    rep.mkdir(parents=True, exist_ok=True)
    (rep / eda.LOCK).write_text(json.dumps({"attempts": [
        {"attempt": k + 1, "status": s, "started_utc": "2026-11-22T14:00:00+00:00",
         **({"finished_utc": "2026-11-22T15:00:00+00:00"} if s != "started" else {})} for k, s in enumerate(statuses)]}))


def synthetic_run(tmp: Path, cohort="all", n=900, seed=1):
    """Synthetic labels, the patient split of `cohort` and a completed holdout lock. Ages carry `.37`, so a single
    age that reached a report would be seen. Returns an object with run() = the EDA command, read() = its JSON."""
    tmp.mkdir(parents=True, exist_ok=True)
    labels = make_labels(n, seed=seed)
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


def pct(n, total):
    return round(100 * n / total, 1)


def marked(n, hidden: bool):
    """What a count is written as: itself, `<10` when hidden and small, `tersembunyi` when hidden and not small."""
    return (SMALL if n < 10 else HIDDEN) if hidden else n


def same(t: dict, unit, cat: pd.Series, dev: pd.Series, y: pd.Series | None, hide=(), hide_all=()):
    """Both parts of table `t` equal the counts made here. `hide` / `hide_all`: the categories whose development /
    "semua" count is expected to be hidden; `hide` may also name class cells as (category, "class")."""
    cat = cat.astype(str)
    assert t["unit"] == unit and set(t["dev"]) == set(cat[dev]) and set(t["all"]) == set(cat)
    for k, c in t["dev"].items():
        m = cat == k
        n = int((m & dev).sum())
        assert (c["n"], c["pct"]) == ((marked(n, True), None) if k in hide else (n, pct(n, dev.sum()))), k
        if y is None:
            assert "n_ref" not in c
        else:
            ref, pos, h = int((m & dev & y).sum()), int((dev & y).sum()), k in hide or (k, "class") in hide
            assert (c["n_ref"], c["pct_ref"], c["n_nonref"], c["pct_nonref"], c["ref_rate"]) == (
                (marked(ref, True), None, marked(n - ref, True), None, None) if h else
                (ref, pct(ref, pos), n - ref, pct(n - ref, dev.sum() - pos), pct(ref, n))), k
    for k, c in t["all"].items():
        n = int((cat == k).sum())
        assert (c["n"], c["pct"]) == ((marked(n, True), None) if k in hide_all else (n, pct(n, len(cat)))), k


def per_patient(d: pd.DataFrame, col: str) -> pd.Series:
    """A patient's value: the one value recorded on their images, `kosong` if none, `tidak konsisten` if several."""
    def one(v):
        v = set(v) - {"kosong"}
        return "kosong" if not v else v.pop() if len(v) == 1 else "tidak konsisten"
    return d.groupby("patient_id")[col].agg(one)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    r = synthetic_run(tmp_path_factory.mktemp("eda"))
    r.run()
    return r


def test_counts_equal_manual_counts(run):
    res, d = run.read(), manual(run)
    dev = d["split"].isin(DEV)
    assert res["header"]["cohort"] == "all" and res["header"]["target"] == "DR_ICDR >= 2" and res["header"]["min_cell"] == 10
    assert res["counts"]["images"] == {"dev": int(dev.sum()), "all": len(d)}

    # per image: ICDR, referable, age band, sex, camera, eye, quality, missing data
    # ICDR 4 has fewer than 10 images in the test split, so its "semua" cell and one more of the referable grades
    # are hidden (complement inside ICDR 2-4, whose total is the published referable count)
    test_n = d.loc[~dev, "g"].value_counts()
    assert test_n[4] < 10 and test_n[[2, 3]].idxmin() == 3
    img = res["images"]
    same(img["ICDR"], "gambar", d["g"], dev, None, hide_all=("3", "4"))
    same(img["referable"], "gambar", d["y"].map({True: "referable", False: "tidak referable"}), dev, None)
    same(img["usia"], "gambar", d["usia"], dev, d["y"])
    same(img["jenis kelamin"], "gambar", d["kelamin"], dev, d["y"])
    same(img["kamera"], "gambar", d["camera"], dev, d["y"])
    same(img["mata"], "gambar", d["mata"], dev, d["y"])
    for c in QUALITY:
        same(res["quality"][c], "gambar", d[f"q_{c}"], dev, d["y"])
    same(res["quality"]["minimal satu label kurang"], "gambar", d["any_bad"], dev, d["y"])
    same(res["missing"]["diabetes_time"], "gambar", pd.Series(np.where(d["diabetes_time"] == "", "kosong", "terisi"), d.index), dev, d["y"])
    same(res["missing"]["insulin_use"], "gambar", pd.Series(np.where(d["insulin_use"] == "", "kosong", "terisi"), d.index), dev, d["y"])
    assert list(img["usia"]["dev"]) == ["< 50", "50–64", "≥ 65", "kosong"] and list(img["ICDR"]["dev"]) == list("01234")

    # per patient: a patient is referable when any image is
    g = d.groupby("patient_id")
    p = pd.DataFrame({"n": g.size(), "y": g["y"].max(), "g": g["g"].max(), "eyes": g["exam_eye"].nunique(),
                      "split": g["split"].first(), "usia": per_patient(d, "usia"), "kelamin": per_patient(d, "kelamin"),
                      "age": g["age"].median()})
    pdev, pat = p["split"].isin(DEV), res["patients"]
    assert res["counts"]["patients"] == {"dev": int(pdev.sum()), "all": len(p)}
    same(pat["gambar per pasien"], "pasien", p["n"].map(lambda k: str(k) if k <= 2 else "lebih dari 2"), pdev, p["y"])
    same(pat["kedua mata difoto"], "pasien", p["eyes"].map({2: "ya", 1: "tidak"}), pdev, p["y"])
    same(pat["referable"], "pasien", p["y"].map({True: "referable", False: "tidak referable"}), pdev, None)
    assert p.loc[~pdev, "g"].value_counts()[4] < 10
    same(pat["ICDR tertinggi"], "pasien", p["g"], pdev, None, hide_all=("3", "4"))
    same(pat["jenis kelamin"], "pasien", p["kelamin"], pdev, p["y"])
    # fewer than 10 patients have no age on any image: that cell is hidden, with the smallest other age band
    assert (p["usia"][pdev] == "kosong").sum() < 10 and p["usia"][pdev].value_counts().drop("kosong").idxmin() == "50–64"
    assert (p["usia"] == "kosong").sum() < 10 and p["usia"].value_counts().drop("kosong").idxmin() == "50–64"
    same(pat["usia"], "pasien", p["usia"], pdev, p["y"], hide=("50–64", "kosong"), hide_all=("50–64", "kosong"))
    ages = p.loc[pdev, "age"].dropna()  # per patient, from the patient's own images
    assert res["age_years"] == {"unit": "pasien", "median": round(ages.median()), "min": round(ages.min()), "max": round(ages.max())}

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


def test_the_patient_group_filter_of_the_pipeline_is_used(tmp_path):
    r = synthetic_run(tmp_path, "diabetes")
    r.run()
    res, d = r.read(), manual(r)
    assert res["header"]["cohort"] == "diabetes" and 0 < len(d) < len(r.labels)
    assert res["counts"]["images"]["all"] == len(d) and res["counts"]["patients"]["all"] == d["patient_id"].nunique()
    assert sum(v["images"] for v in res["splits"].values()) == len(d)


def test_patient_demographics_that_differ_between_images_are_named(tmp_path):
    """Sex and age band per patient come from the patient's images: a recorded value wins over a missing one, and
    images that disagree make the patient `tidak konsisten` instead of counting them in some band."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    first = raw.groupby("patient_id").cumcount() == 0
    two = raw["patient_id"].map(raw.groupby("patient_id").size()) >= 2
    pats = raw.loc[two, "patient_id"].unique()
    a, b, c = pats[:30], pats[30:60], pats[60:90]
    raw.loc[first & raw["patient_id"].isin(a), "patient_sex"] = raw["patient_sex"].map({"1": "2", "2": "1"})  # disagree
    raw.loc[first & raw["patient_id"].isin(b), "patient_age"] = "20.37"   # one image under 50,
    raw.loc[~first & raw["patient_id"].isin(b), "patient_age"] = "80.37"  # the others 65 or more
    raw.loc[first & raw["patient_id"].isin(c), ["patient_age", "patient_sex"]] = ""  # one image without the values
    raw.loc[~first & raw["patient_id"].isin(c), ["patient_age", "patient_sex"]] = ["55.37", "2"]
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res, d = r.read(), manual(r)
    d["kelamin"] = d["kelamin"].fillna("kosong")
    p = pd.DataFrame({"y": d.groupby("patient_id")["y"].max(), "split": d.groupby("patient_id")["split"].first(),
                      "usia": per_patient(d, "usia"), "kelamin": per_patient(d, "kelamin")})
    pdev = p["split"].isin(DEV)
    assert (p["kelamin"] == "tidak konsisten").sum() == 30 and (p["usia"] == "tidak konsisten").sum() == 30
    assert set(p.loc[c, "usia"]) == {"50–64"} and set(p.loc[c, "kelamin"]) == {"perempuan"}  # the recorded value
    assert p.loc[pdev, "kelamin"].value_counts()["tidak konsisten"] >= 10
    for name, col in (("usia", "usia"), ("jenis kelamin", "kelamin")):
        t = res["patients"][name]
        assert list(t["dev"])[-1] == "tidak konsisten" and t["unit"] == "pasien"
        for k, cell in t["dev"].items():
            n = int((pdev & (p[col] == k)).sum())
            assert cell["n"] in (n, marked(n, True)) and (cell["n"] == n or cell["pct"] is None), (name, k)
    # sex has no small cell here, so its count is printed (in the age table it is the hidden partner of `kosong`)
    assert res["patients"]["jenis kelamin"]["dev"]["tidak konsisten"]["n"] == int((pdev & (p["kelamin"] == "tidak konsisten")).sum())
    # per image nothing is merged: the image table has no such category
    assert "tidak konsisten" not in res["images"]["usia"]["dev"] and "tidak konsisten" not in res["images"]["jenis kelamin"]["dev"]
    assert "tidak konsisten" in res["header"]["notes"][6]


def cells(t: dict, part: str, key: str = "n") -> list:
    return [c[key] for c in t[part].values()]


def hidden(v) -> bool:
    return isinstance(v, str)


def no_back_calculation(t: dict, linked=()):
    """No hidden count can be computed from the visible ones: never exactly one hidden cell in a column (the column
    total is published), a class count only hidden together with the other class, and never exactly one category
    whose test count ("semua" minus development) is not computable while the others are. A category that a part
    does not list has no unit there, which a reader knows. linked: the fixed categories of a table that is tied to
    a second total; there one hidden count means every count of the column is hidden, under one marker."""
    for part, keys in (("dev", ("n", "n_ref", "n_nonref")), ("all", ("n",))):
        for key in keys:
            if t[part] and key in next(iter(t[part].values())):
                assert sum(map(hidden, cells(t, part, key))) != 1, (part, key)
        for c in t[part].values():
            for key in ("", "_ref", "_nonref"):  # a hidden count has no percentage
                if f"n{key}" in c and hidden(c[f"n{key}"]):
                    assert c[f"pct{key}"] is None and c[f"n{key}"] in (SMALL, HIDDEN)
            if "n_ref" in c:
                assert hidden(c["n_ref"]) == hidden(c["n_nonref"]) and (not hidden(c["n"]) or hidden(c["n_ref"]))
                assert c["ref_rate"] is None or not hidden(c["n_ref"])
    unknown = [k for k, c in t["all"].items() if hidden(c["n"]) or (k in t["dev"] and hidden(t["dev"][k]["n"]))]
    assert len(unknown) != 1 or len(t["all"]) == 1, unknown
    if linked:
        for part in ("dev", "all"):
            if any(map(hidden, cells(t, part))):
                assert list(t[part]) == list(linked) and set(cells(t, part)) == {HIDDEN}, part
        assert not any(map(hidden, cells(t, "dev"))) or any(map(hidden, cells(t, "all")))


def units(dev: dict, test: dict, ref: dict | None = None):
    """cat, dev mask and class of made-up units: `dev[c]` development units of category c, `ref[c]` of them
    referable, `test[c]` test units."""
    cat = [c for c, n in dev.items() for _ in range(n)] + [c for c, n in test.items() for _ in range(n)]
    mask = [True] * sum(dev.values()) + [False] * sum(test.values())
    y = None if ref is None else [int(k < ref[c]) for c, n in dev.items() for k in range(n)] + [0] * sum(test.values())
    return cat, mask, y


def test_small_cells_are_hidden_with_the_cell_that_would_give_them_away():
    # a count under 10 is `<10`, without a percentage; the other cell of the column would give it away from the total
    t = eda.table(*units({"a": 50, "b": 5}, {"a": 20, "b": 20}), 10, "gambar")
    assert t["dev"] == {"a": {"n": HIDDEN, "pct": None}, "b": {"n": SMALL, "pct": None}} and t["unit"] == "gambar"
    assert cells(t, "all") == [70, 25]  # no test count is published, so these give nothing away
    no_back_calculation(t)

    # with three categories only one more cell is hidden: the smallest, and the rest stays
    t = eda.table(*units({"a": 50, "b": 5, "c": 30}, {"a": 20, "b": 20, "c": 20}), 10, "gambar")
    assert cells(t, "dev") == [50, SMALL, HIDDEN] and cells(t, "dev", "pct") == [pct(50, 85), None, None]
    no_back_calculation(t)

    # class counts: 4 referable in b. The total of b stays, so its non-referable count is hidden too, and in each
    # class column a second cell
    t = eda.table(*units({"a": 100, "b": 100, "c": 100}, {"a": 30, "b": 30, "c": 30}, {"a": 40, "b": 4, "c": 50}), 10, "gambar")
    assert cells(t, "dev") == [100, 100, 100] and (t["dev"]["b"]["n_ref"], t["dev"]["b"]["n_nonref"]) == (SMALL, HIDDEN)
    assert t["dev"]["b"]["pct_ref"] is None and t["dev"]["b"]["pct_nonref"] is None and t["dev"]["b"]["ref_rate"] is None
    no_back_calculation(t)

    # the "semua" column: all - dev would give a test count of 3 for b, so the all cell of b is hidden and one more
    t = eda.table(*units({"a": 100, "b": 100, "c": 100}, {"a": 50, "b": 3, "c": 60}), 10, "gambar")
    assert cells(t, "dev") == [100, 100, 100] and cells(t, "all") == [HIDDEN, HIDDEN, 160]
    assert cells(t, "all", "pct") == [None, None, pct(160, 413)]
    no_back_calculation(t)

    # ICDR: the totals of grades 0-1 and 2-4 are published (the referable counts), so the complement of the small
    # grade 3 is taken among the referable grades. Without the blocks it would be grade 1, and grade 3 would follow
    # from the referable total.
    grades = units({"0": 500, "1": 12, "2": 100, "3": 5, "4": 30}, {g: 20 for g in "01234"})
    t = eda.table(*grades, 10, "gambar", order=list("01234"), blocks=[["0", "1"], ["2", "3", "4"]])
    assert cells(t, "dev") == [500, 12, 100, SMALL, HIDDEN]
    assert cells(eda.table(*grades, 10, "gambar", order=list("01234")), "dev") == [500, HIDDEN, 100, SMALL, 30]
    for block in (["0", "1"], ["2", "3", "4"]):
        no_back_calculation({part: {g: t[part][g] for g in block} for part in ("dev", "all")})

    # a table whose test counts are published elsewhere (totals, referable counts): a hidden development cell with
    # a visible "semua" cell would follow from all - test, so the "semua" cell is hidden with it
    made = units({"referable": 6, "tidak referable": 300}, {"referable": 40, "tidak referable": 60})
    assert cells(eda.table(*made, 10, "pasien", test_published=True), "all") == [HIDDEN, HIDDEN]
    assert cells(eda.table(*made, 10, "pasien"), "all") == [46, 360]


def test_the_development_part_does_not_depend_on_the_test_rows():
    """Review: a category that only the test split has used to be listed in the development part with a count of 0,
    which hid a second development cell. The development part comes from the development units alone."""
    before = eda.table(*units({"Canon": 175}, {"Canon": 60}, {"Canon": 80}), 10, "gambar")
    after = eda.table(*units({"Canon": 175}, {"Canon": 30, "Topcon": 30}, {"Canon": 80}), 10, "gambar")
    assert after["dev"] == before["dev"] == {"Canon": {"n": 175, "pct": 100.0, "n_ref": 80, "pct_ref": 100.0, "n_nonref": 95,
                                                       "pct_nonref": 100.0, "ref_rate": pct(80, 175)}}
    assert after["all"] == {"Canon": {"n": 205, "pct": pct(205, 235)}, "Topcon": {"n": 30, "pct": pct(30, 235)}}
    # a small test-only category: its "semua" cell is its test count, so it is hidden, with a second cell
    small = eda.table(*units({"Canon": 175}, {"Canon": 55, "Topcon": 5}, {"Canon": 80}), 10, "gambar")
    assert small["dev"] == before["dev"] and cells(small, "all") == [HIDDEN, SMALL]
    no_back_calculation(small)


def solutions(patients: int, images: int) -> set:
    """Every (one image, two images, more than two) split of `patients` that `images` allows, when a patient with
    more than two images has at least three: what a reader can solve for from the two published totals."""
    return {(a, patients - a - c, c) for a in range(patients + 1) for c in range(patients - a + 1)
            if images - a - 2 * (patients - a - c) >= 3 * c and (c or images == a + 2 * (patients - a))}


def test_patients_by_number_of_images_cannot_be_solved_from_the_totals():
    """Review (blocker): 5 patients with one image and 85 with two, none with more. `<10` and its hidden partner are
    two unknowns, and the published totals give two equations: 2 x 90 - 175 = 5. The table is tied to both totals,
    so every category is listed, the empty one too, and the whole column is hidden under one marker."""
    dev, test = {"1": 5, "2": 85, "lebih dari 2": 0}, {"1": 15, "2": 25, "lebih dari 2": 0}
    order = list(dev)
    assert solutions(90, 175) & {(a, b, 0) for a in range(91) for b in range(91)} == {(5, 85, 0)}  # the leak, if c = 0 is known
    plain = eda.table(*units(dev, test), 10, "pasien", order=order)
    assert plain["dev"] == {"1": {"n": SMALL, "pct": None}, "2": {"n": HIDDEN, "pct": None}}  # says that nobody has more than two
    t = eda.table(*units(dev, test, {"1": 2, "2": 40, "lebih dari 2": 0}), 10, "pasien", order=order, linked=True)
    assert cells(t, "dev") == [HIDDEN] * 3 and list(t["dev"]) == order  # not `<10`: that would bound the solution
    assert cells(t, "all") == [HIDDEN] * 3 and list(t["all"]) == order  # "semua" must not say it either
    assert all(c["n_ref"] == c["n_nonref"] == HIDDEN and c["pct"] is None for c in t["dev"].values())
    no_back_calculation(t, order)
    assert len({a for a, _, _ in solutions(90, 175)}) > 1  # with the third category unknown, one image is not fixed

    # nothing to hide: the table is as before, and a category without patients is not listed
    t = eda.table(*units({"1": 50, "2": 85, "lebih dari 2": 0}, {"1": 15, "2": 25, "lebih dari 2": 0}), 10, "pasien",
                  order=order, linked=True)
    assert cells(t, "dev") == [50, 85] and cells(t, "all") == [65, 110]
    # a small test count hides the whole "semua" column, and leaves the development column as it is
    t = eda.table(*units({"1": 50, "2": 85, "lebih dari 2": 0}, {"1": 4, "2": 25, "lebih dari 2": 0}), 10, "pasien",
                  order=order, linked=True)
    assert cells(t, "dev") == [50, 85] and cells(t, "all") == [HIDDEN] * 3 and list(t["all"]) == order
    no_back_calculation(t, order)


def test_a_report_with_few_single_image_patients_hides_both_linked_tables(tmp_path):
    """The same case through the command: every patient has two images but 5 development patients with one."""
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
    assert res["counts"]["patients"]["dev"] == len(n) and res["counts"]["images"]["dev"] == int(dev.sum())  # both totals stay
    for name, order in (("gambar per pasien", ["1", "2", "lebih dari 2"]), ("kedua mata difoto", ["ya", "tidak"])):
        t = res["patients"][name]
        no_back_calculation(t, order)
        assert cells(t, "dev") == cells(t, "all") == [HIDDEN] * len(order), name
    assert len({a for a, _, _ in solutions(len(n), int(dev.sum()))}) > 1
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert "| lebih dari 2 | tersembunyi | tersembunyi | tersembunyi | tersembunyi |" in md


def all_tables(res: dict) -> dict:
    return {**{f"pasien: {k}": t for k, t in res["patients"].items()}, **res["images"], **res["quality"], **res["missing"]}


LINKED = {"pasien: gambar per pasien": ["1", "2", "lebih dari 2"], "pasien: kedua mata difoto": ["ya", "tidak"]}


def check_report(res: dict):
    """Every table of a report, the ICDR tables per block, and the totals: no hidden count follows from the rest."""
    for name, t in all_tables(res).items():
        for block in ([["0", "1"], ["2", "3", "4"]] if "ICDR" in name else [None]):
            sub = t if block is None else {part: {k: c for k, c in t[part].items() if k in block} for part in ("dev", "all")}
            no_back_calculation(sub, LINKED.get(name, ()))
    for key, unit in (("images", "images"), ("patients", "patients")):
        ref, s = res[key]["referable"], res["splits"]
        cnt = {k: s[k][unit] for k in s}
        pos = {k: s[k][f"referable_{unit}"] for k in s}
        for name in ("referable", "tidak referable"):
            # per split the class count is the published one, or units minus it: hidden when either is
            split = {k: hidden(pos[k]) or (name != "referable" and hidden(cnt[k])) for k in s}
            d, a = (hidden(ref[p][name]["n"]) if name in ref[p] else False for p in ("dev", "all"))
            assert sum(split[k] for k in DEV) != 1 or d, (key, name)  # development splits add up to the development count
            assert d + split["test"] + a != 1, (key, name)            # development + test = all
            # the ICDR grades of a class add up to its count
            icdr = res[key]["ICDR" if key == "images" else "ICDR tertinggi"]
            for part, h in (("dev", d), ("all", a)):
                assert not h or all(map(hidden, cells(icdr, part))), (key, part)
        total = [hidden(res["counts"][key]["dev"]), hidden(cnt["test"]), hidden(res["counts"][key]["all"])]
        assert sum(total) != 1 and sum(hidden(cnt[k]) for k in DEV) != 1, key
        for k in s:  # a hidden count has no percentage
            assert s[k][f"pct_referable_{unit}"] is None or not hidden(pos[k])


def test_every_table_of_a_report_with_small_cells_resists_back_calculation(tmp_path):
    """A rare camera, an undocumented focus value and a few rows without sex: cells under 10 in three tables."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    raw.loc[raw.index[:6], "camera"], raw.loc[raw.index[10:14], "focus"], raw.loc[raw.index[20:23], "patient_sex"] = "Topcon", "0", ""
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res = r.read()
    assert sum(c["n"] == SMALL for t in all_tables(res).values() for c in t["dev"].values()) >= 4
    check_report(res)
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert f"| {SMALL} |" in md and HIDDEN in md
    assert res["images"]["kamera"]["dev"]["Topcon"]["n"] == SMALL and res["quality"]["focus"]["dev"]["0 (kurang)"]["n"] == SMALL
    assert res["images"]["jenis kelamin"]["dev"]["kosong"]["n"] == SMALL and res["images"]["jenis kelamin"]["dev"]["kosong"]["pct"] is None


def test_a_split_with_a_small_class_hides_cells_and_still_writes_the_report(tmp_path):
    """Manager decision: a small class in a split does not stop the run. Its count and percentage are hidden, with
    the partner cells that would give it away; the rest of the report is written."""
    r = synthetic_run(tmp_path / "200", n=200)
    r.run()
    res, d = r.read(), manual(r)
    p = pd.DataFrame({"y": d.groupby("patient_id")["y"].max(), "split": d.groupby("patient_id")["split"].first()})
    ref, size = p.groupby("split")["y"].sum(), p.groupby("split").size()
    assert ref["val_a"] < 10 and ref["val_b"] < 10 <= ref["val_a"] + ref["val_b"] and size.min() >= 10
    s = res["splits"]
    for k in ("val_a", "val_b"):  # the two small classes hide each other: their sum is known and is 10 or more
        assert (s[k]["referable_patients"], s[k]["pct_referable_patients"]) == (SMALL, None)
        assert s[k]["patients"] == int(size[k])  # the number of patients is no small cell
    assert (s["train"]["referable_patients"], s["train"]["pct_referable_patients"]) == (int(ref["train"]), pct(ref["train"], size["train"]))
    assert res["patients"]["referable"]["dev"]["referable"]["n"] == int(ref[list(DEV)].sum())  # the development total stays
    assert s["val_a"]["referable_images"] >= 10  # per image the class is not small, and is printed
    check_report(res)
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert f"| val_a | {s['val_a']['images']} | {s['val_a']['patients']} |" in md and f"| {SMALL} |" in md

    # smaller still: two development splits with fewer than 10 patients each. Their sizes are hidden too, and the
    # small classes add up to less than 10, so the third development split is hidden with them
    r = synthetic_run(tmp_path / "120", n=120)
    r.run()
    res, d = r.read(), manual(r)
    p = pd.DataFrame({"y": d.groupby("patient_id")["y"].max(), "split": d.groupby("patient_id")["split"].first()})
    ref, size = p.groupby("split")["y"].sum(), p.groupby("split").size()
    s = res["splits"]
    assert size["val_a"] < 10 and size["val_b"] < 10 and ref["val_a"] + ref["val_b"] < 10
    assert [s[k]["patients"] for k in s] == [int(size["train"]), SMALL, SMALL, int(size["test"])]
    assert [s[k]["referable_patients"] for k in DEV] == [HIDDEN, SMALL, SMALL]
    assert res["counts"]["patients"] == {"dev": int(size[list(DEV)].sum()), "all": len(p)}
    check_report(res)

    # a small class in the test split: its count is hidden, and so is the "semua" count that would give it away
    # (all - development), with the ICDR grades that add up to it
    r = synthetic_run(tmp_path / "test", n=400)
    raw = r.labels.copy()
    test = (raw["patient_id"].map(r.split) == "test").to_numpy()
    keep = raw.loc[test & (raw["DR_ICDR"].astype(int) >= 2), "patient_id"].unique()[:4]
    raw.loc[test & ~raw["patient_id"].isin(keep), ["DR_ICDR", "DR_SDRG"]] = "0"
    raw.to_csv(r.tmp / "labels.csv", index=False)
    r.run()
    res = r.read()
    assert res["splits"]["test"]["referable_patients"] == SMALL and res["splits"]["test"]["pct_referable_patients"] is None
    assert res["splits"]["test"]["patients"] == int((r.split == "test").sum())
    for key, icdr in (("patients", "ICDR tertinggi"), ("images", "ICDR")):
        assert cells(res[key]["referable"], "all") == [HIDDEN, HIDDEN]
        assert not any(map(hidden, cells(res[key]["referable"], "dev")))  # the development part is untouched
        assert all(map(hidden, cells(res[key][icdr], "all")))
    check_report(res)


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
    """The report without everything that may use rows of the test split: the "semua" part of every table and of
    the totals, and the test row of the per-split table."""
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
    # every test image now has focus 2: none with focus 1 is left there, a small cell, so both "semua" cells are hidden
    assert cells(after["quality"]["focus"], "all") == [HIDDEN, HIDDEN] != cells(before["quality"]["focus"], "all")

    # review: values that only the test split has (a camera, a focus value, a sex left empty) change no development
    # cell and add no category to a development part; they are listed in "semua" only
    raw = r.labels.copy()
    half = raw.index[test][::2]
    raw.loc[half, "camera"], raw.loc[half, "focus"] = "Topcon TRC", "3"
    raw.loc[raw.index[test][:40], "patient_sex"] = ""
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    new = r.read()
    assert strip_test(new) == strip_test(before)
    assert list(new["images"]["kamera"]["dev"]) == ["Canon CR", "NIKON NF5050"]
    assert list(new["images"]["kamera"]["all"]) == ["Canon CR", "NIKON NF5050", "Topcon TRC"]
    assert new["images"]["kamera"]["all"]["Topcon TRC"]["n"] == len(half)
    assert "3 (kurang)" in new["quality"]["focus"]["all"] and "3 (kurang)" not in new["quality"]["focus"]["dev"]
    assert new["images"]["jenis kelamin"]["all"]["kosong"]["n"] == 40 and "kosong" not in new["images"]["jenis kelamin"]["dev"]
    assert "| Topcon TRC | – | – | – |" in (r.rep / "eda.md").read_text(encoding="utf-8")
    check_report(new)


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

    # a hidden cell is drawn as ×, never as a bar of some height
    r = synthetic_run(tmp_path / "small")
    r.run()
    res = r.read()
    res["images"]["ICDR"]["dev"]["3"].update(n=HIDDEN, pct=None)
    res["images"]["ICDR"]["dev"]["4"].update(n=SMALL, pct=None)
    fig = eda_figures.fig_icdr({"Semua pasien": res})
    assert "×" in texts(fig) and "disembunyikan" in texts(fig)
    heights = [b.get_height() for b in fig.axes[0].patches]
    assert heights == [c["pct"] or 0 for c in res["images"]["ICDR"]["dev"].values()] and heights[3:] == [0, 0]
    # age and sex are drawn per patient
    said = texts(eda_figures.fig_age_sex({"Semua pasien": res}))
    assert "usia (per pasien)" in said and "% pasien di kelas itu" in said and "pasien referable" in said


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
