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


def same(table: dict, cat: pd.Series, dev: pd.Series, y: pd.Series | None, hidden_all=()):
    """Every cell of `table` equals the count made here. Nothing is hidden, but n_all of `hidden_all`."""
    assert set(table) == set(cat.astype(str))
    for k, c in table.items():
        m = cat.astype(str) == k
        n = int((m & dev).sum())
        assert (c["n"], c["pct"]) == (n, pct(n, dev.sum())), k
        if k in hidden_all:
            assert (c["n_all"], c["pct_all"]) == (HIDDEN, None), k
        else:
            assert (c["n_all"], c["pct_all"]) == (int(m.sum()), pct(m.sum(), len(cat))), k
        if y is None:
            assert "n_ref" not in c
        else:
            ref, pos = int((m & dev & y).sum()), int((dev & y).sum())
            assert (c["n_ref"], c["pct_ref"], c["n_nonref"], c["pct_nonref"], c["ref_rate"]) == (
                ref, pct(ref, pos), n - ref, pct(n - ref, dev.sum() - pos), pct(ref, n)), k


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    r = synthetic_run(tmp_path_factory.mktemp("eda"))
    r.run()
    return r


def test_counts_equal_manual_counts(run):
    res, d = run.read(), manual(run)
    dev = d["split"].isin(DEV)
    assert res["header"]["cohort"] == "all" and res["header"]["target"] == "DR_ICDR >= 2" and res["header"]["min_cell"] == 10
    assert res["counts"]["images"] == {"dev": int(dev.sum()), "dev_referable": int((dev & d["y"]).sum()), "all": len(d)}

    # per image: ICDR, referable, age band, sex, camera, eye, quality, missing data
    # ICDR 4 has fewer than 10 images in the test split, so its "semua" cell and one more of the referable grades
    # are hidden (complement inside ICDR 2-4, whose total is the published referable count)
    test_n = d.loc[~dev, "g"].value_counts()
    assert test_n[4] < 10 and test_n[[2, 3]].idxmin() == 3
    same(res["images"]["ICDR"], d["g"], dev, None, hidden_all=("3", "4"))
    same(res["images"]["referable"], d["y"].map({True: "referable", False: "tidak referable"}), dev, None)
    same(res["images"]["usia"], d["usia"], dev, d["y"])
    same(res["images"]["jenis kelamin"], d["kelamin"], dev, d["y"])
    same(res["images"]["kamera"], d["camera"], dev, d["y"])
    same(res["images"]["mata"], d["mata"], dev, d["y"])
    for c in QUALITY:
        same(res["quality"][c], d[f"q_{c}"], dev, d["y"])
    same(res["quality"]["minimal satu label kurang"], d["any_bad"], dev, d["y"])
    same(res["missing"]["diabetes_time"], pd.Series(np.where(d["diabetes_time"] == "", "kosong", "terisi"), d.index), dev, d["y"])
    same(res["missing"]["insulin_use"], pd.Series(np.where(d["insulin_use"] == "", "kosong", "terisi"), d.index), dev, d["y"])
    assert list(res["images"]["usia"]) == ["< 50", "50–64", "≥ 65", "kosong"] and list(res["images"]["ICDR"]) == list("01234")
    ages = d.loc[dev, "age"].dropna()
    assert res["age_years"] == {"median": round(ages.median()), "min": round(ages.min()), "max": round(ages.max())}

    # per patient: images per patient, both eyes, highest grade, referable when any image is
    g = d.groupby("patient_id")
    p = pd.DataFrame({"n": g.size(), "y": g["y"].max(), "g": g["g"].max(), "eyes": g["exam_eye"].nunique(), "split": g["split"].first()})
    pdev = p["split"].isin(DEV)
    assert res["counts"]["patients"] == {"dev": int(pdev.sum()), "dev_referable": int((pdev & p["y"]).sum()), "all": len(p)}
    same(res["patients"]["gambar per pasien"], p["n"].map(lambda k: str(k) if k <= 2 else "lebih dari 2"), pdev, p["y"])
    same(res["patients"]["kedua mata difoto"], p["eyes"].map({2: "ya", 1: "tidak"}), pdev, p["y"])
    same(res["patients"]["referable"], p["y"].map({True: "referable", False: "tidak referable"}), pdev, None)
    assert p.loc[~pdev, "g"].value_counts()[4] < 10
    same(res["patients"]["ICDR tertinggi"], p["g"], pdev, None, hidden_all=("3", "4"))

    # per split, the test split included
    assert list(res["splits"]) == ["train", "val_a", "val_b", "test"]
    for s, v in res["splits"].items():
        m, pm = d["split"] == s, p["split"] == s
        assert v == {"images": int(m.sum()), "patients": int(pm.sum()),
                     "referable_images": int(d["y"][m].sum()), "pct_referable_images": pct(d["y"][m].sum(), m.sum()),
                     "referable_patients": int(p["y"][pm].sum()), "pct_referable_patients": pct(p["y"][pm].sum(), pm.sum())}
    assert {s: v["patients"] for s, v in res["splits"].items()} == run.split.value_counts().to_dict()


def test_the_patient_group_filter_of_the_pipeline_is_used(tmp_path):
    r = synthetic_run(tmp_path, "diabetes")
    r.run()
    res, d = r.read(), manual(r)
    assert res["header"]["cohort"] == "diabetes" and 0 < len(d) < len(r.labels)
    assert res["counts"]["images"]["all"] == len(d) and res["counts"]["patients"]["all"] == d["patient_id"].nunique()
    assert sum(v["images"] for v in res["splits"].values()) == len(d)


def cells(t: dict, key: str) -> list:
    return [c[key] for c in t.values()]


def no_back_calculation(t: dict):
    """No hidden count can be computed from the visible ones: never exactly one hidden cell in a column (the column
    total is published), a class count only hidden together with the other class, and never exactly one category
    whose test count (n_all - n) is not computable while the others are."""
    hidden = lambda v: isinstance(v, str)  # noqa: E731
    for key in ("n", "n_all", "n_ref", "n_nonref"):
        if key in next(iter(t.values())):
            assert sum(map(hidden, cells(t, key))) != 1, key
    for c in t.values():
        if "n_ref" in c:
            assert hidden(c["n_ref"]) == hidden(c["n_nonref"]) and (not hidden(c["n"]) or hidden(c["n_ref"]))
        for key in ("", "_all", "_ref", "_nonref"):  # a hidden count has no percentage
            if f"n{key}" in c and hidden(c[f"n{key}"]):
                assert c[f"pct{key}"] is None and c[f"n{key}"] in (SMALL, HIDDEN)
        if "n_ref" in c and hidden(c["n_ref"]):
            assert c["ref_rate"] is None
    assert sum(hidden(c["n"]) or hidden(c["n_all"]) for c in t.values()) != 1


def units(dev: dict, test: dict, ref: dict | None = None):
    """cat, dev mask and class of made-up units: `dev[c]` development units of category c, `ref[c]` of them
    referable, `test[c]` test units."""
    cat = [c for c, n in dev.items() for _ in range(n)] + [c for c, n in test.items() for _ in range(n)]
    mask = [True] * sum(dev.values()) + [False] * sum(test.values())
    y = None if ref is None else [int(k < ref[c]) for c, n in dev.items() for k in range(n)] + [0] * sum(test.values())
    return cat, mask, y


def test_small_cells_are_hidden_with_the_cell_that_would_give_them_away():
    # a count under 10 is `<10`, without a percentage; the other cell of the column would give it away from the total
    t = eda.table(*units({"a": 50, "b": 5}, {"a": 20, "b": 20}), 10)
    assert (t["b"]["n"], t["b"]["pct"]) == (SMALL, None) and (t["a"]["n"], t["a"]["pct"]) == (HIDDEN, None)
    assert (t["a"]["n_all"], t["b"]["n_all"]) == (70, 25)  # no test count is published, so these give nothing away
    no_back_calculation(t)

    # with three categories only one more cell is hidden: the smallest, and the rest stays
    t = eda.table(*units({"a": 50, "b": 5, "c": 30}, {"a": 20, "b": 20, "c": 20}), 10)
    assert cells(t, "n") == [50, SMALL, HIDDEN] and cells(t, "pct") == [pct(50, 85), None, None]
    no_back_calculation(t)

    # class counts: 4 referable in b. The total of b stays, so its non-referable count is hidden too, and in each
    # class column a second cell
    t = eda.table(*units({"a": 100, "b": 100, "c": 100}, {"a": 30, "b": 30, "c": 30}, {"a": 40, "b": 4, "c": 50}), 10)
    assert cells(t, "n") == [100, 100, 100] and (t["b"]["n_ref"], t["b"]["n_nonref"]) == (SMALL, HIDDEN)
    assert t["b"]["pct_ref"] is None and t["b"]["pct_nonref"] is None and t["b"]["ref_rate"] is None
    no_back_calculation(t)

    # the "semua" column: n_all - n would give a test count of 3 for b, so n_all of b is hidden and one more
    t = eda.table(*units({"a": 100, "b": 100, "c": 100}, {"a": 50, "b": 3, "c": 60}), 10)
    assert cells(t, "n") == [100, 100, 100] and cells(t, "n_all") == [HIDDEN, HIDDEN, 160]
    assert cells(t, "pct_all") == [None, None, pct(160, 413)]
    no_back_calculation(t)

    # a category that the development data does not have at all
    t = eda.table(*units({"a": 100, "b": 100, "z": 0}, {"a": 30, "b": 30, "z": 30}), 10)
    assert t["z"]["n"] == SMALL and t["z"]["n_all"] == 30
    no_back_calculation(t)

    # ICDR: the totals of grades 0-1 and 2-4 are published (the referable counts), so the complement of the small
    # grade 3 is taken among the referable grades. Without the blocks it would be grade 1, and grade 3 would follow
    # from the referable total.
    grades = units({"0": 500, "1": 12, "2": 100, "3": 5, "4": 30}, {g: 20 for g in "01234"})
    t = eda.table(*grades, 10, order=list("01234"), blocks=[["0", "1"], ["2", "3", "4"]])
    assert cells(t, "n") == [500, 12, 100, SMALL, HIDDEN]
    assert cells(eda.table(*grades, 10, order=list("01234")), "n") == [500, HIDDEN, 100, SMALL, 30]
    for block in (["0", "1"], ["2", "3", "4"]):
        no_back_calculation({g: t[g] for g in block})


def test_every_table_of_a_report_with_small_cells_resists_back_calculation(tmp_path):
    """A rare camera, an undocumented focus value and a few rows without sex: cells under 10 in three tables. Every
    table of the report is checked, the two ICDR tables per block."""
    r = synthetic_run(tmp_path)
    raw = r.labels.copy()
    raw.loc[raw.index[:6], "camera"], raw.loc[raw.index[10:14], "focus"], raw.loc[raw.index[20:23], "patient_sex"] = "Topcon", "0", ""
    raw.to_csv(tmp_path / "labels.csv", index=False)
    r.run()
    res = r.read()
    tables = {**res["patients"], **res["images"], **res["quality"], **res["missing"]}
    assert sum(v == SMALL for t in tables.values() for c in t.values() for v in c.values()) >= 5
    for name, t in tables.items():
        for block in ([["0", "1"], ["2", "3", "4"]] if "ICDR" in name else [list(t)]):
            no_back_calculation({k: t[k] for k in block if k in t})
    md = (r.rep / "eda.md").read_text(encoding="utf-8")
    assert f"| {SMALL} |" in md and HIDDEN in md
    assert res["images"]["kamera"]["Topcon"]["n"] == SMALL and res["quality"]["focus"]["0 (kurang)"]["n"] == SMALL
    assert res["images"]["jenis kelamin"]["kosong"] == {**res["images"]["jenis kelamin"]["kosong"], "n": SMALL, "pct": None}


def test_reports_hold_no_id_file_name_single_age_or_excluded_column(run):
    labels = run.labels
    for f in ("eda.json", "eda.md"):
        text = (run.rep / f).read_text(encoding="utf-8")
        assert not re.search(r"\bimg\d+|\bP\d{4}\b|\.jpe?g|\.png|\d\.37\b", text)  # ids, file names, a single age
        assert not any(v in text for v in set(labels["comorbidities"]) | set(labels["nationality"]) if v)
        assert "comorbidities" not in text and "nationality" not in text and str(run.tmp) not in text
        assert not re.search(r"\d{4}-\d{2}-\d{2}", text.replace("2026-11-22T15:00:00+00:00", ""))  # no date but the lock's
    res = run.read()
    assert all(isinstance(v, int) for v in res["age_years"].values())
    # nothing longer than a table: no list of per-row values anywhere
    longest = max(len(v) for v in json.dumps(res).split('"') if re.fullmatch(r"[\d., \[\]:-]+", v))
    assert longest < 20


def test_a_column_with_many_values_is_not_printed(run, monkeypatch):
    with pytest.raises(SystemExit, match="camera has more than schema.low_cardinality_max distinct values"):
        eda._few([f"cam{k}" for k in range(21)], {"schema": {"low_cardinality_max": 20}}, "camera")


def strip_test(d):
    """The report without everything that may use rows of the test split."""
    if isinstance(d, dict):
        return {k: strip_test(v) for k, v in d.items() if k not in ("n_all", "pct_all", "test", "all")}
    return d


def test_test_rows_reach_only_section_6_and_the_semua_column(tmp_path):
    r = synthetic_run(tmp_path)
    r.run()
    before, md = r.read(), (r.rep / "eda.md").read_text(encoding="utf-8")
    # the report says when the test rows were read
    assert "dibaca setelah holdout selesai" in md and "dibaca setelah holdout selesai" in before["header"]["notes"][0]
    assert before["header"]["holdout_completed_utc"] == "2026-11-22T15:00:00+00:00" and "2026-11-22T15:00:00+00:00" in md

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
    canon, nikon = before["images"]["kamera"]["Canon CR"], before["images"]["kamera"]["NIKON NF5050"]
    assert after["images"]["kamera"]["Canon CR"]["n_all"] == canon["n"] + nikon["n_all"] - nikon["n"]  # the swap
    # every test image now has focus 2: none with focus 1 is left there, a small cell, so both "semua" cells are hidden
    assert cells(after["quality"]["focus"], "n_all") == [HIDDEN, HIDDEN] != cells(before["quality"]["focus"], "n_all")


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


def test_a_split_with_a_small_class_writes_nothing(tmp_path):
    r = synthetic_run(tmp_path, n=120)
    with pytest.raises(SystemExit, match=r"Disclosure gate: the val_a split \(patients, EDA\) has fewer than 10"):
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


def test_every_auroc_is_quoted_from_metrics_exact():
    rows = pd.read_csv(LIT / eda_literature.AUROC, dtype=str, keep_default_na=False)
    assert list(rows.columns) == ["study_id", "auroc", "quote", "split_note"] and rows["study_id"].is_unique
    by_id = PAPERS.set_index("study_id")
    for r in rows.itertuples():
        assert r.quote in by_id.loc[r.study_id, "metrics_exact"], r.study_id  # the quote is in the study's own cell
        assert re.search(rf"(AUC|AUROC) {re.escape(r.auroc)}(?!\d)", r.quote), r.study_id  # and holds the number as written
        assert by_id.loc[r.study_id, "label_definition"] in eda_literature.REFERABLE_LABELS and r.split_note
    res = eda_literature.summarise(LIT)["auroc_referable"]
    assert [(r["study_id"], r["auroc"]) for r in res["rows"]] == [(r.study_id, float(r.auroc)) for r in rows.itertuples()]
    assert [r["study_id"] for r in res["rows"]] == ["S014", "S020", "S043", "S072"]
    # every study with a referable-DR label is charted or excluded with a reason
    named = set(PAPERS.loc[PAPERS["label_definition"].isin(eda_literature.REFERABLE_LABELS), "study_id"])
    assert set(rows["study_id"]) | set(res["excluded"]) == named and not set(rows["study_id"]) & set(res["excluded"])
    assert any("tidak bisa dibandingkan langsung" in n for n in res["notes"])


@pytest.mark.parametrize("old,new", [("0.9892,", "0.9982,"), ("MobileNet AUC 0.93", "MobileNet AUC 0.95"), ("S014", "S010")])
def test_an_auroc_that_is_not_in_the_csv_of_studies_is_refused(tmp_path, old, new):
    for f in (eda_literature.PAPERS, eda_literature.AUROC):
        shutil.copy(LIT / f, tmp_path)
    eda_literature.summarise(tmp_path)
    text = (tmp_path / eda_literature.AUROC).read_text(encoding="utf-8")
    (tmp_path / eda_literature.AUROC).write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match brset-papers.csv|must be in auroc_referable.csv"):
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
    said = texts(eda_figures.fig_lit_auroc(lit, ours))
    assert "tidak bisa dibandingkan langsung" in said and "Penelitian ini: pasien diabetes, per pasien (F1)" in said
    assert all(r["study"] in said and f"{r['auroc']:.3f}" in said for r in lit["auroc_referable"]["rows"])
    assert "split: per pasien" in said and f"{ours[0]['auroc']:.3f}" in said

    # fewer than 3 comparable studies: a table, and the reason
    few = {**lit, "auroc_referable": {**lit["auroc_referable"], "rows": lit["auroc_referable"]["rows"][:2]}}
    fig = eda_figures.fig_lit_auroc(few, ours)
    assert len(fig.axes[0].tables) == 1 and not fig.axes[0].lines
    assert "Hanya 2 studi yang sebanding (kurang dari 3)" in texts(fig) and "tidak bisa dibandingkan langsung" in texts(fig)

    # a hidden cell is drawn as ×, never as a bar of some height
    r = synthetic_run(tmp_path / "small")
    r.run()
    res = r.read()
    res["images"]["ICDR"]["3"].update(n=HIDDEN, pct=None)
    res["images"]["ICDR"]["4"].update(n=SMALL, pct=None)
    fig = eda_figures.fig_icdr({"Semua pasien": res})
    assert "×" in texts(fig) and "disembunyikan" in texts(fig)
    heights = [b.get_height() for b in fig.axes[0].patches]
    assert heights == [c["pct"] or 0 for c in res["images"]["ICDR"].values()] and heights[3:] == [0, 0]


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
