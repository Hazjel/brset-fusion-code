"""External validation (external.py) on synthetic data only. No mBRSET file and no weights are involved: the locked
state is a toy holdout (toy embeddings, test_cnn_cv's stand-in for the CNN), and the "external" rows are the toy rows
that no model was fitted on."""
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from brset_fusion import cnn_cv, data, embed, external, holdout, probe, stage4, train
from brset_fusion.config import load_config
from brset_fusion.data import FundusDataset
from brset_fusion.evaluate import paired_bootstrap_delta
from brset_fusion.external import NO_GRADE, NO_REFERENCE
from brset_fusion.holdout import FROZEN, RFG
from synth import make_labels, write_images
from test_cnn_cv import fake  # noqa: F401  (fixture behind fake_cnn)
from test_holdout import FAST4, dev_part, fake_cnn, stand_in_selection, steady, write_preproc  # noqa: F401  (fixtures)
from test_k3 import toy, toy_cfg
from test_probe import mock, synth_run  # noqa: F401  (mock: the fixture behind steady)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Q0", "F1", "F0", RFG, "CNN", "F1-CNN"]
SCHEMA = {"schema": {"missing_markers": ["", "na", "nan", "none", "null"], "low_cardinality_max": 20},
          "target_threshold": 2}


def frame(**cols) -> pd.DataFrame:
    n = len(next(iter(cols.values())))
    base = {"patient": [f"PX{k // 2:04d}" for k in range(n)], "file": [f"mb{k:05d}.jpg" for k in range(n)],
            "final_icdr": ["0"] * n, "final_quality": ["yes"] * n}
    return pd.DataFrame({**base, **cols})


def test_labels_map_to_icdr_2_or_more_and_what_cannot_be_mapped_is_kept_or_stops():
    raw = frame(final_icdr=["0", "1.0", " 2 ", "3.0", "4", "", "NaN", "2,0"],
                final_quality=["Yes", "no", "YES", "No ", "1", "0", "", "yes"])
    d, ext = external.map_labels(raw, SCHEMA)
    assert ext == ".jpg" and list(d["image_id"]) == [f"mb{k:05d}" for k in range(8)]  # the id is the name, no extension
    assert list(d["patient_id"]) == [f"PX{k // 2:04d}" for k in range(8)]
    assert list(d["grade"]) == ["0", "1", "2", "3", "4", NO_GRADE, NO_GRADE, "2"]
    assert d["y"].tolist()[:5] == [0.0, 0.0, 1.0, 1.0, 1.0] and d["y"].iloc[7] == 1.0
    assert d["y"].iloc[5:7].isna().all()  # no grade: no reference standard, and the row stays
    assert list(d["quality"]) == ["adequate", "inadequate", "adequate", "inadequate", "adequate", "inadequate",
                                  "unknown", "adequate"]
    assert external.map_labels(raw, {**SCHEMA, "target_threshold": 1})[0]["y"].tolist()[1] == 1.0  # the config's target

    # a file column without extensions: .jpg is assumed, and a dot inside the name is not an extension
    d, ext = external.map_labels(frame(file=["1.1", "1.2", "2.1"]), SCHEMA)
    assert ext == ".jpg" and list(d["image_id"]) == ["1.1", "1.2", "2.1"]
    assert external.map_labels(frame(file=["a.PNG", "b.PNG"]), SCHEMA)[1] == ".PNG"

    stops = "The protocol names no rule for this, so nothing was mapped, locked or predicted"
    for cols, why in (({"final_icdr": ["0", "5", "ungradable"]}, r"`final_icdr` has values outside 0-4: \['5', 'ungradable'\]"),
                      ({"final_icdr": ["0", "-1"]}, r"outside 0-4: \['-1'\]"),
                      ({"final_quality": ["yes", "maybe"]}, r"`final_quality` has values other than yes/no: \['maybe'\]"),
                      ({"file": ["a.jpg", "a.jpg"]}, "`file` is not unique"),
                      ({"file": ["a.jpg", ""]}, "empty values"),
                      ({"patient": ["", "PX1"]}, "empty values"),
                      ({"file": ["a.jpg", "b.png"]}, r"mixes extensions \['.jpg', '.png'\]")):
        with pytest.raises(SystemExit, match=rf"(?s){why}.*{stops}") as e:
            external.map_labels(frame(**cols), SCHEMA)
        assert "PX" not in str(e.value) and "mb0" not in str(e.value)  # category values only, never an id


def test_only_the_named_columns_are_loaded_and_a_missing_required_one_stops(tmp_path):
    raw = frame(final_icdr=["0", "2"]).assign(age=["61", "47"], sex=["0", "1"], final_edema=["No", "Yes"],
                                              insurance="INSURANCE_SENTINEL", referable_dr="REFERABLE_SENTINEL")
    raw.to_csv(tmp_path / "l.csv", index=False)
    got, facts = external.read_labels(tmp_path / "l.csv", SCHEMA)
    assert list(got.columns) and set(got.columns) == {*external.READ, *external.OPTIONAL} and "SENTINEL" not in got.to_csv()
    assert facts["columns"] == list(raw.columns) and facts["columns_read"] == [*external.READ, *external.OPTIONAL]
    assert facts["values"] == {"final_icdr": "['0', '2']", "final_quality": "['yes']", "final_edema": "['no', 'yes']",
                               "sex": "['0', '1']"}  # single ages are not printed
    # the columns of the secondary analyses are optional: without them the file is read as before
    raw[list(external.READ)].to_csv(tmp_path / "l.csv", index=False)
    got, facts = external.read_labels(tmp_path / "l.csv", SCHEMA)
    assert set(got.columns) == set(external.READ) and facts["columns_read"] == list(external.READ)
    assert set(external.map_labels(got, SCHEMA)[0].columns) == {"image_id", "patient_id", "grade", "y", "quality"}
    raw.drop(columns="final_quality").to_csv(tmp_path / "l.csv", index=False)
    with pytest.raises(SystemExit, match=r"no column \['final_quality'\]"):
        external.read_labels(tmp_path / "l.csv", SCHEMA)


def test_referable_with_macular_oedema_is_icdr_2_or_more_or_edema_yes_and_empty_values_give_no_reference():
    icdr = ["0", "0", "0", "1", "2", "3", "", "", "", "1", "4"]
    edema = ["no", "Yes", "", "0", "No", "", "yes", "NO", "", "maybe", "1"]
    d, _ = external.map_labels(frame(final_icdr=icdr, final_edema=edema), SCHEMA)
    #         both no; edema; edema empty; both no; grade; grade (edema empty); edema (no grade); grade empty and no
    #         edema; both empty; an unknown value counts as empty; both
    want = [0, 1, np.nan, 0, 1, 1, 1, np.nan, np.nan, np.nan, 1]
    assert np.array_equal(d["y_dme"].to_numpy(), np.array(want, float), equal_nan=True)
    assert list(d["edema"]) == ["no", "yes", "empty or unknown", "no", "no", "empty or unknown", "yes", "no",
                                "empty or unknown", "empty or unknown", "yes"]
    primary = external.map_labels(frame(final_icdr=icdr), SCHEMA)[0]
    assert d[list(primary.columns)].equals(primary) and "y_dme" not in primary  # the primary label does not change
    seen = d["y"].notna()
    assert (d["y_dme"][seen & d["y_dme"].notna()] >= d["y"][seen & d["y_dme"].notna()]).all()  # never less referable


def test_sex_and_age_band_are_mapped_as_documented_and_a_patient_with_two_values_is_inconsistent():
    raw = frame(sex=["0", " 1 ", "Female", "male", "2", "", "1.0", "0"], age=["49", "50", "64.0", "65", "", "abc", "17", "90"],
                patient=["a", "a", "b", "b", "c", "c", "d", "d"])
    d, _ = external.map_labels(raw, SCHEMA)
    assert list(d["sex"]) == ["female", "male", "female", "male", "missing", "missing", "male", "female"]
    assert list(d["age_band"]) == ["<50", "50-64", "50-64", ">=65", "missing", "missing", "<50", ">=65"]
    one = external.per_patient(d["sex"], d["patient_id"])
    assert one.to_dict() == {"a": "inconsistent", "b": "inconsistent", "c": "missing", "d": "inconsistent"}
    assert external.per_patient(["x", "x", "y"], ["p2", "p2", "p1"]).to_dict() == {"p1": "y", "p2": "x"}
    assert list(external.per_patient(["x", "x", "y"], ["p2", "p2", "p1"]).index) == ["p1", "p2"]  # np.unique order


def test_subgroups_merge_until_10_patients_per_class_or_are_not_printed():
    rng = np.random.default_rng(3)
    e = {"min_cell": 10, "n_bootstrap": 40, "bootstrap_seed": 0}

    def make(sizes):  # category -> (referable, other)
        cat = np.concatenate([[c] * (a + b) for c, (a, b) in sizes.items()])
        y = np.concatenate([[1] * a + [0] * b for a, b in sizes.values()])
        return cat, y, np.clip(0.35 * y + rng.random(len(y)) * 0.65, 0, 1)

    cat, y, s = make({"female": (17, 44), "male": (12, 31), "missing": (2, 3)})
    res = external.subgroup(cat, ["female", "male", "missing", "inconsistent"], (), y, s, e)
    assert list(res["rows"]) == ["female", "male or missing"]  # the small group is pooled with the smaller of the others
    assert res["rows"]["female"]["patients"] == 60 and res["rows"]["female"]["referable"] == 15  # 61 -> 60, 17 -> 15
    assert res["rows"]["male or missing"] == {**res["rows"]["male or missing"], "patients": 50, "referable": 15}
    m = cat == "female"
    for name, mask in (("female", m), ("male or missing", ~m)):
        r = res["rows"][name]
        assert r["auroc"] == pytest.approx(roc_auc_score(y[mask], s[mask])) and r["ci95"][0] <= r["auroc"] <= r["ci95"][1]

    # age bands are a scale: a band with too few patients of one class joins its neighbour, not the largest band
    cat, y, s = make({"<50": (4, 30), "50-64": (15, 40), ">=65": (20, 35), "missing": (1, 2)})
    res = external.subgroup(cat, [*external.BANDS, "missing", "inconsistent"], external.BANDS, y, s, e)
    assert list(res["rows"]) == ["<50 or 50-64", ">=65 or missing"]  # `missing` is on no scale: to the smallest group
    assert all(v % 5 == 0 for r in res["rows"].values() for v in (r["patients"], r["referable"]))

    # one class too small everywhere, or one group left: nothing is printed
    cat, y, s = make({"female": (6, 40), "male": (3, 30)})
    assert external.subgroup(cat, ["female", "male"], (), y, s, e) == {
        "not_printed": "a group with fewer than 10 patients of one class is left with all categories merged"}
    cat, y, s = make({"female": (12, 40), "male": (3, 30)})
    assert external.subgroup(cat, ["female", "male"], (), y, s, e) == {"not_printed": "one group is left after merging"}
    cat, y, s = make({"female": (12, 40)})
    assert external.subgroup(cat, ["female", "male"], (), y, s, e) == {"not_printed": "one group is left after merging"}


def counts_of(node) -> list[int]:
    """Every integer of a describe() result but min_cell."""
    if isinstance(node, dict):
        return [n for k, v in node.items() if k != "min_cell" for n in counts_of(v)]
    return [node] if isinstance(node, int) else []


def test_small_cells_are_merged_until_10_patients_and_counts_are_multiples_of_5():
    def images(grade, patients, per=2, first=0):
        return [(f"P{first + p:04d}", grade) for p in range(patients) for _ in range(per)]

    rows = images("0", 203) + images("1", 4, first=300) + images("2", 31, first=400) + images("3", 3, first=500) \
        + images("4", 12, first=600) + images(NO_GRADE, 6, first=700)
    pat, grade = map(np.array, zip(*rows))
    t = external.table(grade, pat, [*external.GRADES, NO_GRADE], 10, external.GRADES,
                       (external.GRADES[:2], external.GRADES[2:]))
    # grade 1 joins grade 0 and grade 3 its smaller neighbour above the referable threshold: no row mixes the two
    # sides of the target; the six patients without a grade go to the smallest remaining row
    assert list(t["rows"]) == ["0 or 1", "2", f"3 or 4 or {NO_GRADE}"]
    assert t["rows"]["0 or 1"] == {"images": 415, "patients": 205}  # 414 -> 415, 207 -> 205
    assert t["rows"]["2"] == {"images": 60, "patients": 30} and t["rows"][f"3 or 4 or {NO_GRADE}"] == {"images": 40, "patients": 20}
    assert all(n % 5 == 0 for n in counts_of(t))
    # one category left, or a small cell with everything merged: the table is not printed
    assert external.table(grade[:20], pat[:20], ["0"], 10) == {"not_printed": "one category is left after merging"}
    small = external.table(np.array(["a"] * 6 + ["b"] * 6), np.array([f"P{k}" for k in range(12)]), ["a", "b"], 10)
    assert small == {"not_printed": "one category is left after merging"}
    tiny = external.table(np.array(["a", "b"]), np.array(["P1", "P2"]), ["a", "b"], 10)
    assert tiny == {"not_printed": "a cell under 10 patients is left with all categories merged"}

    d = pd.DataFrame({"image_id": [f"i{k}" for k in range(len(pat))], "patient_id": pat, "grade": grade,
                      "y": [np.nan if g == NO_GRADE else float(int(g) >= 2) for g in grade],
                      "quality": np.where(np.arange(len(pat)) % 9 == 0, "inadequate", "adequate")})
    res = external.describe(d, 10)
    assert res["images"] == 520 and res["patients"] == 260 and counts_of(res) and all(n % 5 == 0 for n in counts_of(res))
    # six patients without a graded image: pooled with the smallest other row, as in the EDA report
    assert list(res["target_per_patient"]["rows"]) == [f"referable or {NO_REFERENCE}", "not referable"]
    assert res["target_per_patient"]["rows"]["not referable"] == {"patients": 205}  # 207 patients; no image column
    assert res["images_per_patient"] == {"not_printed": "one category is left after merging"}  # everyone has two


def test_sensitivity_anchored_threshold_is_the_highest_with_90_percent_on_val_b():
    rng = np.random.default_rng(0)
    for n_pos in (7, 10, 20, 25, 41):
        y = np.r_[np.ones(n_pos, int), np.zeros(60, int)]
        p = np.r_[rng.beta(4, 2, n_pos), rng.beta(2, 4, 60)]
        t = external.sens_threshold(y, p)
        above = np.sort(p[y == 1])[::-1]
        assert (p[y == 1] >= t).mean() >= 0.90 and t in p[y == 1]
        nxt = above[above > t].min()  # the next threshold up loses a positive and falls under 0.90
        assert (p[y == 1] >= nxt).mean() < 0.90
    assert (np.arange(20) >= external.sens_threshold(np.ones(20, int), np.arange(20.0))).sum() == 18  # 0.9 * 20, not 19

    rows = pd.DataFrame({"split": ["val_b"] * 6 + ["train"] * 2, "patient_id": ["a", "a", "b", "b", "c", "c", "t", "t"],
                         "y": [1, 0, 0, 0, 1, 1, 1, 1]})
    fixed = {"val_b": {"Q0": np.array([0.9, 0.2, 0.3, 0.1, 0.6, 0.4]), "CNN": np.array([0.8, 0.1, 0.2, 0.3, 0.7, 0.5])}}
    thr = external.sens_thresholds(fixed, rows)  # train rows and their labels play no part
    assert thr == {"Q0": 0.4, "CNN": 0.5, "F1": pytest.approx(0.5), "F0": 0.6, "F1-CNN": pytest.approx(0.45)}


def test_calibration_slope_and_intercept_match_a_library_fit():
    rng = np.random.default_rng(1)
    p = rng.beta(2, 3, 4000)
    lp = np.log(p / (1 - p))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.4 + 1.6 * lp)))).astype(int)
    slope, intercept = external.calibration(y, p)
    lr = LogisticRegression(C=1e9, max_iter=1000).fit(lp[:, None], y)
    assert slope == pytest.approx(lr.coef_[0, 0], abs=1e-3) and 1.4 < slope < 1.8
    grid = np.linspace(-3, 3, 6001)  # the intercept with the slope fixed at 1: its likelihood, maximised on a grid
    ll = [np.sum(y * (a + lp) - np.log1p(np.exp(a + lp))) for a in grid]
    assert intercept == pytest.approx(grid[int(np.argmax(ll))], abs=2e-3)
    perfect = external.calibration(np.r_[np.zeros(50), np.ones(50)], np.r_[np.full(50, 0.1), np.full(50, 0.9)])
    assert np.isnan(perfect[0])  # separated classes: no finite slope, reported as n/a
    assert external._f(perfect[0]) == "n/a" and external._f(0.5) == "0.500" and external._f(0.02, True) == "+0.020"


def test_bootstrap_resamples_whole_patients_as_the_holdout_does():
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(80), 3)
    y = np.repeat(rng.integers(0, 2, 80), 3)
    p = np.clip(0.3 * y + rng.random(240) * 0.7, 0, 1)
    ci, skipped, lost = external.boot(y, g, lambda r: {"auroc": roc_auc_score(y[r], p[r])}, 60, 0)
    _, lo, hi = paired_bootstrap_delta(y, p, np.zeros(240), g, 60, 0)  # holdout.score's interval: the same draws
    assert ci["auroc"] == pytest.approx([lo + 0.5, hi + 0.5]) and skipped == 0 and lost == {}
    seen = []
    external.boot(y, g, lambda r: seen.append(r) or {"n": len(r)}, 20, 0)
    assert all(len(r) == 240 and (np.bincount(g[r], minlength=80) % 3 == 0).all() for r in seen)  # whole patients only
    # a value that could not be computed in a resample is left out of its interval, and counted
    turn = iter(range(20))
    ci, skipped, lost = external.boot(y, g, lambda r: {"a": 1.0, "b": np.nan if next(turn) % 4 == 0 else 2.0}, 20, 0)
    assert lost == {"b": 5} and skipped == 0 and ci == {"a": [1.0, 1.0], "b": [2.0, 2.0]}
    row = external.row(np.r_[np.zeros(50, int), np.ones(50, int)], np.r_[np.full(50, 0.1), np.full(50, 0.9)], 0.5, 0.5,
                       np.arange(100), {"eval": {"n_bootstrap": 20, "bootstrap_seed": 0, "ece_bins": 15}})
    assert row["bootstrap_nan"] == {"cal_slope": 20} and np.isnan(row["ci95"]["cal_slope"]).all()  # separated classes


def test_h_ext2_reading_and_h_ext1_reading_follow_the_protocol():
    assert external.MARGIN == 0.02
    assert external.non_inferiority([-0.010, 0.019]) == "non-inferior"
    assert external.non_inferiority([0.001, 0.019]) == "non-inferior"  # CNN higher, but by less than the margin
    assert external.non_inferiority([0.021, 0.060]) == "inferior by more than the margin"
    assert external.non_inferiority([0.005, 0.030]) == "non-inferiority not shown"
    assert external.non_inferiority([-0.010, 0.020]) == "non-inferiority not shown"  # the limit itself does not pass
    internal = {"auroc": 0.95, "auroc_ci95": [0.92, 0.98]}
    s = external.shift({"auroc": 0.90, "auroc_ci95": [0.88, 0.92]}, internal)
    se = np.hypot(0.04 / 3.92, 0.06 / 3.92)
    assert s["delta"] == pytest.approx(-0.05) and s["ci95"] == pytest.approx([-0.05 - 1.96 * se, -0.05 + 1.96 * se])
    assert s["reading"] == "supported" and s["internal_auroc"] == 0.95
    assert external.shift({"auroc": 0.94, "auroc_ci95": [0.92, 0.96]}, internal)["reading"] == "not shown"
    assert external.shift({"auroc": 0.995, "auroc_ci95": [0.99, 1.0]}, internal)["reading"] == "contradicted"


def test_preprocessing_is_that_of_the_holdout_only_the_image_source_differs(tmp_path):
    cfg = toy_cfg(tmp_path, paths={"image_dir": str(tmp_path / "brset"), "embed_cache": str(tmp_path / "cache"),
                                   "cache_dir": str(tmp_path / "resized"), "labels_csv": "labels.csv"})
    x = external.data_cfg(cfg, tmp_path / "mbrset", ".jpg", tmp_path / "work")
    assert {k: v for k, v in x.items() if k != "paths"} == {k: v for k, v in cfg.items() if k != "paths"}
    changed = {k for k in x["paths"] if x["paths"][k] != cfg["paths"].get(k)}
    assert changed == {"image_dir", "embed_cache", "cache_dir", "labels_csv", "cache_in_memory"} and cfg["paths"]["cache_dir"]
    assert x["paths"]["cache_dir"] is None and x["paths"]["labels_csv"] is None
    # embeddings of the external images never land in the BRSET cache, whatever the ids are
    assert embed.embed_dir(x, "dinov2_b").parent == tmp_path / "work" / "embeddings"
    assert embed.embed_dir(x, "dinov2_b").parent != embed.embed_dir(cfg, "dinov2_b").parent
    assert embed.input_size(x, "dinov2_b") == embed.input_size(cfg, "dinov2_b") and embed.precision(x) == embed.precision(cfg)

    # the same photo in the BRSET folder and in the external folder gives the same model input, for every locked model
    labels = make_labels(3, seed=1).head(2)
    write_images(labels, tmp_path / "brset", size=60)
    shutil.copytree(tmp_path / "brset", tmp_path / "mbrset")
    ids = list(labels["image_id"])
    for name in ("dinov2_b", RFG):
        spec, size = embed.BACKBONES[name], embed.input_size(cfg, name)
        a, b = embed.Images(ids, cfg, spec, size), embed.Images(ids, x, spec, size)
        assert all(torch.equal(a[k], b[k]) for k in range(2)) and a[0].shape == (3, size, size)

    def cnn_inputs(c):
        ds = FundusDataset(ids, np.zeros((2, 1)), np.zeros(2), c, train=False)
        return [ds[k][0] for k in range(2)]

    def same(a, b):
        return all(torch.equal(u, v) for u, v in zip(a, b))

    # The CNN, holdout WITH the image cache (the owner's config): a crop is stored as JPEG on its first read and read
    # from there afterwards, so the network was trained and thresholded on re-encoded crops. The external crop gets
    # the same encoding in memory, and no cache file.
    plain = {**cfg, "paths": {**cfg["paths"], "cache_dir": None}}
    decoded = cnn_inputs(plain)  # the crop as decoded, never through the cache
    cnn_inputs(cfg)  # the read that fills the cache
    cached, files = cnn_inputs(cfg), sorted(f.name for f in (tmp_path / "resized").rglob("*.jpg"))
    assert files == sorted(f"{i}.jpg" for i in ids) and not same(cached, decoded)  # the re-encoding changes the pixels
    assert x["paths"]["cache_in_memory"] is True
    external_on = cnn_inputs(x)
    assert same(external_on, cached) and external_on[0].shape[-1] == cfg["train"]["image_size"]
    assert sorted(f.name for f in (tmp_path / "resized").rglob("*")) == [str(cfg["train"]["image_size"]), *files]
    assert not (tmp_path / "work").exists()  # nothing was written for the external images, here or there
    assert data.CACHE_JPEG == {"format": "JPEG", "quality": 95}  # the one setting behind the cache and from_cache
    # holdout WITHOUT the image cache: the crop as decoded, on both sides
    x_off = external.data_cfg(plain, tmp_path / "mbrset", ".jpg", tmp_path / "work")
    assert x_off["paths"]["cache_in_memory"] is False and x_off["paths"]["cache_dir"] is None
    assert same(cnn_inputs(x_off), decoded) and same(cnn_inputs(plain), decoded)
    assert external.CNN_INPUT[True] != external.CNN_INPUT[False] and "JPEG quality 95" in external.CNN_INPUT[True]


@pytest.fixture
def state(tmp_path, monkeypatch, fake_cnn):  # noqa: F811
    """A completed toy holdout (snapshot, checkpoint, lock, final_holdout.json) and a synthetic mBRSET-like folder
    made of the toy rows no model was fitted on. The loaders of BRSET development data are stand-ins; thaw, verify,
    the frozen pipelines and everything after them are the real code."""
    df, E = toy(700)
    emb = {"dinov2_b": E, RFG: np.random.default_rng(1).normal(size=(len(df), 6)) + 0.8 * df["y"].to_numpy()[:, None]}
    cfg = toy_cfg(tmp_path, cohort="diabetes", fm={"export": True},
                  paths={"image_dir": str(tmp_path / "img"), "run_dir": str(tmp_path / "runs" / "{tag}_x"),
                         "reports_dir": str(tmp_path / "reports" / "{tag}_x")})
    out, run_dir = probe._out(cfg), Path(cfg["paths"]["run_dir"])
    work_h = run_dir / "holdout"
    work_h.mkdir()
    rows, dev_emb = dev_part(df, emb)
    sel = stand_in_selection()
    sel["stage4"]["dev_inputs"]["precision"] = "fp32"
    inputs = holdout.lock_inputs(sel)
    fixed = holdout.freeze(holdout.fit_models(rows, dev_emb, cfg, work_h), inputs, cfg, work_h)
    lock = holdout.new_lock([], inputs, fixed, {}, cfg)
    lock["attempts"][-1].update(status="completed", finished_utc="2026-11-22T14:21:07+00:00")
    (out / holdout.LOCK).write_text(json.dumps(lock))
    (out / "final_holdout.json").write_text(json.dumps(
        {"models": {m: {"auroc": 0.97, "auroc_ci95": [0.95, 0.99]} for m in MODELS}}))

    te = (df["split"] == "test").to_numpy()
    ext, rng = df[te].reset_index(drop=True), np.random.default_rng(5)
    n = len(ext)
    grade = np.where(ext["y"] == 1, rng.integers(2, 5, n), rng.integers(0, 2, n)).astype(float).astype(str)  # "2.0"
    grade[rng.random(n) < 0.08] = ""
    labels = pd.DataFrame({
        "patient": "PX" + ext["patient_id"].str[1:], "insurance": "INSURANCE_SENTINEL",
        "age": ext["age"].map(lambda v: "" if np.isnan(v) else str(int(v))), "sex": (1 - ext["female"]).astype(int).astype(str),
        "file": "mb" + ext["image_id"].str[3:] + ".jpg", "laterality": np.where(rng.random(n) < 0.5, "Left", "Right"),
        "final_artifacts": "ARTIFACT_SENTINEL", "final_quality": np.where(rng.random(n) < 0.15, "No", "Yes"),
        "final_icdr": grade, "final_edema": rng.choice(["Yes", "No", ""], n, p=[0.12, 0.83, 0.05]),
        "referable_dr": "REFERABLE_SENTINEL"})
    data = tmp_path / "mbrset"
    (data / "images").mkdir(parents=True)
    labels.to_csv(data / external.LABELS, index=False)
    for f in labels["file"]:
        Image.new("RGB", (12, 10), (150, 60, 30)).save(data / "images" / f)
    ids = [f[:-4] for f in labels["file"]]
    vectors = {b: {**dict(zip(rows["image_id"], dev_emb[b])), **dict(zip(ids, X[te]))} for b, X in emb.items()}
    calls = []

    def status():
        f = out / external.LOCK
        return json.loads(f.read_text())["attempts"][-1]["status"] if f.exists() else None

    def extract(name, image_ids, c):  # stands in for the backbone: the toy embedding of every id that is asked for
        image_ids = [str(i) for i in image_ids]
        calls.append(SimpleNamespace(name=name, ids=tuple(image_ids), paths=c["paths"], size=c["fm"]["image_size"],
                                     lock=status()))
        X = np.stack([vectors[name][i] for i in image_ids])
        return X, {"dim": X.shape[1], "image_size": c["fm"]["image_size"], "device": "cpu", "fp16": False,
                   "n_extracted": len(image_ids), "extract_seconds": 0.0, "peak_gpu_mb": None}

    asked = []
    monkeypatch.setattr(external, "_with_split", lambda c, splits=None: (asked.append(splits), rows.copy())[1])
    monkeypatch.setattr(stage4, "extras", lambda d, c: (None, None))
    monkeypatch.setattr(holdout, "load_selections", lambda *a: sel)
    monkeypatch.setattr(external, "extract", extract)
    args = ["--config", str(tmp_path / "c.yaml"), "--preset", str(ROOT / "configs" / "fm_smoke.yaml"),
            "--dataset", "mbrset", "--data-dir", str(data)]
    return SimpleNamespace(args=args, cfg=cfg, out=out, work_h=work_h, work=run_dir / "external_mbrset", data=data,
                           labels=labels, ids=ids, rows=rows, fixed=fixed, calls=calls, asked=asked, cnn=fake_cnn,
                           status=status, tmp=tmp_path, vectors=vectors)


def no_fit(monkeypatch):
    """From here on, fitting or training anything fails the test."""
    def boom(*a, **k):
        raise AssertionError("a model was fitted during the external validation")

    for cls in (LogisticRegression, LogisticRegressionCV, GridSearchCV, StandardScaler, Pipeline):
        monkeypatch.setattr(cls, "fit", boom)
    for module, name in ((stage4, "search"), (stage4, "fit"), (probe, "fit_probe"), (probe, "fit_predict"),
                         (cnn_cv, "run_fold"), (cnn_cv, "train_one"), (train, "fit"), (holdout, "fit_models"),
                         (holdout, "freeze")):
        monkeypatch.setattr(module, name, boom)


def leaks(text: str, s) -> list[str]:
    """Ids, file names or values of unread columns in a text that leaves the machine."""
    words = [*s.ids, *set(s.labels["patient"]), *set(s.rows["image_id"]), *set(s.rows["patient_id"]), "SENTINEL"]
    return [w for w in words if w in text]


def test_preflight_stops_before_any_label_is_read(state, monkeypatch, capsys):
    s = state
    read = []
    monkeypatch.setattr(external, "read_labels", lambda *a: read.append(a) or pytest.fail("the label file was read"))
    monkeypatch.setattr(Image, "open", lambda *a, **k: pytest.fail("an image was opened"))
    no_fit(monkeypatch)
    before = {f.name: f.read_bytes() for f in s.out.iterdir()}

    def refused(match, argv=None, dry=(False, True)):
        for dry_run in dry:
            with pytest.raises(SystemExit, match=rf"(?s){match}") as e:
                external.main([*(argv or s.args), *(["--dry-run"] if dry_run else [])])
            assert e.value.code not in (None, 0)
            assert not read and not s.calls and not s.asked and not s.work.exists()
            assert {f.name: f.read_bytes() for f in s.out.iterdir()} == before  # no lock, no report

    unread = "No mBRSET label was read and no mBRSET image was opened"
    lock, final = s.out / holdout.LOCK, s.out / "final_holdout.json"
    saved = lock.read_bytes()
    done = json.loads(saved)
    for status in ("started", "failed"):  # the holdout is not completed
        done["attempts"][-1]["status"] = status
        lock.write_text(json.dumps(done))
        before[lock.name] = lock.read_bytes()
        refused(rf"does not list a completed holdout.*{unread}")
    lock.unlink()
    del before[lock.name]
    refused(rf"does not list a completed holdout.*run that first.*{unread}")
    lock.write_bytes(saved)
    before[lock.name] = saved
    kept = final.read_bytes()
    final.unlink()
    del before[final.name]
    refused("does not list a completed holdout \\(or final_holdout.json is missing\\)")
    final.write_bytes(kept)
    before[final.name] = kept

    snap, ckpt = s.work_h / FROZEN, s.fixed["cnn"]["ckpt"]
    for f, why in ((snap, rf"{FROZEN} is missing or is not the snapshot recorded in holdout_lock.json \(sha256\)"),
                   (ckpt, r"the CNN checkpoint in .* is missing or is not the one recorded in holdout_lock.json")):
        content = f.read_bytes()
        for change in (lambda: f.write_bytes(content + b" "), f.unlink):  # another file, no file
            change()
            refused(rf"{why}.*{unread}")
            f.write_bytes(content)

    with monkeypatch.context() as m:
        m.setattr(external, "precision", lambda cfg: "fp16")  # the holdout of this toy run was fp32
        refused(rf"the holdout made its embeddings in fp32 and this run would use fp16.*{unread}")

    (s.tmp / "all.yaml").write_text((s.tmp / "c.yaml").read_text().replace("cohort: diabetes", "cohort: all"))
    with pytest.raises(SystemExit, match=rf"(?s)trained for the diabetes cohort only.*{unread}"):
        external.main(["--config", str(s.tmp / "all.yaml"), *s.args[2:]])
    assert not read and not s.calls

    refused(rf"label file .* was not found; pass --labels.*{unread}", [*s.args[:-1], str(s.tmp / "nowhere")])
    refused(rf"label file .*other.csv was not found; pass --labels.*{unread}",
            [*s.args, "--labels", str(s.data / "other.csv")])
    refused(rf"image folder .*photos was not found; pass --image-dir.*{unread}",
            [*s.args, "--image-dir", str(s.data / "photos")])
    with pytest.raises(SystemExit):  # argparse: no other data set has a protocol
        external.main([*s.args[:5], "messidor2", *s.args[6:]])
    capsys.readouterr()
    assert not read and not s.calls and not s.asked


def test_the_locked_models_must_reproduce_val_b_before_any_label_is_read(state, monkeypatch):
    s = state
    monkeypatch.setattr(external, "read_labels", lambda *a: pytest.fail("the label file was read"))
    no_fit(monkeypatch)
    real = holdout.thaw

    def other_embeddings(*a):  # the library, the weights or the preprocessing changed since the holdout
        fixed = real(*a)
        return {**fixed, "val_b": {**fixed["val_b"], "Q0": fixed["val_b"]["Q0"] + 1e-3}}

    monkeypatch.setattr(holdout, "thaw", other_embeddings)
    with pytest.raises(SystemExit, match=r"(?s)External validation refused: the locked models could not be verified\. No "
                                         r"mBRSET label was read.*Cause: the frozen models no longer give their stored "
                                         r"val_b probabilities \(largest difference: \{'Q0'"):
        external.main(s.args)
    assert s.asked == [probe.DEV] and not (s.out / external.LOCK).exists()  # development rows only, no lock
    assert all(c.paths["image_dir"] == s.cfg["paths"]["image_dir"] for c in s.calls)  # no external image was embedded
    monkeypatch.setattr(holdout, "thaw", real)
    rows = s.rows.assign(y=s.rows["y"].where(s.rows.index != 0, 1 - s.rows["y"]))  # a development label changed
    monkeypatch.setattr(external, "_with_split", lambda c, splits=None: rows)
    with pytest.raises(SystemExit, match=r"(?s)could not be verified.*Cause:.*differs from the snapshot frozen before "
                                         r"attempt 1 in: cnn \(development rows of the fold"):
        external.main(s.args)
    assert not (s.out / external.LOCK).exists() and not (s.out / external.OWN[0]).exists()


def test_dry_run_then_one_run_with_the_locked_models_unfitted_and_an_id_free_report(state, monkeypatch, capsys):
    s = state
    no_fit(monkeypatch)  # nothing may be fitted from here on: the models come out of the snapshot as they are
    trained = len([e for e in s.cnn["events"] if e[0] == "train"])
    before = {f.name: f.read_bytes() for f in s.out.iterdir()}
    mapped = []
    real_map = external.map_labels
    monkeypatch.setattr(external, "map_labels", lambda raw, cfg: (mapped.append(list(raw.columns)), real_map(raw, cfg))[1])

    # ---- 1. the dry run: schema and rounded counts, and nothing else ----
    capsys.readouterr()
    for flag in ("--dry-run", "--schema"):
        external.main([*s.args, flag])
    printed = capsys.readouterr().out
    assert printed.count("Dry run: nothing was written and no image was scored") == 2
    shown = json.loads(printed[printed.index("{"):printed.index("Dry run")])
    assert shown["schema"]["columns"] == list(s.labels.columns)
    assert shown["schema"]["columns_read"] == [*external.READ, *external.OPTIONAL]
    assert shown["schema"]["values"] == {"final_icdr": "['', '0', '1', '2', '3', '4']", "final_quality": "['no', 'yes']",
                                         "final_edema": "['', 'no', 'yes']", "sex": "['0', '1']"}
    assert shown["files"] == {"extension": ".jpg", "n_missing": 0, "n_unreadable": 0}
    counts = shown["counts"]
    assert counts_of(counts) and all(n % 5 == 0 for n in counts_of(counts))
    assert counts["images"] == external._round(len(s.labels)) and counts["patients"] == external._round(s.labels["patient"].nunique())
    assert NO_GRADE in " ".join(counts["final_icdr"]["rows"]) and set(counts["final_quality"]["rows"]) == {"adequate", "inadequate"}
    assert all(set(cols) == {*external.READ, *external.OPTIONAL} for cols in mapped)  # no other column was loaded
    assert {"final_edema", "target_dme_per_image", "target_dme_per_patient", "sex", "age_band"} <= set(counts)
    assert set(counts["sex"]["rows"]) == {"female", "male"} and "images" not in counts["sex"]["rows"]["female"]
    assert not leaks(printed, s), leaks(printed, s)
    assert not s.calls and not s.asked and not s.work.exists()  # no embedding, no development row, no file
    assert {f.name: f.read_bytes() for f in s.out.iterdir()} == before

    # ---- 2. the run: locked models verified, labels mapped, lock written, and only then external images scored ----
    read_at = []
    real_read = external.read_labels
    monkeypatch.setattr(external, "read_labels",
                        lambda *a: (read_at.append((len(s.calls), len(s.cnn["events"]), s.status())), real_read(*a))[1])
    external.main(s.args)
    said = capsys.readouterr().out
    assert "written (attempt 1); mBRSET images are scored from here on" in said and "Do not run it again" in said
    dev, ext = [c for c in s.calls if c.lock is None], [c for c in s.calls if c.lock is not None]
    # before the lock: the BRSET development embeddings only, from the BRSET folder and cache, and the val_b check
    assert [c.name for c in dev] == ["dinov2_b", RFG] and all(c.ids == tuple(s.rows["image_id"]) for c in dev)
    assert all(c.paths == s.cfg["paths"] for c in dev) and s.asked == [probe.DEV]
    assert read_at == [(2, len(s.cnn["events"]) - 1, None)]  # labels: after both checks (CNN val_b included), no lock yet
    # after the lock: every external image through both backbones, with the holdout settings and its own cache folder
    assert [c.name for c in ext] == ["dinov2_b", RFG] and all(c.lock == "started" and c.ids == tuple(s.ids) for c in ext)
    for c in ext:
        assert c.size == s.cfg["fm"]["image_size"] and c.paths["image_dir"] == str(s.data / "images")
        assert c.paths["embed_cache"] == str(s.work / "embeddings") and c.paths["cache_dir"] is None
    # the CNN: no training; the frozen checkpoint predicted val_b (check) and then the external images, once
    events = s.cnn["events"]
    assert len([e for e in events if e[0] == "train"]) == trained
    assert events[-1][0] == "predict" and events[-1][3] == tuple(s.ids) and events[-2][3] != tuple(s.ids)
    assert events[-1][2] == pytest.approx(s.fixed["cnn"]["lr"])  # by the learning rate the holdout chose

    lock = json.loads((s.out / external.LOCK).read_text())
    (a,) = lock["attempts"]
    hold = json.loads((s.out / holdout.LOCK).read_text())["attempts"][-1]["fixed_before_test"]
    assert a["status"] == "completed" and a["attempt"] == 1 and len(a["id"]) == 32 and "error" not in a
    assert a["fixed"]["hashes"] == {
        "labels_sha256": holdout._sha(s.data / external.LABELS), "protocol_sha256": holdout._sha(external.PROTOCOL),
        "snapshot_sha256": hold["snapshot_sha256"] == holdout._sha(s.work_h / FROZEN) and hold["snapshot_sha256"],
        "cnn_checkpoint_sha256": hold["cnn_checkpoint_sha256"], "holdout_lock_sha256": holdout._sha(s.out / holdout.LOCK)}
    assert a["fixed"]["thresholds_val_b"] == hold["thresholds_val_b"] == s.fixed["thresholds"]  # not re-estimated
    assert a["fixed"]["thresholds_sens90_val_b"] == external.sens_thresholds(s.fixed, s.rows)
    assert a["fixed"]["margin"] == 0.02 and max(a["fixed"]["val_b_reproduced_max_abs_diff"].values()) <= 1e-6
    assert lock["target"] == "final_icdr >= 2" and lock["dataset"] == "mbrset"

    res = json.loads((s.out / external.OWN[0]).read_text())
    md = (s.out / external.OWN[1]).read_text(encoding="utf-8")
    assert set(res["models"]) == set(MODELS) and res["lock"] == lock and res["counts"] == counts
    # the numbers are those of the frozen pipelines on the external rows: recomputed here from the snapshot
    d = external.map_labels(s.labels[[*external.READ, *external.OPTIONAL]], s.cfg)[0]
    g = d["y"].notna().to_numpy()
    q0 = joblib.load(s.work_h / FROZEN)["fitted"]["Q0"][0]  # the file the lock vouches for
    p = q0.predict_proba(np.stack([s.vectors["dinov2_b"][i] for i in s.ids]))[:, 1]
    assert res["models"]["Q0"]["auroc"] == pytest.approx(roc_auc_score(d["y"][g], p[g]))
    yp, f1 = d[g].groupby("patient_id")["y"].max(), pd.Series(p[g]).groupby(d["patient_id"][g].to_numpy()).mean()
    assert res["models"]["F1"]["auroc"] == pytest.approx(roc_auc_score(yp, f1))
    t = hold["thresholds_val_b"]["F1"]
    assert res["models"]["F1"]["sensitivity"] == pytest.approx((f1[yp == 1] >= t).mean())
    assert res["models"]["F1"]["threshold"] == t and res["models"]["F1"]["threshold_sens90"] == a["fixed"]["thresholds_sens90_val_b"]["F1"]
    assert res["n"] == {"images": external._round(int(g.sum())), "patients": external._round(len(yp))}
    # all images: the patient's ungraded images count for the score, and an ungradable image refers the patient
    full = pd.Series(p).groupby(d["patient_id"].to_numpy()).mean()
    bad = (d["quality"] == "inadequate").groupby(d["patient_id"].to_numpy()).any()
    assert res["all_images"]["F1"]["auroc"] == pytest.approx(roc_auc_score(yp, full[yp.index]))
    pol = res["refer_ungradable"]["F1"]["youden"]
    flag = (full >= t) | bad
    assert pol["ungradable_refer"]["sensitivity"] == pytest.approx(flag[yp.index][yp == 1].mean())
    assert pol["ungradable_refer"]["referred"] == pytest.approx(flag.mean())  # every patient, graded or not
    assert pol["threshold_only"]["referred"] == pytest.approx((full >= t).mean())
    assert pol["ungradable_refer"]["sensitivity"] >= pol["threshold_only"]["sensitivity"]
    assert pol["ungradable_refer"]["specificity"] <= pol["threshold_only"]["specificity"]
    img = res["refer_ungradable"]["Q0"]["sens90"]["ungradable_refer"]
    t90 = a["fixed"]["thresholds_sens90_val_b"]["Q0"]
    assert img["referred"] == pytest.approx(((p >= t90) | (d["quality"] == "inadequate")).mean())
    # every interval holds its estimate; hypotheses are read as the protocol says
    for m in res["models"].values():
        assert m["auroc_ci95"][0] <= m["auroc"] <= m["auroc_ci95"][1] and m["bootstrap_skipped"] == 0
        assert set(m["bootstrap_nan"]) <= {"cal_slope", "cal_intercept"}  # counted per value, usually none
        assert all(lo <= m[k] <= hi for k, (lo, hi) in m["ci95"].items())
    assert md.count("Resamples left out of an interval because the value could not be computed") == 2  # both labels
    assert res["header"]["cnn_input"] == external.CNN_INPUT[False] and "CNN input: the 512 px crop as decoded" in md
    h2 = res["h_ext2"]
    assert h2["margin"] == 0.02 and h2["reading"] == external.non_inferiority(res["contrasts"]["F1-CNN - F1"]["ci95"])
    assert set(res["contrasts"]) == {"F1-CNN - F1", "CNN - Q0", f"{RFG} - Q0"}
    assert res["contrasts"]["F1-CNN - F1"]["delta"] == pytest.approx(res["models"]["F1-CNN"]["auroc"] - res["models"]["F1"]["auroc"])
    assert set(res["h_ext1"]) == {"F1", "Q0", "F1-CNN", "CNN"} and res["h_ext1"]["F1"]["internal_auroc"] == 0.97
    assert res["h_ext1"]["F1"]["delta"] == pytest.approx(res["models"]["F1"]["auroc"] - 0.97)
    for words in ("H-ext1", "H-ext2", "margin 0.02", "evaluated once", "Ungradable images referred", "calibration slope",
                  "sensitivity ≥ 0.90 on BRSET val_b", a["fixed"]["hashes"]["protocol_sha256"][:12], a["id"][:12]):
        assert words in md, words

    # ---- 2b. the secondary analyses: another label and subgroups, with the same models and thresholds ----
    assert set(a["fixed"]) == {"hashes", "thresholds_val_b", "thresholds_sens90_val_b", "margin",
                               "val_b_reproduced_max_abs_diff"}  # the lock is what it was: nothing secondary in it
    dme = res["referable_dme"]
    k = d["y_dme"].notna().to_numpy()
    assert k.sum() != g.sum() and (d["y_dme"][k] != d["y"][k]).any()  # another analysis set and other labels
    assert set(dme["models"]) == set(MODELS) and dme["n"]["image"] == external._round(int(k.sum()))
    assert dme["models"]["Q0"]["auroc"] == pytest.approx(roc_auc_score(d["y_dme"][k], p[k]))
    yd, f1d = d[k].groupby("patient_id")["y_dme"].max(), pd.Series(p[k]).groupby(d["patient_id"][k].to_numpy()).mean()
    assert dme["models"]["F1"]["auroc"] == pytest.approx(roc_auc_score(yd, f1d)) and dme["n"]["patient"] == external._round(len(yd))
    assert dme["models"]["F1"]["sensitivity"] == pytest.approx((f1d[yd == 1] >= t).mean())
    for name in MODELS:  # the thresholds of the primary analysis, as locked
        assert dme["models"][name]["threshold"] == hold["thresholds_val_b"][name] == res["models"][name]["threshold"]
        assert dme["models"][name]["threshold_sens90"] == a["fixed"]["thresholds_sens90_val_b"][name]
        assert set(dme["models"][name]) == set(res["models"][name])  # the same metrics
    sub = res["subgroups"]
    assert sub["model"] == "F1" and set(sub) == {"model", "sex", "age_band"}
    sex = external.per_patient(d["sex"], d["patient_id"]).reindex(yp.index)  # from all rows of the patient
    assert set(sub["sex"]["rows"]) == {"female", "male"} and (sex.index == yp.index).all()
    for group, r in sub["sex"]["rows"].items():
        m = (sex == group).to_numpy()
        assert r["auroc"] == pytest.approx(roc_auc_score(yp[m], f1[m])) and r["ci95"][0] <= r["auroc"] <= r["ci95"][1]
        assert r["patients"] == external._round(int(m.sum())) and r["referable"] == external._round(int(yp[m].sum()))
    ages = sub["age_band"]["rows"]  # 30% of the toy patients have no age: a row of its own or merged, never dropped
    assert "missing" in " ".join(ages) and all(v % 5 == 0 for r in ages.values() for v in (r["patients"], r["referable"]))
    for words in ("## Secondary analyses", "### Referable including macular oedema", "#### Per patient",
                  "### Subgroups of `F1`, per patient (descriptive)", "| sex | female |", "| age_band |"):
        assert words in md, words
    assert md.index("## Secondary analyses") > md.index("## Ungradable images referred") > md.index("## Hypotheses")

    # ---- 3. aggregates only: no id, no file name, no value of an unread column, in anything that leaves ----
    for f in s.out.iterdir():
        text = f.read_text(encoding="utf-8")
        assert not leaks(text, s), (f.name, leaks(text, s))
        assert str(s.data) not in text and str(s.tmp) not in text.replace("\\\\", "\\")  # no local path either
    assert not leaks(said, s)
    assert sorted(f.name for f in s.out.iterdir()) == sorted([*before, external.LOCK, *external.OWN])
    local = pd.read_csv(s.work / "predictions.csv")  # per image: the run folder only
    assert list(local["image_id"]) == s.ids and {"Q0", RFG, "CNN"} <= set(local.columns)

    # ---- 4. the lock: a second run is refused before anything is read, with or without the resume flag ----
    n_calls, n_events, files = len(s.calls), len(events), {f.name: f.read_bytes() for f in s.out.iterdir()}
    monkeypatch.setattr(external, "read_labels", lambda *a: pytest.fail("the label file was read again"))
    for extra, more in (([], ""), (["--resume-after-failure"], ".*--resume-after-failure applies only after a failed run")):
        with pytest.raises(SystemExit, match=rf"(?s)was completed on .* \(attempt 1\)\. mBRSET is evaluated once\. No "
                                             rf"mBRSET label was read{more}") as e:
            external.main([*s.args, *extra])
        assert e.value.code not in (None, 0)
    assert len(s.calls) == n_calls and len(events) == n_events and s.asked == [probe.DEV]
    assert {f.name: f.read_bytes() for f in s.out.iterdir()} == files
    monkeypatch.setattr(external, "read_labels", real_read)
    external.main([*s.args, "--dry-run"])  # still allowed: it reads the labels and writes nothing
    assert {f.name: f.read_bytes() for f in s.out.iterdir()} == files and len(s.calls) == n_calls


def test_a_failed_run_stays_in_the_lock_and_resumes_only_unchanged(state, monkeypatch, capsys):
    s = state
    no_fit(monkeypatch)
    def out_of_memory(*a):
        raise MemoryError("CUDA out of memory")

    with monkeypatch.context() as m:
        m.setattr(external, "predict", out_of_memory)
        with pytest.raises(MemoryError):
            external.main(s.args)
    assert "FAILED after the lock was written" in capsys.readouterr().out
    lock = json.loads((s.out / external.LOCK).read_text())
    assert [(a["attempt"], a["status"], a["error"]) for a in lock["attempts"]] == [(1, "failed", "MemoryError")]
    assert not any((s.out / f).exists() for f in external.OWN)
    kept = (s.out / external.LOCK).read_bytes()

    with pytest.raises(SystemExit, match=r"attempt 1 started on .* did not finish \(status `failed`\).*add --resume-"):
        external.main(s.args)
    resume = [*s.args, "--resume-after-failure"]
    labels = s.data / external.LABELS
    original = labels.read_bytes()
    changed = s.labels.copy()
    changed.loc[0, "final_icdr"] = "4.0" if changed.loc[0, "final_icdr"] != "4.0" else "0.0"
    changed.to_csv(labels, index=False)  # another label file than the one of attempt 1
    with pytest.raises(SystemExit, match=r"differs from attempt 1 in: hashes\. Continuing would be a protocol deviation"):
        external.main(resume)
    assert (s.out / external.LOCK).read_bytes() == kept
    labels.write_bytes(original)
    with monkeypatch.context() as m:  # a threshold rule that changed after the first attempt
        m.setattr(external, "sens_thresholds", lambda fixed, rows: {k: 0.5 for k in MODELS})
        with pytest.raises(SystemExit, match=r"differs from attempt 1 in: thresholds_sens90_val_b"):
            external.main(resume)
    assert (s.out / external.LOCK).read_bytes() == kept

    external.main(resume)
    lock = json.loads((s.out / external.LOCK).read_text())
    assert [(a["attempt"], a["status"]) for a in lock["attempts"]] == [(1, "failed"), (2, "completed")]
    assert lock["attempts"][0]["fixed"] == {**lock["attempts"][1]["fixed"]} and lock["attempts"][0]["id"] != lock["attempts"][1]["id"]
    md = (s.out / external.OWN[1]).read_text(encoding="utf-8")
    assert "**Evaluation completed at attempt 2**" in md and "failed (MemoryError)" in md and "evaluated once" not in md
    with pytest.raises(SystemExit, match=r"was completed on .* \(attempt 2\)"):
        external.main(resume)

    # a lock of a killed run (`started`), and report files without a lock
    (s.out / external.LOCK).write_text(json.dumps({"attempts": [{**lock["attempts"][0], "status": "started"}]}))
    with pytest.raises(SystemExit, match=r"did not finish \(status `started`\)"):
        external.main(s.args)
    assert [a["status"] for a in external.prior(s.out, True)] == ["interrupted"]
    (s.out / external.LOCK).unlink()
    with pytest.raises(SystemExit, match=rf"holds {external.OWN[0]}, {external.OWN[1]} but no {external.LOCK}"):
        external.main(s.args)
    for f in external.OWN:
        (s.out / f).unlink()
    with pytest.raises(SystemExit, match="--resume-after-failure was given, but .* does not exist"):
        external.main(resume)


def test_secondary_analyses_change_nothing_primary_and_are_left_out_when_they_cannot_be_given(state, monkeypatch):
    s = state
    no_fit(monkeypatch)
    cfg, rng = s.cfg, np.random.default_rng(7)
    full = external.map_labels(s.labels[[*external.READ, *external.OPTIONAL]], cfg)[0]
    bare = external.map_labels(s.labels[list(external.READ)], cfg)[0]
    sig = full["y"].fillna(0.3).to_numpy()
    p = {m: np.clip(0.4 * sig + 0.6 * rng.random(len(full)), 0.01, 0.99) for m in ("Q0", RFG, "CNN")}
    thr = {m: 0.5 for m in MODELS}
    internal = {m: {"auroc": 0.97, "auroc_ci95": [0.95, 0.99]} for m in MODELS}
    a, b = (external.evaluate(d, p, thr, thr, cfg, internal) for d in (full, bare))
    secondary = ("referable_dme", "subgroups")
    assert {k: v for k, v in a.items() if k not in secondary} == {k: v for k, v in b.items() if k not in secondary}
    absent = {"not_printed": "the label file has no such column"}
    assert b["referable_dme"] == absent and b["subgroups"] == {"model": "F1", "sex": absent, "age_band": absent}
    assert "models" in a["referable_dme"] and "rows" in a["subgroups"]["sex"]

    # a file without the three columns: the run completes, and the report says what is missing
    s.labels.drop(columns=list(external.OPTIONAL)).to_csv(s.data / external.LABELS, index=False)
    external.main(s.args)
    res = json.loads((s.out / external.OWN[0]).read_text())
    md = (s.out / external.OWN[1]).read_text(encoding="utf-8")
    assert res["referable_dme"] == absent and res["subgroups"]["sex"] == absent and set(res["models"]) == set(MODELS)
    assert not {"final_edema", "sex", "age_band", "target_dme_per_image"} & set(res["counts"])
    assert md.count("the label file has no such column") == 3 and "#### Per patient" not in md

    # the other label with a class under 10: left out, with the reason; the rest of the evaluation is as before
    lone = full.assign(y_dme=np.where(full["y"].notna(), 1.0, np.nan))  # everything referable
    c = external.evaluate(lone, p, thr, thr, cfg, internal)
    assert c["referable_dme"] == {"not_printed": "a class has fewer than 10 images or patients"}
    assert c["models"] == a["models"] and c["subgroups"] == a["subgroups"]

    # sex and age band are the patient's: taken from all rows, graded or not, as in the descriptive tables
    assert not any("inconsistent" in g for g in a["subgroups"]["sex"]["rows"])
    row = full.index[full["y"].isna() & full["patient_id"].isin(full.loc[full["y"].notna(), "patient_id"])][0]
    odd = full.copy()
    odd.loc[row, "sex"] = "male" if odd.loc[row, "sex"] == "female" else "female"  # an ungraded row that disagrees
    e = external.evaluate(odd, p, thr, thr, cfg, internal)
    assert sum("inconsistent" in g for g in e["subgroups"]["sex"]["rows"]) == 1 and e["models"] == a["models"]
    one = external.per_patient(odd["sex"], odd["patient_id"])
    assert (one == "inconsistent").sum() == 1 and "inconsistent" in " ".join(external.describe(odd, 10)["sex"]["rows"])
    none = external.other_label(np.full(len(full), np.nan), full["patient_id"].to_numpy(), p, thr, thr, cfg)
    assert none == {"not_printed": "no image has this reference label"}


def test_small_external_classes_stop_before_the_lock(state, monkeypatch):
    s = state
    no_fit(monkeypatch)
    few = s.labels.copy()
    referable = few["final_icdr"].isin(["2.0", "3.0", "4.0"])
    few.loc[referable[referable].index[4:], "final_icdr"] = "0.0"  # four referable images are left
    few.to_csv(s.data / external.LABELS, index=False)
    with pytest.raises(SystemExit, match=r"Disclosure gate: mBRSET \(graded images\) has fewer than 10 positives"):
        external.main(s.args)
    assert not (s.out / external.LOCK).exists() and not any((s.out / f).exists() for f in external.OWN)
    assert all(c.paths["image_dir"] == s.cfg["paths"]["image_dir"] for c in s.calls)  # no external image was scored


def test_missing_and_undecodable_image_files_are_left_out_and_counted(state, monkeypatch, capsys):
    s = state
    no_fit(monkeypatch)
    gone, broken = s.labels["file"].iloc[3], s.labels["file"].iloc[7]
    (s.data / "images" / gone).unlink()
    (s.data / "images" / broken).write_bytes(b"not an image")
    external.main([*s.args, "--dry-run"])
    printed = capsys.readouterr().out
    shown = json.loads(printed[printed.index("{"):printed.index("Dry run")])
    assert shown["files"] == {"extension": ".jpg", "n_missing": 1, "n_unreadable": 1} and not leaks(printed, s)
    external.main(s.args)
    scored = [c for c in s.calls if c.lock == "started"][0].ids
    assert len(scored) == len(s.ids) - 2 and gone[:-4] not in scored and broken[:-4] not in scored
    res = json.loads((s.out / external.OWN[0]).read_text())
    assert res["header"]["files"]["n_missing"] == 1 and res["header"]["files"]["n_unreadable"] == 1
    # a wrong folder: every file is missing, and the run stops instead of scoring nothing
    (s.data / "empty").mkdir()
    with pytest.raises(SystemExit, match="none of the .* image files was found .* Pass --image-dir"):
        external.main([*s.args, "--dry-run", "--image-dir", str(s.data / "empty")])


def test_end_to_end_after_a_real_holdout_on_synthetic_images(tmp_path, steady, monkeypatch, capsys):  # noqa: F811
    """No stand-in for the loaders: stage 3, stage 4 and the holdout run on synthetic BRSET-like data (mock
    backbones, a small untrained EfficientNet-B0), then the external command reads the locked files they left."""
    args, run = synth_run(tmp_path, suffix="ext", n_patients=450, subset_patients=None, fm={"export": True},
                          paths={"embed_cache": str(tmp_path / "embed_cache")}, eval={"n_bootstrap": 40}, stage4=FAST4,
                          train={"pretrained": False, "image_size": 64})
    rep, cfg = tmp_path / "reports" / "diabetes_icdr2_ext", load_config(args[1], preset=args[3])
    probe.main(args)
    stage4.main(args)
    s4 = json.loads((rep / "stage4_selection.json").read_text())
    for m, variant in zip(s4["final_models"], ("Q0", "F1")):  # whatever the synthetic CV picked: the real list
        m["variant"] = variant
    (rep / "stage4_selection.json").write_text(json.dumps(s4, indent=2))
    write_preproc(rep, cfg, probe._with_split(cfg, probe.DEV))
    holdout.main(args)
    hold = json.loads((rep / holdout.LOCK).read_text())["attempts"][-1]
    assert hold["status"] == "completed"

    # an mBRSET-like folder: other patients, the documented column names and codings, some images without a grade
    new = make_labels(260, seed=11)
    new["image_id"] = "mb" + new["image_id"].str[3:]
    rng = np.random.default_rng(4)
    data = tmp_path / "mbrset"
    write_images(new, data / "images", size=40)
    pd.DataFrame({"patient": "PX" + new["patient_id"].str[1:], "age": new["patient_age"], "file": new["image_id"] + ".jpg",
                  "sex": new["patient_sex"].map({"1": "1", "2": "0"}), "insurance": "INSURANCE_SENTINEL",
                  "laterality": new["exam_eye"].map({"1": "Right", "2": "Left"}),
                  "final_quality": np.where(new["focus"] == "1", "Yes", "No"),
                  "final_icdr": (new["DR_ICDR"] + ".0").where(rng.random(len(new)) > 0.06, ""),
                  "final_edema": new["macular_edema"].map({"1": "Yes", "0": "No"})}).to_csv(data / external.LABELS, index=False)
    ext_ids, brset_ids = list(new["image_id"]), set(pd.read_csv(tmp_path / "labels.csv", dtype=str)["image_id"])
    datasets, before = [], steady["images"]

    class Spy(train.FundusDataset):
        def __init__(self, image_ids, meta, y, cfg, aug):
            datasets.append((tuple(image_ids), bool(aug), cfg["paths"]["cache_dir"], cfg["train"]["image_size"],
                             cfg["paths"].get("cache_in_memory")))
            super().__init__(image_ids, meta, y, cfg, aug)

    monkeypatch.setattr(train, "FundusDataset", Spy)
    no_fit(monkeypatch)
    ext_args = [*args, "--dataset", "mbrset", "--data-dir", str(data)]
    capsys.readouterr()
    external.main([*ext_args, "--dry-run"])
    assert "Dry run: nothing was written" in capsys.readouterr().out
    assert steady["images"] == before and not datasets and not (rep / external.LOCK).exists()
    external.main(ext_args)

    lock = json.loads((rep / external.LOCK).read_text())
    assert [a["status"] for a in lock["attempts"]] == ["completed"]
    assert lock["attempts"][0]["fixed"]["thresholds_val_b"] == hold["fixed_before_test"]["thresholds_val_b"]
    assert lock["attempts"][0]["fixed"]["hashes"]["snapshot_sha256"] == holdout._sha(run / "holdout" / FROZEN)
    # the backbones saw every external image once each and nothing else: the BRSET embeddings came from the cache
    assert steady["images"] == before + 2 * len(ext_ids)
    for name in ("dinov2_b", RFG):
        mine = external.data_cfg(cfg, data / "images", ".jpg", run / "external_mbrset")
        assert {f.stem for f in embed.embed_dir(mine, name).glob("*.npy")} == set(ext_ids)
        assert {f.stem for f in embed.embed_dir(cfg, name).glob("*.npy")} <= brset_ids  # the BRSET cache: untouched
    # the CNN: the frozen checkpoint, no augmentation, the holdout's input size; val_b first (check), then mBRSET
    # this synthetic holdout ran without the image cache, so the external crops are not re-encoded either
    assert [d[1:] for d in datasets] == [(False, None, 64, None), (False, None, 64, False)]
    assert json.loads((rep / external.OWN[0]).read_text())["header"]["cnn_input"] == external.CNN_INPUT[False]
    assert set(datasets[0][0]) <= brset_ids and datasets[1][0] == tuple(ext_ids)
    res = json.loads((rep / external.OWN[0]).read_text())
    assert set(res["models"]) == set(MODELS) and all(0.5 < res["models"][k]["auroc"] <= 1 for k in ("Q0", "F1"))
    assert set(res["referable_dme"]["models"]) == set(MODELS) and "rows" in res["subgroups"]["sex"]  # secondary
    assert max(lock["attempts"][0]["fixed"]["val_b_reproduced_max_abs_diff"].values()) <= holdout.ATOL_CNN
    for f in (external.LOCK, *external.OWN):  # aggregates only
        text = (rep / f).read_text(encoding="utf-8")
        assert not re.search(r"mb\d{5}|img\d{5}|PX\d{4}|\bP1\d{3}\b|SENTINEL", text), f
    with pytest.raises(SystemExit, match="mBRSET is evaluated once"):
        external.main(ext_args)


def test_gitignore_keeps_the_external_reports_and_ignores_the_local_files():
    if not shutil.which("git"):
        pytest.skip("git not available")

    def ignored(path):
        return subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0

    for f in (external.LOCK, *external.OWN):
        assert not ignored(f"reports/diabetes_icdr2_fm_full/{f}"), f
    for f in ("runs/diabetes_icdr2_fm_full/external_mbrset/predictions.csv",
              "runs/diabetes_icdr2_fm_full/external_mbrset/embeddings/dinov2_b_392px_fp16_v1_0123456789ab/1.1.npy",
              "reports/diabetes_icdr2_fm_full/predictions.csv", "labels_mbrset.csv", "data/mbrset/images/1.1.jpg"):
        assert ignored(f), f


def test_the_protocol_names_what_the_code_does():
    text = external.PROTOCOL.read_text(encoding="utf-8")
    for words in ("Non-inferiority margin: 0.02", "H-ext1", "H-ext2", "final_icdr", "at least 0.90", "2,000 resamples",
                  "multiple of 5", "at least 10 patients", "ungradable → refer", "No model is fitted, tuned or recalibrated"):
        assert words in text, words
    assert re.search(r"Columns read: `patient`, `file`, `final_icdr`, `final_quality`", text)
    assert external.READ == ("patient", "file", "final_icdr", "final_quality") and external.SENSITIVITY == 0.90
    # the secondary analyses, fixed before the data were opened
    for words in ("## 10a. Secondary analyses", "`referable_dme` = `final_icdr` ≥ 2 **or** `final_edema` = yes",
                  "treated like an empty `final_icdr`", "< 50, 50–64, ≥ 65", "at least 10 referable and 10 other patients",
                  "The primary analysis, the hypotheses, the margin and the lock are as first written",
                  "and only if the file has them: `final_edema`, `sex`, `age`"):
        assert words in text, words
    assert external.OPTIONAL == ("final_edema", "sex", "age") and external.BANDS == ("<50", "50-64", ">=65")
    # after review: the CNN input, the reasons for the margin, and what H-ext1 can show
    for words in ("stores every 512 px crop as a JPEG of quality 95", "`data.from_cache`", "No cache file is written",
                  "0.012 to 0.013 per image and 0.016 to 0.017 per patient", "not the variation of retraining alone",
                  "the camera and also in the case mix", "The words `female` and `male` are read as well",
                  "from all rows of the patient", "the report gives the number of such resamples per model"):
        assert words in text, words
    assert "retraining alone produces" not in text and external.SEX["female"] == "female"
    assert external.EDEMA == {"yes": 1.0, "1": 1.0, "no": 0.0, "0": 0.0} and external.SEX["0"] == "female"
