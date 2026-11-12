import json

import numpy as np
import pandas as pd
import pytest
import yaml

from brset_fusion.config import load_config
from brset_fusion.data import COLUMNS, EXCLUDED, MetaFeatures, prepare, schema_report
from brset_fusion.evaluate import ece, paired_bootstrap_delta, subgroup_table, suppress
from brset_fusion.run import main
from brset_fusion.split import split_patients
from synth import FIXTURE, make_labels, write_images


@pytest.fixture
def cfg():
    return load_config()


def test_fixture_matches_schema(cfg):
    df = pd.read_csv(FIXTURE, dtype=str, keep_default_na=False)
    assert list(df.columns) == COLUMNS and len(COLUMNS) == 33
    report, errors = schema_report(df, cfg)
    assert errors == []
    assert report["columns"]["patient_age"]["n_missing"] > 0
    assert report["columns"]["diabetes_time"]["n_missing"] > 0
    assert (df.groupby("patient_id")["exam_eye"].nunique() == 2).mean() > 0.5  # both eyes for most patients
    assert "values" not in report["columns"]["image_id"] and "min" not in report["columns"]["patient_id"]


def test_schema_fails_on_unmapped_values(cfg):
    df = make_labels(10)
    df.loc[df.index[:3], "diabetes"] = "2"
    df.loc[df.index[:2], "diabetes_time"] = "unknown"
    _, errors = schema_report(df, cfg)
    assert any("diabetes has values" in e and "'2'" in e for e in errors)
    assert any("diabetes_time has non-numeric" in e for e in errors)
    cfg["schema"]["numeric_unparseable"] = "missing"
    cfg["schema"]["diabetes"]["negative"].append("2")
    assert schema_report(df, cfg)[1] == []


def test_split_by_patient_and_stratified(cfg):
    df = prepare(make_labels(400, seed=1), cfg)
    s = split_patients(df, seed=42)
    assert s.index.is_unique  # one split per patient
    df["split"] = df["patient_id"].map(s)
    assert df.groupby("patient_id")["split"].nunique().max() == 1
    frac = s.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.02 and abs(frac["test"] - 0.15) < 0.02
    prev = df.groupby("patient_id").agg(y=("y", "max"), split=("split", "first")).groupby("split")["y"].mean()
    assert prev.max() - prev.min() < 0.05
    assert split_patients(df, seed=42).equals(s)  # fixed seed -> same split


def test_excluded_columns_never_reach_features(cfg):
    raw = make_labels(50)
    a = prepare(raw, cfg)
    assert not set(EXCLUDED) & set(a.columns)
    assert not any(c in name for c in EXCLUDED for name in MetaFeatures.names)
    scrambled = raw.copy()
    scrambled["comorbidities"], scrambled["nationality"] = "xx", "yy"
    b = prepare(scrambled, cfg)
    f = MetaFeatures().fit(a)
    np.testing.assert_array_equal(f.transform(a), MetaFeatures().fit(b).transform(b))


def test_imputer_fitted_on_train_only():
    train = pd.DataFrame({"age": [30.0, 30.0, np.nan], "female": [1.0, 0, 1], "diabetes_time": [5.0, 5, 5],
                          "insulin": [1.0, 0, np.nan]})
    test = pd.DataFrame({"age": [90.0, 90.0, np.nan], "female": [0.0, 0, 0], "diabetes_time": [40.0, 40, np.nan],
                         "insulin": [1.0, 1, 1]})
    f = MetaFeatures().fit(train)
    assert f.median["age"] == 30 and f.median["diabetes_time"] == 5
    X = f.transform(test)
    assert X[2, 0] == (30 - f.mean["age"]) / f.std["age"]  # imputed with the train median
    assert X[2, MetaFeatures.names.index("age_missing")] == 1


def test_bootstrap_delta_toy():
    rng = np.random.default_rng(0)
    y = np.repeat(rng.integers(0, 2, 200), 2)  # 200 patients, 2 images each
    groups = np.repeat(np.arange(200), 2)
    perfect, noise = y + 0.0, rng.random(400)
    d, lo, hi = paired_bootstrap_delta(y, perfect, noise, groups, n_boot=300)
    assert 0.35 < d < 0.65 and lo < d < hi and lo > 0.2
    assert paired_bootstrap_delta(y, noise, noise, groups, n_boot=100) == (0.0, 0.0, 0.0)


def test_ece_zero_when_calibrated():
    p = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert ece(y, p, 15) == pytest.approx(0.0)
    assert ece(np.ones(4), np.zeros(4)) == pytest.approx(1.0)


def test_subgroup_suppression():
    rng = np.random.default_rng(0)
    groups = np.array(["big"] * 100 + ["mid"] * 40 + ["tiny"] * 5)
    y = np.r_[np.tile([0, 1], 50), [1] * 5 + [0] * 35, [0, 1, 0, 1, 0]]
    test = pd.DataFrame({"p": np.clip(y * 0.5 + rng.random(len(y)) * 0.5, 0, 1)})
    out = subgroup_table(y, test, {"m": ["p"]}, {"p": 0.5}, groups, 10)
    assert out["tiny"] == {"n": "suppressed", "n_pos": "suppressed", "models": "suppressed"}
    assert out["mid"]["n"] == "suppressed"  # complementary: tiny n not recoverable from total - big
    assert out["mid"]["models"] == "suppressed" and out["mid"]["n_pos"] == "suppressed"  # only 5 positives
    assert out["big"]["n"] == 100 and isinstance(out["big"]["models"]["m"]["auroc"], float)
    assert suppress({"a": 50, "b": 60}, 10) == set()


def test_smoke_end_to_end(tmp_path):
    labels = make_labels(80, seed=3)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    write_images(labels, tmp_path / "img", size=64)
    reports = tmp_path / "reports"
    conf = {"paths": {"labels_csv": str(tmp_path / "labels.csv"), "image_dir": str(tmp_path / "img"),
                      "run_dir": str(tmp_path / "runs" / "{tag}"), "reports_dir": str(reports),
                      "cache_dir": str(tmp_path / "cache")},
            "train": {"pretrained": False, "device": "cpu", "num_workers": 0},
            "smoke": {"train": {"image_size": 64}}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf))
    main(["--config", str(tmp_path / "config.yaml"), "--stage", "all", "--smoke"])

    m = json.loads((reports / "metrics.json").read_text())
    assert m["header"]["smoke"] is True
    assert set(m["models"]) == {"metadata_lr", "image_only", "late_fusion", "intermediate_fusion"}
    assert len(m["models"]["image_only"]["per_seed"]) == 2
    assert {p.name for p in reports.iterdir()} == {"metrics.json", "results.md", "roc.png", "calibration.png",
                                                   "subgroups.png", "schema_report.json"}
    def keys(o):
        return set(o) | set().union(*map(keys, o.values())) if isinstance(o, dict) else             set().union(*map(keys, o)) if isinstance(o, list) else set()
    assert not keys(m) & {"image_id", "patient_id"}
    ids = set(labels["image_id"]) | set(labels["patient_id"])
    for f in ("metrics.json", "results.md", "schema_report.json"):
        text = (reports / f).read_text(encoding="utf-8")
        assert not any(i in text for i in ids), f"id leaked into {f}"
    run = tmp_path / "runs" / "diabetes_icdr2_smoke"
    assert (run / "predictions.csv").exists() and (run / "gradcam_LOCAL_ONLY" / "README.txt").exists()
