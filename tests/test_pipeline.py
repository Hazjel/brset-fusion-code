import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from brset_fusion.config import load_config
from brset_fusion.data import COLUMNS, EXCLUDED, MetaFeatures, prepare, read_labels, schema_report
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
    # positives in tiny + mid = 7 < 10, so big's positive count (and its rates) are complementary-suppressed
    assert out["big"]["n"] == 100 and out["big"]["n_pos"] == "suppressed" and out["big"]["models"] == "suppressed"
    assert suppress({"a": 50, "b": 60}, 10) == set()


def test_smoke_end_to_end(tmp_path):
    labels = make_labels(240, seed=3)  # test split must pass the >= 10 per class export gate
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
    assert json.loads((reports / "schema_report.json").read_text())["images"]["n_unreadable"] == 0


# ---- fix round 1 ----

def _write_cfg(tmp_path, **paths):
    conf = {"paths": {"run_dir": str(tmp_path / "runs" / "{tag}"), "reports_dir": str(tmp_path / "reports" / "{tag}"),
                      **{k: str(v) for k, v in paths.items()}}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(conf))
    return tmp_path / "c.yaml"


@pytest.mark.parametrize("key, sub", [("run_dir", "reports/{tag}/private"), ("cache_dir", "reports/diabetes_icdr2/cache"),
                                      ("run_dir", "reports/{tag}"), ("run_dir", "reports"), ("image_dir", "reports/x/..")])
def test_local_paths_must_not_overlap_reports(tmp_path, key, sub):
    with pytest.raises(SystemExit, match="must not overlap"):
        load_config(_write_cfg(tmp_path, **{key: tmp_path / sub}))
    load_config(_write_cfg(tmp_path, cache_dir=tmp_path / "cache"))  # separate dirs are fine


def test_gitignore_allows_only_aggregate_figures():
    import shutil
    import subprocess
    if not shutil.which("git"):
        pytest.skip("git not available")

    def ignored(path):
        return subprocess.run(["git", "check-ignore", "-q", "--no-index", path]).returncode == 0
    for f in ("roc.png", "calibration.png", "subgroups.png", "metrics.json", "results.md"):
        assert not ignored(f"reports/diabetes_icdr2/{f}"), f
    for f in ("reports/diabetes_icdr2/gradcam_LOCAL_ONLY/01_x.png", "reports/diabetes_icdr2/fundus.png",
              "reports/diabetes_icdr2_smoke/metrics.json", "reports/all_icdr2_smoke/roc.png", "runs/x/split.csv"):
        assert ignored(f), f
    # example photos are credentialed data: the whole folder is ignored (docs/HISTORY_REWRITE.md)
    for f in ("figures/other.png", "figures/samples/icdr0_1.png", "figures/samples/README.md",
              "figures/samples/sub/x.png", "figures/samples/x.jpg"):
        assert ignored(f), f
    assert "!figures/samples" not in (Path(__file__).parents[1] / ".gitignore").read_text()
    # the manuscript is kept in a separate repository and never comes back here
    for f in ("paper/latex/main.tex", "paper/NUMBERS.md", "paper/build.py"):
        assert ignored(f), f


def test_schema_rejects_extra_columns_without_values(cfg):
    df = make_labels(10)
    df["patient_name"] = "Jane Doe"
    report, errors = schema_report(df, cfg)
    assert any("patient_name" in e for e in errors)
    assert report["extra_columns"] == {"count": 1, "names": ["patient_name"]}
    assert "jane doe" not in json.dumps(report).lower()
    cfg["schema"]["allow_extra_columns"] = True
    report, errors = schema_report(df, cfg)
    assert errors == [] and "jane doe" not in json.dumps(report).lower() and "patient_name" not in report["columns"]


def test_complementary_cells_suppress_metrics():
    rng = np.random.default_rng(0)
    groups = np.array(["A"] * 100 + ["B"] * 40 + ["C"] * 5)
    y = np.r_[np.tile([0, 1], 50), np.tile([0, 1], 20), [0, 1, 0, 1, 0]]
    test = pd.DataFrame({"p": np.clip(y * 0.5 + rng.random(len(y)) * 0.5, 0, 1)})
    out = subgroup_table(y, test, {"m": ["p"]}, {"p": 0.5}, groups, 10)
    assert out["B"]["n"] == "suppressed" and out["B"]["models"] == "suppressed"
    assert out["C"]["models"] == "suppressed"
    assert out["A"]["n"] == 100 and isinstance(out["A"]["models"]["m"]["auroc"], float)


def test_split_counts_hide_small_negative_margin():
    from brset_fusion.run import _counts
    rows = [("test", f"t{i}", int(i >= 3)) for i in range(50)] + [("train", f"r{i}", i % 2) for i in range(200)] + \
        [("val_a", f"a{i}", i % 2) for i in range(40)] + [("val_b", f"b{i}", i % 2) for i in range(40)]
    df = pd.DataFrame(rows, columns=["split", "patient_id", "y"])
    c = _counts(df, 10)
    assert c["test"]["positives"] == "suppressed"  # 47 positives of 50 -> 3 negatives
    hidden = [s for s in c if c[s]["positives"] == "suppressed"]
    assert len(hidden) >= 2  # complementary: total positives cannot reveal the test cell
    assert c["train"]["images"] == 200


def test_split_has_two_validation_halves(cfg):
    df = prepare(make_labels(400, seed=1), cfg)
    s = split_patients(df, seed=42)
    assert set(s) == {"train", "val_a", "val_b", "test"} and s.index.is_unique
    frac = s.value_counts(normalize=True)
    assert abs(frac["val_a"] - 0.075) < 0.02 and abs(frac["val_b"] - 0.075) < 0.02


def test_thresholds_chosen_on_val_b(cfg):
    from brset_fusion.evaluate import evaluate, youden
    rng = np.random.default_rng(0)
    n = 60
    preds = pd.DataFrame({"split": np.repeat(["val_a", "val_b", "test"], n), "y": np.tile([0, 1], 3 * n // 2),
                          "patient_id": [f"p{i}" for i in range(3 * n)], "camera": "c", "age": 60.0, "female": 1.0})
    for c in ["meta_lr", "image_s0", "late_s0", "inter_s0"]:
        preds[c] = rng.random(3 * n)
    cfg["train"]["seeds"], cfg["eval"]["n_bootstrap"] = [0], 20
    res = evaluate(preds, cfg)
    vb = preds[preds["split"] == "val_b"]
    assert res["models"]["image_only"]["per_seed"][0]["threshold"] == youden(vb["y"], vb["image_s0"])


def test_youden_keeps_all_negative_threshold():
    from brset_fusion.evaluate import metrics, youden
    y, p = np.array([0, 1]), np.array([1.0, 0.0])
    thr = youden(y, p)
    assert thr > 1.0 and np.isfinite(thr)
    m = metrics(y, p, thr)
    assert m["sensitivity"] == 0.0 and m["specificity"] == 1.0


def test_stage_train_fits_features_on_train_only(tmp_path, monkeypatch):
    import brset_fusion.run as run
    labels = make_labels(120, seed=4)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    cfg = load_config(_write_cfg(tmp_path, labels_csv=tmp_path / "labels.csv"))
    run.stage_split(cfg)
    seen = []

    class Spy(run.MetaFeatures):
        def fit(self, df):
            seen.append(set(df["split"]))
            return super().fit(df)
    monkeypatch.setattr(run, "MetaFeatures", Spy)
    monkeypatch.setattr(run, "train_net", lambda kind, df, X, cfg, seed, ckpt:
                        {s: np.zeros((df["split"] == s).sum()) for s in set(df["split"]) - {"train"}})
    cfg["train"]["seeds"] = [0]
    run.stage_train(cfg)
    assert seen == [{"train"}]


def test_bootstrap_resamples_patients_not_images():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 40)
    a, b = y * 0.3 + rng.random(40), rng.random(40)
    one = paired_bootstrap_delta(y, a, b, np.arange(40), n_boot=200)
    k = 5  # every patient has k identical images: patient-level resampling gives the same CI
    many = paired_bootstrap_delta(np.repeat(y, k), np.repeat(a, k), np.repeat(b, k), np.repeat(np.arange(40), k), n_boot=200)
    assert many == pytest.approx(one)

# ---- fix round 2 ----

def test_export_refused_when_test_class_margin_small(tmp_path):
    import brset_fusion.run as run
    cfg = load_config(_write_cfg(tmp_path))
    cfg["train"]["seeds"], cfg["eval"]["n_bootstrap"] = [0], 20
    rng = np.random.default_rng(0)
    y = np.r_[np.tile([0, 1], 20), np.tile([0, 1], 20), [0] * 3 + [1] * 47]  # test: 50 images, 47 positives
    preds = pd.DataFrame({"split": ["val_a"] * 40 + ["val_b"] * 40 + ["test"] * 50, "y": y,
                          "image_id": [f"i{i}" for i in range(130)], "patient_id": [f"p{i}" for i in range(130)],
                          "camera": "c", "age": 60.0, "female": 1.0})
    for c in ["meta_lr", "image_s0", "late_s0", "inter_s0"]:
        preds[c] = np.clip(y * 0.4 + rng.random(130) * 0.6, 0, 1)
    rd, rep = Path(cfg["paths"]["run_dir"]), Path(cfg["paths"]["reports_dir"])
    rd.mkdir(parents=True)
    preds.to_csv(rd / "predictions.csv", index=False)
    (rd / "counts.json").write_text("{}")
    with pytest.raises(SystemExit, match="fewer than 10 negatives"):
        run.stage_eval(cfg)
    assert not rep.exists() or not any(rep.iterdir())  # nothing partial written


@pytest.mark.parametrize("allow", [False, True])
def test_schema_numeric_list_cannot_name_undocumented_columns(tmp_path, capsys, allow):
    import brset_fusion.run as run
    df = make_labels(10)
    df["visit_date"] = "PRIVATE_SYNTH_DATE_2026_11_13"
    df.to_csv(tmp_path / "labels.csv", index=False)
    cfg = load_config(_write_cfg(tmp_path, labels_csv=tmp_path / "labels.csv"))
    cfg["schema"]["numeric"] = [*cfg["schema"]["numeric"], "visit_date"]
    cfg["schema"]["allow_extra_columns"] = allow
    with pytest.raises(SystemExit) as exc:
        run.stage_schema(cfg)
    assert "schema.numeric" in str(exc.value) and "visit_date" in str(exc.value)
    out = capsys.readouterr()
    texts = [out.out, out.err, str(exc.value)] + [f.read_text(encoding="utf-8") for f in
                                                  (tmp_path / "runs").rglob("*.json")] +         [f.read_text(encoding="utf-8") for f in (tmp_path / "reports").rglob("*.json")]
    assert not any("private_synth" in t.lower() for t in texts)


def test_split_preflight_when_too_few_minority_patients(cfg):
    df = prepare(make_labels(400, seed=1), cfg)
    pos = df.loc[df["y"] == 1, "patient_id"].unique()[3:]
    df = df[~df["patient_id"].isin(pos)]  # only 3 positive patients left
    with pytest.raises(SystemExit, match="too few"):
        split_patients(df, seed=42)


# ---- schema.rename ----

V102_RENAMED = {"diabetes_time": "diabetes_time_y", "insulin_use": "insulin", "drusens": "drusen"}


def _v102_labels(n=60, seed=0):
    """Synthetic labels shaped like the real v1.0.2 header: three renamed columns plus `quality`."""
    df = make_labels(n, seed=seed).rename(columns=V102_RENAMED)
    df["quality"] = "SYNTH_QUALITY_VALUE"
    return df


def test_schema_lists_extra_columns_when_columns_are_missing(cfg):
    df = _v102_labels()
    extra = [*V102_RENAMED.values(), "quality"]
    for c in extra:
        df[c] = f"PRIVATE_{c.upper()}"  # distinctive values: must never show up in the report
    report, errors = schema_report(df, cfg)
    missing = [e for e in errors if "missing columns" in e]
    assert len(missing) == 1 and all(c in missing[0] for c in V102_RENAMED)
    assert report["extra_columns"] == {"count": 4, "names": extra}
    assert not set(extra) & set(report["columns"])
    assert "private_" not in json.dumps(report).lower()


def test_schema_rename_maps_v102_header(tmp_path):
    import brset_fusion.run as run
    df = _v102_labels()
    df.to_csv(tmp_path / "labels.csv", index=False)
    cfg = load_config(_write_cfg(tmp_path, labels_csv=tmp_path / "labels.csv"))
    cfg["schema"]["allow_extra_columns"] = True  # default rename; only `quality` stays extra
    raw = read_labels(tmp_path / "labels.csv", cfg)
    assert [c for c in raw.columns if c in COLUMNS] == COLUMNS
    report, errors = schema_report(raw, cfg)
    assert errors == [] and report["extra_columns"] == {"count": 1, "names": ["quality"]}
    assert "synth_quality" not in json.dumps(report).lower()
    out = run._cohort(cfg)  # training path goes through the same reader
    src = df.set_index("image_id").loc[out["image_id"]]
    np.testing.assert_array_equal(out["diabetes_time"].notna().to_numpy(), (src["diabetes_time_y"] != "").to_numpy())
    np.testing.assert_array_equal(out["insulin"].notna().to_numpy(), (src["insulin"] != "").to_numpy())
    assert out["diabetes_time"].notna().any() and out["insulin"].notna().any()


def test_schema_rename_rejects_bad_targets(tmp_path, cfg):
    assert schema_report(read_labels(FIXTURE, cfg), cfg)[1] == []  # default rename: absent sources are ignored
    df = make_labels(10)
    df.to_csv(tmp_path / "labels.csv", index=False)
    assert list(read_labels(tmp_path / "labels.csv", cfg).columns) == COLUMNS
    cfg["schema"]["rename"] = {"insulin": "patient_name"}
    with pytest.raises(SystemExit, match="patient_name"):
        read_labels(tmp_path / "labels.csv", cfg)
    df["insulin"] = "yes"
    df.to_csv(tmp_path / "labels.csv", index=False)
    cfg["schema"]["rename"] = {"insulin": "insulin_use"}  # target already in the frame: no silent duplicate
    with pytest.raises(SystemExit, match="insulin_use.*schema.rename: null"):
        read_labels(tmp_path / "labels.csv", cfg)
    df["insulin2"] = "no"
    df.drop(columns="insulin_use").to_csv(tmp_path / "labels.csv", index=False)
    cfg["schema"]["rename"] = {"insulin": "insulin_use", "insulin2": "insulin_use"}  # two headers, one target
    with pytest.raises(SystemExit, match="duplicate.*insulin_use"):
        read_labels(tmp_path / "labels.csv", cfg)


@pytest.mark.parametrize("rename", [["insulin", "insulin_use"], "insulin: insulin_use"])
def test_schema_rename_must_be_a_mapping(tmp_path, cfg, rename):
    make_labels(5).to_csv(tmp_path / "labels.csv", index=False)
    cfg["schema"]["rename"] = rename
    with pytest.raises(SystemExit, match="must be a mapping"):
        read_labels(tmp_path / "labels.csv", cfg)


# ---- decimal comma + unreadable images ----

def test_decimal_comma_numeric(cfg):
    from brset_fusion.data import _norm
    df = make_labels(10)
    rows = df.index[:3]
    df.loc[rows, "diabetes_time"], df.loc[rows, "diabetes"] = ["0,5", "10,00", "1,5"], "yes"
    report, errors = schema_report(df, cfg)  # numeric_unparseable: fail
    assert not any("diabetes_time" in e for e in errors) and "unparseable_numeric" not in report
    assert report["columns"]["diabetes_time"]["dtype"] == "numeric" and report["columns"]["diabetes_time"]["min"] == 0.5
    out = prepare(df, cfg).set_index("image_id")
    assert out.loc[df.loc[rows, "image_id"], "diabetes_time"].tolist() == [0.5, 10.0, 1.5]

    bad = df.index[3:5]
    df.loc[bad, "diabetes_time"], df.loc[bad, "diabetes"] = ["1o", "não"], "yes"
    _, errors = schema_report(df, cfg)
    assert any("diabetes_time has non-numeric" in e and "'1o'" in e and "'não'" in e for e in errors)
    cfg["schema"]["numeric_unparseable"] = "missing"
    report, errors = schema_report(df, cfg)
    assert errors == [] and report["unparseable_numeric"] == {"diabetes_time": 2}
    assert prepare(df, cfg).set_index("image_id").loc[df.loc[bad, "image_id"], "diabetes_time"].isna().all()

    # only a pure <digits>,<digits> value is converted; categorical values keep their commas and mappings
    assert _norm(pd.Series(["SAH, diabetes", "1,2,3", "a,1", "1,", ",5", "+0,5", "Canon CR, v2", "1,5"])).tolist() == \
        ["sah, diabetes", "1,2,3", "a,1", "1,", ",5", "+0,5", "canon cr, v2", "1.5"]
    out = prepare(df, cfg)
    assert out["female"].notna().all() and out["diabetes"].eq(1).all()


def test_unreadable_images_counted_and_excluded(tmp_path, capsys):
    import brset_fusion.run as run
    labels = make_labels(120, seed=5)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    write_images(labels, tmp_path / "img", size=32)
    bad = labels.loc[labels["diabetes"] == "yes", "image_id"].iloc[0]  # in the cohort
    f = tmp_path / "img" / f"{bad}.jpg"
    f.write_bytes(f.read_bytes()[: f.stat().st_size // 2])  # truncated JPEG: opens, cannot be decoded
    cfg = load_config(_write_cfg(tmp_path, labels_csv=tmp_path / "labels.csv", image_dir=tmp_path / "img"))
    run._cohort(cfg)  # before --stage schema: a hint, no ids, nothing excluded
    out = capsys.readouterr().out
    assert "unreadable_images.txt not found" in out and "--stage schema" in out and bad not in out
    run.stage_schema(cfg)  # unreadable is not a schema error
    assert bad not in capsys.readouterr().out
    rd = tmp_path / "runs" / "diabetes_icdr2"
    for d in (rd, tmp_path / "reports" / "diabetes_icdr2"):
        text = (d / "schema_report.json").read_text(encoding="utf-8")
        assert json.loads(text)["images"]["n_unreadable"] == 1 and bad not in text
    assert (rd / "unreadable_images.txt").read_text().split() == [bad]

    df = run._cohort(cfg)
    out = capsys.readouterr().out
    assert bad not in set(df["image_id"]) and "dropped 1 unreadable" in out and "not found" not in out
    run.stage_split(cfg)
    assert bad not in set(run._with_split(cfg)["image_id"])  # same exclusion in split/train/eval
    capsys.readouterr()
    (rd / "unreadable_images.txt").unlink()
    full = run._cohort(cfg)
    assert bad in set(full["image_id"]) and len(full) == len(df) + 1
    out = capsys.readouterr().out
    assert "dropped" not in out and "not found" in out
    cfg["paths"]["image_dir"] = None
    run._cohort(cfg)
    assert "not found" not in capsys.readouterr().out  # no image_dir: no decode check, no hint
