"""K3 (image-level split, diabetes status as an input) on synthetic data only. No weights are downloaded."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedKFold

from brset_fusion import embed, k3, probe
from brset_fusion.config import load_config
from synth import make_labels, write_images
from test_probe import mock, synth_run  # noqa: F401  (mock is a fixture)
from test_stage4 import _counts_in, row_ids

ROOT = Path(__file__).resolve().parents[1]
OTHER_REPORTS = ("stage4_cv.json", "stage4_cv.md", "stage4_selection.json", "preproc_cv.json", "preproc_cv.md",
                 "preproc_selection.json")


def toy_cfg(tmp_path, **over):
    conf = {"train": {"device": "cpu"}, "eval": {"n_bootstrap": 40}, "k3": {"fold_seeds": [42, 43]}, **over}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(conf))
    return load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_smoke.yaml")  # 3 folds, 2 inner folds, seed 42


def toy(n_patients=240, dim=10, seed=0):
    """Rows of three development splits and a test split, one to three images per patient, with age (30% missing), sex
    and diabetes status (more positives among the diabetic). The embeddings carry the label."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        diabetic, split = rng.random() < 0.6, rng.choice(["train", "val_a", "val_b", "test"], p=[0.6, 0.1, 0.1, 0.2])
        pos, age = rng.random() < (0.45 if diabetic else 0.2), float(rng.integers(20, 90)) if rng.random() > 0.3 else np.nan
        female = float(rng.integers(2))
        for _ in range((2, 2, 1, 3)[rng.integers(4)]):
            rows.append((f"P{p:04d}", split, int(pos and rng.random() < 0.85), age, female, float(diabetic)))
    df = pd.DataFrame(rows, columns=["patient_id", "split", "y", "age", "female", "diabetes"])
    df.insert(0, "image_id", [f"img{k:05d}" for k in range(len(df))])
    E = rng.normal(size=(len(df), dim)) + 1.2 * df["y"].to_numpy()[:, None] * rng.normal(size=dim)
    return df, E


def dev_arrays(df, E):
    dev = (df["split"] != "test").to_numpy()
    return E[dev], df["y"].to_numpy()[dev], df["patient_id"].to_numpy()[dev], np.flatnonzero(dev)


def spy_fits(monkeypatch, E):
    """Records every probe.fit_predict call: fitting rows, test rows (row numbers of E), inner groups, seed."""
    calls, ids, real = [], row_ids(E), probe.fit_predict

    def spy(X, y, g, X_out, fm, seed):
        calls.append((ids(X), ids(X_out), tuple(g), seed))
        return real(X, y, g, X_out, fm, seed)

    monkeypatch.setattr(probe, "fit_predict", spy)
    return calls


def test_default_config_has_the_k3_block():
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    assert cfg["k3"] == {"backbone": "dinov2_b", "fold_seeds": [42, 43, 44, 45, 46]}
    assert cfg["k3"]["fold_seeds"][0] == cfg["split"]["seed"]  # the primary analysis runs on the stage-3 folds


def test_scheme_p_is_probe_cv_and_patient_disjoint_and_scheme_i_is_per_image(tmp_path, monkeypatch):
    df, E = toy()
    cfg = toy_cfg(tmp_path)
    X, y, g, dev = dev_arrays(df, E)
    calls = spy_fits(monkeypatch, E)
    probe.cv(df, {"dinov2_b": (E, {})}, cfg)
    stage3 = calls.copy()
    calls.clear()
    res = k3.k3a(X, y, g, cfg)
    assert len(stage3) == 3 and len(calls) == 2 * 2 * 3  # 2 seeds x (P, I) x 3 folds
    p42, i42, p43, i43 = (calls[k:k + 3] for k in (0, 3, 6, 9))
    assert p42 == stage3  # same fitting rows, test rows, inner groups (patients) and seed as probe.cv
    patient = dict(zip(dev.tolist(), g))
    for folds, seed in ((p42, 42), (i42, 42), (p43, 43), (i43, 43)):
        assert all(s == seed for *_, s in folds)
        assert sorted(i for _, te, *_ in folds for i in te) == dev.tolist()  # every development image tested once
        assert all(set(tr) | set(te) == set(dev.tolist()) and not set(tr) & set(te) for tr, te, *_ in folds)
    for tr, te, groups, _ in p42 + p43:  # P: no patient on both sides, inner folds by patient
        assert not {patient[i] for i in tr} & {patient[i] for i in te}
        assert groups == tuple(patient[i] for i in tr)
    for tr, te, groups, _ in i42 + i43:  # I: patients on both sides, inner folds per image
        assert len({patient[i] for i in tr} & {patient[i] for i in te}) > 20
        assert len(set(groups)) == len(groups) == len(tr)
    assert [te for _, te, *_ in p43] != [te for _, te, *_ in p42]  # another seed, other folds
    # I is StratifiedKFold on the development images, whatever their patient
    expected = [tuple(dev[te]) for _, te in StratifiedKFold(3, shuffle=True, random_state=42).split(y, y)]
    assert [te for _, te, *_ in i42] == expected != [te for _, te, *_ in p42]

    assert set(res["per_seed"]) == {"42", "43"} and res["primary_seed"] == 42
    for r in res["per_seed"].values():
        assert r["delta_oof"] == r["I"]["auroc_oof"] - r["P"]["auroc_oof"]
        assert len(r["P"]["auroc_folds"]) == len(r["I"]["auroc_folds"]) == 3
        assert r["patients_split"]["pct_of_patients"] > 30  # most patients have two or three images
    assert res["delta"]["delta"] == pytest.approx(res["per_seed"]["42"]["delta_oof"])  # the CI belongs to the first seed
    assert res["delta"]["ci95"][0] <= res["delta"]["delta"] <= res["delta"]["ci95"][1]
    rg = res["range_over_seeds"]
    assert rg["delta_oof"] == [min(r["delta_oof"] for r in res["per_seed"].values()),
                               max(r["delta_oof"] for r in res["per_seed"].values())]

    with pytest.raises(SystemExit, match="shares a patient"):  # the P guard, on folds that are not grouped
        k3.check_folds(k3.folds_of("I", y, g, 3, 42), y, g, cfg, grouped=True)


def test_m0_is_the_stage3_probe_and_metadata_is_imputed_from_the_fitting_rows_only(tmp_path, monkeypatch):
    df, E = toy()
    cfg = toy_cfg(tmp_path, cohort="all")
    X, y, g, dev = dev_arrays(df, E)
    meta = df.iloc[dev][["age", "female", "diabetes"]]
    calls = spy_fits(monkeypatch, E)
    pr = probe.cv(df, {"dinov2_b": (E, {})}, cfg)["models"]["dinov2_b"]
    stage3 = calls.copy()
    monkeypatch.undo()
    imputed, real = [], k3.meta_features
    monkeypatch.setattr(k3, "meta_features", lambda M, tr, *how: (imputed.append((list(M.columns), tuple(dev[tr]), how)),
                                                                  real(M, tr, *how))[1])
    res = k3.k3b(X, meta, y, g, cfg)

    m0 = res["variants"]["M0"]
    assert m0["auroc_folds"] == pr["auroc_folds"] and m0["auroc_mean"] == pr["auroc_mean"]  # the probe's numbers exactly
    assert m0["auprc_mean"] == pr["auprc_mean"] and res["fold_seed"] == cfg["split"]["seed"]
    a = k3.k3a(X, y, g, cfg)["per_seed"]["42"]["P"]
    assert a == {k: m0[k] for k in a}  # ... and scheme P of K3a at the stage-3 seed
    # every imputation uses the fitting rows of its fold, on each of the 3 stage-3 folds; (values, indicators) per variant
    fit_rows = [tr for tr, *_ in stage3]
    base, full = ["age", "female"], ["age", "female", "diabetes"]
    assert imputed == [(cols, tr, how) for cols, how in ((base, (True, True)), (full, (True, True)),      # M1, M2
                                                         (base, (True, False)), (full, (True, False)),    # M1', M2'
                                                         (["diabetes"], (True, True)), (["age"], (False, True)))  # D, A
                       for tr in fit_rows]
    assert list(res["variants"]) == ["M0", "M1", "M2", "M1'", "M2'", "D", "A"]
    assert list(res["deltas"]) == ["M2 - M1", "M2' - M1'", "M1 - M0", "M1' - M0"]
    assert (res["primary_delta"], res["sensitivity_delta"]) == ("M2 - M1", "M2' - M1'") and res["primary_note"] == k3.PRIMARY
    assert res["deltas"]["M2 - M1"]["role"].startswith("primary") and res["deltas"]["M2' - M1'"]["role"].startswith("sensitivity")
    for n, v in res["variants"].items():
        assert (n == "A" or 0.5 < v["auroc_oof"] <= 1) and len(v["auroc_folds"]) == 3, n
    for name, d in res["deltas"].items():
        hi, lo = name.split(" - ")
        assert d["delta"] == pytest.approx(res["variants"][hi]["auroc_oof"] - res["variants"][lo]["auroc_oof"])
        assert d["ci95"][0] <= d["delta"] <= d["ci95"][1]
    assert 0.35 < res["variants"]["A"]["auroc_oof"] < 0.65  # age is missing at random in this toy: the indicator knows nothing
    missing = meta["age"].isna().to_numpy()
    assert res["images_by_age"] == {"recorded": {"n": int((~missing).sum()), "n_pos": int(y[~missing].sum())},
                                    "missing": {"n": int(missing.sum()), "n_pos": int(y[missing].sum())}}
    assert res["variants"]["D"]["auroc_oof"] < res["variants"]["M0"]["auroc_oof"]  # status alone is the weaker model here
    table = res["images_by_diabetes_status"]
    assert table == {s: {"n": int((meta["diabetes"] == v).sum()), "n_pos": int(y[(meta["diabetes"] == v).to_numpy()].sum())}
                     for s, v in (("yes", 1), ("no", 0))}

    # meta_features itself: medians of the rows tr, whatever the other rows hold
    M = pd.DataFrame({"age": [10.0, np.nan, 30.0, 1e9, np.nan], "female": [1.0, 1.0, 0.0, np.nan, 0.0],
                      "none": [np.nan, np.nan, np.nan, 5.0, 5.0]})
    F = real(M, np.array([0, 1, 2]))
    assert F[:, 0].tolist() == [10, 20, 30, 1e9, 20]  # 20 = median of the fitting rows 10 and 30, not of 1e9
    assert F[:, 1].tolist() == [1, 1, 0, 1, 0]  # the missing sex gets the fitting rows' median
    assert F[:, 2].tolist() == [0, 0, 0, 5, 5]  # no value among the fitting rows: 0
    assert F[:, 3:].tolist() == [[0, 0, 1], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 0, 0]]  # one indicator per column
    M2 = M.copy()
    M2.iloc[3:] = [[-7.0, 0.0, 1.0], [8e8, np.nan, np.nan]]  # the rows outside tr change: tr's features do not
    assert np.array_equal(real(M2, np.array([0, 1, 2]))[:3], F[:3])
    tr = np.array([0, 1, 2])  # the two halves on their own: M1' / M2' take the values, A takes the indicators
    assert np.array_equal(real(M, tr, True, False), F[:, :3]) and np.array_equal(real(M, tr, False, True), F[:, 3:])


def test_sensitivity_pair_shows_the_diabetes_effect_that_the_age_missing_indicator_hides(tmp_path):
    """The reviewer's case: age is 50 whenever it is recorded and it is missing exactly for the diabetic, the label
    depends on the diabetes status only, the embedding knows nothing. With the indicator M1 already has the status,
    so M2 - M1 is about 0; without it the same effect is large."""
    rng = np.random.default_rng(0)
    n = 500
    diabetes = (rng.random(n) < 0.5).astype(float)
    y = (rng.random(n) < np.where(diabetes == 1, 0.6, 0.05)).astype(int)
    meta = pd.DataFrame({"age": np.where(diabetes == 1, np.nan, 50.0), "female": rng.integers(2, size=n).astype(float),
                         "diabetes": diabetes})
    X, g = rng.normal(size=(n, 10)), np.array([f"P{i:04d}" for i in range(n)])
    res = k3.k3b(X, meta, y, g, toy_cfg(tmp_path, cohort="all"))
    v, d = res["variants"], res["deltas"]
    assert abs(d["M2 - M1"]["delta"]) < 0.03  # the primary difference: the indicator has already told M1
    assert d["M2' - M1'"]["delta"] > 0.2 and d["M2' - M1'"]["ci95"][0] > 0.1  # the sensitivity difference
    assert d["M2' - M1'"]["delta"] > d["M2 - M1"]["delta"] + 0.2 and d["M2 - M1"]["ci95"][1] < d["M2' - M1'"]["ci95"][0]
    assert v["M1'"]["auroc_oof"] < 0.6 < 0.7 < min(v[k]["auroc_oof"] for k in ("M1", "M2", "M2'"))
    assert d["M1 - M0"]["delta"] > 0.2 and abs(d["M1' - M0"]["delta"]) < 0.1  # where the indicator's information enters
    assert v["A"]["auroc_oof"] == pytest.approx(v["D"]["auroc_oof"]) and v["A"]["auroc_oof"] > 0.7  # A sees what D sees
    assert res["images_by_age"]["missing"] == res["images_by_diabetes_status"]["yes"]


def test_cv_never_reads_test_rows_and_k3b_runs_on_all_patients_only(tmp_path):
    df, E = toy()
    te = (df["split"] == "test").to_numpy()
    assert te.sum() > 50
    cfg = toy_cfg(tmp_path, cohort="all")
    clean = k3.cv(df, E, cfg)
    E2 = E.copy()
    E2[te] = np.nan  # any use of a test row would break a fit, shift a median or change a count
    poisoned = df.assign(y=df["y"].where(~te, 7), age=df["age"].where(~te, 1e9), female=df["female"].where(~te, 9.0),
                         diabetes=df["diabetes"].where(~te, np.nan))
    assert k3.cv(poisoned, E2, cfg) == clean
    assert clean["K3b"]["run"] and clean["K3c"]["run"] is False and "not been confirmed" in clean["K3c"]["reason"]
    assert clean["K3a"]["per_seed"]["42"]["patients_split"]["patients"] == df.loc[~te, "patient_id"].nunique()

    res = k3.cv(df, E, toy_cfg(tmp_path))  # the diabetes cohort: the status is constant
    assert res["K3b"]["run"] is False and "constant" in res["K3b"]["reason"] and res["K3a"] == clean["K3a"]


def test_deltas_are_taken_on_the_same_images(tmp_path, monkeypatch):
    df, E = toy()
    cfg = toy_cfg(tmp_path, cohort="all")
    X, y, g, _ = dev_arrays(df, E)
    seen, real = [], k3.paired_bootstrap_delta

    def spy(y, a, b, groups, n_boot, seed):
        seen.append((np.asarray(y), a, b, np.asarray(groups), n_boot, seed))
        return real(y, a, b, groups, n_boot, seed)

    monkeypatch.setattr(k3, "paired_bootstrap_delta", spy)
    k3.cv(df, E, cfg)
    assert len(seen) == 1 + len(k3.DELTAS) == 5  # K3a primary seed, then the four K3b differences
    for yy, a, b, groups, n_boot, seed in seen:  # one OOF probability per development image in both, same row order
        assert np.array_equal(yy, y) and np.array_equal(groups, g) and (n_boot, seed) == (40, 0)
        assert a.shape == b.shape == y.shape and np.isfinite(a).all() and np.isfinite(b).all()
        assert not np.array_equal(a, b)

    with pytest.raises(SystemExit, match="no out-of-fold prediction"):  # folds that leave an image out are refused
        folds = k3.folds_of("P", y, g, 3, 42)[:2]
        k3.oof(lambda tr: X, y, g, folds, cfg["fm"], 42)


def twins(n_patients=300, dim=400, seed=0):
    """Two almost identical images per patient, a weak real signal, and more dimensions than patients, so a linear
    model can memorise a patient from one image and recognise the other."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n_patients) < 0.4).astype(int)
    P = rng.normal(size=(n_patients, dim))
    P[:, 0] += y
    X = np.repeat(P, 2, axis=0) + 0.01 * rng.normal(size=(2 * n_patients, dim))
    return X, np.repeat(y, 2), np.repeat([f"P{i:04d}" for i in range(n_patients)], 2)


def test_image_level_split_raises_auroc_when_a_patients_images_are_nearly_identical(tmp_path):
    X, y, g = twins()
    cfg = toy_cfg(tmp_path)
    res = k3.k3a(X, y, g, cfg)
    for r in res["per_seed"].values():
        assert r["I"]["auroc_oof"] > r["P"]["auroc_oof"] + 0.1 and r["I"]["auroc_mean"] > r["P"]["auroc_mean"] + 0.1
        assert r["patients_split"]["pct_of_patients"] > 50
    assert res["delta"]["delta"] > 0.1 and res["delta"]["ci95"][0] > 0
    assert res["range_over_seeds"]["delta_oof"][0] > 0.1

    # control: one image per patient, so no patient can be on both sides and the two schemes agree
    one = k3.k3a(X[::2], y[::2], g[::2], cfg)
    assert all(abs(r["delta_oof"]) < 0.1 for r in one["per_seed"].values())
    assert one["per_seed"]["42"]["patients_split"]["split"] == "suppressed"  # nobody is split: an empty cell is hidden
    assert one["range_over_seeds"]["pct_of_patients_split"] is None


def test_small_cells_are_suppressed():
    def split_counts(one, together, apart):
        """Patients with one image, with two images in one fold, with two images in different folds."""
        pidx = np.r_[np.arange(one), np.repeat(np.arange(one, one + together + apart), 2)]
        fold = np.r_[np.zeros(one + 2 * together, int), np.tile([0, 1], apart)]
        folds = [(None, np.flatnonzero(fold == k)) for k in (0, 1)]
        return k3.patients_split(folds, pidx, 10)

    assert split_counts(30, 20, 50) == {"patients": 100, "with_2_or_more_images": 70, "split": 50, "pct_of_patients": 50.0,
                                        "pct_of_patients_with_2_or_more_images": pytest.approx(100 * 50 / 70)}
    hidden = {"split": "suppressed", "pct_of_patients": "suppressed", "pct_of_patients_with_2_or_more_images": "suppressed"}
    assert split_counts(30, 5, 65) == {"patients": 100, "with_2_or_more_images": 70, **hidden}  # 5 kept together
    assert split_counts(30, 65, 5) == {"patients": 100, "with_2_or_more_images": 70, **hidden}  # 5 split
    # 5 with one image: the number with 2+ images is hidden, and the split count then gives neither group away
    assert split_counts(5, 20, 75) == {"patients": 100, "with_2_or_more_images": "suppressed", "split": 75,
                                       "pct_of_patients": 75.0, "pct_of_patients_with_2_or_more_images": "suppressed"}
    assert split_counts(5, 90, 5) == {"patients": 100, "with_2_or_more_images": "suppressed", **hidden}
    assert split_counts(0, 3, 97) == {"patients": 100, "with_2_or_more_images": "suppressed", **hidden}  # 3 not split

    d, y = np.r_[np.ones(100), np.zeros(100)], np.r_[np.ones(40), np.zeros(60), np.ones(12), np.zeros(88)].astype(int)
    assert k3.diabetes_table(d, y, 10) == ({"yes": {"n": 100, "n_pos": 40}, "no": {"n": 100, "n_pos": 12}}, False)
    y[100:112] = [1] * 4 + [0] * 8  # 4 positives without diabetes: both class counts go, and D's metrics with them
    assert k3.diabetes_table(d, y, 10) == ({"yes": {"n": 100, "n_pos": "suppressed"},
                                            "no": {"n": 100, "n_pos": "suppressed"}}, True)
    d[:3] = np.nan  # 3 images without a status: a small cell of its own
    table, hidden = k3.diabetes_table(d, y, 10)
    assert hidden and table["missing"] == {"n": "suppressed", "n_pos": "suppressed"}

    age, y = np.r_[np.full(150, 60.0), np.full(50, np.nan)], np.r_[np.ones(30), np.zeros(120), np.ones(15), np.zeros(35)].astype(int)
    assert k3.age_table(age, y, 10) == ({"recorded": {"n": 150, "n_pos": 30}, "missing": {"n": 50, "n_pos": 15}}, False)
    y[150:165] = [1] * 6 + [0] * 9  # 6 positives without an age: the A row goes with the class counts
    assert k3.age_table(age, y, 10) == ({"recorded": {"n": 150, "n_pos": "suppressed"},
                                         "missing": {"n": 50, "n_pos": "suppressed"}}, True)
    assert k3.age_table(np.full(200, 60.0), y, 10) == ({"recorded": {"n": 200, "n_pos": int(y.sum())}}, False)  # none missing


def test_a_row_is_hidden_when_the_age_table_has_a_small_class_count(tmp_path):
    df, E = toy()
    X, y, g, dev = dev_arrays(df, E)
    meta = df.iloc[dev][["age", "female", "diabetes"]].copy()
    meta["age"] = 50.0
    meta.iloc[np.r_[np.flatnonzero(y == 1)[:3], np.flatnonzero(y == 0)[:30]], 0] = np.nan  # 33 without an age, 3 positive
    res = k3.k3b(X, meta, y, g, toy_cfg(tmp_path, cohort="all"))
    assert res["images_by_age"] == {"recorded": {"n": len(y) - 33, "n_pos": "suppressed"},
                                    "missing": {"n": 33, "n_pos": "suppressed"}}
    assert res["variants"]["A"] == {"what": k3.WHAT["A"], "suppressed": True}  # its AUROC would give the 3 away
    assert "auroc_oof" in res["variants"]["D"] and "suppressed" not in json.dumps(res["images_by_diabetes_status"])
    assert all("auroc_oof" in v for n, v in res["variants"].items() if n != "A") and len(res["deltas"]) == 4


def test_k3_end_to_end_reads_no_test_patient_extracts_nothing_and_reports_aggregates_only(tmp_path, mock, monkeypatch, capsys):
    labels = make_labels(450, seed=3)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    write_images(labels, tmp_path / "img", size=40)
    cache = tmp_path / "embed_cache"
    args, _ = synth_run(tmp_path, suffix="k3", cohort="all", subset_patients=None, paths={"embed_cache": str(cache)},
                        fm={"export": True, "backbones": ["dinov2_b"]}, eval={"n_bootstrap": 40},
                        k3={"fold_seeds": [42, 43]})
    run, rep = tmp_path / "runs" / "all_icdr2_k3", tmp_path / "reports" / "all_icdr2_k3"
    cfg = load_config(args[1], preset=args[3])
    split = pd.read_csv(run / "split.csv", dtype=str)
    test_patients = set(split.loc[split["split"] == "test", "patient_id"])
    lab = pd.read_csv(tmp_path / "labels.csv", dtype=str, keep_default_na=False)
    assert len(split) == lab["patient_id"].nunique()  # all patients, diabetic or not
    is_test = lab["patient_id"].isin(test_patients)
    test_ids = set(lab.loc[is_test, "image_id"])
    # poison everything that belongs to a test patient: label, metadata, images and cached embeddings
    lab.loc[is_test, ["DR_ICDR", "patient_age", "patient_sex", "diabetes"]] = "TEST_READ_SENTINEL"
    lab.to_csv(tmp_path / "labels.csv", index=False)
    d = embed.embed_dir(cfg, "dinov2_b")
    d.mkdir(parents=True)
    for i in test_ids:
        (tmp_path / "img" / f"{i}.jpg").write_bytes(b"not an image")
        np.save(d / f"{i}.npy", np.full(768, np.nan, np.float32))
    probe.main(args)  # stage 3: fm_cv.json, fm_selection.json and the development embeddings in the cache
    for f in OTHER_REPORTS:  # stand-ins for the stage-4 and preprocessing reports of the same folder
        (rep / f).write_text(f"SENTINEL {f}")
    before = {f.name: f.read_bytes() for f in rep.iterdir()}
    n_loads, n_images, cached = mock["loads"].copy(), mock["images"], set(cache.rglob("*"))
    assert n_loads == ["dinov2_b"]

    loaded, opened, real_load, real_open = [], [], np.load, Image.open
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (loaded.append(Path(f).stem), real_load(f, *a, **k))[1])
    monkeypatch.setattr(Image, "open", lambda f, *a, **k: (opened.append(f), real_open(f, *a, **k))[1])
    capsys.readouterr()
    k3.main(args)
    out = capsys.readouterr().out
    assert "k3_cv.json / .md written" in out and all(line.isascii() for line in out.splitlines() if "K3" in line)

    # embeddings come from the cache: no backbone, no image, nothing extracted or written; development images only
    assert mock["loads"] == n_loads and mock["images"] == n_images and not opened and set(cache.rglob("*")) == cached
    rows = probe._with_split(cfg, probe.DEV)
    dev_ids = set(rows["image_id"])
    assert set(loaded) == dev_ids and not set(loaded) & test_ids
    assert all(np.isnan(real_load(d / f"{i}.npy")).all() for i in test_ids)  # the sentinels were left alone

    # the other reports are untouched; the two new files hold aggregates only
    assert {f.name: f.read_bytes() for f in rep.iterdir() if f.name in before} == before
    assert sorted(f.name for f in rep.rglob("*")) == sorted([*before, "k3_cv.json", "k3_cv.md"])
    assert not list(run.rglob("k3*"))  # nothing per image is written by this analysis
    text = (rep / "k3_cv.json").read_text() + (rep / "k3_cv.md").read_text(encoding="utf-8")
    assert not any(i in text for i in [*lab["image_id"], *lab["patient_id"]]) and str(tmp_path) not in text
    assert "SENTINEL" not in text
    res = json.loads((rep / "k3_cv.json").read_text())
    h, a, b = res["header"], res["K3a"], res["K3b"]
    assert list(h["counts"]) == list(probe.DEV) and h["checks"]["splits_checked"] == list(probe.DEV)
    assert h["embeddings"]["n_extracted"] == 0 and h["embeddings"]["n_reused"] == len(dev_ids)
    assert h["backbone"] == "dinov2_b" and h["cohort"] == "all" and h["k3"] == cfg["k3"]
    counts = [*_counts_in(res), *(r["patients_split"][k] for r in a["per_seed"].values()
                                  for k in ("with_2_or_more_images", "split"))]
    assert len(counts) >= 15 and all(c == "suppressed" or (isinstance(c, int) and c >= 10) for c in counts)

    # K3a: scheme P at the stage-3 seed and M0 are the stage-3 DINOv2-B row
    fm_cv = json.loads(before["fm_cv.json"])["models"]["dinov2_b"]
    p42 = a["per_seed"]["42"]["P"]
    assert {k: p42[k] for k in fm_cv} == fm_cv and h["stage3_auroc_mean"] == fm_cv["auroc_mean"]
    assert h["p_reproduces_stage3"] is True and h["split_seed"] == 42 == a["primary_seed"]
    assert {k: b["variants"]["M0"][k] for k in p42} == p42
    assert set(a["per_seed"]) == {"42", "43"} and a["per_seed"]["42"]["patients_split"]["patients"] == rows["patient_id"].nunique()
    assert all(0 < r["patients_split"]["pct_of_patients"] < 100 for r in a["per_seed"].values())

    # K3b: few positives without diabetes in this synthetic cohort, so the class counts and the D row are hidden
    assert b["run"] and list(b["deltas"]) == list(k3.DELTAS) and b["primary_delta"] == "M2 - M1"
    n_pos_no = int(rows.loc[rows["diabetes"] == 0, "y"].sum())
    assert n_pos_no < 10 and b["images_by_diabetes_status"]["no"]["n_pos"] == "suppressed"
    assert b["images_by_diabetes_status"]["no"]["n"] == int((rows["diabetes"] == 0).sum())
    assert b["variants"]["D"] == {"what": k3.WHAT["D"], "suppressed": True}
    assert all(0.5 < b["variants"][n]["auroc_oof"] <= 1 for n in ("M0", "M1", "M2", "M1'", "M2'"))
    # the A row follows the age table by the same rule: hidden exactly when a class count there is hidden
    miss = rows["age"].isna().to_numpy()
    small = min(int(rows["y"][miss].sum()), int((1 - rows["y"][miss]).sum()), int(rows["y"][~miss].sum())) < 10
    assert miss.sum() >= 10 and ("suppressed" in b["variants"]["A"]) == small
    assert (b["images_by_age"]["missing"]["n_pos"] == "suppressed") == small and b["images_by_age"]["missing"]["n"] == int(miss.sum())

    md = (rep / "k3_cv.md").read_text(encoding="utf-8")
    assert k3.NOTE in md and "not a replication" in md and h["note"] == k3.NOTE
    assert "The test split is not read" in md and "| test |" not in md and "(reproduced)" in md
    assert "| 42 (primary) |" in md and "| D | diabetes status alone, no image | suppressed |" in md
    assert "## K3c: InSight (Raghu et al. 2025)" in md and "Not done:" in md and "Hypertension" in md
    assert "lower bound" not in md and "descriptive estimates for this pipeline" in md and "are not measured" in md
    assert "no selection rule" in md and all(s in md for s in k3.LIMITATIONS)
    assert k3.PRIMARY in md and "| **M2 − M1** | primary: adding diabetes status" in md
    assert "| M2' − M1' | sensitivity: the same without any missing indicator |" in md and "| age | images | positives |" in md
    assert "| A | age-missing indicator alone, no image and no age value |" in md


def test_k3_stops_on_an_incomplete_cache_without_extracting_and_k3b_is_skipped_for_the_diabetes_cohort(tmp_path, mock, monkeypatch):
    args, run = synth_run(tmp_path, suffix="k3", paths={"embed_cache": str(tmp_path / "embed_cache")},
                          fm={"backbones": ["dinov2_b"]}, eval={"n_bootstrap": 40}, k3={"fold_seeds": [42]})
    cfg = load_config(args[1], preset=args[3])
    opened, real_open = [], Image.open
    monkeypatch.setattr(Image, "open", lambda f, *a, **k: (opened.append(f), real_open(f, *a, **k))[1])
    before = set(tmp_path.rglob("*"))

    def refused(n_missing):
        with pytest.raises(SystemExit, match=rf"(?s){n_missing} of \d+ development images have no cached `dinov2_b` "
                                             r"embedding.*does not extract.*--stage embed") as e:
            k3.main(args)
        assert e.value.code not in (None, 0)

    refused(len(probe._with_split(cfg, probe.DEV)))  # empty cache: every development image is missing
    assert mock["loads"] == [] and mock["images"] == 0 and not opened  # no backbone loaded, no image read
    assert set(tmp_path.rglob("*")) == before  # no cache file, no cache folder, no report

    probe.main([*args, "--stage", "embed"])  # stage 3 fills the cache ...
    d = embed.embed_dir(cfg, "dinov2_b")
    gone = sorted(d.glob("*.npy"))[:2]
    kept = [(f, f.read_bytes()) for f in gone]
    for f in gone:  # ... and two development embeddings go missing
        f.unlink()
    state = (mock["loads"].copy(), mock["images"], len(opened), set(tmp_path.rglob("*")))
    refused(2)
    assert (mock["loads"], mock["images"], len(opened), set(tmp_path.rglob("*"))) == state
    assert not list(tmp_path.rglob("k3*"))

    for f, data in kept:  # complete again: the diabetes cohort gets K3a only (smoke preset: the report stays in run_dir)
        f.write_bytes(data)
    k3.main(args)
    assert (mock["loads"], mock["images"], len(opened)) == state[:3]
    res = json.loads((run / "k3_cv.json").read_text())
    assert res["K3b"]["run"] is False and list(res["K3a"]["per_seed"]) == ["42"]
    assert res["header"]["stage3_auroc_mean"] is None and res["header"]["p_reproduces_stage3"] is None  # no fm_cv.json here
    md = (run / "k3_cv.md").read_text(encoding="utf-8")
    assert "Not run: the diabetes status is constant in the diabetes cohort" in md and "No stage-3 row" in md
    assert not (tmp_path / "reports" / "diabetes_icdr2_k3" / "k3_cv.json").exists()
