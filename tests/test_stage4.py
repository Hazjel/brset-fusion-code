"""Stage 4 (quality labels K1, two-eye fusion K2) on synthetic data only. No weights are downloaded."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from sklearn.model_selection import StratifiedGroupKFold

from brset_fusion import embed, probe, stage4
from brset_fusion.config import load_config
from synth import make_labels, write_images
from test_probe import mock, synth_run  # noqa: F401  (mock is a fixture)

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"eval": {"n_bootstrap": 40}, "stage4": {"f3": {"epochs": 2, "n_seeds": 2}}}


def toy_cfg(tmp_path, **over):
    conf = {"train": {"device": "cpu"}, **SMALL}
    for k, v in over.items():
        conf[k] = {**conf.get(k, {}), **v}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(conf))
    return load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_smoke.yaml")  # 3 folds, 2 inner folds


def toy(n_patients=240, dim=10, seed=0):
    """Rows of three development splits and a test split; embeddings carry the label, noisier when a quality label
    is inadequate. Returns df, E, Q (5 flags), eye."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        pos, split = rng.random() < 0.3, rng.choice(["train", "val_a", "val_b", "test"], p=[0.6, 0.1, 0.1, 0.2])
        for eye in [[0, 1], [0, 1], [0], [0, 1, 0]][rng.integers(4)]:
            rows.append((f"P{p:04d}", split, eye, int(pos and rng.random() < 0.85), rng.random() < 0.25))
    df = pd.DataFrame(rows, columns=["patient_id", "split", "eye", "y", "bad"])
    df["image_id"] = [f"img{k:05d}" for k in range(len(df))]
    w = rng.normal(size=dim)
    E = rng.normal(size=(len(df), dim)) * np.where(df["bad"], 2.5, 1.0)[:, None] + 1.2 * df["y"].to_numpy()[:, None] * w
    Q = np.zeros((len(df), 5))
    Q[:, 0], Q[:, 4] = df["bad"], df["bad"] & (rng.random(len(df)) < 0.3)
    return df[["image_id", "patient_id", "split", "y"]], E, Q, df["eye"].to_numpy()


def row_ids(E):
    """Maps embedding rows back to their row number, to see which rows a spied function was given."""
    index = {r.tobytes(): i for i, r in enumerate(E)}
    return lambda X: tuple(index[r.tobytes()] for r in np.asarray(X))


def test_quality_flags_focus_zero_is_inadequate_and_flagged(tmp_path):
    cfg = toy_cfg(tmp_path)
    raw = pd.DataFrame({"focus": ["1", "2", "0", " 0.0 ", "3", "", "1.0"], "illumination": ["1", "1", "1", "1", "1", "1", "2"],
                        "image_field": ["1"] * 7, "artifacts": ["1", "1", "1", "1", "1", "1", "0"]})
    Q = stage4.quality_flags(raw, cfg)
    assert stage4.FLAGS == ("focus_inadequate", "illumination_inadequate", "image_field_inadequate",
                            "artifacts_inadequate", "focus_zero")
    assert Q[:, 0].tolist() == [0, 1, 1, 1, 1, 1, 0]  # anything but the adequate value "1", focus = 0 included
    assert Q[:, 4].tolist() == [0, 0, 1, 1, 0, 0, 0]  # focus == 0 only; artifacts = 0 is not this flag
    assert Q[:, 1].tolist() == [0, 0, 0, 0, 0, 0, 1] and not Q[:, 2].any() and Q[:, 3].tolist() == [0] * 6 + [1]

    assert stage4.eyes(pd.DataFrame({"exam_eye": ["1", "2", " 2.0"]}), cfg).tolist() == [0, 1, 1]
    with pytest.raises(SystemExit, match="exam_eye has values not in schema.exam_eye"):
        stage4.eyes(pd.DataFrame({"exam_eye": ["1", "3"]}), cfg)


def test_patient_label_is_the_maximum_image_label_and_scores_aggregate_per_patient():
    assert stage4.patient_labels(np.array([0, 1, 0, 0, 0]), np.array([0, 0, 1, 1, 2]), 3).tolist() == [1, 0, 0]
    p, idx = np.array([0.2, 0.8, 0.5, 0.1]), np.array([7, 7, 3, 7])
    assert stage4._agg(p, idx, "max").tolist() == [0.5, 0.8]  # patients in np.unique order: 3, 7
    assert np.allclose(stage4._agg(p, idx, "mean"), [0.5, 1.1 / 3])


def test_patient_features_and_bags_use_only_the_patients_own_images():
    X = np.array([[1., 1.], [3., 3.], [5., 5.], [7., 7.], [9., 9.]])
    pidx, eye = np.array([0, 0, 0, 1, 2]), np.array([0, 0, 1, 1, 0])
    F = stage4.patient_features(X, pidx, eye, 3)
    assert F.tolist() == [[2, 2, 5, 5, 0, 0],   # right mean, left, both present
                          [7, 7, 7, 7, 1, 0],   # right missing: filled with the patient's left eye, flagged
                          [9, 9, 9, 9, 0, 1]]
    B, M = stage4.bags(X, pidx, 3)
    assert B.shape == (3, 3, 2) and M.tolist() == [[True, True, True], [True, False, False], [True, False, False]]
    assert B[0].tolist() == [[1, 1], [3, 3], [5, 5]] and B[1, 0].tolist() == [7, 7] and not B[1, 1:].any()
    X2 = X.copy()
    X2[pidx != 0] += 100  # other patients change: patient 0 keeps its features and its bag
    assert np.array_equal(stage4.patient_features(X2, pidx, eye, 3)[0], F[0])
    assert np.array_equal(stage4.bags(X2, pidx, 3)[0][0], B[0])
    assert np.isnan(stage4.patient_features(X[:3], pidx[:3], eye[:3], 3)[1:, :4]).all()  # no row: NaN, never another patient


def test_folds_are_those_of_probe_cv_and_the_baseline_reproduces_the_probe(tmp_path, monkeypatch):
    df, E, Q, eye = toy()
    cfg = toy_cfg(tmp_path)
    ids, calls, real = row_ids(E), [], probe.fit_predict

    def spy(X, y, g, X_out, fm, seed):
        calls.append((ids(X), ids(X_out)))
        return real(X, y, g, X_out, fm, seed)

    monkeypatch.setattr(probe, "fit_predict", spy)
    pr = probe.cv(df, {"dinov2_b": (E, {})}, cfg)["models"]["dinov2_b"]
    probe_folds = calls.copy()
    calls.clear()
    res = stage4.cv(df, E, Q, eye, cfg)
    assert calls == probe_folds and len(calls) == cfg["fm"]["n_folds"] == res["n_folds"]  # same fitting and test rows
    test_rows = sorted(i for _, te in calls for i in te)
    assert test_rows == np.flatnonzero(df["split"] != "test").tolist()  # every development row once, no test row
    k1 = res["K1"]
    assert k1["variants"]["S3"]["auroc_folds"] == pr["auroc_folds"]  # stage-3 settings: the probe's numbers exactly
    assert k1["variants"]["S3"]["auroc_mean"] == pr["auroc_mean"] and k1["variants"]["S3"]["auprc_mean"] == pr["auprc_mean"]
    assert set(k1["deltas"]) == {"Q1 - Q0", "Q2 - Q0", "Q3 - Q0", "Q0 - S3"}
    assert set(res["K2"]["deltas"]) == {"F1 - F0", "F2 - F0", "F3 - F0"} and "delta_vs_F0" in res["QF"]
    for v in [*k1["variants"].values(), *res["K2"]["variants"].values(), res["QF"]]:
        assert 0.5 < v["auroc_mean"] <= 1 and 0 < v["auprc_mean"] <= 1 and 0 <= v["sens_at_spec90_mean"] <= 1
    assert all(len(v["chosen"]) == 3 and set(v["chosen"][0]) >= {"C", "class_weight"}
               for n, v in k1["variants"].items() if n != "S3")
    assert "quality_weight" in k1["variants"]["Q2"]["chosen"][0] and "quality_weight" not in k1["variants"]["Q0"]["chosen"][0]
    f3 = res["K2"]["variants"]["F3"]
    assert f3["n_seeds"] == 2 and len(f3["per_seed"]) == 2 and f3["auroc_sd_seeds"] is not None
    assert k1["selected"] in stage4.K1 and res["K2"]["selected"] in stage4.K2  # F3 and QF never enter the list
    assert [m["variant"] for m in res["final_models"]] == [k1["selected"], res["K2"]["selected"]]

    # Q0 with the stage-3 grid is the stage-3 probe: same estimator, same folds
    same = toy_cfg(tmp_path, stage4={"Cs": cfg["fm"]["Cs"], "class_weight": [None]})
    k1 = stage4.cv(df, E, Q, eye, same)["K1"]
    assert k1["variants"]["Q0"]["auroc_folds"] == pr["auroc_folds"] and k1["deltas"]["Q0 - S3"]["delta"] == 0


def test_no_patient_is_on_both_sides_of_any_fit(tmp_path, monkeypatch):
    df, E, Q, eye = toy()
    cfg = toy_cfg(tmp_path)
    seen, real = [], stage4._guard

    def spy(fit_groups, out_groups):
        seen.append((set(fit_groups), set(out_groups)))
        return real(fit_groups, out_groups)

    monkeypatch.setattr(stage4, "_guard", spy)
    res = stage4.cv(df, E, Q, eye, cfg)
    # per fold: the image and patient fold checks, Q0-Q3, F2 and F3 per seed (2); QF adds a fit when it builds on F2
    assert len(seen) == 3 * (2 + 4 + 1 + 2) + (3 if res["QF"]["k2"] == "F2" else 0)
    assert all(a and b and not a & b for a, b in seen)
    dev_patients = df.loc[df["split"] != "test", "patient_id"].nunique()
    by_patient = [(a, b) for a, b in seen if not isinstance(next(iter(a)), str)]  # fold check, F2, F3 per seed (, QF)
    assert len(by_patient) == len(seen) - 3 * 5  # the rest: fold check and Q0-Q3, on the images' patient ids
    assert sum(a | b == set(range(dev_patients)) for a, b in by_patient) >= 3 * 4  # every development patient, split in two

    y, g = df["y"].to_numpy(), df["patient_id"].to_numpy()
    with pytest.raises(SystemExit, match="fitted on a patient it is evaluated on"):  # F0-F2 and Q0-Q3 go through fit
        stage4.fit(E[:100], y[:100], g[:100], E[99:120], g[99:120], cfg)
    pidx = pd.factorize(g)[0]
    B, M = stage4.bags(E.astype(np.float32), pidx, pidx.max() + 1)
    with pytest.raises(SystemExit, match="fitted on a patient it is evaluated on"):
        stage4.fit_attn(B, M, np.zeros(len(B)), np.arange(20), np.arange(19, 30), cfg, 0)


def test_cv_never_reads_test_rows(tmp_path):
    df, E, Q, eye = toy()
    te = (df["split"] == "test").to_numpy()
    assert te.sum() > 50
    E, Q, eye = E.copy(), Q.copy(), eye.copy()
    E[te], Q[te], eye[te] = np.nan, np.nan, -1  # any use of a test row would break a fit or a patient feature
    df = df.assign(y=df["y"].where(~te, 7))     # ... or the labels
    res = stage4.cv(df, E, Q, eye, toy_cfg(tmp_path))
    assert all(np.isfinite(v["auroc_mean"]) for v in [*res["K1"]["variants"].values(), *res["K2"]["variants"].values()])
    n = res["K1"]["subgroups"]
    assert n["adequate"]["n"] + n["inadequate"]["n"] == int((~te).sum())


def test_q3_fits_on_adequate_images_and_is_scored_on_all(tmp_path, monkeypatch):
    df, E, Q, eye = toy()
    cfg, ids = toy_cfg(tmp_path), row_ids(E)
    y, g, bad = df["y"].to_numpy(), df["patient_id"].to_numpy(), Q[:, :4].any(axis=1)
    tr, te = np.arange(0, 300), np.arange(300, 420)
    assert bad[tr].sum() > 20 and bad[te].sum() > 10
    got = {}

    def spy(X, y, g, X_out, g_out, cfg, bad=None):
        got.update(X=X, X_out=X_out, bad=bad, n=len(y))
        return np.zeros(len(X_out)), {}

    monkeypatch.setattr(stage4, "fit", spy)
    p, _ = stage4.fit_image("Q3", E, Q, bad, y, g, tr, te, cfg)
    assert ids(got["X"]) == tuple(tr[~bad[tr]]) and got["n"] == int((~bad[tr]).sum())  # no inadequate image is fitted on
    assert ids(got["X_out"]) == tuple(te) and len(p) == len(te) and got["bad"] is None  # every test image is scored
    stage4.fit_image("Q0", E, Q, bad, y, g, tr, te, cfg)
    assert ids(got["X"]) == tuple(tr) and got["bad"] is None and got["X"].shape[1] == E.shape[1]
    stage4.fit_image("Q2", E, Q, bad, y, g, tr, te, cfg)  # all images, the inadequate ones marked for a smaller weight
    assert ids(got["X"]) == tuple(tr) and got["bad"].tolist() == bad[tr].tolist() and ids(got["X_out"]) == tuple(te)
    stage4.fit_image("Q1", E, Q, bad, y, g, tr, te, cfg)  # the 5 flags are appended as features
    assert got["X"].shape[1] == E.shape[1] + 5 and np.array_equal(got["X"][:, -5:], Q[tr]) and got["bad"] is None

    monkeypatch.undo()  # through cv: the inadequate images are part of Q3's evaluation
    sub = stage4.cv(df, E, Q, eye, cfg)["K1"]["subgroups"]["inadequate"]
    assert sub["n"] == int(bad[df["split"] != "test"].sum()) and 0 < sub["auroc"]["Q3"] <= 1


def test_q2_weights_change_the_fit_but_not_the_inner_score_weights(tmp_path):
    df, E, Q, eye = toy()
    cfg = toy_cfg(tmp_path, stage4={"quality_weights": [1.0, 0.25]})
    y, g, bad = df["y"].to_numpy(), df["patient_id"].to_numpy(), Q[:, :4].any(axis=1).astype(float)
    base = stage4.candidates(E, y, g, cfg)
    weighted = stage4.candidates(E, y, g, cfg, 1 - 0.75 * bad)
    assert len(base) == len(weighted) == 2 and all(0.5 < s <= 1 for s, _, _ in base + weighted)
    assert not np.allclose(base[0][2].predict_proba(E)[:, 1], weighted[0][2].predict_proba(E)[:, 1])
    # weight 1 through the hand-fitted path gives the inner score of the LogisticRegressionCV path: both unweighted
    assert [c[1] for c in stage4.candidates(E, y, g, cfg, np.ones(len(y)))] == [c[1] for c in base]
    assert np.allclose([c[0] for c in stage4.candidates(E, y, g, cfg, np.ones(len(y)))], [c[0] for c in base], atol=1e-3)
    a = pd.factorize(g)[0] < 150
    p, chosen = stage4.fit(E[a], y[a], g[a], E[~a], g[~a], cfg, bad[a])
    assert chosen["quality_weight"] in (1.0, 0.25) and len(p) == int((~a).sum())


def test_qf_every_combination_of_k1_and_k2_runs_without_leakage(tmp_path, monkeypatch):
    df, E, Q, eye = toy()
    cfg = toy_cfg(tmp_path)
    dev = (df["split"] != "test").to_numpy()
    y, g, X, Q, eye = df["y"].to_numpy()[dev], df["patient_id"].to_numpy()[dev], E[dev], Q[dev], eye[dev]
    bad, pidx = Q[:, :4].any(axis=1), pd.factorize(g)[0]
    yp = stage4.patient_labels(y, pidx, pidx.max() + 1)
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, y, g))
    pfolds = [(np.unique(pidx[tr]), np.unique(pidx[te])) for tr, te in folds]
    probs = [(np.linspace(0, 1, len(te)), pidx[te]) for _, te in folds]
    fitted, real = [], stage4.fit

    def spy(X, y, g, X_out, g_out, cfg, bad=None):
        fitted.append((X.shape, set(g), set(g_out), bad))
        return real(X, y, g, X_out, g_out, cfg, bad)

    monkeypatch.setattr(stage4, "fit", spy)
    dim = X.shape[1]
    for q in stage4.K1[1:]:
        scores, chosen, how = stage4.fit_combined(q, "F1", X, Q, bad, eye, pidx, yp, pfolds, probs, cfg)
        assert not fitted and chosen == [] and q in how  # score fusion: no new fit
        assert all(np.allclose(s, stage4._agg(p, i, "mean")) for s, (p, i) in zip(scores, probs))
        scores, chosen, how = stage4.fit_combined(q, "F2", X, Q, bad, eye, pidx, yp, pfolds, probs, cfg)
        assert len(chosen) == 3 and [len(s) for s in scores] == [len(pte) for _, pte in pfolds]  # every test patient
        assert all(np.isfinite(s).all() for s in scores) and how.startswith("F2")
        for (shape, fit_p, out_p, w), (ptr, pte) in zip(fitted, pfolds):
            assert not fit_p & out_p and out_p == set(pte) and fit_p <= set(ptr)
            assert shape[1] == 2 * (dim + 5 if q == "Q1" else dim) + 2
            assert (w is not None) == (q == "Q2") and ("quality_weight" in chosen[0]) == (q == "Q2")
            if q == "Q3":  # only patients with an adequate image are fitted on
                assert fit_p == set(ptr) & set(pidx[~bad]) and len(fit_p) < len(ptr)
            else:
                assert fit_p == set(ptr)
        fitted.clear()


def test_decision_rule_with_synthetic_intervals():
    auc = {"Q0": 0.950, "Q1": 0.960, "Q2": 0.955}
    sel, why = stage4.decide(auc, {"Q1": [0.002, 0.018], "Q2": [-0.01, 0.02]}, "Q0")
    assert sel == "Q1" and "lies above 0" in why
    for ci in ([-0.001, 0.020], [0.0, 0.020], [-0.03, -0.01]):  # includes 0, touches 0, below 0: the baseline stays
        sel, why = stage4.decide(auc, {"Q1": ci, "Q2": [0.001, 0.008]}, "Q0")  # Q2's own CI is above 0 but Q2 is not the best
        assert sel == "Q0" and "does not lie above 0" in why
    assert stage4.decide({"Q0": 0.96, "Q1": 0.95}, {"Q1": [0.001, 0.01]}, "Q0")[0] == "Q0"  # the baseline is the best
    assert stage4.decide({"F0": 0.96, "F1": 0.96, "F2": 0.90}, {"F1": [0.001, 0.01], "F2": [0.1, 0.2]}, "F0")[0] == "F0"  # tie
    assert stage4.K1[0] == "Q0" and stage4.K2 == ("F0", "F1", "F2")  # F3 is not a candidate
    assert "F3 and QF are reported and take no part" in stage4.DECISION_RULE


def test_small_cells_are_suppressed():
    assert stage4._show(3, 100, 10) == "suppressed" and stage4._show(97, 100, 10) == "suppressed"
    assert stage4._show(50, 100, 10) == 50 and stage4._show(0, 100, 10) == "suppressed"

    def counts(one, two_both, two_same, three):
        pidx, eye, p = [], [], 0
        for n, e in ((one, [0]), (two_both, [0, 1]), (two_same, [1, 1]), (three, [0, 1, 0])):
            for _ in range(n):
                pidx += [p] * len(e)
                eye += e
                p += 1
        return stage4.image_counts(np.array(pidx), np.array(eye), 10)

    assert counts(30, 13, 12, 12) == {"1": 30, ">=2": 37, "2": 25, ">2": 12, "both_eyes": 25}
    # 3 patients with more than 2 images: the 2 / >2 split is hidden, the >=2 total is not
    assert counts(30, 13, 12, 3) == {"1": 30, ">=2": 28, "2": "suppressed", ">2": "suppressed", "both_eyes": 16}
    # both eyes would reveal the 4 patients with two images of one eye (29 - 25)
    assert counts(30, 25, 4, 0)["both_eyes"] == "suppressed" and counts(30, 25, 4, 0)[">=2"] == 29
    assert counts(5, 25, 12, 12) == {"1": "suppressed", ">=2": "suppressed", "2": "suppressed", ">2": "suppressed",
                                     "both_eyes": "suppressed"}

    rng = np.random.default_rng(0)
    y, bad = np.r_[np.ones(40), np.zeros(160), np.ones(5), np.zeros(25)].astype(int), np.r_[np.zeros(200), np.ones(30)] > 0
    folds = [(None, np.arange(0, 230, 2)), (None, np.arange(1, 230, 2))]
    img = {"Q0": [rng.random(115), rng.random(115)]}
    sub = stage4.quality_subgroups(y, bad, folds, img, 10)
    assert sub["inadequate"] == {"n": 30, "n_pos": "suppressed", "folds_used": "suppressed", "auroc": "suppressed"}
    assert sub["adequate"]["n"] == 200 and sub["adequate"]["auroc"] == "suppressed"  # complement of the hidden positives
    y[200:215] = 1  # 15 positives among the inadequate images: both cells are shown
    sub = stage4.quality_subgroups(y, bad, folds, img, 10)
    assert sub["inadequate"]["n_pos"] == 15 and sub["inadequate"]["folds_used"] == 2 and 0 <= sub["inadequate"]["auroc"]["Q0"] <= 1


def test_config_hash_covers_the_stage4_block(tmp_path):
    h = stage4.config_hash(toy_cfg(tmp_path))
    assert stage4.config_hash(toy_cfg(tmp_path, fm={"batch_size": 4}, paths={"embed_cache": "x"})) == h
    for over in ({"stage4": {"Cs": [0.1]}}, {"stage4": {"class_weight": [None]}}, {"stage4": {"quality_weights": [1.0]}},
                 {"stage4": {"backbone": "dinov2_s"}}, {"stage4": {"f3": {"epochs": 3}}}, {"fm": {"n_folds": 4}},
                 {"split": {"seed": 1}}, {"eval": {"bootstrap_seed": 1}}):
        assert stage4.config_hash(toy_cfg(tmp_path, **over)) != h, over


def _counts_in(node):
    """Every count field of the report: an int or 'suppressed'."""
    if isinstance(node, dict):
        for k, v in node.items():
            count = k in ("n", "n_pos", "images", "patients", "positives", "1", ">=2", "2", ">2", "both_eyes")
            if count and not isinstance(v, dict):
                yield v
            else:
                yield from _counts_in(v)


def test_stage4_end_to_end_reads_no_test_patient_and_reports_aggregates_only(tmp_path, mock, monkeypatch, capsys):
    labels = make_labels(450, seed=3)
    rng = np.random.default_rng(1)
    labels.loc[rng.random(len(labels)) < 0.08, "focus"] = "0"  # the undocumented value of the real label file
    labels.to_csv(tmp_path / "labels.csv", index=False)
    write_images(labels, tmp_path / "img", size=40)
    cache = tmp_path / "embed_cache"
    args, run = synth_run(tmp_path, suffix="s4", subset_patients=None, paths={"embed_cache": str(cache)},
                          fm={"export": True}, **SMALL)
    rep = tmp_path / "reports" / "diabetes_icdr2_s4"
    cfg = load_config(args[1], preset=args[3])
    split = pd.read_csv(run / "split.csv", dtype=str)
    test_patients = set(split.loc[split["split"] == "test", "patient_id"])
    lab = pd.read_csv(tmp_path / "labels.csv", dtype=str, keep_default_na=False)
    is_test = lab["patient_id"].isin(test_patients)
    test_ids = set(lab.loc[is_test, "image_id"])
    # poison everything that belongs to a test patient: labels, quality, eye, images and cached embeddings
    poisoned = ["DR_ICDR", "focus", "illumination", "image_field", "artifacts", "exam_eye"]
    lab.loc[is_test, poisoned] = "TEST_READ_SENTINEL"
    lab.to_csv(tmp_path / "labels.csv", index=False)
    d = embed.embed_dir(cfg, "dinov2_b")
    d.mkdir(parents=True)
    for i in test_ids:
        (tmp_path / "img" / f"{i}.jpg").write_bytes(b"not an image")
        np.save(d / f"{i}.npy", np.full(768, np.nan, np.float32))

    seen, loaded, real_load = [], [], np.load
    for fn in ("quality_flags", "eyes"):
        def spy(raw, cfg, real=getattr(stage4, fn)):
            seen.append(set(raw["patient_id"]))
            return real(raw, cfg)

        monkeypatch.setattr(stage4, fn, spy)
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (loaded.append(Path(f).stem), real_load(f, *a, **k))[1])

    stage4.main(args)  # cold cache: the development images go through the (mock) backbone
    assert mock["loads"] == ["dinov2_b"] and not loaded  # stage4.backbone only, nothing read from the sentinels
    stage4.main(args)  # warm cache: embeddings are read, none extracted
    assert mock["loads"] == ["dinov2_b"]
    rows = probe._with_split(cfg, probe.DEV)
    dev_ids = set(rows["image_id"])
    assert set(loaded) == dev_ids and not set(loaded) & test_ids and mock["images"] == len(dev_ids)
    assert len(seen) == 4 and all(s and not s & test_patients for s in seen)  # quality and eye of development rows only
    assert all(np.isnan(real_load(d / f"{i}.npy")).all() for i in test_ids)  # the sentinels were left alone

    assert sorted(f.name for f in rep.rglob("*")) == ["schema_report.json", "stage4_cv.json", "stage4_cv.md",
                                                      "stage4_selection.json"]
    assert not list(run.rglob("stage4*"))  # nothing per image is written by this stage
    text = "".join(f.read_text(encoding="utf-8") for f in rep.iterdir())
    assert not any(i in text for i in [*lab["image_id"], *lab["patient_id"]]) and str(tmp_path) not in text
    res = json.loads((rep / "stage4_cv.json").read_text())
    h = res["header"]
    assert list(h["counts"]) == list(probe.DEV) and h["checks"]["splits_checked"] == list(probe.DEV)
    assert h["backbone"] == "dinov2_b" and "supervisor decision" in h["backbone_note"] and h["stage4"] == cfg["stage4"]
    assert h["embeddings"]["n_extracted"] == 0 and h["embeddings"]["n_reused"] == len(dev_ids)
    counts = list(_counts_in(res))
    assert len(counts) >= 20 and all(c == "suppressed" or (isinstance(c, int) and c >= 10) for c in counts)
    assert all(v == "suppressed" or v >= 10 for v in h["quality"].values()) and h["quality"]["focus_zero"] != "suppressed"
    assert h["quality"]["focus_inadequate"] >= h["quality"]["focus_zero"]  # focus = 0 counts as not adequate
    patient_pos = rows.groupby("patient_id")["y"].max()
    assert h["patients"] == {"n": len(patient_pos), "positives": int(patient_pos.sum()),  # any image positive
                             "images_per_patient": h["patients"]["images_per_patient"]}
    assert h["patients"]["images_per_patient"]["1"] == int((rows.groupby("patient_id").size() == 1).sum())

    # the reference row equals the stage-3 probe on the same rows and embeddings
    E = embed.extract("dinov2_b", rows["image_id"], cfg)[0]
    pr = probe.cv(rows, {"dinov2_b": (E, {})}, cfg)["models"]["dinov2_b"]
    assert res["K1"]["variants"]["S3"]["auroc_folds"] == pr["auroc_folds"]

    sel = json.loads((rep / "stage4_selection.json").read_text())
    Q, eye = stage4.extras(rows, cfg)
    assert sel["config_hash"] == stage4.config_hash(cfg) and sel["config"] == stage4.selection_inputs(cfg)
    assert sel["config"]["stage4"] == cfg["stage4"] and sel["config"]["fm"]["n_folds"] == cfg["fm"]["n_folds"]
    assert sel["split_sha256"] == hashlib.sha256((run / "split.csv").read_bytes()).hexdigest()
    assert sel["dev_inputs"] == stage4.dev_inputs(rows, Q, eye, cfg)
    assert set(sel["dev_inputs"]) == {"rows_sha256", "image_source_sha256", "precision", "quality_eye_sha256"}
    assert sel["dev_inputs"]["rows_sha256"] == probe.dev_inputs(rows, cfg)["rows_sha256"]
    Q2 = Q.copy()
    Q2[0, 0] = 1 - Q2[0, 0]  # one quality label of one development image changes
    assert stage4.dev_inputs(rows, Q2, eye, cfg)["quality_eye_sha256"] != sel["dev_inputs"]["quality_eye_sha256"]
    assert sel["final_models"] == res["final_models"] and sel["decision_rule"] == stage4.DECISION_RULE
    assert [(m["contribution"], m["unit"]) for m in sel["final_models"]] == [("K1", "image"), ("K2", "patient")]
    assert sel["final_models"][0]["variant"] in stage4.K1 and sel["final_models"][1]["variant"] in stage4.K2
    assert not sel["fm_holdout_report_existed"] and (len(sel["git_commit"]) == 40 or sel["git_commit"] == "unknown")
    md = (rep / "stage4_cv.md").read_text(encoding="utf-8")
    assert "The test split is not read at this stage" in md and "| test |" not in md and "## Final model list" in md
