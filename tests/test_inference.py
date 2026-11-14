import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from brset_fusion.inference import (Fold, Interval, auroc, clopper_pearson_upper, corrected_cv_t, fold_deltas,
                                    h1_supported, paired_patient_bootstrap, weighted_auroc)


def _fold(rng, n_patients, n_pos_patients=None, shift=1.0):
    """One test fold: 2 images per patient, patient-level labels, score_a = score_b + signal."""
    patient = np.repeat(np.arange(n_patients), 2)
    y_pat = np.zeros(n_patients)
    k = n_patients // 3 if n_pos_patients is None else n_pos_patients
    y_pat[rng.choice(n_patients, k, replace=False)] = 1
    y = y_pat[patient]
    score_b = rng.normal(size=len(y)) + y
    return Fold(y, score_b + shift * y + 0.3 * rng.normal(size=len(y)), score_b, patient)


def test_auroc_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(size=300) + y, 1)  # ties
    assert auroc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    w = rng.integers(0, 4, (5, 300))
    got = weighted_auroc(s, y, w)
    for b in range(5):
        assert got[b] == pytest.approx(roc_auc_score(np.repeat(y, w[b]), np.repeat(s, w[b])), abs=1e-12)
    assert np.isnan(weighted_auroc(s, y, (y == 1).astype(int)[None, :])[0])  # no negatives


def test_clopper_pearson_gate_threshold():
    assert clopper_pearson_upper(16, 1000) == pytest.approx(0.0242, abs=5e-4)
    assert clopper_pearson_upper(16, 1000) <= 0.025
    assert clopper_pearson_upper(17, 1000) > 0.025
    assert clopper_pearson_upper(1000, 1000) == 1.0
    assert 0 < clopper_pearson_upper(0, 1000) < 0.004


def test_corrected_cv_t_hand_computed():
    # J = 5, mean 0.03, S^2 = 0.00025, SE = sqrt((1/5 + 1/3) * 0.00025) = 0.0115470, t(0.975, 4) = 2.776445
    ci = corrected_cv_t([0.01, 0.02, 0.03, 0.04, 0.05])
    assert ci.point == pytest.approx(0.03, abs=1e-12)
    assert ci.lower == pytest.approx(0.03 - 2.776445 * 0.0115470, abs=1e-6)
    assert ci.upper == pytest.approx(0.03 + 2.776445 * 0.0115470, abs=1e-6)
    # J = 25: df 24, SE factor 1/25 + 1/3
    d = np.linspace(-0.01, 0.03, 25)
    ci = corrected_cv_t(d)
    assert ci.upper - ci.point == pytest.approx(2.063899 * np.sqrt((1 / 25 + 1 / 3) * d.var(ddof=1)), abs=1e-6)


def test_bootstrap_deterministic_and_seed_dependent():
    rng = np.random.default_rng(2)
    folds = [_fold(rng, 120) for _ in range(5)]
    a = paired_patient_bootstrap(folds, 120, n_boot=300, seed=0)
    b = paired_patient_bootstrap(folds, 120, n_boot=300, seed=0)
    c = paired_patient_bootstrap(folds, 120, n_boot=300, seed=1)
    assert (a.lower, a.upper, a.n_skipped) == (b.lower, b.upper, b.n_skipped)
    assert a.point == pytest.approx(fold_deltas(folds).mean())
    assert a.lower < a.point < a.upper
    assert (a.lower, a.upper) != (c.lower, c.upper)


def test_bootstrap_keeps_arms_and_repeats_paired():
    rng = np.random.default_rng(3)
    f = _fold(rng, 100)
    same = Fold(f.y, f.score_b.copy(), f.score_b, f.patient)  # identical arms: every resample gives delta 0
    r = paired_patient_bootstrap([same], 100, n_boot=200, seed=0)
    assert r.lower == 0.0 == r.upper
    # the same resample is applied to every repeat: a repeat duplicated gives exactly the one-repeat interval
    one = paired_patient_bootstrap([f], 100, n_boot=200, seed=0)
    two = paired_patient_bootstrap([f, Fold(f.y, f.score_a, f.score_b, f.patient)], 100, n_boot=200, seed=0)
    assert (one.lower, one.upper) == (two.lower, two.upper)
    # a resample counts a patient's images m times in each repeat: shifting the patient ids changes nothing
    shifted = paired_patient_bootstrap([Fold(f.y, f.score_a, f.score_b, f.patient[::-1])], 100, n_boot=200, seed=0)
    assert shifted.point == one.point


def test_bootstrap_skip_rule_and_flag():
    rng = np.random.default_rng(4)
    rare = _fold(rng, 60, n_pos_patients=1)  # one positive patient: about 37% of resamples lack positives
    r = paired_patient_bootstrap([rare], 60, n_boot=400, seed=0)
    assert 0.25 * 400 < r.n_skipped < 0.5 * 400 and r.flagged
    assert np.isfinite(r.lower) and np.isfinite(r.upper)
    common = _fold(rng, 60)
    r = paired_patient_bootstrap([common], 60, n_boot=400, seed=0)
    assert r.n_skipped == 0 and not r.flagged


def test_joint_rule_needs_both_upper_limits_below_delta():
    delta = 0.02
    ok, bad = Interval(0.0, -0.01, 0.019), Interval(0.0, -0.01, 0.020)
    assert h1_supported(ok, ok, delta)
    assert not h1_supported(ok, bad, delta)
    assert not h1_supported(bad, ok, delta)
    assert not h1_supported(bad, bad, delta)
