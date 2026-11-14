"""Simulation gate S1: generator, partitions, learners and replication plumbing. Synthetic data only."""
import numpy as np
import pytest
from scipy.special import expit

from brset_fusion.inference import auroc
from brset_fusion.sim_s1 import (DESIGNS, IMAGE_AUROC, MISSING_SLOPE, POP_PATIENTS, POP_SEED, SCENARIOS, TUNING_SEED,
                                 Params, Scenario, draw_base, fit_arms, missing_intercept, one_fit, partition,
                                 population, realise, replicate, summarise, tune_sigma)


@pytest.fixture(scope="module")
def pop_base():
    return draw_base(np.random.default_rng(POP_SEED), POP_PATIENTS)


@pytest.fixture(scope="module")
def tuning_base():
    return draw_base(np.random.default_rng(TUNING_SEED), 200_000)


def test_scenario_table():
    assert sorted(SCENARIOS) == list(range(1, 17))
    assert sum(s.gated for s in SCENARIOS.values()) == 14
    assert all(SCENARIOS[i].design == ("D" if i <= 8 else "F") for i in SCENARIOS)
    assert SCENARIOS[5].rho == 0.9 and SCENARIOS[5].dd_missing and SCENARIOS[5].instability
    assert SCENARIOS[1].window(0.02) == pytest.approx((0.019, 0.02))
    assert SCENARIOS[14].window(0.02) == pytest.approx((0.029, 0.031))
    assert SCENARIOS[16].window(0.02) == pytest.approx((-0.001, 0.001)) and not SCENARIOS[16].gated


@pytest.mark.parametrize("design", ["D", "F"])
def test_generator_marginals_on_tuning_stream(design, pop_base, tuning_base):
    d = DESIGNS[design]
    sigma = tune_sigma(pop_base, design)
    p = Params(sigma, 0.5, beta0={k: missing_intercept(d["missing"][k]) for k in ("m3", "m4")})
    c = realise(tuning_base, Scenario(0, design, "boundary"), p)
    assert c.y.mean() == pytest.approx(d["prevalence"], abs=0.005)
    assert auroc(c.X[:, 0], c.y) == pytest.approx(IMAGE_AUROC, abs=0.002)
    for col, k in ((1, "m1"), (3, "m3"), (4, "m4")):
        assert np.isnan(c.X[:, col]).mean() == pytest.approx(d["missing"][k], abs=0.01)
    assert not np.isnan(c.X[:, 2]).any() and (c.X[:, 6] == 0).all()  # m2 never missing
    assert np.array_equal(np.isnan(c.X[:, 3]), c.X[:, 7] == 1)  # indicators match the nan pattern
    # disease-dependent missingness keeps the marginal rates and makes healthier patients (low u) miss more
    cd = realise(tuning_base, Scenario(0, design, "boundary", dd_missing=True), p)
    for col, k in ((3, "m3"), (4, "m4")):
        assert np.isnan(cd.X[:, col]).mean() == pytest.approx(d["missing"][k], abs=0.01)
        miss_pat = np.isnan(cd.X[:, col])[np.unique(cd.patient, return_index=True)[1]]
        assert tuning_base.u[miss_pat].mean() < tuning_base.u[~miss_pat].mean()
    # images per patient and the latent correlation
    n_img = np.bincount(c.patient)
    assert (n_img == 2).mean() == pytest.approx(0.91, abs=0.01) and set(n_img) == {1, 2}


def test_missing_intercept_matches_rate():
    u = np.random.default_rng(TUNING_SEED + 1).normal(size=400_000)
    for rate in (0.26, 0.34, 0.88):
        assert expit(missing_intercept(rate) - MISSING_SLOPE * u).mean() == pytest.approx(rate, abs=0.003)


def test_partitions_disjoint_by_patient_and_stratified():
    rng = np.random.default_rng(5)
    c = realise(draw_base(rng, 1346), SCENARIOS[1], Params(0.355, 0.5))
    parts = partition(np.random.default_rng(1), c.y_patient, 5)
    assert len(parts) == 25
    P = np.array(parts)
    assert set(np.unique(P)) == {0, 1, 2, 3}
    for r in range(5):  # every patient is in the test fold exactly once per repeat
        assert np.array_equal((P[5 * r:5 * r + 5] == 3).sum(0), np.ones(1346))
    for part in parts:
        shares = np.bincount(part, minlength=4) / 1346
        assert np.allclose(shares, [0.6, 0.1, 0.1, 0.2], atol=0.01)
        prev = [c.y_patient[part == k].mean() for k in range(4)]
        assert max(prev) - min(prev) < 0.02
        img_part = part[c.patient]  # all of a patient's images share the part
        assert (np.bincount(c.patient, img_part) / np.bincount(c.patient) == part).all()
    assert all(np.array_equal(a, b) for a, b in zip(parts, partition(np.random.default_rng(1), c.y_patient, 5)))


def test_learners_and_population_delta(pop_base):
    sc, p = SCENARIOS[1], Params(0.355, 0.6)
    pop = population(pop_base, sc, p)
    rng = np.random.default_rng(7)
    c = realise(draw_base(rng, 1346), sc, p)
    part = partition(rng, c.y_patient, 1)[0]
    fit = fit_arms(c, part, 0.0, None, late=True)
    assert fit.fusion[-1].coef_.shape == (1, 9) and fit.fusion[-1].get_params()["C"] == 1.0
    assert fit.fusion[-1].solver == "lbfgs" and fit.fusion[-1].max_iter == 1000
    for arm in ("image", "fusion", "late"):  # the affine shortcut equals the sklearn pipelines
        assert np.allclose(fit.score(arm, c.X), fit._pipeline_score(arm, c.X), atol=1e-9)
    direct = auroc(fit.score("fusion", pop.cohort.X), pop.cohort.y) - auroc(fit.score("image", pop.cohort.X), pop.cohort.y)
    assert pop.delta(fit, "fusion") == pytest.approx(direct, abs=1e-12)
    # training instability perturbs only the fusion metadata coefficients
    noisy = fit_arms(c, part, 0.3, np.random.default_rng(0), late=False)
    assert noisy.fusion[-1].coef_[0, 0] == fit.fusion[-1].coef_[0, 0]
    assert not np.allclose(noisy.fusion[-1].coef_[0, 1:], fit.fusion[-1].coef_[0, 1:])
    assert np.array_equal(noisy.image[-1].coef_, fit.image[-1].coef_)
    assert one_fit(sc, p, np.random.default_rng(1)).fusion[-1].coef_.shape == (1, 9)


def test_replicate_is_deterministic_and_summarised(pop_base):
    sc, p = SCENARIOS[9], Params(0.493, 0.5)
    pop = population(pop_base, sc, p)
    a = replicate(sc, p, pop, 900_001, n_boot=100)
    b = replicate(sc, p, pop, 900_001, n_boot=100)
    for arm in ("fusion", "late"):
        assert a["arms"][arm] == {k: v for k, v in b["arms"][arm].items()}
        assert a["arms"][arm]["a"][0] <= a["arms"][arm]["point"] <= a["arms"][arm]["a"][1]
    assert replicate(sc, p, pop, 900_002, n_boot=100)["arms"]["fusion"]["point"] != a["arms"]["fusion"]["point"]
    s = summarise(sc, [a, b], truth=0.0)
    assert s["n_replications"] == 2 and s["arms"]["fusion"]["false_exclusion_count"] in (0, 2)
    assert s["arms"]["fusion"]["clopper_pearson_upper"] > 0 and not s["gate_pass"]  # not 1,000 replications
    assert "b_coverage_vs_unconditional" in s["arms"]["fusion"]
