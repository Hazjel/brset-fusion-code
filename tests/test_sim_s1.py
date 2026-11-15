"""Simulation gate S1 (SAP v1.2): generator, partitions, learners, fixed search, truth accounting. Synthetic only."""
import numpy as np
import pytest
from scipy.special import expit

from brset_fusion import sim_s1
from brset_fusion.inference import auroc
from brset_fusion.sim_s1 import (DELTA, DESIGNS, KAPPA, MISSING_SLOPE, POP_PATIENTS, SCENARIOS, T_BOUND, TUNING_POP_SEED,
                                 Params, Scenario, Tuner, beta0_for, combine, draw_base, fit_arms, label_truth,
                                 lambda2_max, latents, missing_intercept, one_fit, params_of, partition, population,
                                 realise, replicate, summarise, truth_criteria, tune_sigma)


@pytest.fixture(scope="module")
def tuning_base():
    return draw_base(np.random.default_rng(TUNING_POP_SEED), POP_PATIENTS)


def test_scenario_table():
    assert sorted(SCENARIOS) == list(range(1, 19))
    assert sum(s.gated for s in SCENARIOS.values()) == 16
    assert all(SCENARIOS[i].design == ("D" if i <= 9 else "F") for i in SCENARIOS)
    assert SCENARIOS[5].rho == 0.9 and SCENARIOS[5].dd_missing and SCENARIOS[5].instability == "m2"
    assert SCENARIOS[9].image_auroc == 0.93 and SCENARIOS[9].instability == "m3" and SCENARIOS[18].design == "F"
    assert SCENARIOS[1].target() == pytest.approx(0.0187) and SCENARIOS[15].target() == pytest.approx(0.022)
    assert SCENARIOS[17].target() == 0 and not SCENARIOS[17].gated
    assert SCENARIOS[1].taus == [0.0] and SCENARIOS[4].taus == pytest.approx([0.1 * k for k in range(13)])


@pytest.mark.parametrize("design", ["D", "F"])
def test_generator_marginals_on_tuning_population(design, tuning_base):
    d = DESIGNS[design]
    sc = Scenario(0, design, "boundary")
    l2 = lambda2_max(tuning_base, sc)
    assert l2 == pytest.approx({"D": 0.112, "F": 0.195}[design], abs=0.005)  # SAP feasibility figures
    lambda2 = 0.9 * l2
    sigma = tune_sigma(tuning_base, sc, lambda2)
    p = Params(lambda2, sigma, beta0=beta0_for(Scenario(0, design, "boundary", dd_missing=True)))
    c = realise(tuning_base, sc, p)
    assert c.y.mean() == pytest.approx(d["prevalence"], abs=0.005)
    assert auroc(c.X[:, 0], c.y) == pytest.approx(sc.image_auroc, abs=0.002)
    exp = {"m1": 0.33, "m3": 0.26, "m4": 0.34} if design == "D" else {"m1": 0.33, "m3": 0.882, "m4": 0.895}
    for col, k in ((1, "m1"), (3, "m3"), (4, "m4")):
        assert np.isnan(c.X[:, col]).mean() == pytest.approx(exp[k], abs=0.01)
    assert not np.isnan(c.X[:, 2]).any() and (c.X[:, 6] == 0).all()  # m2 never missing; its indicator slot is 0
    assert np.array_equal(np.isnan(c.X[:, 3]), c.X[:, 7] == 1)
    # m1, m3, m4 carry v with kappa 0.99; m2 carries nothing; x never sees v
    first = np.unique(c.patient, return_index=True)[1]
    v = tuning_base.v
    for col in (1, 3):
        ok = ~np.isnan(c.X[first, col])
        assert np.corrcoef(c.X[first, col][ok], v[ok])[0, 1] > (0.98 if design == "D" or col == 1 else 0.9)  # F: m3 only for g = 1
    ok = ~np.isnan(c.X[first, 4])
    if design == "D":
        assert abs(np.corrcoef(c.X[first, 4][ok], v[ok])[0, 1] - 0.79) < 0.03  # corr(1[N>0], N) = sqrt(2/pi)
    assert abs(np.corrcoef(c.X[first, 2], v)[0, 1]) < 0.01
    assert abs(np.corrcoef(c.X[:, 0], v[c.patient])[0, 1]) < 0.01
    if design == "F":  # m3/m4 present only among simulated diabetic patients g = 1[v > q]
        g = v > sim_s1.threshold(d["diabetic_share"])
        assert g.mean() == pytest.approx(0.159, abs=0.003)
        assert np.isnan(c.X[first, 3][~g]).all() and np.isnan(c.X[first, 3][g]).mean() == pytest.approx(0.26, abs=0.01)
    # disease-dependent missingness keeps the marginal rates; healthier (low u) patients miss more
    cd = realise(tuning_base, Scenario(0, design, "boundary", dd_missing=True), p)
    for col, k in ((3, "m3"), (4, "m4")):
        assert np.isnan(cd.X[:, col]).mean() == pytest.approx(exp[k], abs=0.01)
        miss = np.isnan(cd.X[first, col])
        assert tuning_base.u[miss].mean() < tuning_base.u[~miss].mean()
    n_img = np.bincount(c.patient)
    assert (n_img == 2).mean() == pytest.approx(0.91, abs=0.01) and set(n_img) == {1, 2}
    # label latent is exactly N(0, 1) whatever lambda: prevalence does not move with lambda
    assert latents(tuning_base, sc, 0.0)[1].mean() == pytest.approx(latents(tuning_base, sc, l2)[1].mean(), abs=0.004)
    # lambda above lambda2_max is infeasible at sigma = 0
    assert tune_sigma(tuning_base, sc, l2 + 0.02) is None


def test_missing_intercept_matches_rate():
    u = np.random.default_rng(TUNING_POP_SEED + 1).normal(size=400_000)
    for rate in (0.26, 0.34):
        assert expit(missing_intercept(rate) - MISSING_SLOPE * u).mean() == pytest.approx(rate, abs=0.003)


def test_partitions_disjoint_by_patient_and_stratified():
    rng = np.random.default_rng(5)
    c = realise(draw_base(rng, 1346), SCENARIOS[1], Params(0.1, 0.1))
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


def test_learners_and_population_delta(tuning_base):
    sc, p = SCENARIOS[1], Params(0.1, 0.11)
    pop = population(tuning_base, sc, p)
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
    assert 0.015 < direct < 0.03  # the v1.2 generator reaches the boundary region
    noisy = fit_arms(c, part, 0.3, np.random.default_rng(0), late=False)  # instability: 8 metadata slots only
    assert noisy.fusion[-1].coef_[0, 0] == fit.fusion[-1].coef_[0, 0]
    assert not np.allclose(noisy.fusion[-1].coef_[0, 1:], fit.fusion[-1].coef_[0, 1:])
    assert np.array_equal(noisy.image[-1].coef_, fit.image[-1].coef_)
    assert one_fit(sc, p, np.random.default_rng(1)).fusion[-1].coef_.shape == (1, 9)


def test_truth_accounting_combined_se_and_bounds():
    draws = [[0.0190, 0.0194, 0.0186], [0.0180, 0.0184, 0.0176], [0.0200, 0.0204, 0.0196]]
    c = combine(draws)
    t_r = np.array([0.019, 0.018, 0.020])
    assert c["T_r"] == pytest.approx(t_r.tolist()) and c["T_hat"] == pytest.approx(0.019)
    assert c["combined_se"] == pytest.approx(t_r.std(ddof=1) / np.sqrt(3))
    within = np.var([-0.0004, 0, 0.0004], ddof=1)  # the same within-population variance in every population
    assert c["training_draw_se"] == pytest.approx(np.sqrt(within / 9))
    assert c["reference_population_se"] == pytest.approx(np.sqrt(c["combined_se"] ** 2 - within / 9))
    assert c["n_draws_total"] == 9 and c["per_fit_sd"] == pytest.approx(np.sqrt(within))
    # t(0.975, 9) bound and the three criteria
    assert T_BOUND == pytest.approx(2.262, abs=0.0005)
    b = truth_criteria(SCENARIOS[1], 0.0190, 0.0003)
    assert b["upper_bound"] == pytest.approx(0.0190 + 2.2622 * 0.0003, abs=1e-6) and b["met"]
    assert b["clearance"] == pytest.approx(DELTA - b["upper_bound"])
    assert not truth_criteria(SCENARIOS[1], 0.0194, 0.0003)["met"]  # U = 0.02008 >= delta
    assert not truth_criteria(SCENARIOS[1], 0.0175, 0.0001)["met"]  # below delta - 0.002
    i = truth_criteria(SCENARIOS[6], 0.0220, 0.0003)
    assert i["lower_bound"] == pytest.approx(0.0220 - 2.2622 * 0.0003, abs=1e-6) and i["met"]
    assert not truth_criteria(SCENARIOS[6], 0.0205, 0.0003)["met"] and not truth_criteria(SCENARIOS[6], 0.0230, 0.0001)["met"]
    assert truth_criteria(SCENARIOS[8], 0.0006, 0.001)["met"] and not truth_criteria(SCENARIOS[8], -0.0008, 0.0001)["met"]


def _fake_tuner(sc, means, sds, monkeypatch):
    """Tuner whose draws return fixed means per (lambda2, tau) through a linear surrogate: mean = slope(tau) * lambda2."""
    tuner = Tuner.__new__(Tuner)
    tuner.sc, tuner.base, tuner.n_draws, tuner.i, tuner.beta0, tuner.lambda2_max = sc, None, 100, 0, None, 0.1

    def draws(p, n=None):
        tuner.i += 100
        rng = np.random.default_rng(1)
        return means(p) + sds(p) * rng.standard_normal(100) * 0  # exact mean, exact SD via std() patch below
    tuner.draws = draws
    monkeypatch.setattr(sim_s1, "tune_sigma", lambda base, sc, l2: 0.1)
    monkeypatch.setattr(sim_s1, "latents_x", lambda base, sc, l2, s: (np.array([0.0, 1.0]), np.array([0.0, 1.0])))
    return tuner


def test_fixed_search_rules(monkeypatch):
    # tau <= 0.5 reachable (mean rises to the target with lambda2), tau > 0.5 never reaches it
    sc = SCENARIOS[4]  # D, boundary, m2
    tuner = _fake_tuner(sc, lambda p: (0.5 if p.tau <= 0.5 else 0.05) * p.lambda2, lambda p: 0.0, monkeypatch)
    out = tuner.search()
    assert [g["reachable"] for g in out["grid"].values()] == [True] * 6 + [False] * 7
    assert out["selected"]["tau"] == 0.5 and out["candidates"] == [0.5, 0.4, 0.3, 0.2, 0.1, 0.0]  # M2: largest first
    assert abs(out["selected"]["mean"] - sc.target()) <= 0.0002 and out["selected"]["steps"] <= 20
    assert out["grid"]["0.6"]["steps"] == 20 and out["n_tuning_draws"] == 100 * sum(g["steps"] for g in out["grid"].values())
    # M3: smallest admissible tau with SD >= target first, then the rest in descending order
    sc9 = SCENARIOS[9]
    tuner = _fake_tuner(sc9, lambda p: 0.5 * p.lambda2 if p.tau <= 0.8 else 0.0, lambda p: 0.0, monkeypatch)
    sd_of = {0.0: 0.001, 0.1: 0.005, 0.2: 0.010, 0.3: 0.019, 0.4: 0.021, 0.5: 0.025, 0.6: 0.03, 0.7: 0.04, 0.8: 0.05}
    orig = tuner.draws

    def draws(p, n=None):
        d = orig(p, n)
        return d.mean() + sd_of.get(p.tau, 0.05) * np.random.default_rng(2).standard_normal(100) / np.std(np.random.default_rng(2).standard_normal(100), ddof=1)
    tuner.draws = draws
    out = tuner.search()
    assert out["selected"]["tau"] == 0.3 and out["candidates"][:2] == [0.3, 0.4] and out["candidates"][-1] == 0.0
    assert params_of(out, 1).tau == 0.4
    # a zero-target scenario with nothing reachable is flagged
    tuner = _fake_tuner(SCENARIOS[8], lambda p: 0.01 + p.lambda2, lambda p: 0.0, monkeypatch)
    out = tuner.search()
    assert not out["reachable"] and out["selected"] is None and out["candidates"] == []


def test_label_truth_rules():
    entry = {"candidates": [0.5, 0.4]}
    good = {"se_cap_reached": True, "criteria": {"met": True}, "per_fit_sd": 0.004, "combined_se": 0.0002}
    bad = {**good, "criteria": {"met": False}}
    assert label_truth(SCENARIOS[4], entry, {"attempts": {"0": good}})["status"] == "pass"
    assert label_truth(SCENARIOS[4], entry, {"attempts": {"0": bad}})["status"] == "retune"
    assert label_truth(SCENARIOS[4], entry, {"attempts": {"0": bad, "1": bad}})["status"] == "inconclusive"
    assert label_truth(SCENARIOS[1], {"candidates": [0.0]}, {"attempts": {"0": bad}})["status"] == "inconclusive"
    nocap = {**good, "se_cap_reached": False, "combined_se": 0.0004}
    assert "cap" in label_truth(SCENARIOS[4], entry, {"attempts": {"0": nocap}})["reasons"][0]
    m3 = label_truth(SCENARIOS[9], entry, {"attempts": {"0": {**good, "per_fit_sd": 0.013}}})
    assert m3["status"] == "pass" and m3["label"].startswith("instability, SD 0.0130") and "not reached" in m3["label"]
    assert label_truth(SCENARIOS[9], entry, {"attempts": {"0": {**good, "per_fit_sd": 0.008}}})["reasons"]  # below 0.009 floor
    assert label_truth(SCENARIOS[18], entry, {"attempts": {"0": {**good, "per_fit_sd": 0.006}}})["status"] == "pass"


def test_replicate_is_deterministic_and_summarised(tuning_base):
    sc, p = SCENARIOS[10], Params(0.17, 0.16)
    pop = population(tuning_base, sc, p)
    a = replicate(sc, p, pop, 900_001, n_boot=100)
    b = replicate(sc, p, pop, 900_001, n_boot=100)
    for arm in ("fusion", "late"):
        assert a["arms"][arm] == b["arms"][arm]
        assert a["arms"][arm]["a"][0] <= a["arms"][arm]["point"] <= a["arms"][arm]["a"][1]
    assert replicate(sc, p, pop, 900_002, n_boot=100)["arms"]["fusion"]["point"] != a["arms"]["fusion"]["point"]
    s = summarise(sc, [a, b], truth=0.02)
    assert s["n_replications"] == 2 and s["arms"]["fusion"]["exclusion_count"] in (0, 2)
    assert s["arms"]["fusion"]["clopper_pearson_upper"] > 0 and not s["gate_pass"]  # not 1,000 replications
    assert "b_coverage_vs_unconditional" in s["arms"]["fusion"]
