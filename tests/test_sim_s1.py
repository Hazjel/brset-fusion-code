"""Simulation gate S1 (SAP v1.3): generator, partitions, learners, two-stage search, confirmation loop, truth
accounting, gate, resume and worker-order independence. Synthetic only."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import pytest
from scipy.special import expit

from brset_fusion import sim_s1
from brset_fusion.inference import auroc
from brset_fusion.sim_s1 import (DELTA, DESIGNS, GATED, _stream, _dump, _load, stage_b, MISSING_SLOPE, N_REPLICATIONS, POP_PATIENTS, SCENARIOS,
                                 STAGE_B_CAP, T_BOUND, TUNING_POP_SEED, VALIDATION_SEED, Params, Scenario, Store,
                                 _rep_job, _run, active_params, beta0_for, candidate_order, combine, confirm_scenario,
                                 draw_base, estimate_truth, fit_arms, gate_overall, lambda2_max, latents,
                                 missing_intercept, one_fit, partition, population, realise, replicate, stage_a,
                                 stage_b_draws, summarise, truth_by_arm, truth_criteria, tune_sigma)


class _Interrupted(Exception):
    """Simulated interruption of a long run."""


@pytest.fixture(scope="module")
def tuning_base():
    return draw_base(np.random.default_rng(TUNING_POP_SEED), POP_PATIENTS)


# --- scenarios and generator -----------------------------------------------------------------------------------

def test_scenario_table():
    assert sorted(SCENARIOS) == list(range(1, 19)) and GATED == [s for s in range(1, 19) if s not in (8, 17)]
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
    first = np.unique(c.patient, return_index=True)[1]
    v = tuning_base.v
    for col in (1, 3):  # m1, m3 carry v with kappa 0.99 (F: m3 only for g = 1, a truncated range)
        ok = ~np.isnan(c.X[first, col])
        assert np.corrcoef(c.X[first, col][ok], v[ok])[0, 1] > (0.98 if design == "D" or col == 1 else 0.9)
    if design == "D":
        ok = ~np.isnan(c.X[first, 4])
        assert abs(np.corrcoef(c.X[first, 4][ok], v[ok])[0, 1] - 0.79) < 0.03  # corr(1[N>0], N) = sqrt(2/pi)
    assert abs(np.corrcoef(c.X[first, 2], v)[0, 1]) < 0.01 and abs(np.corrcoef(c.X[:, 0], v[c.patient])[0, 1]) < 0.01
    if design == "F":
        g = v > sim_s1.threshold(d["diabetic_share"])
        assert g.mean() == pytest.approx(0.159, abs=0.003)
        assert np.isnan(c.X[first, 3][~g]).all() and np.isnan(c.X[first, 3][g]).mean() == pytest.approx(0.26, abs=0.01)
    cd = realise(tuning_base, Scenario(0, design, "boundary", dd_missing=True), p)
    for col, k in ((3, "m3"), (4, "m4")):
        assert np.isnan(cd.X[:, col]).mean() == pytest.approx(exp[k], abs=0.01)
        miss = np.isnan(cd.X[first, col])
        assert tuning_base.u[miss].mean() < tuning_base.u[~miss].mean()
    n_img = np.bincount(c.patient)
    assert (n_img == 2).mean() == pytest.approx(0.91, abs=0.01) and set(n_img) == {1, 2}
    assert latents(tuning_base, sc, 0.0)[1].mean() == pytest.approx(latents(tuning_base, sc, l2)[1].mean(), abs=0.004)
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
    for r in range(5):
        assert np.array_equal((P[5 * r:5 * r + 5] == 3).sum(0), np.ones(1346))
    for part in parts:
        assert np.allclose(np.bincount(part, minlength=4) / 1346, [0.6, 0.1, 0.1, 0.2], atol=0.01)
        prev = [c.y_patient[part == k].mean() for k in range(4)]
        assert max(prev) - min(prev) < 0.02
        assert (np.bincount(c.patient, part[c.patient]) / np.bincount(c.patient) == part).all()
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
    for arm in ("image", "fusion", "late"):
        assert np.allclose(fit.score(arm, c.X), fit._pipeline_score(arm, c.X), atol=1e-9)
    direct = auroc(fit.score("fusion", pop.cohort.X), pop.cohort.y) - auroc(fit.score("image", pop.cohort.X), pop.cohort.y)
    assert pop.delta(fit, "fusion") == pytest.approx(direct, abs=1e-12) and 0.015 < direct < 0.03
    noisy = fit_arms(c, part, 0.3, np.random.default_rng(0), late=False)
    assert noisy.fusion[-1].coef_[0, 0] == fit.fusion[-1].coef_[0, 0]
    assert not np.allclose(noisy.fusion[-1].coef_[0, 1:], fit.fusion[-1].coef_[0, 1:])
    assert np.array_equal(noisy.image[-1].coef_, fit.image[-1].coef_)
    assert one_fit(sc, p, np.random.default_rng(1)).fusion[-1].coef_.shape == (1, 9)


# --- truth accounting --------------------------------------------------------------------------------------------

def test_truth_accounting_combined_se_and_bounds():
    draws = [[0.0190, 0.0194, 0.0186], [0.0180, 0.0184, 0.0176], [0.0200, 0.0204, 0.0196]]
    c = combine(draws)
    t_r = np.array([0.019, 0.018, 0.020])
    assert c["T_r"] == pytest.approx(t_r.tolist()) and c["T_hat"] == pytest.approx(0.019)
    assert c["combined_se"] == pytest.approx(t_r.std(ddof=1) / np.sqrt(3))
    within = np.var([-0.0004, 0, 0.0004], ddof=1)
    assert c["training_draw_se"] == pytest.approx(np.sqrt(within / 9))
    assert c["reference_population_se"] == pytest.approx(np.sqrt(c["combined_se"] ** 2 - within / 9))
    assert c["n_draws_total"] == 9 and c["per_fit_sd"] == pytest.approx(np.sqrt(within))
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


# --- fixed search: Stage A, n_B, Stage B and the confirmation loop (fake evaluators) ---------------------------------

def test_stage_b_draw_count():
    assert stage_b_draws(0.0003) == 400 and stage_b_draws(0.0029) == 400 and stage_b_draws(0.0031) == 428
    assert stage_b_draws(0.026) == 30045 and stage_b_draws(0.030) == 40000 == STAGE_B_CAP
    assert stage_b_draws(0.0301) is None  # over the cap: not placeable before any draw


def _fake_stage_a(sc, slope_of, sd_of, monkeypatch, store=None, counter=None):
    """Stage A with mean = slope(tau) * lambda2 (+ a fixed spread giving the wanted SD) and lambda2_max = 0.1."""
    monkeypatch.setattr(sim_s1, "lambda2_max", lambda base, sc, tol=0.0005: 0.1)
    monkeypatch.setattr(sim_s1, "tune_sigma", lambda base, sc, l2, tol=0.001: 0.1)
    spread = np.linspace(-1, 1, 400) / np.std(np.linspace(-1, 1, 400), ddof=1)

    def draws(p):
        if counter is not None:
            counter.append(p.lambda2)
        return (slope_of(p.tau) * p.lambda2 + sd_of(p.tau) * spread).tolist()
    return stage_a(sc, None, store or Store(None), draws)


def test_stage_a_rules(monkeypatch):
    sc = SCENARIOS[4]  # D, boundary, m2: tau <= 0.5 reachable, above never
    a = _fake_stage_a(sc, lambda tau: 0.5 if tau <= 0.5 else 1e6, lambda tau: 0.002 + tau / 100, monkeypatch)
    assert [g["admissible"] for g in a["grid"].values()] == [True] * 6 + [False] * 7
    assert a["candidates"] == [0.5, 0.4, 0.3, 0.2, 0.1, 0.0]  # M2: largest admissible first, the rest descending
    g = a["grid"]["0.5"]
    assert abs(g["mean"] - sc.target()) <= 0.0005 and g["steps"] <= 20 and g["sd"] == pytest.approx(0.007)
    assert a["grid"]["0.6"]["steps"] == 20 and "lambda2" not in a["grid"]["0.6"]
    assert a["n_stage_a_draws"] == 400 * sum(g["steps"] for g in a["grid"].values())
    # M3 order: admissible tau with SD_A >= target ascending, then the rest descending
    sc9 = SCENARIOS[9]
    a = _fake_stage_a(sc9, lambda tau: 0.5 if tau <= 0.8 else 1e6, lambda tau: {0.3: 0.019, 0.4: 0.021, 0.5: 0.025}.get(tau, 0.005), monkeypatch)
    assert a["candidates"][:3] == [0.3, 0.4, 0.5] and a["candidates"][3:] == [0.8, 0.7, 0.6, 0.2, 0.1, 0.0]
    assert candidate_order(sc9, {k: {**g, "sd": 0.001} for k, g in a["grid"].items()}) == [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    # nothing reachable -> no candidates
    a = _fake_stage_a(SCENARIOS[8], lambda tau: 1e6, lambda tau: 0.001, monkeypatch)
    assert a["candidates"] == [] and not a["grid"]["0.0"]["admissible"]


def test_stage_a_common_random_numbers_and_resume(monkeypatch, tmp_path):
    sc = SCENARIOS[4]
    calls = []
    a = _fake_stage_a(sc, lambda tau: 0.5, lambda tau: 0.002, monkeypatch, Store(tmp_path / "a.jsonl"), calls)
    n_calls = len(calls)
    # interrupted run: the fake raises after 5 fresh evaluations; the resumed run reuses every stored step
    calls2 = []
    monkeypatch.setattr(sim_s1, "lambda2_max", lambda base, sc, tol=0.0005: 0.1)
    monkeypatch.setattr(sim_s1, "tune_sigma", lambda base, sc, l2, tol=0.001: 0.1)
    spread = np.linspace(-1, 1, 400) / np.std(np.linspace(-1, 1, 400), ddof=1)

    interrupt = [True]

    def draws(p):
        if interrupt[0] and len(calls2) == 5:
            interrupt[0] = False
            raise _Interrupted
        calls2.append(p.lambda2)
        return (0.5 * p.lambda2 + 0.002 * spread).tolist()
    with pytest.raises(_Interrupted):
        stage_a(sc, None, Store(tmp_path / "b.jsonl"), draws)
    resumed = stage_a(sc, None, Store(tmp_path / "b.jsonl"), draws)
    assert resumed == a and len(calls2) == n_calls  # identical result, no unit computed twice
    # the same seeds for every step and tau would make a per-draw record identical across tau at equal lambda2
    assert calls[0] == 0.05 and all(abs(c - 0.05) < 0.1 for c in calls)


def _fake_entry(sd_a, lambda2_max=0.1, taus=(0.5, 0.4, 0.3, 0.2, 0.1)):
    grid = {str(t): {"tau": t, "admissible": True, "lambda2": 0.05, "sigma": 0.1, "mean": 0.0187, "sd": sd_a(t), "steps": 3} for t in taus}
    return {"scenario": 4, "design": "D", "lambda2_max": lambda2_max, "beta0": None, "grid": grid, "candidates": list(taus)}


def _fake_confirm(sc, entry, monkeypatch, slope=lambda tau: 0.374, truth_mean=lambda tau: 0.0187, late_mean=lambda tau: 0.015,
                  pop_spread=1e-6, store=None, blocks_hook=None):
    """confirm_scenario with fake Stage-B draws (mean = slope * lambda2, SD from spec) and fake truth blocks."""
    monkeypatch.setattr(sim_s1, "tune_sigma", lambda base, sc, l2, tol=0.001: 0.1)

    def many(p, specs):
        return [[slope(p.tau) * p.lambda2 + (0.001 if i % 2 else -0.001) for i in range(n)] for _, n in specs]

    def blocks(p, attempt, specs):
        if blocks_hook:
            blocks_hook(p, attempt, specs)
        return [[[truth_mean(p.tau) + pop_spread * r, late_mean(p.tau) + pop_spread * r] for _ in range(j0, j1)] for r, j0, j1 in specs]
    return confirm_scenario(sc, entry, None, store or Store(None), many, blocks)


def test_confirmation_loop_pass_and_scenario_13_retune(monkeypatch):
    sc = SCENARIOS[4]
    out = _fake_confirm(sc, _fake_entry(lambda t: 0.0029), monkeypatch)
    assert out["final"]["status"] == "pass" and out["final"]["active_candidate"] == 0 and out["final"]["active_attempt"] == 0
    c = out["candidates"][0]
    assert c["stage_b"]["placeable"] and c["stage_b"]["n_b"] == 400 and abs(c["stage_b"]["mean"] - sc.target()) <= 0.0001
    assert c["stage_b"]["steps"] <= 16 and c["truth"]["criteria"]["met"] and c["outcome"] == "pass"
    assert c["truth"]["arms"]["late"]["T_hat"] == pytest.approx(0.015 + 1e-6 * 4.5)  # the late-like arm has its own truth
    assert c["truth"]["reference_population_seeds"] == [49_200 + r for r in range(10)]
    act = active_params(out)
    assert act is not None and act[0].tau == 0.5 and act[0].lambda2 == c["stage_b"]["lambda2"] and act[1] == 0
    assert truth_by_arm(out) == {"fusion": c["truth"]["arms"]["fusion"]["T_hat"], "late": c["truth"]["arms"]["late"]["T_hat"]}
    # scenario-13 case: the first candidate fails truth, the retune passes -> the active candidate is the retune
    out = _fake_confirm(sc, _fake_entry(lambda t: 0.0029), monkeypatch, truth_mean=lambda tau: 0.0179 if tau == 0.5 else 0.0187)
    assert [c["outcome"] for c in out["candidates"]] == ["truth_fail", "pass"]
    assert out["candidates"][1]["truth"]["attempt"] == 1 and out["candidates"][1]["truth"]["reference_population_seeds"][0] == 49_300
    assert out["final"] == {**out["final"], "status": "pass", "active_candidate": 1, "active_attempt": 1, "truth_attempts": 2}
    p, attempt = active_params(out)
    assert p.tau == 0.4 and attempt == 1 and out["counters"] == {"not_placeable": 0, "truth_failures": 1}
    assert truth_by_arm(out)["fusion"] == out["candidates"][1]["truth"]["arms"]["fusion"]["T_hat"]


def test_confirmation_loop_counters_and_inconclusive(monkeypatch):
    sc = SCENARIOS[4]
    # two truth failures -> inconclusive, exactly two truth attempts, no active candidate
    out = _fake_confirm(sc, _fake_entry(lambda t: 0.0029), monkeypatch, truth_mean=lambda tau: 0.0179)
    assert out["final"]["status"] == "inconclusive" and out["final"]["reasons"] == ["second truth failure"]
    assert len(out["candidates"]) == 2 and out["final"]["truth_attempts"] == 2 and active_params(out) is None
    # a single-candidate scenario that fails truth: no further candidate
    out = _fake_confirm(SCENARIOS[1], _fake_entry(lambda t: 0.0003, taus=(0.0,)), monkeypatch, truth_mean=lambda tau: 0.0179)
    assert out["final"]["status"] == "inconclusive" and "no further candidate" in out["final"]["reasons"][0]
    # not placeable (n_B over the cap) does not use the retune; three of them end the search
    out = _fake_confirm(sc, _fake_entry(lambda t: 0.031 if t >= 0.4 else 0.0029), monkeypatch)
    assert [c["outcome"] for c in out["candidates"]] == ["not_placeable", "not_placeable", "pass"]
    assert out["final"]["active_candidate"] == 2 and out["final"]["active_attempt"] == 0 and out["counters"]["not_placeable"] == 2
    out = _fake_confirm(sc, _fake_entry(lambda t: 0.031), monkeypatch)
    assert out["final"]["status"] == "inconclusive" and "3 not-placeable" in out["final"]["reasons"][0] and len(out["candidates"]) == 3
    # not placeable because 16 Stage-B steps do not reach the tolerance; counters are cumulative: np, fail, np, fail -> 4 candidates
    out = _fake_confirm(sc, _fake_entry(lambda t: 0.0029), monkeypatch, slope=lambda tau: 1e6 if tau in (0.5, 0.3) else 0.374,
                        truth_mean=lambda tau: 0.0179)
    assert [c["outcome"] for c in out["candidates"]] == ["not_placeable", "truth_fail", "not_placeable", "truth_fail"]
    assert out["candidates"][0]["stage_b"]["steps"] == 16 and "16 Stage-B steps" in out["candidates"][0]["stage_b"]["reason"]
    assert out["final"]["status"] == "inconclusive" and out["counters"] == {"not_placeable": 2, "truth_failures": 2}
    # SE cap not reached at the full budget -> inconclusive at once, no retune
    out = _fake_confirm(sc, _fake_entry(lambda t: 0.0029), monkeypatch, pop_spread=0.001)
    assert out["final"]["status"] == "inconclusive" and "cap" in out["final"]["reasons"][0] and len(out["candidates"]) == 1
    assert out["candidates"][0]["truth"]["arms"]["fusion"]["n_draws_total"] == 20_000  # 2,000 per population
    # no admissible candidate
    out = _fake_confirm(sc, {**_fake_entry(lambda t: 0.0029), "candidates": []}, monkeypatch)
    assert out["final"]["status"] == "inconclusive" and out["final"]["reasons"] == ["no admissible candidate"]
    # M3 floor: criteria met but truth-stream per-fit SD below the run-matched phase-1 SD -> inconclusive, labelled
    e = {**_fake_entry(lambda t: 0.0029, taus=(1.0,)), "scenario": 9, "candidates": [1.0]}
    out = _fake_confirm(SCENARIOS[9], e, monkeypatch)
    assert out["final"]["status"] == "inconclusive" and "below the run-matched" in out["final"]["reasons"][0]
    assert out["final"]["label"].startswith("instability, SD")


def test_truth_blocks_stop_at_cap_and_resume(monkeypatch, tmp_path):
    sc, p = SCENARIOS[4], Params(0.05, 0.1, 0.5)
    calls = []

    def blocks(p, attempt, specs):
        calls.append(specs[0][1])
        return [[[0.0187 + 1e-4 * r + 1e-5 * (j % 3), 0.015] for j in range(j0, j1)] for r, j0, j1 in specs]
    t = estimate_truth(sc, p, 0, Store(tmp_path / "t.jsonl"), blocks)
    assert t["se_cap_reached"] and t["arms"]["fusion"]["n_draws_per_population"] == [40] * 10 and calls == [0]
    # a larger population spread needs more blocks; interrupt after two blocks, resume, compare with uninterrupted
    def wide(p, attempt, specs):
        calls.append(specs[0][1])
        return [[[0.0187 + 1.2e-3 * r / (1 + specs[0][1] / 80), 0.015] for _ in range(j0, j1)] for r, j0, j1 in specs]
    full = estimate_truth(sc, p, 0, Store(None), wide)
    n_full = len(calls) - 1
    calls.clear()

    interrupt = [True]

    def wide_interrupted(p, attempt, specs):
        if interrupt[0] and len(calls) == 2:
            interrupt[0] = False
            raise _Interrupted
        return wide(p, attempt, specs)
    with pytest.raises(_Interrupted):
        estimate_truth(sc, p, 0, Store(tmp_path / "w.jsonl"), wide_interrupted)
    resumed = estimate_truth(sc, p, 0, Store(tmp_path / "w.jsonl"), wide)
    assert resumed == full and len(calls) == n_full and full["arms"]["fusion"]["n_draws_total"] > 400


# --- gate, truth by arm, active candidate routing, worker order, run resume ------------------------------------------

def _fake_reps(n, x, cond=0.0187, late_cond=0.015):
    reps = []
    for i in range(n):
        excl = i < x
        reps.append({"seed": VALIDATION_SEED * 4 + i + 1, "arms": {
            "fusion": {"point": 0.019, "a": [0.010, 0.0199 if excl else 0.028], "b": [0.005, 0.0199 if excl else 0.03],
                       "n_skipped": 0, "flagged": False, "h1_supported": excl, "gain_shown": False, "higher": True, "lower": False,
                       "conditional_truth": cond, "fit_sd": 0.0003},
            "late": {"point": 0.016, "a": [0.010, 0.022], "b": [0.005, 0.0157 + 0.0001 * ((i % 5) - 1)],
                     "n_skipped": 0, "flagged": False, "h1_supported": False, "gain_shown": False, "higher": True, "lower": False,
                     "conditional_truth": late_cond, "fit_sd": 0.0003}}})
    return reps


def test_gate_at_1000_replications_and_overall():
    sc = SCENARIOS[4]
    truth = {"fusion": 0.0187, "late": 0.0157}
    s16 = summarise(sc, _fake_reps(1000, 16), truth, confirmed=True)
    s17 = summarise(sc, _fake_reps(1000, 17), truth, confirmed=True)
    assert s16["arms"]["fusion"]["exclusion_count"] == 16 and s16["scenario_pass"]
    assert s17["arms"]["fusion"]["exclusion_count"] == 17 and not s17["scenario_pass"]
    assert not summarise(sc, _fake_reps(1000, 16), truth, confirmed=False)["scenario_pass"]  # no confirmed truth
    assert not summarise(sc, _fake_reps(999, 16), truth, confirmed=True)["scenario_pass"]  # frozen count
    assert not summarise(SCENARIOS[8], _fake_reps(1000, 0), truth, confirmed=True)["scenario_pass"]  # descriptive
    b = summarise(sc, _fake_reps(10, 0), truth, confirmed=True, gate_eligible=False)
    assert "scenario_pass" not in b and b["gate_evidence"] is False
    # each arm against its own unconditional truth; unavailable without a confirmed truth
    assert s16["arms"]["late"]["unconditional_truth"] == 0.0157 and s16["arms"]["fusion"]["unconditional_truth"] == 0.0187
    assert s16["arms"]["late"]["b_coverage_vs_unconditional"] == pytest.approx(0.8)  # upper 0.0160 misses 0.0157 in 1 of 5
    assert s16["arms"]["fusion"]["b_coverage_vs_unconditional"] == 1.0
    assert summarise(sc, _fake_reps(10, 0), None, confirmed=False)["arms"]["late"]["b_coverage_vs_unconditional"] == "unavailable"
    # overall gate over all 16 gated scenarios
    good = {str(s): {"final": {"status": "pass", "active": asdict(Params(0.05, 0.1)), "active_attempt": 0, "active_candidate": 0}} for s in SCENARIOS}
    runs = {s: summarise(SCENARIOS[s], _fake_reps(1000, 16), truth, True) for s in GATED}
    assert gate_overall(runs, good)["status"] == "pass"
    assert gate_overall({s: r for s, r in runs.items() if s != 7}, good)["status"] == "incomplete"
    assert gate_overall({**runs, 7: summarise(SCENARIOS[7], _fake_reps(999, 0), truth, True)}, good)["status"] == "incomplete"
    assert gate_overall({**runs, 7: summarise(SCENARIOS[7], _fake_reps(1000, 17), truth, True)}, good)["status"] == "fail"
    bad9 = {**good, "9": {"final": {"status": "inconclusive", "active": None}}}
    assert gate_overall(runs, bad9)["status"] == "inconclusive" and gate_overall(runs, bad9)["gated_scenarios"]["9"] == "inconclusive"
    assert gate_overall({**runs, 7: summarise(SCENARIOS[7], _fake_reps(1000, 17), truth, True)}, bad9)["status"] == "inconclusive"
    assert gate_overall(runs, {k: v for k, v in good.items() if k != "9"})["status"] == "inconclusive"  # missing truth
    # N1: the descriptive scenarios 8 and 17 need confirmed truth too, although they carry no exclusion gate
    for s in ("8", "17"):
        missing = gate_overall(runs, {k: v for k, v in good.items() if k != s})
        inconclusive = gate_overall(runs, {**good, s: {"final": {"status": "inconclusive", "active": None}}})
        assert missing["status"] == inconclusive["status"] == "inconclusive"
        assert missing["scenarios_without_confirmed_truth"] == [int(s)] and not inconclusive["truth_confirmed"][s]
        assert all(v == "pass" for v in inconclusive["gated_scenarios"].values())  # the 16 gated results are untouched
    assert gate_overall(runs, good)["scenarios_without_confirmed_truth"] == [] and len(gate_overall(runs, good)["truth_confirmed"]) == 18
    assert active_params({}) is None and active_params({"final": {"status": "pass", "active": None}}) is None


def _probe(sc, p, seed):
    return {"seed": seed, "params": asdict(p), "process": multiprocessing.current_process().name}


def test_rep_job_uses_confirmed_candidate_and_formula_seed():
    entry = {"final": {"status": "pass", "active": asdict(Params(0.1852, 0.1117, 0.4)), "active_attempt": 1, "active_candidate": 1}}
    p, attempt = active_params(entry)
    index, rep = _rep_job(13, asdict(p), attempt, 7, rep_fn=_probe)
    assert index == 13 and rep["seed"] == 100_000 * 13 + 7 and rep["params"]["tau"] == 0.4 and rep["params"]["lambda2"] == 0.1852
    with ThreadPoolExecutor(2) as ex:
        res = _run(ex, {"13": entry}, 13, range(1, 6), rep_fn=_probe)
    assert [r["seed"] for r in res] == [1_300_001 + i for i in range(5)] and all(r["params"]["tau"] == 0.4 for r in res)
    with pytest.raises(ValueError), ThreadPoolExecutor(1) as ex:
        _run(ex, {"9": {"final": {"status": "inconclusive", "active": None}}}, 9, range(1, 3), rep_fn=_probe)


def test_replication_seed_independent_of_worker_order():
    entry = {"final": {"status": "pass", "active": asdict(Params(0.05, 0.1)), "active_attempt": 0, "active_candidate": 0}}
    truth = {"4": entry}
    with ProcessPoolExecutor(1, initializer=sim_s1._init) as ex:
        one = _run(ex, truth, 4, range(1, 13), rep_fn=_probe)
    with ProcessPoolExecutor(4, initializer=sim_s1._init) as ex:
        four = _run(ex, truth, 4, range(1, 13), rep_fn=_probe)
        reversed_order = _run(ex, truth, 4, range(12, 0, -1), rep_fn=_probe)
    assert len({r["process"] for r in four}) > 1  # the work really was spread over several processes
    assert [r["seed"] for r in one] == [r["seed"] for r in four] == [VALIDATION_SEED * 4 + i for i in range(1, 13)]
    assert [r["seed"] for r in reversed_order] == [r["seed"] for r in one][::-1]


def test_run_resume_reuses_completed_replications(tmp_path):
    entry = {"final": {"status": "pass", "active": asdict(Params(0.05, 0.1)), "active_attempt": 0, "active_candidate": 0}}
    truth = {"4": entry}
    with ThreadPoolExecutor(2) as ex:
        full = _run(ex, truth, 4, range(1, 9), Store(tmp_path / "full.jsonl"), rep_fn=_probe)
        partial = Store(tmp_path / "part.jsonl")
        _run(ex, truth, 4, range(1, 4), partial, rep_fn=_probe)  # "interrupted" after 3 replications
        assert sorted(partial.data) == ["R|1", "R|2", "R|3"]
        resumed = _run(ex, truth, 4, range(1, 9), Store(tmp_path / "part.jsonl"), rep_fn=_probe)
    assert [r["seed"] for r in resumed] == [r["seed"] for r in full] and len(Store(tmp_path / "part.jsonl").data) == 8


def test_cli_has_no_attempt_knob():
    with pytest.raises(SystemExit):
        sim_s1.main(["truth", "--attempt", "1"])
    with pytest.raises(SystemExit):
        sim_s1.main(["truth", "--attempt", "0"])


def test_replicate_is_deterministic_and_summarised(tuning_base):
    sc, p = SCENARIOS[10], Params(0.17, 0.16)
    pop = population(tuning_base, sc, p)
    a = replicate(sc, p, pop, 900_001, n_boot=100)
    b = replicate(sc, p, pop, 900_001, n_boot=100)
    for arm in ("fusion", "late"):
        assert a["arms"][arm] == b["arms"][arm]
        assert a["arms"][arm]["a"][0] <= a["arms"][arm]["point"] <= a["arms"][arm]["a"][1]
    assert replicate(sc, p, pop, 900_002, n_boot=100)["arms"]["fusion"]["point"] != a["arms"]["fusion"]["point"]
    assert "timing" not in a
    s = summarise(sc, [a, b], {"fusion": 0.0187, "late": 0.016}, confirmed=True)
    assert s["n_replications"] == 2 and s["arms"]["fusion"]["exclusion_count"] in (0, 2) and not s["scenario_pass"]


# --- round-2 findings: persistence, streaming, counters, reference attempt ------------------------------------------

def test_store_recovers_truncated_final_record_only(tmp_path):
    good = Store(tmp_path / "ok.jsonl")
    good.put("A|0.0|0.05", [1.0, 2.0])
    good.put("A|0.0|0.025", [3.0, 4.0])
    raw = (tmp_path / "ok.jsonl").read_bytes()
    # interrupted final append: a truncated last record is dropped, the complete ones are kept and the file cut back
    cut = tmp_path / "cut.jsonl"
    cut.write_bytes(raw + b'{"key": "A|0.0|0.0375", "value": [5.0, 6')
    st = Store(cut)
    assert st.data == good.data and cut.read_bytes() == raw
    st.put("A|0.0|0.0375", [5.0, 6.0])  # appending after recovery yields a clean file
    assert Store(cut).data == {**good.data, "A|0.0|0.0375": [5.0, 6.0]}
    # a complete last record without its newline is treated the same way (recomputed, never corrupted)
    nonl = tmp_path / "nonl.jsonl"
    nonl.write_bytes(raw.rstrip(b"\n"))
    assert Store(nonl).data == {"A|0.0|0.05": [1.0, 2.0]} and nonl.read_bytes() == raw.splitlines(keepends=True)[0]
    # interior corruption is an error, not silently skipped
    bad = tmp_path / "bad.jsonl"
    lines = raw.splitlines(keepends=True)
    bad.write_bytes(lines[0][:-10] + b"\n" + lines[1])
    with pytest.raises(ValueError, match="damaged record on line 1"):
        Store(bad)
    assert Store(tmp_path / "absent.jsonl").data == {}


def test_dump_is_atomic_under_interrupted_write(tmp_path, monkeypatch):
    path = tmp_path / "truth.json"
    _dump(path, {"a": 1})
    before = path.read_bytes()

    def boom(src, dst):
        raise OSError("interrupted")
    monkeypatch.setattr(sim_s1.os, "replace", boom)
    with pytest.raises(OSError):
        _dump(path, {"a": 2, "big": list(range(1000))})
    assert path.read_bytes() == before and _load(path) == {"a": 1} and not path.with_name("truth.json.tmp").exists()
    monkeypatch.undo()
    _dump(path, {"a": 2})
    assert _load(path) == {"a": 2} and not list(tmp_path.glob("*.tmp"))


def test_stage_b_streams_chunks_to_store_through_production_path(monkeypatch, tmp_path):
    """Interrupt after two completed 400-draw chunks on the production collection path; resume computes the rest."""
    monkeypatch.setattr(sim_s1, "tune_sigma", lambda base, sc, l2, tol=0.001: 0.1)
    sc, calls = SCENARIOS[4], []
    cand = {"tau": 0.4, "lambda2": 0.05, "sigma": 0.1, "mean": 0.0187, "sd": 0.0045}  # n_B = 900 -> 3 chunks
    assert stage_b_draws(cand["sd"]) == 900

    def chunk(seed0, n, l2):
        calls.append(seed0)
        if len(calls) == 3 and interrupt[0]:
            interrupt[0] = False
            raise _Interrupted
        return ([0.374 * l2 + 0.001 * (1 if i % 2 else -1) for i in range(n)], {"cpu_s": 0.0})

    def many(p, specs):  # the same generator pattern as cmd_truth: ex.map over chunks, streamed by _stream
        with ThreadPoolExecutor(1) as ex:
            yield from _stream(ex.map(lambda spec: chunk(spec[0], spec[1], p.lambda2), specs), {"cpu_s": 0.0})
    interrupt = [True]
    store = Store(tmp_path / "b.jsonl")
    with pytest.raises(_Interrupted):
        stage_b(sc, None, cand, 0, 0.1, None, store, many)
    assert sorted(store.data) == ["B|0|0.05|0", "B|0|0.05|1"]  # the two completed chunks of the first step are on disk
    n_before = len(calls)
    out = stage_b(sc, None, cand, 0, 0.1, None, Store(tmp_path / "b.jsonl"), many)
    assert out["placeable"] and out["n_b"] == 900
    assert calls[n_before] == sim_s1.STAGE_B_SEED + sim_s1.SCENARIO_STRIDE * 4 + 800  # resume starts at chunk 2 of step 1
    uninterrupted = stage_b(sc, None, cand, 0, 0.1, None, Store(None), many)
    assert out == uninterrupted and len(calls) == n_before + 3 * out["steps"] - 2 + 3 * uninterrupted["steps"]
    # deterministic spec/result association: chunk c of lambda2 l2 is stored under its own key with its own seeds
    assert set(k.split("|")[3] for k in Store(tmp_path / "b.jsonl").data if k.startswith("B|0|0.05|")) == {"0", "1", "2"}


def test_truth_attempt_count_on_se_budget_exhaustion(monkeypatch):
    sc = SCENARIOS[4]
    out = _fake_confirm(sc, _fake_entry(lambda t: 0.0029), monkeypatch, pop_spread=0.001)
    assert out["final"]["status"] == "inconclusive" and "cap" in out["final"]["reasons"][0]
    assert out["final"]["truth_attempts"] == 1 and out["final"]["active"] is None  # one truth calculation was run
    # the retune exhausts the budget: two calculations invoked, none active
    state = {"n": 0}

    def hook(p, attempt, specs):
        state["n"] = attempt
    spread = lambda: 0.001 if state["n"] == 1 else 1e-6  # noqa: E731
    monkeypatch.setattr(sim_s1, "tune_sigma", lambda base, sc, l2, tol=0.001: 0.1)

    def many(p, specs):
        return [[0.374 * p.lambda2 + (0.001 if i % 2 else -0.001) for i in range(n)] for _, n in specs]

    def blocks(p, attempt, specs):
        hook(p, attempt, specs)
        mean = 0.0179 if p.tau == 0.5 else 0.0187
        return [[[mean + spread() * r, 0.015 + spread() * r] for _ in range(j0, j1)] for r, j0, j1 in specs]
    out = confirm_scenario(sc, _fake_entry(lambda t: 0.0029), None, Store(None), many, blocks)
    assert [c["outcome"] for c in out["candidates"]] == ["truth_fail", "se_cap_not_reached"]
    assert out["final"]["truth_attempts"] == 2 and out["final"]["status"] == "inconclusive" and out["final"]["active"] is None
    assert out["counters"] == {"not_placeable": 0, "truth_failures": 1}


def test_rep_job_uses_confirming_reference_attempt(monkeypatch):
    seen = {}
    monkeypatch.setattr(sim_s1, "_ref_pop", lambda sc, p, r, attempt: seen.setdefault("ref", (sc.index, r, attempt)) and None)
    monkeypatch.setattr(sim_s1, "replicate", lambda sc, p, pop, seed: {"seed": seed, "arms": {}})
    p = Params(0.2381, 0.4647, 0.5)
    index, rep = _rep_job(18, asdict(p), 1, 1)  # scenario 18 was confirmed on its retune (attempt 1)
    assert index == 18 and rep["seed"] == 1_800_001 and seen["ref"] == (18, 0, 1) and "timing" in rep
    seen.clear()
    _rep_job(4, asdict(p), 0, 3)
    assert seen["ref"] == (4, 0, 0)


def test_run_resume_does_not_recompute_completed_replications(tmp_path):
    entry = {"final": {"status": "pass", "active": asdict(Params(0.05, 0.1)), "active_attempt": 0, "active_candidate": 0}}
    truth = {"4": entry}
    store = Store(tmp_path / "r.jsonl")
    with ThreadPoolExecutor(2) as ex:
        _run(ex, truth, 4, range(1, 3), store, rep_fn=_counting_probe)
        _COUNTS.clear()
        res = _run(ex, truth, 4, range(1, 4), Store(tmp_path / "r.jsonl"), rep_fn=_counting_probe)
    assert sorted(_COUNTS) == [VALIDATION_SEED * 4 + 3]  # only the outstanding replication was evaluated
    assert [r["seed"] for r in res] == [VALIDATION_SEED * 4 + i for i in (1, 2, 3)]
    keys = [json.loads(line)["key"] for line in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert keys == ["R|1", "R|2", "R|3"]  # each completed unit is persisted exactly once


_COUNTS = []


def _counting_probe(sc, p, seed):
    _COUNTS.append(seed)
    return {"seed": seed, "params": asdict(p)}
