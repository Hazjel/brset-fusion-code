"""Simulation gate S1 of the phase-2 SAP v1.2 (docs/analysis-plan-phase2.md, section 7). Synthetic data only, CPU.

    python -m brset_fusion.sim_s1 tune       # fixed lambda/sigma/tau search per scenario (M1-M3) -> sim/s1/params.json
    python -m brset_fusion.sim_s1 truth      # truth on 10 reference populations, criteria, M4 -> sim/s1/truth.json
    python -m brset_fusion.sim_s1 benchmark  # 10 replications of scenarios 1 and 10, CPU time -> sim/s1/benchmark.json
    python -m brset_fusion.sim_s1 run        # gate replications (S1b) -> sim/s1/run/

Seed streams (section 7): tuning draws 10,000,000 + 100,000 s + i (scenario s, i counting across all tuning steps),
evaluated on the tuning population (seed 19,999); truth draw j for reference population r: 20,000 + 10 j + r on
population r (seed 39,000 + r), retune 25,000 + 10 j + r on 39,100 + r; validation replication i of scenario s:
100,000 s + i, split by `Generator.spawn` into data, partitions, fits and bootstrap. Each process computes its own
draws from these seeds, so results do not depend on worker order.

Implementation choices confirmed in SAP v1.2 (section 7, "Engineer ML's implementation choices"): all LR inputs are
standardised on train; the instability noise perturbs all 8 standardised metadata slots (4 values + 4 indicator
slots, the m2 slot being a zero column); the effect knob lambda targets the window centre. The M3 candidate order is
the admissible tau with tuning SD >= target in ascending order, then the remaining admissible tau in descending
order (so "if none, the largest admissible tau" is first). Timings are written to sim/s1/timing.json so that
params.json and truth.json are reproducible byte for byte."""
import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import NormalDist

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .inference import Fold, auroc, clopper_pearson_upper, corrected_cv_t, fold_deltas, h1_supported, paired_patient_bootstrap

DELTA = 0.02  # D1
DESIGNS = {"D": dict(n_patients=1346, repeats=5, prevalence=0.23, mcar={"m1": 0.33, "m3": 0.26, "m4": 0.34},
                     diabetic_share=None, sd_target=0.019, sd_floor=0.009),
           "F": dict(n_patients=8524, repeats=1, prevalence=0.057, mcar={"m1": 0.33, "m3": 0.26, "m4": 0.34},
                     diabetic_share=0.159, sd_target=0.009, sd_floor=0.005)}
FOLDS = 5
P_TWO_IMAGES = 0.91
RHO_BASE, RHO_STRESS = 0.5, 0.9
KAPPA = 0.99
MISSING_SLOPE = 1.5  # P(miss) = logistic(beta0 - 1.5 u)
N_BOOT = 2000
N_META = 8  # m1-m4 + 4 indicator slots (m2 has no indicator: zero column)
POP_PATIENTS = 200_000
TUNING_POP_SEED, TUNING_SEED, TUNING_STRIDE = 19_999, 10_000_000, 100_000
REF_SEED, DRAW_SEED, RETUNE_REF_SEED, RETUNE_DRAW_SEED = 39_000, 20_000, 39_100, 25_000
N_REF, TRUTH_BLOCK, TRUTH_MAX_PER_POP, TRUTH_SE_CAP = 10, 40, 500, 0.0003
T_BOUND = float(student_t.ppf(0.975, N_REF - 1))  # 2.262
VALIDATION_SEED = 100_000
TAU_GRID = [round(0.1 * k, 1) for k in range(13)]
LAMBDA2_TOL, SIGMA_TOL, MEAN_TOL, TUNING_DRAWS, MAX_STEPS = 0.0005, 0.001, 0.0002, 100, 20
OUT = Path("sim/s1")


@dataclass(frozen=True)
class Scenario:
    index: int
    design: str
    truth: str  # boundary | interior | zero
    image_auroc: float = 0.97
    rho: float = RHO_BASE
    dd_missing: bool = False
    instability: str = "none"  # none | m2 (largest admissible tau) | m3 (phase-1-scale SD target)

    @property
    def gated(self):
        return self.truth != "zero"

    def target(self, delta=DELTA):
        return {"boundary": delta - 0.0013, "interior": delta + 0.002, "zero": 0.0}[self.truth]

    @property
    def taus(self):
        return TAU_GRID if self.instability != "none" else [0.0]


_ALL = dict(rho=RHO_STRESS, dd_missing=True, instability="m2")
_SETTINGS = [("boundary", {}), ("boundary", dict(rho=RHO_STRESS)), ("boundary", dict(dd_missing=True)),
             ("boundary", dict(instability="m2")), ("boundary", _ALL), ("interior", {}), ("interior", _ALL),
             ("zero", {}), ("boundary", dict(image_auroc=0.93, instability="m3"))]
SCENARIOS = {i + 1 + 9 * d: Scenario(i + 1 + 9 * d, design, truth, **kw)
             for d, design in enumerate("DF") for i, (truth, kw) in enumerate(_SETTINGS)}


@dataclass
class Params:
    lambda2: float
    sigma: float
    tau: float = 0.0
    beta0: dict | None = None  # disease-dependent missingness intercepts for m3, m4


# --- generator -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Base:
    """Parameter-free random draws for one cohort; `realise` turns them into data for given parameters."""
    patient: np.ndarray  # image -> patient index
    u: np.ndarray  # patient image-visible latent
    v: np.ndarray  # patient image-invisible latent
    e: np.ndarray  # image latent noise
    eps: np.ndarray  # image feature noise
    n1: np.ndarray  # metadata noise m1
    u2: np.ndarray  # uniform for m2
    n3: np.ndarray
    n4: np.ndarray
    u_miss: np.ndarray  # (3, n_patients) uniforms for m1, m3, m4 missingness

    @property
    def n_patients(self):
        return len(self.u)


@dataclass(frozen=True)
class Cohort:
    y: np.ndarray
    X: np.ndarray  # columns: x, m1, m2, m3, m4, miss1, 0, miss3, miss4 (nan where missing)
    patient: np.ndarray
    n_patients: int

    @property
    def y_patient(self):
        return np.bincount(self.patient, self.y, self.n_patients) > 0


def draw_base(rng, n_patients) -> Base:
    n_img = np.where(rng.random(n_patients) < P_TWO_IMAGES, 2, 1)
    n = int(n_img.sum())
    return Base(np.repeat(np.arange(n_patients), n_img), rng.normal(size=n_patients), rng.normal(size=n_patients),
                rng.normal(size=n), rng.normal(size=n), rng.normal(size=n_patients), rng.random(n_patients),
                rng.normal(size=n_patients), rng.normal(size=n_patients), rng.random((3, n_patients)))


def threshold(share) -> float:
    """c with P(N(0, 1) > c) = share."""
    return NormalDist().inv_cdf(1 - share)


def missing_intercept(rate, slope=MISSING_SLOPE, n_nodes=80) -> float:
    """beta0 with E_u[logistic(beta0 - slope u)] = rate, u ~ N(0, 1) (Gauss-Hermite quadrature + bisection)."""
    x, w = hermegauss(n_nodes)
    w = w / w.sum()
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (w * expit(mid - slope * x)).sum() < rate else (lo, mid)
    return (lo + hi) / 2


def beta0_for(sc: Scenario) -> dict | None:
    return {k: missing_intercept(DESIGNS[sc.design]["mcar"][k]) for k in ("m3", "m4")} if sc.dd_missing else None


def latents(base: Base, sc: Scenario, lambda2: float):
    """(w, y): image-visible latent per image and the label for the unseen share lambda2."""
    w = np.sqrt(sc.rho) * base.u[base.patient] + np.sqrt(1 - sc.rho) * base.e
    z = np.sqrt(1 - lambda2) * w + np.sqrt(lambda2) * base.v[base.patient]
    return w, (z > threshold(DESIGNS[sc.design]["prevalence"])).astype(float)


def realise(base: Base, sc: Scenario, p: Params) -> Cohort:
    d = DESIGNS[sc.design]
    w, y = latents(base, sc, p.lambda2)
    x = w + p.sigma * base.eps
    k = np.sqrt(1 - KAPPA ** 2)
    m1, m3 = KAPPA * base.v + k * base.n1, KAPPA * base.v + k * base.n3
    m4 = (KAPPA * base.v + k * base.n4 > 0).astype(float)
    m2 = (base.u2 < 0.5).astype(float)
    rates = [np.full(base.n_patients, d["mcar"]["m1"])] + [
        expit(p.beta0[f] - MISSING_SLOPE * base.u) if sc.dd_missing else np.full(base.n_patients, d["mcar"][f])
        for f in ("m3", "m4")]
    miss1, miss3, miss4 = (base.u_miss[i] < rates[i] for i in range(3))
    if d["diabetic_share"] is not None:  # design F: m3 and m4 exist only for simulated diabetic patients g = 1
        g = base.v > threshold(d["diabetic_share"])
        miss3, miss4 = miss3 | ~g, miss4 | ~g
    meta = np.column_stack([np.where(miss1, np.nan, m1), m2, np.where(miss3, np.nan, m3), np.where(miss4, np.nan, m4),
                            miss1, np.zeros(base.n_patients), miss3, miss4])
    return Cohort(y, np.column_stack([x, meta[base.patient]]), base.patient, base.n_patients)


# --- learners and partitions -----------------------------------------------------------------------------------

def _lr():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000))


def _assign(rng, y_patient, shares) -> np.ndarray:
    """Stratified assignment of patients to len(shares) groups with the given shares, by class."""
    g = np.empty(len(y_patient), np.int8)
    for cls in (0, 1):
        idx = rng.permutation(np.flatnonzero(y_patient == cls))
        bounds = np.round(np.cumsum(shares) / np.sum(shares) * len(idx)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx, bounds)):
            g[chunk] = k
    return g


def partition(rng, y_patient, repeats) -> list[np.ndarray]:
    """One int8 array per fit (r, k): patient -> 0 train (60%), 1 val_a (10%), 2 val_b (10%), 3 test (20%),
    stratified on the patient-level target; every patient is in the test fold exactly once per repeat."""
    out = []
    for _ in range(repeats):
        fold = _assign(rng, y_patient, [1] * FOLDS)
        for k in range(FOLDS):
            part = np.full(len(y_patient), 3, np.int8)
            rest = fold != k
            part[rest] = _assign(rng, y_patient[rest], [6, 1, 1])
            out.append(part)
    return out


@dataclass
class Fit:
    image: object
    fusion: object
    late: object | None = None

    def _meta(self, X):
        return self.fusion[:-1].transform(X)[:, 1:]  # metadata imputed and standardised on train

    def _pipeline_score(self, arm, X) -> np.ndarray:
        if arm == "image":
            return self.image.decision_function(X[:, :1])
        if arm == "fusion":
            return self.fusion.decision_function(X)
        return self.late.decision_function(np.column_stack([self._pipeline_score("image", X), self._meta(X)]))

    def linear(self, arm):
        """Every arm is affine in the median-imputed raw features: returns (w, b, medians) with
        score = (X with nan -> medians) @ w + b. Used for the large evaluation populations."""
        b = self._pipeline_score(arm, np.zeros((1, 1 + N_META)))[0]
        return self._pipeline_score(arm, np.eye(1 + N_META)) - b, b, self.fusion[0].statistics_

    def score(self, arm, X) -> np.ndarray:
        w, b, med = self.linear(arm)
        return np.where(np.isnan(X), med, X) @ w + b


def fit_arms(c: Cohort, part, tau=0.0, rng=None, late=True) -> Fit:
    """Image only: LR on x. Fusion: LR on [x, metadata imputed + standardised on train, indicator slots], with
    N(0, tau^2) noise on its 8 standardised metadata coefficients. Late-like: LR on [image logit, metadata] on val_a."""
    tr = part[c.patient] == 0
    fit = Fit(_lr().fit(c.X[tr, :1], c.y[tr]), _lr().fit(c.X[tr], c.y[tr]))
    if tau:
        fit.fusion[-1].coef_[0, 1:] += tau * rng.normal(size=N_META)
    if late:
        va = part[c.patient] == 1
        fit.late = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)).fit(
            np.column_stack([fit.score("image", c.X[va]), fit._meta(c.X[va])]), c.y[va])
    return fit


# --- evaluation populations ------------------------------------------------------------------------------------

@dataclass
class Population:
    cohort: Cohort
    auroc_x: float  # AUROC of x itself = image-only population AUROC when its coefficient is positive
    X0: np.ndarray  # features with nan -> 0
    M: np.ndarray  # missing mask as float

    def delta(self, fit: Fit, arm) -> float:
        """Population AUROC(arm) - AUROC(image only). The image-only LR is monotone in x, so its AUROC is that of x
        (or its complement if the coefficient is negative)."""
        image = self.auroc_x if fit.image[-1].coef_[0, 0] > 0 else 1 - self.auroc_x
        w, b, med = fit.linear(arm)
        return auroc(self.X0 @ w + self.M @ (w * med) + b, self.cohort.y) - image


def population(base: Base, sc: Scenario, p: Params) -> Population:
    c = realise(base, sc, p)
    m = np.isnan(c.X)
    return Population(c, auroc(c.X[:, 0], c.y), np.where(m, 0.0, c.X), m.astype(float))


def one_fit(sc: Scenario, p: Params, rng, late=False) -> Fit:
    """A fresh cohort, one partition and one fit (the unit of the tuning and truth streams)."""
    r_data, r_part, r_fit = rng.spawn(3)
    c = realise(draw_base(r_data, DESIGNS[sc.design]["n_patients"]), sc, p)
    part = partition(r_part, c.y_patient, 1)[0]
    return fit_arms(c, part, p.tau, r_fit, late)


# --- fixed search on the tuning stream (section 7, "Fixed search") --------------------------------------------

def lambda2_max(base: Base, sc: Scenario, tol=LAMBDA2_TOL) -> float:
    """Largest unseen share lambda^2 for which sigma = 0 still gives image-only AUROC >= the scenario level."""
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        w, y = latents(base, sc, mid)
        lo, hi = (mid, hi) if auroc(w, y) >= sc.image_auroc else (lo, mid)
    return lo


def tune_sigma(base: Base, sc: Scenario, lambda2: float, tol=SIGMA_TOL) -> float | None:
    """sigma on [0, 3] with image-only population AUROC = the scenario level; None if even sigma = 0 is below it."""
    w, y = latents(base, sc, lambda2)
    if auroc(w, y) < sc.image_auroc:
        return None
    lo, hi = 0.0, 3.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if auroc(w + mid * base.eps, y) >= sc.image_auroc else (lo, mid)
    return (lo + hi) / 2


class Tuner:
    """Fixed search for one scenario: lambda bisection per tau on the frozen tau grid, M2/M3 selection."""

    def __init__(self, sc: Scenario, tuning_base: Base, n_draws=TUNING_DRAWS):
        self.sc, self.base, self.n_draws, self.i = sc, tuning_base, n_draws, 0
        self.beta0 = beta0_for(sc)
        self.lambda2_max = lambda2_max(tuning_base, sc)

    def draws(self, p: Params, n=None) -> np.ndarray:
        """Population delta of n fresh tuning-stream training draws (seed counter keeps counting)."""
        pop = population(self.base, self.sc, p)
        out = []
        for _ in range(n or self.n_draws):
            rng = np.random.default_rng(TUNING_SEED + TUNING_STRIDE * self.sc.index + self.i)
            self.i += 1
            out.append(pop.delta(one_fit(self.sc, p, rng), "fusion"))
        return np.array(out)

    def tune_lambda(self, tau: float) -> dict:
        """Bisect lambda^2 on [0, lambda2_max] until the tuning-stream mean delta is within MEAN_TOL of the target
        centre, for at most MAX_STEPS steps; otherwise the target is not reachable at this tau."""
        target, lo, hi, log = self.sc.target(), 0.0, self.lambda2_max, []
        for step in range(1, MAX_STEPS + 1):
            mid = (lo + hi) / 2
            sigma = tune_sigma(self.base, self.sc, mid)
            d = self.draws(Params(mid, sigma, tau, self.beta0))
            log.append({"lambda2": mid, "sigma": sigma, "mean": float(d.mean()), "sd": float(d.std(ddof=1))})
            if abs(d.mean() - target) <= MEAN_TOL:
                return {"tau": tau, "reachable": True, "lambda2": mid, "sigma": sigma, "mean": float(d.mean()),
                        "sd": float(d.std(ddof=1)), "steps": step, "log": log}
            lo, hi = (mid, hi) if d.mean() < target else (lo, mid)
        return {"tau": tau, "reachable": False, "steps": MAX_STEPS, "log": log}

    def search(self) -> dict:
        grid = [self.tune_lambda(tau) for tau in self.sc.taus]
        adm = [g for g in grid if g["reachable"]]
        if self.sc.instability == "m3":
            target = DESIGNS[self.sc.design]["sd_target"]
            order = sorted([g for g in adm if g["sd"] >= target], key=lambda g: g["tau"]) + \
                sorted([g for g in adm if g["sd"] < target], key=lambda g: -g["tau"])
        else:  # m2: largest admissible tau first; none: tau = 0 only
            order = sorted(adm, key=lambda g: -g["tau"])
        sel = order[0] if order else None
        return {"scenario": self.sc.index, "design": self.sc.design, "target_centre": self.sc.target(),
                "lambda2_max": self.lambda2_max, "beta0": self.beta0, "reachable": sel is not None,
                "candidates": [g["tau"] for g in order],
                "selected": None if sel is None else {k: sel[k] for k in ("tau", "lambda2", "sigma", "mean", "sd", "steps")},
                "image_auroc_tuning_population": None if sel is None else
                auroc(*latents_x(self.base, self.sc, sel["lambda2"], sel["sigma"])),
                "grid": {str(g["tau"]): g for g in grid}, "n_tuning_draws": self.i}


def latents_x(base, sc, lambda2, sigma):
    w, y = latents(base, sc, lambda2)
    return w + sigma * base.eps, y


def params_of(entry: dict, attempt=0) -> Params:
    """Candidate `attempt` (0 = selected, 1 = the one permitted retune) of a params.json entry."""
    g = entry["grid"][str(entry["candidates"][attempt])]
    return Params(g["lambda2"], g["sigma"], g["tau"], entry["beta0"])


# --- truth on independent reference populations ----------------------------------------------------------------

def truth_criteria(sc: Scenario, t_hat: float, se: float, delta=DELTA) -> dict:
    """Bound-based truth criteria of section 7 with t(0.975, 9)."""
    if sc.truth == "boundary":
        u = t_hat + T_BOUND * se
        return {"upper_bound": u, "clearance": delta - u, "met": bool(u < delta and t_hat >= delta - 0.002)}
    if sc.truth == "interior":
        lo = t_hat - T_BOUND * se
        return {"lower_bound": lo, "clearance": lo - delta, "met": bool(lo > delta and t_hat <= delta + 0.0027)}
    return {"met": bool(abs(t_hat) <= 0.0007)}


def combine(draws: list[list[float]]) -> dict:
    """T_r per reference population, T-hat, combined SE = SD(T_r)/sqrt(R) and its two components."""
    t_r = np.array([np.mean(d) for d in draws])
    n_total = sum(len(d) for d in draws)
    se = float(t_r.std(ddof=1) / np.sqrt(len(t_r)))
    se_train = float(np.sqrt(np.mean([np.var(d, ddof=1) for d in draws]) / n_total))
    return {"T_r": t_r.tolist(), "T_hat": float(t_r.mean()), "combined_se": se, "training_draw_se": se_train,
            "reference_population_se": float(np.sqrt(max(0.0, se ** 2 - se_train ** 2))), "n_draws_total": n_total,
            "n_draws_per_population": [len(d) for d in draws],
            "per_fit_sd": float(np.sqrt(np.mean([np.var(d, ddof=1) for d in draws])))}


def _ref_base(r, attempt):
    return draw_base(np.random.default_rng((RETUNE_REF_SEED if attempt else REF_SEED) + r), POP_PATIENTS)


def estimate_truth(sc: Scenario, p: Params, attempt=0, delta=DELTA, block=TRUTH_BLOCK, max_per_pop=TRUTH_MAX_PER_POP,
                   se_cap=TRUTH_SE_CAP, n_ref=N_REF) -> dict:
    """Blocks of `block` draws per reference population until the combined SE <= se_cap (max `max_per_pop` each).
    Populations are regenerated from their seeds per block (one in memory at a time)."""
    draw_seed = RETUNE_DRAW_SEED if attempt else DRAW_SEED
    draws = [[] for _ in range(n_ref)]
    j0 = 0
    while j0 < max_per_pop:
        j1 = min(j0 + block, max_per_pop)
        for r in range(n_ref):
            pop = population(_ref_base(r, attempt), sc, p)
            for j in range(j0, j1):
                draws[r].append(pop.delta(one_fit(sc, p, np.random.default_rng(draw_seed + 10 * j + r)), "fusion"))
        j0 = j1
        if combine(draws)["combined_se"] <= se_cap:
            break
    out = combine(draws)
    out["se_cap_reached"] = out["combined_se"] <= se_cap
    out["criteria"] = truth_criteria(sc, out["T_hat"], out["combined_se"], delta)
    out["attempt"], out["params"] = attempt, asdict(p)
    return out


def structure_record(sc: Scenario, p: Params, attempt=0) -> dict:
    """M4: within-patient label correlation, class support per test fold, score correlations within classes."""
    base = _ref_base(0, attempt)
    pop = population(base, sc, p)
    two = np.flatnonzero(np.bincount(base.patient) == 2)
    first = np.searchsorted(base.patient, two)
    label_corr = float(np.corrcoef(pop.cohort.y[first], pop.cohort.y[first + 1])[0, 1])
    rng = np.random.default_rng((RETUNE_DRAW_SEED if attempt else DRAW_SEED))  # cohort and fit of draw j = 0, r = 0
    r_data, r_part, r_fit = rng.spawn(3)
    d = DESIGNS[sc.design]
    c = realise(draw_base(r_data, d["n_patients"]), sc, p)
    parts = partition(r_part, c.y_patient, d["repeats"])
    fit = fit_arms(c, parts[0], p.tau, r_fit, late=False)
    pos = [int(c.y[part[c.patient] == 3].sum()) for part in parts]
    neg = [int((1 - c.y[part[c.patient] == 3]).sum()) for part in parts]
    s_img, s_fus = fit.score("image", pop.cohort.X), fit.score("fusion", pop.cohort.X)
    y = pop.cohort.y == 1
    return {"within_patient_label_correlation": label_corr,
            "test_fold_positives": {"min": min(pos), "median": float(np.median(pos))},
            "test_fold_negatives": {"min": min(neg), "median": float(np.median(neg))},
            "score_correlation_positives": float(np.corrcoef(s_img[y], s_fus[y])[0, 1]),
            "score_correlation_negatives": float(np.corrcoef(s_img[~y], s_fus[~y])[0, 1]),
            "reference_population_image_auroc": pop.auroc_x, "reference_population_prevalence": float(pop.cohort.y.mean())}


def label_truth(sc: Scenario, entry: dict, truth: dict) -> dict:
    """Pass / inconclusive with reasons for one scenario, from its truth attempts so far."""
    d = DESIGNS[sc.design]
    attempts = truth["attempts"]
    last = attempts[str(max(int(k) for k in attempts))]
    reasons = []
    if not last["se_cap_reached"]:
        reasons.append(f"combined SE {last['combined_se']:.5f} above the cap {TRUTH_SE_CAP} within the frozen budget")
    if not last["criteria"]["met"]:
        reasons.append("truth criteria not met")
    if sc.instability == "m3" and last["per_fit_sd"] < d["sd_floor"]:
        reasons.append(f"truth-stream per-fit SD {last['per_fit_sd']:.4f} below the run-matched phase-1 SD {d['sd_floor']}")
    ok = not reasons
    out = {"status": "pass" if ok else ("inconclusive" if (len(attempts) > 1 or len(entry["candidates"]) < 2) else "retune"),
           "reasons": reasons, "attempts_used": len(attempts)}
    if sc.instability == "m3":
        out["label"] = f"instability, SD {last['per_fit_sd']:.4f}" + ("" if last["per_fit_sd"] >= d["sd_target"] else
                                                                     f" (target {d['sd_target']} not reached)")
    return out


# --- one validation replication ---------------------------------------------------------------------------------

def replicate(sc: Scenario, p: Params, pop: Population, seed: int, delta=DELTA, n_boot=N_BOOT) -> dict:
    """One validation replication: cohort, J fits, intervals (a) and (b) for the fusion (gated) and late-like arms,
    the decision outcomes and the conditional truth (mean population delta of the J fits on reference population 0)."""
    t0, c0 = time.perf_counter(), time.process_time()
    r_data, r_part, r_fit, r_boot = np.random.default_rng(seed).spawn(4)
    d = DESIGNS[sc.design]
    c = realise(draw_base(r_data, d["n_patients"]), sc, p)
    parts = partition(r_part, c.y_patient, d["repeats"])
    folds, pop_delta = {"fusion": [], "late": []}, {"fusion": [], "late": []}
    for part, rng in zip(parts, r_fit.spawn(len(parts))):
        fit = fit_arms(c, part, p.tau, rng)
        te = part[c.patient] == 3
        image = fit.score("image", c.X[te])
        for arm in folds:
            folds[arm].append(Fold(c.y[te], fit.score(arm, c.X[te]), image, c.patient[te]))
            pop_delta[arm].append(pop.delta(fit, arm))
    boot_seed = int(r_boot.integers(2 ** 31))
    out = {"seed": seed, "arms": {}}
    for arm in folds:
        a = paired_patient_bootstrap(folds[arm], c.n_patients, n_boot, boot_seed)
        b = corrected_cv_t(fold_deltas(folds[arm]))
        out["arms"][arm] = {
            "point": a.point, "a": [a.lower, a.upper], "b": [b.lower, b.upper],
            "n_skipped": a.n_skipped, "flagged": a.flagged,
            "h1_supported": h1_supported(a, b, delta),
            "gain_shown": a.lower >= delta and b.lower >= delta,
            "higher": a.lower > 0 and b.lower > 0, "lower": a.upper < 0 and b.upper < 0,
            "conditional_truth": float(np.mean(pop_delta[arm])), "fit_sd": float(np.std(pop_delta[arm], ddof=1))}
    out["wall_s"], out["cpu_s"] = time.perf_counter() - t0, time.process_time() - c0
    return out


def summarise(sc: Scenario, reps: list[dict], truth: float | None, delta=DELTA) -> dict:
    """Gate count and the reported-not-gated rates of section 7 for one scenario."""
    n = len(reps)
    out = {"scenario": sc.index, "design": sc.design, "gated": sc.gated, "n_replications": n, "arms": {}}
    for arm in ("fusion", "late"):
        r = [x["arms"][arm] for x in reps]
        a_lo, a_hi = np.array([x["a"] for x in r]).T
        b_lo, b_hi = np.array([x["b"] for x in r]).T
        cond = np.array([x["conditional_truth"] for x in r])
        x_err = sum(x["h1_supported"] for x in r)
        s = {"exclusion_count": int(x_err), "clopper_pearson_upper": clopper_pearson_upper(x_err, n),
             "a_upper_tail_error_vs_conditional": float(np.mean(a_hi < cond)),
             "a_coverage_vs_conditional": float(np.mean((a_lo <= cond) & (cond <= a_hi))),
             "a_mean_width": float(np.mean(a_hi - a_lo)), "b_mean_width": float(np.mean(b_hi - b_lo)),
             "gain_shown_rate": float(np.mean([x["gain_shown"] for x in r])),
             "higher_rate": float(np.mean([x["higher"] for x in r])), "lower_rate": float(np.mean([x["lower"] for x in r])),
             "mean_point": float(np.mean([x["point"] for x in r])), "mean_conditional_truth": float(cond.mean()),
             "mean_fit_sd": float(np.mean([x["fit_sd"] for x in r])),
             "mean_skipped_resamples": float(np.mean([x["n_skipped"] for x in r])),
             "n_flagged": int(sum(x["flagged"] for x in r))}
        if truth is not None:
            s["b_upper_tail_error_vs_unconditional"] = float(np.mean(b_hi < truth))
            s["b_coverage_vs_unconditional"] = float(np.mean((b_lo <= truth) & (truth <= b_hi)))
        out["arms"][arm] = s
    g = out["arms"]["fusion"]
    out["gate_pass"] = bool(sc.gated and n == 1000 and g["clopper_pearson_upper"] <= 0.025)
    return out


# --- parallel driver -------------------------------------------------------------------------------------------

_W = {}  # per-worker state: reference population 0 for the conditional truth of replications


def _init():
    threadpool_limits(1)
    _W["pop"] = {}


def _pop(sc: Scenario, p: Params) -> Population:
    key = (sc.index, p.lambda2, p.sigma, p.tau)
    if key not in _W["pop"]:
        _W["pop"] = {key: population(_ref_base(0, 0), sc, p)}  # one cached population per worker
    return _W["pop"][key]


def _timed(fn, *args):
    t0, c0 = time.perf_counter(), time.process_time()
    out = fn(*args)
    return out, {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0}


def _tune_job(index):
    tuner = Tuner(SCENARIOS[index], draw_base(np.random.default_rng(TUNING_POP_SEED), POP_PATIENTS))
    out, timing = _timed(tuner.search)
    return index, out, timing


def _truth_job(index, entry, attempt):
    sc = SCENARIOS[index]
    p = params_of(entry, attempt)
    out, timing = _timed(estimate_truth, sc, p, attempt)
    out["m4"] = structure_record(sc, p, attempt)
    return index, out, timing


def _rep_job(index, entry, i):
    sc = SCENARIOS[index]
    p = params_of(entry)
    return index, replicate(sc, p, _pop(sc, p), VALIDATION_SEED * index + i)


def _pool(workers):
    return ProcessPoolExecutor(workers or os.cpu_count(), initializer=_init)


def _dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _scenarios(arg) -> list[int]:
    return sorted(SCENARIOS) if arg == "all" else [int(s) for s in arg.split(",")]


def _record_timing(out_dir: Path, kind: str, index, timing):
    t = _load(out_dir / "timing.json")
    t.setdefault(kind, {})[str(index)] = timing
    _dump(out_dir / "timing.json", t)


def cmd_tune(args):
    out = _load(args.out / "params.json")
    with _pool(args.workers) as ex:
        for index, p, timing in ex.map(_tune_job, _scenarios(args.scenarios)):
            out[str(index)] = p
            _record_timing(args.out, "tune", index, timing)
            print(f"scenario {index}: reachable={p['reachable']} selected={p['selected']} lambda2_max={p['lambda2_max']:.4f} "
                  f"draws={p['n_tuning_draws']} cpu={timing['cpu_s']:.0f}s", flush=True)
            _dump(args.out / "params.json", out)


def cmd_truth(args):
    params, out = _load(args.out / "params.json"), _load(args.out / "truth.json")
    idx = [i for i in _scenarios(args.scenarios) if params[str(i)]["reachable"]]
    for i in _scenarios(args.scenarios):
        if not params[str(i)]["reachable"]:
            out[str(i)] = {"attempts": {}, "final": {"status": "inconclusive", "reasons": ["target not reachable at any tau"]}}
    with _pool(args.workers) as ex:
        for index, t, timing in ex.map(_truth_job, idx, [params[str(i)] for i in idx], [args.attempt] * len(idx)):
            entry = out.setdefault(str(index), {"attempts": {}})
            entry["attempts"][str(args.attempt)] = t
            entry["final"] = label_truth(SCENARIOS[index], params[str(index)], entry)
            _record_timing(args.out, f"truth_attempt_{args.attempt}", index, timing)
            print(f"scenario {index}: T={t['T_hat']:.5f} SE={t['combined_se']:.5f} (train {t['training_draw_se']:.5f}, "
                  f"pop {t['reference_population_se']:.5f}) n={t['n_draws_total']} criteria={t['criteria']} "
                  f"-> {entry['final']['status']} cpu={timing['cpu_s']:.0f}s", flush=True)
            _dump(args.out / "truth.json", out)


def _run(ex, params, indices, reps):
    jobs = [(i, params[str(i)], r) for i in indices for r in reps]
    results = {i: [] for i in indices}
    for index, rep in ex.map(_rep_job, *zip(*jobs), chunksize=1):
        results[index].append(rep)
    return results


def cmd_benchmark(args):
    params, truth, timing = _load(args.out / "params.json"), _load(args.out / "truth.json"), _load(args.out / "timing.json")
    idx = _scenarios(args.scenarios)
    reps = range(1, args.reps + 1)
    t0, c0 = time.perf_counter(), time.process_time()
    population(_ref_base(0, 0), SCENARIOS[idx[0]], params_of(params[str(idx[0])]))
    pop_time = {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                "memory_mb_estimate": 3 * POP_PATIENTS * (1 + P_TWO_IMAGES) * (1 + N_META) * 8 / 1e6}
    out = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count_logical": os.cpu_count(),
                       "workers": args.workers or os.cpu_count()}, "n_replications_per_scenario": args.reps,
           "n_bootstrap": N_BOOT, "reference_population_generation": pop_time, "scenarios": {}, "timing": {}}
    total = 0.0
    with _pool(args.workers) as ex:
        for index in idx:
            t0 = time.perf_counter()
            res = _run(ex, params, [index], reps)[index]
            wall = time.perf_counter() - t0
            cpu = float(np.mean([r["cpu_s"] for r in res]))
            sc = SCENARIOS[index]
            n_design = sum(s.design == sc.design for s in SCENARIOS.values())
            full = cpu * 1000 * n_design / 3600
            total += full
            out["timing"][str(index)] = {"wall_s": wall, "cpu_s_per_replication": cpu,
                                         "cpu_s_per_replication_sd": float(np.std([r["cpu_s"] for r in res], ddof=1)),
                                         "wall_s_per_replication": float(np.mean([r["wall_s"] for r in res])),
                                         "extrapolated_cpu_hours_full_design": full}
            t_est = truth.get(str(index), {}).get("attempts", {})
            t_hat = t_est[str(max(map(int, t_est)))]["T_hat"] if t_est else None
            out["scenarios"][str(index)] = {"design": sc.design, "scenarios_in_design": n_design,
                                            "summary": summarise(sc, res, t_hat),
                                            "replications": [{k: v for k, v in r.items() if k not in ("wall_s", "cpu_s")} for r in res]}
            print(f"scenario {index}: {cpu:.2f} CPU-s per replication, {wall:.1f} s wall for {args.reps}", flush=True)
    out["timing"]["extrapolated_cpu_hours_full_s1"] = total
    out["timing"]["note"] = ("18 scenarios x 1,000 replications (16 gated + 2 descriptive); excludes the tuning and truth "
                             "streams, whose measured times are in timing.json")
    out["timing"]["tuning_cpu_hours"] = sum(v["cpu_s"] for v in timing.get("tune", {}).values()) / 3600
    out["timing"]["truth_cpu_hours"] = sum(v["cpu_s"] for k, vs in timing.items() if k.startswith("truth") for v in vs.values()) / 3600
    _dump(args.out / "benchmark.json", out)
    print(f"full S1 (18 scenarios x 1,000 replications): about {total:.1f} CPU-hours", flush=True)


def cmd_run(args):
    params, truth = _load(args.out / "params.json"), _load(args.out / "truth.json")
    with _pool(args.workers) as ex:
        for index in _scenarios(args.scenarios):
            res = _run(ex, params, [index], range(1, args.reps + 1))[index]
            t_est = truth.get(str(index), {}).get("attempts", {})
            s = summarise(SCENARIOS[index], res, t_est[str(max(map(int, t_est)))]["T_hat"] if t_est else None)
            _dump(args.out / "run" / f"scenario_{index:02d}.json", {"summary": s, "replications": res})
            print(f"scenario {index}: x = {s['arms']['fusion']['exclusion_count']} / {len(res)}, "
                  f"CP upper = {s['arms']['fusion']['clopper_pearson_upper']:.4f}, pass = {s['gate_pass']}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--scenarios", default="all")
    t.set_defaults(fn=cmd_tune)
    u = sub.add_parser("truth")
    u.add_argument("--scenarios", default="all")
    u.add_argument("--attempt", type=int, default=0, help="0 = selected candidate; 1 = the one permitted retune")
    u.set_defaults(fn=cmd_truth)
    b = sub.add_parser("benchmark")
    b.add_argument("--scenarios", default="1,10")
    b.add_argument("--reps", type=int, default=10)
    b.set_defaults(fn=cmd_benchmark)
    r = sub.add_parser("run")
    r.add_argument("--scenarios", default="all")
    r.add_argument("--reps", type=int, default=1000)
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    threadpool_limits(1)
    args.fn(args)


if __name__ == "__main__":
    main()
