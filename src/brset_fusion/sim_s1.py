"""Simulation gate S1 of the phase-2 SAP v1.3 (docs/analysis-plan-phase2.md, section 7). Synthetic data only, CPU.

    python -m brset_fusion.sim_s1 tune       # Stage A screening of every tau (CRN, 400 draws) -> sim/s1/params.json
    python -m brset_fusion.sim_s1 truth      # Stage B placement + truth confirmation loop per scenario -> sim/s1/truth.json
    python -m brset_fusion.sim_s1 benchmark  # 10 replications of scenarios 1 and 10 -> sim/s1/benchmark.json (never gate evidence)
    python -m brset_fusion.sim_s1 run        # gate replications (S1b) -> sim/s1/run/, overall result in sim/s1/run/gate.json

Every completed unit (Stage-A step, Stage-B chunk of 400 draws, truth block, replication) is appended to
sim/s1/progress/*.jsonl as it finishes; re-running the same command skips completed units and gives the result of an
uninterrupted run, because the uninterrupted run reads the same stored values. Measured CPU and wall times go to
sim/s1/timing.json only, so params.json, truth.json, benchmark.json and run/*.json are reproducible byte for byte.

Seeds (SAP v1.3): tuning population 19,999; Stage A draw i: 20,000,000 + 100,000 s + i (i < 400, the same seeds for
every step and every tau); Stage B draw i: 30,000,000 + 100,000 s + i (i restarting for each candidate); truth draw j
on reference population r: population seed 49,200 + r and draw seed 40,000,000 + 10 j + r for the first confirmation,
49,300 + r and 41,000,000 + 10 j + r for the one permitted retune; validation replication i of scenario s:
100,000 s + i, split by `Generator.spawn` into data, partitions, fits and bootstrap. Each process computes its own
draws from these seeds, so results do not depend on worker order.

Implementation choices confirmed in SAP v1.2/v1.3 (section 7): all LR inputs standardised on train; instability noise
on all 8 standardised metadata slots (the m2 indicator slot is a zero column); lambda targets the window centre. The
candidate order after the selected one is the remaining admissible tau in the selection order (M2: descending tau;
M3: admissible tau with SD_A >= target ascending, then the rest descending). A truth failure of a scenario whose
candidate list is exhausted is inconclusive ("no further candidate"). A combined SE above the cap at the full truth
budget is inconclusive at once and does not use the retune (SAP: "the cap is not loosened")."""
import argparse
import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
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
TUNING_POP_SEED = 19_999
SCENARIO_STRIDE = 100_000
STAGE_A_SEED, STAGE_A_DRAWS, STAGE_A_TOL, STAGE_A_STEPS = 20_000_000, 400, 0.0005, 20
STAGE_B_SEED, STAGE_B_TOL, STAGE_B_STEPS, STAGE_B_SE_TARGET, STAGE_B_CAP, STAGE_B_MIN = 30_000_000, 0.0001, 16, 0.00015, 40_000, 400
MAX_NOT_PLACEABLE, MAX_TRUTH_FAILURES = 3, 2
REF_SEEDS, DRAW_SEEDS = (49_200, 49_300), (40_000_000, 41_000_000)  # per truth attempt (0 = first, 1 = retune)
N_REF, TRUTH_BLOCK, TRUTH_MAX_PER_POP, TRUTH_SE_CAP = 10, 40, 2000, 0.0003
T_BOUND = float(student_t.ppf(0.975, N_REF - 1))  # 2.262
VALIDATION_SEED, N_REPLICATIONS = 100_000, 1000
TAU_GRID = [round(0.1 * k, 1) for k in range(13)]
LAMBDA2_TOL, SIGMA_TOL = 0.0005, 0.001
CHUNK = 400  # draws per work unit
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
GATED = [s for s in SCENARIOS if SCENARIOS[s].gated]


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


def tuning_base() -> Base:
    return draw_base(np.random.default_rng(TUNING_POP_SEED), POP_PATIENTS)


def ref_base(r, attempt) -> Base:
    return draw_base(np.random.default_rng(REF_SEEDS[attempt] + r), POP_PATIENTS)


def tuning_deltas(sc: Scenario, p: Params, pop: Population, seed0: int, n: int) -> list[float]:
    """Fusion population delta of n training draws with consecutive seeds seed0, seed0 + 1, ..."""
    return [pop.delta(one_fit(sc, p, np.random.default_rng(seed0 + i)), "fusion") for i in range(n)]


def truth_deltas(sc: Scenario, p: Params, pop: Population, attempt: int, r: int, j0: int, j1: int) -> list[list[float]]:
    """[fusion, late-like] population deltas of truth draws j0..j1-1 on reference population r."""
    out = []
    for j in range(j0, j1):
        fit = one_fit(sc, p, np.random.default_rng(DRAW_SEEDS[attempt] + 10 * j + r), late=True)
        out.append([pop.delta(fit, "fusion"), pop.delta(fit, "late")])
    return out


# --- progress store (resume) -----------------------------------------------------------------------------------

class Store:
    """Append-only JSON-lines record of completed units, keyed by string. `path=None` keeps it in memory.
    An interrupted final append (a truncated or unterminated last line) is dropped and the file cut back to its last
    complete record; a damaged record anywhere else is an error, never hidden."""

    def __init__(self, path: Path | None):
        self.path, self.data = path, {}
        if path is not None and path.exists():
            self.data, keep = self._read(path)
            if keep is not None:
                with path.open("r+b") as f:
                    f.truncate(keep)

    @staticmethod
    def _read(path: Path):
        """(records, byte length to keep after an interrupted final append; None when the file is intact)."""
        raw = path.read_bytes()
        terminated = raw.endswith(b"\n")
        lines = raw.split(b"\n")
        if terminated:
            lines.pop()
        data, offset = {}, 0
        for i, line in enumerate(lines):
            last = i == len(lines) - 1
            if line.strip():
                try:
                    if last and not terminated:
                        raise ValueError("no trailing newline")
                    rec = json.loads(line)
                    data[rec["key"]] = rec["value"]
                except (ValueError, KeyError, TypeError) as err:
                    if last:
                        return data, offset  # interrupted final append: keep every record before it
                    raise ValueError(f"{path}: damaged record on line {i + 1}: {err}") from None
            offset += len(line) + 1
        return data, None

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps({"key": key, "value": value}) + "\n")


def _bisection_steps(evaluate, lo, hi, target, tol, max_steps):
    """Bisection of an increasing function on [lo, hi]: evaluate(mid) -> (mean, record); stops when
    |mean - target| <= tol. Returns (placed, accepted record, log)."""
    log = []
    for step in range(1, max_steps + 1):
        mid = (lo + hi) / 2
        mean, rec = evaluate(mid)
        rec = {"step": step, "lambda2": mid, "mean": mean, **rec}
        log.append(rec)
        if abs(mean - target) <= tol:
            return True, rec, log
        lo, hi = (mid, hi) if mean < target else (lo, mid)
    return False, None, log


# --- fixed search, Stage A (tune) ------------------------------------------------------------------------------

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


def candidate_order(sc: Scenario, grid: dict) -> list[float]:
    """Selection rules on Stage-A results; the remaining admissible tau follow in the same order."""
    adm = [g for g in grid.values() if g["admissible"]]
    if sc.instability == "m3":
        target = DESIGNS[sc.design]["sd_target"]
        order = sorted([g for g in adm if g["sd"] >= target], key=lambda g: g["tau"]) + \
            sorted([g for g in adm if g["sd"] < target], key=lambda g: -g["tau"])
    else:
        order = sorted(adm, key=lambda g: -g["tau"])
    return [g["tau"] for g in order]


def stage_a(sc: Scenario, base: Base, store: Store, draws=None) -> dict:
    """Screen every tau on the grid: bisect lambda^2 on [0, lambda2_max] with the same 400 CRN draws per step until
    the tuning mean is within STAGE_A_TOL of the target centre (at most 20 steps). Each step is one stored unit."""
    beta0, l2max, target = beta0_for(sc), lambda2_max(base, sc), sc.target()
    draws = draws or (lambda p: tuning_deltas(sc, p, population(base, sc, p), STAGE_A_SEED + SCENARIO_STRIDE * sc.index, STAGE_A_DRAWS))
    grid = {}
    for tau in sc.taus:
        def evaluate(l2):
            key, sigma = f"A|{tau}|{l2!r}", tune_sigma(base, sc, l2)
            vals = store.get(key)
            if vals is None:
                vals = draws(Params(l2, sigma, tau, beta0))
                store.put(key, vals)
            v = np.array(vals)
            return float(v.mean()), {"sigma": sigma, "sd": float(v.std(ddof=1)), "n": len(v)}
        ok, rec, log = _bisection_steps(evaluate, 0.0, l2max, target, STAGE_A_TOL, STAGE_A_STEPS)
        grid[str(tau)] = {"tau": tau, "admissible": ok, "steps": len(log), "log": log,
                          **({k: rec[k] for k in ("lambda2", "sigma", "mean", "sd")} if ok else {})}
    return {"scenario": sc.index, "design": sc.design, "target_centre": target, "lambda2_max": l2max, "beta0": beta0,
            "grid": grid, "candidates": candidate_order(sc, grid),
            "n_stage_a_draws": STAGE_A_DRAWS * sum(g["steps"] for g in grid.values())}


# --- Stage B placement and truth confirmation (truth) -----------------------------------------------------------

def stage_b_draws(sd_a: float) -> int | None:
    """n_B = max(400, ceil((SD_A / 0.00015)^2)); None when it would exceed the 40,000 cap (not placeable)."""
    n = max(STAGE_B_MIN, math.ceil((sd_a / STAGE_B_SE_TARGET) ** 2))
    return n if n <= STAGE_B_CAP else None


def stage_b(sc: Scenario, base: Base, cand: dict, k: int, l2max: float, beta0, store: Store, many) -> dict:
    """Place candidate k: bisect lambda^2 with n_B draws (CRN) until the mean is within STAGE_B_TOL of the centre,
    at most 16 steps. `many(params, specs)` evaluates [(seed0, n), ...] chunks and returns their value lists."""
    n_b = stage_b_draws(cand["sd"])
    if n_b is None:
        return {"placeable": False, "reason": f"n_B over the cap {STAGE_B_CAP} (SD_A {cand['sd']:.4f})", "n_b": None}

    def evaluate(l2):
        p = Params(l2, tune_sigma(base, sc, l2), cand["tau"], beta0)
        keys = [f"B|{k}|{l2!r}|{c}" for c in range(math.ceil(n_b / CHUNK))]
        specs = [(STAGE_B_SEED + SCENARIO_STRIDE * sc.index + c * CHUNK, min(CHUNK, n_b - c * CHUNK)) for c in range(len(keys))]
        todo = [i for i, key in enumerate(keys) if store.get(key) is None]
        for i, vals in zip(todo, many(p, [specs[i] for i in todo])):
            store.put(keys[i], vals)
        v = np.concatenate([np.array(store.get(key)) for key in keys])
        return float(v.mean()), {"sigma": p.sigma, "sd": float(v.std(ddof=1)), "se": float(v.std(ddof=1) / np.sqrt(len(v))), "n": len(v)}
    ok, rec, log = _bisection_steps(evaluate, 0.0, l2max, sc.target(), STAGE_B_TOL, STAGE_B_STEPS)
    out = {"placeable": ok, "n_b": n_b, "steps": len(log), "log": log}
    if ok:
        out.update({x: rec[x] for x in ("lambda2", "sigma", "mean", "sd", "se")})
        out["sd_minus_stage_a"] = rec["sd"] - cand["sd"]
    else:
        out["reason"] = f"{STAGE_B_STEPS} Stage-B steps did not reach the tolerance {STAGE_B_TOL}"
    return out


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


def estimate_truth(sc: Scenario, p: Params, attempt: int, store: Store, blocks, delta=DELTA, block=TRUTH_BLOCK,
                   max_per_pop=TRUTH_MAX_PER_POP, se_cap=TRUTH_SE_CAP, n_ref=N_REF) -> dict:
    """Blocks of `block` draws per reference population until the fusion arm's combined SE <= se_cap (at most
    `max_per_pop` per population). `blocks(params, attempt, [(r, j0, j1), ...])` returns per-population lists of
    [fusion, late] deltas. Each block is one stored unit. The late-like arm gets its own truth estimate."""
    draws = {"fusion": [[] for _ in range(n_ref)], "late": [[] for _ in range(n_ref)]}
    j0, n_blocks = 0, 0
    while j0 < max_per_pop:
        j1 = min(j0 + block, max_per_pop)
        key = f"T|{attempt}|{n_blocks}"
        vals = store.get(key)
        if vals is None:
            vals = blocks(p, attempt, [(r, j0, j1) for r in range(n_ref)])
            store.put(key, vals)
        for r in range(n_ref):
            for f, l in vals[r]:
                draws["fusion"][r].append(f)
                draws["late"][r].append(l)
        j0, n_blocks = j1, n_blocks + 1
        if combine(draws["fusion"])["combined_se"] <= se_cap:
            break
    out = {"arms": {arm: combine(draws[arm]) for arm in draws}, "attempt": attempt, "params": asdict(p),
           "reference_population_seeds": [REF_SEEDS[attempt] + r for r in range(n_ref)]}
    out["se_cap_reached"] = out["arms"]["fusion"]["combined_se"] <= se_cap
    out["criteria"] = truth_criteria(sc, out["arms"]["fusion"]["T_hat"], out["arms"]["fusion"]["combined_se"], delta)
    return out


def confirm_scenario(sc: Scenario, a: dict, base: Base, store: Store, many, blocks, log=lambda *x: None) -> dict:
    """Stage B + truth confirmation over the candidate order with the cumulative counters of SAP v1.3: a not-placeable
    candidate does not use the retune (3 of them end the search); a second truth failure, an SE cap not reached at the
    full budget, or an exhausted candidate list make the scenario inconclusive."""
    d = DESIGNS[sc.design]
    out = {"scenario": sc.index, "design": sc.design, "candidates": [], "counters": {"not_placeable": 0, "truth_failures": 0}}
    attempt, final, n_truth = 0, None, 0
    for k, tau in enumerate(a["candidates"]):
        cand = a["grid"][str(tau)]
        rec = {"k": k, "tau": tau, "stage_a": {x: cand[x] for x in ("lambda2", "sigma", "mean", "sd")}}
        rec["stage_b"] = stage_b(sc, base, cand, k, a["lambda2_max"], a["beta0"], store, many)
        if not rec["stage_b"]["placeable"]:
            out["counters"]["not_placeable"] += 1
            rec["outcome"] = "not_placeable"
            out["candidates"].append(rec)
            log(f"scenario {sc.index}: candidate {k} tau {tau} not placeable: {rec['stage_b']['reason']}")
            if out["counters"]["not_placeable"] >= MAX_NOT_PLACEABLE:
                final = ("inconclusive", [f"{MAX_NOT_PLACEABLE} not-placeable candidates"], None)
                break
            continue
        p = Params(rec["stage_b"]["lambda2"], rec["stage_b"]["sigma"], tau, a["beta0"])
        rec["truth"] = t = estimate_truth(sc, p, attempt, store, blocks)
        n_truth += 1
        f = t["arms"]["fusion"]
        log(f"scenario {sc.index}: candidate {k} tau {tau} placed (n_B {rec['stage_b']['n_b']}, {rec['stage_b']['steps']} steps); "
            f"truth attempt {attempt}: T={f['T_hat']:.5f} SE={f['combined_se']:.5f} n={f['n_draws_total']} criteria={t['criteria']}")
        if not t["se_cap_reached"]:
            rec["outcome"] = "se_cap_not_reached"
            out["candidates"].append(rec)
            final = ("inconclusive", [f"combined SE {f['combined_se']:.5f} above the cap {TRUTH_SE_CAP} at the full truth budget"], None)
            break
        if t["criteria"]["met"]:
            rec["outcome"] = "pass"
            out["candidates"].append(rec)
            reasons = []
            if sc.instability == "m3" and f["per_fit_sd"] < d["sd_floor"]:
                reasons.append(f"truth-stream per-fit SD {f['per_fit_sd']:.4f} below the run-matched phase-1 SD {d['sd_floor']}")
            final = ("pass" if not reasons else "inconclusive", reasons, (k, attempt, p, f["per_fit_sd"]))
            break
        rec["outcome"] = "truth_fail"
        out["candidates"].append(rec)
        out["counters"]["truth_failures"] += 1
        attempt += 1
        if out["counters"]["truth_failures"] >= MAX_TRUTH_FAILURES:
            final = ("inconclusive", ["second truth failure"], None)
            break
    if final is None:
        final = ("inconclusive", ["no admissible candidate" if not a["candidates"] else "no further candidate after a truth failure"], None)
    status, reasons, active = final
    out["final"] = {"status": status, "reasons": reasons, "truth_attempts": n_truth,
                    "active_candidate": None if active is None else active[0], "active_attempt": None if active is None else active[1],
                    "active": None if active is None else asdict(active[2])}
    if sc.instability == "m3" and active is not None:
        sd = active[3]
        out["final"]["label"] = f"instability, SD {sd:.4f}" + ("" if sd >= d["sd_target"] else f" (target {d['sd_target']} not reached)")
    return out


def active_params(entry: dict) -> tuple[Params, int] | None:
    """The one confirmed candidate of a truth.json entry and the truth attempt that confirmed it; None if the scenario
    has no confirmed truth (then nothing downstream may use it)."""
    f = entry.get("final") or {}
    if f.get("status") != "pass" or f.get("active") is None:
        return None
    return Params(**f["active"]), f["active_attempt"]


def structure_record(sc: Scenario, p: Params, attempt: int) -> dict:
    """M4: within-patient label correlation, class support per test fold, score correlations within classes
    (reference population 0 of the confirming attempt and the cohort of truth draw j = 0, r = 0)."""
    base = ref_base(0, attempt)
    pop = population(base, sc, p)
    two = np.flatnonzero(np.bincount(base.patient) == 2)
    first = np.searchsorted(base.patient, two)
    label_corr = float(np.corrcoef(pop.cohort.y[first], pop.cohort.y[first + 1])[0, 1])
    rng = np.random.default_rng(DRAW_SEEDS[attempt])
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


# --- one validation replication and the gate -------------------------------------------------------------------

def replicate(sc: Scenario, p: Params, pop: Population, seed: int, delta=DELTA, n_boot=N_BOOT) -> dict:
    """One validation replication: cohort, J fits, intervals (a) and (b) for the fusion (gated) and late-like arms,
    the decision outcomes and the conditional truth (mean population delta of the J fits on reference population 0)."""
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
    return out


def summarise(sc: Scenario, reps: list[dict], truth: dict | None, confirmed: bool, gate_eligible=True, delta=DELTA) -> dict:
    """Exclusion count, Clopper-Pearson bound and the reported-not-gated rates for one scenario. `truth` maps each arm
    to its own unconditional truth (None when the scenario has no confirmed truth). A scenario passes only when it is
    gated, its truth is confirmed, it has the frozen 1,000 replications and the bound is <= 0.025; benchmark
    summaries (gate_eligible=False) never carry a pass."""
    n = len(reps)
    out = {"scenario": sc.index, "design": sc.design, "gated": sc.gated, "n_replications": n, "truth_confirmed": confirmed, "arms": {}}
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
        t = (truth or {}).get(arm)
        if t is None:
            s["unconditional_truth"] = s["b_upper_tail_error_vs_unconditional"] = s["b_coverage_vs_unconditional"] = "unavailable"
        else:
            s["unconditional_truth"] = t
            s["b_upper_tail_error_vs_unconditional"] = float(np.mean(b_hi < t))
            s["b_coverage_vs_unconditional"] = float(np.mean((b_lo <= t) & (t <= b_hi)))
        out["arms"][arm] = s
    if gate_eligible:
        g = out["arms"]["fusion"]
        out["scenario_pass"] = bool(sc.gated and confirmed and n == N_REPLICATIONS and g["clopper_pearson_upper"] <= 0.025)
    else:
        out["gate_evidence"] = False
    return out


def gate_overall(summaries: dict[int, dict | None], truth: dict) -> dict:
    """Overall S1 result. Every one of the 18 scenarios (the two descriptive ones included) needs confirmed truth,
    otherwise S1 is inconclusive (SAP M1). The exclusion count / Clopper-Pearson requirement applies to the 16 gated
    scenarios only: fail if any confirmed gated scenario with 1,000 replications has a bound above 0.025, else
    incomplete if any gated scenario lacks its 1,000 replications, else pass."""
    confirmed = {s: active_params(truth.get(str(s), {})) is not None for s in SCENARIOS}
    per = {}
    for s in GATED:
        sm = summaries.get(s)
        if not confirmed[s]:
            per[s] = "inconclusive"
        elif sm is None or sm["n_replications"] != N_REPLICATIONS:
            per[s] = "incomplete"
        else:
            per[s] = "pass" if sm["arms"]["fusion"]["clopper_pearson_upper"] <= 0.025 else "fail"
    states = set(per.values())
    if not all(confirmed.values()):
        status = "inconclusive"
    else:
        status = "fail" if "fail" in states else "incomplete" if "incomplete" in states else "pass"
    return {"status": status, "gated_scenarios": {str(s): per[s] for s in GATED},
            "truth_confirmed": {str(s): confirmed[s] for s in SCENARIOS},
            "scenarios_without_confirmed_truth": [s for s in SCENARIOS if not confirmed[s]],
            "n_gated": len(GATED), "replications_required": N_REPLICATIONS}


def truth_by_arm(entry: dict) -> dict | None:
    """Each arm's unconditional truth from the confirmed attempt of a truth.json entry."""
    act = active_params(entry)
    if act is None:
        return None
    t = entry["candidates"][entry["final"]["active_candidate"]]["truth"]["arms"]
    return {arm: t[arm]["T_hat"] for arm in t}


# --- parallel driver -------------------------------------------------------------------------------------------

_W = {}  # per-worker caches


def _init():
    threadpool_limits(1)
    _W.clear()


def _cached(kind, key, make):
    if _W.get(kind, (None,))[0] != key:  # one cached object per kind per worker
        _W[kind] = (key, make())
    return _W[kind][1]


def _tuning_pop(sc: Scenario, p: Params) -> Population:
    base = _cached("tuning_base", TUNING_POP_SEED, tuning_base)
    return _cached("tuning_pop", (sc.index, p.lambda2, p.sigma, p.tau), lambda: population(base, sc, p))


def _ref_pop(sc: Scenario, p: Params, r: int, attempt: int) -> Population:
    return _cached("ref_pop", (sc.index, p.lambda2, p.sigma, p.tau, r, attempt), lambda: population(ref_base(r, attempt), sc, p))


def _timed(fn, *args):
    t0, c0 = time.perf_counter(), time.process_time()
    out = fn(*args)
    return out, {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0}


def _tune_job(index, out_dir):
    sc = SCENARIOS[index]
    out, timing = _timed(stage_a, sc, tuning_base(), Store(Path(out_dir) / "progress" / f"tune_{index:02d}.jsonl"))
    return index, out, timing


def _chunk_job(index, params, seed0, n):
    sc, p = SCENARIOS[index], Params(**params)
    return _timed(tuning_deltas, sc, p, _tuning_pop(sc, p), seed0, n)


def _block_job(index, params, attempt, r, j0, j1):
    sc, p = SCENARIOS[index], Params(**params)
    return _timed(truth_deltas, sc, p, _ref_pop(sc, p, r, attempt), attempt, r, j0, j1)


def _rep_job(index, params, attempt, i, rep_fn=None):
    """Validation replication i of scenario `index`: the seed is 100,000 * index + i whatever process runs it."""
    sc, p = SCENARIOS[index], Params(**params)
    seed = VALIDATION_SEED * index + i
    if rep_fn is not None:
        return index, rep_fn(sc, p, seed)
    out, timing = _timed(replicate, sc, p, _ref_pop(sc, p, 0, attempt), seed)
    return index, {**out, "timing": timing}


def _pool(workers):
    return ProcessPoolExecutor(workers or os.cpu_count(), initializer=_init)


def _dump(path: Path, obj):
    """Atomic write: the file is either its previous content or the complete new content, never a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _scenarios(arg) -> list[int]:
    return sorted(SCENARIOS) if arg == "all" else [int(s) for s in arg.split(",")]


def _record_timing(out_dir: Path, kind: str, index, timing):
    t = _load(out_dir / "timing.json")
    t.setdefault(kind, {})[str(index)] = timing
    _dump(out_dir / "timing.json", t)


def _progress_dir(out_dir: Path) -> Path:
    d = out_dir / "progress"
    d.mkdir(parents=True, exist_ok=True)
    (d / ".gitignore").write_text("*\n!.gitignore\n")
    return d


def cmd_tune(args):
    _progress_dir(args.out)
    out = _load(args.out / "params.json")
    with _pool(args.workers) as ex:
        idx = _scenarios(args.scenarios)
        for index, a, timing in ex.map(_tune_job, idx, [str(args.out)] * len(idx)):
            out[str(index)] = a
            _record_timing(args.out, "tune_stage_a", index, timing)
            adm = [g["tau"] for g in a["grid"].values() if g["admissible"]]
            print(f"scenario {index}: admissible tau {adm}, candidates {a['candidates']}, lambda2_max {a['lambda2_max']:.4f}, "
                  f"Stage-A draws {a['n_stage_a_draws']}, cpu {timing['cpu_s']:.0f}s", flush=True)
            _dump(args.out / "params.json", out)


def cmd_truth(args):
    progress = _progress_dir(args.out)
    params, out = _load(args.out / "params.json"), _load(args.out / "truth.json")
    base = tuning_base()
    with _pool(args.workers) as ex:
        for index in _scenarios(args.scenarios):
            sc, a = SCENARIOS[index], params[str(index)]
            cpu = {"cpu_s": 0.0}

            def many(p, specs):  # yields each chunk as it completes, in spec order, so stage_b stores it at once
                return _stream(ex.map(_chunk_job, [index] * len(specs), [asdict(p)] * len(specs), *zip(*specs)), cpu)

            def blocks(p, attempt, specs):  # one truth block (all populations) is one stored unit
                return list(_stream(ex.map(_block_job, [index] * len(specs), [asdict(p)] * len(specs), [attempt] * len(specs), *zip(*specs)), cpu))
            t0 = time.perf_counter()
            entry = confirm_scenario(sc, a, base, Store(progress / f"truth_{index:02d}.jsonl"), many, blocks, print)
            act = active_params(entry)
            last = [c for c in entry["candidates"] if c["stage_b"]["placeable"]]
            if act is not None:
                entry["m4"] = structure_record(sc, act[0], act[1])
            elif last:
                entry["m4"] = structure_record(sc, Params(**last[-1]["truth"]["params"]), last[-1]["truth"]["attempt"])
            out[str(index)] = entry
            _record_timing(args.out, "truth_stage_b_and_confirmation", index, {"wall_s": time.perf_counter() - t0, "worker_cpu_s": cpu["cpu_s"]})
            print(f"scenario {index}: {entry['final']}", flush=True)
            _dump(args.out / "truth.json", out)


def _stream(results, cpu: dict):
    """Yield each (value, timing) result's value as the executor delivers it (submission order), adding up CPU time."""
    for v, t in results:
        cpu["cpu_s"] += t["cpu_s"]
        yield v


def _run(ex, truth, index, reps, store: Store | None = None, rep_fn=None) -> list[dict]:
    """Replications `reps` of scenario `index` with its confirmed candidate; completed replications in `store` are
    reused. Results are returned in replication order whatever the worker schedule."""
    act = active_params(truth[str(index)])
    if act is None:
        raise ValueError(f"scenario {index} has no confirmed truth; it cannot be validated")
    p, attempt = act
    done = {} if store is None else {int(k.split("|")[1]): v for k, v in store.data.items() if k.startswith("R|")}
    todo = [i for i in reps if i not in done]
    results = dict(done)
    for _, rep in ex.map(_rep_job, [index] * len(todo), [asdict(p)] * len(todo), [attempt] * len(todo), todo, [rep_fn] * len(todo), chunksize=1):
        i = rep["seed"] - VALIDATION_SEED * index
        results[i] = rep
        if store is not None:
            store.put(f"R|{i}", rep)
    return [results[i] for i in reps]


def _strip_timing(rep: dict) -> dict:
    return {k: v for k, v in rep.items() if k != "timing"}


def cmd_benchmark(args):
    truth = _load(args.out / "truth.json")
    idx = [i for i in _scenarios(args.scenarios) if active_params(truth.get(str(i), {})) is not None]
    skipped = [i for i in _scenarios(args.scenarios) if i not in idx]
    reps = range(1, args.reps + 1)
    out = {"note": "Benchmark replications with the confirmed candidate; timing in timing.json. NOT gate evidence.",
           "n_replications_per_scenario": args.reps, "n_bootstrap": N_BOOT, "scenarios": {}, "skipped_unconfirmed": skipped}
    timing = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count_logical": os.cpu_count(),
                          "workers": args.workers or os.cpu_count()}, "scenarios": {}}
    t0, c0 = time.perf_counter(), time.process_time()
    if idx:
        p, attempt = active_params(truth[str(idx[0])])
        population(ref_base(0, attempt), SCENARIOS[idx[0]], p)
    timing["reference_population_generation"] = {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                                                 "memory_mb_estimate": 3 * POP_PATIENTS * (1 + P_TWO_IMAGES) * (1 + N_META) * 8 / 1e6}
    total = 0.0
    with _pool(args.workers) as ex:
        for index in idx:
            t0 = time.perf_counter()
            res = _run(ex, truth, index, reps)
            wall = time.perf_counter() - t0
            cpu = float(np.mean([r["timing"]["cpu_s"] for r in res]))
            sc = SCENARIOS[index]
            n_design = sum(s.design == sc.design for s in SCENARIOS.values())
            full = cpu * N_REPLICATIONS * n_design / 3600
            total += full
            timing["scenarios"][str(index)] = {"wall_s": wall, "cpu_s_per_replication": cpu,
                                               "cpu_s_per_replication_sd": float(np.std([r["timing"]["cpu_s"] for r in res], ddof=1)),
                                               "wall_s_per_replication": float(np.mean([r["timing"]["wall_s"] for r in res])),
                                               "extrapolated_cpu_hours_full_design": full, "scenarios_in_design": n_design}
            out["scenarios"][str(index)] = {"design": sc.design, "summary": summarise(sc, res, truth_by_arm(truth[str(index)]), True, gate_eligible=False),
                                            "replications": [_strip_timing(r) for r in res]}
            print(f"scenario {index}: {cpu:.2f} CPU-s per replication, {wall:.1f} s wall for {args.reps}", flush=True)
    timing["extrapolated_cpu_hours_full_s1"] = total
    timing["note"] = "18 scenarios x 1,000 replications (16 gated + 2 descriptive); excludes the tuning and truth streams"
    _dump(args.out / "benchmark.json", out)
    _record_timing(args.out, "benchmark", "all", timing)
    print(f"full S1 (18 scenarios x 1,000 replications): about {total:.1f} CPU-hours", flush=True)


def cmd_run(args):
    progress = _progress_dir(args.out)
    truth = _load(args.out / "truth.json")
    summaries = {}
    with _pool(args.workers) as ex:
        for index in _scenarios(args.scenarios):
            sc = SCENARIOS[index]
            if active_params(truth.get(str(index), {})) is None:
                print(f"scenario {index}: no confirmed truth, not run (inconclusive)", flush=True)
                continue
            t0 = time.perf_counter()
            res = _run(ex, truth, index, range(1, args.reps + 1), Store(progress / f"run_{index:02d}.jsonl"))
            s = summarise(sc, res, truth_by_arm(truth[str(index)]), True)
            summaries[index] = s
            _dump(args.out / "run" / f"scenario_{index:02d}.json", {"summary": s, "replications": [_strip_timing(r) for r in res]})
            _record_timing(args.out, "run", index, {"wall_s": time.perf_counter() - t0,
                                                    "cpu_s": float(sum(r.get("timing", {}).get("cpu_s", 0) for r in res))})
            print(f"scenario {index}: x = {s['arms']['fusion']['exclusion_count']} / {len(res)}, "
                  f"CP upper = {s['arms']['fusion']['clopper_pearson_upper']:.4f}, scenario pass = {s['scenario_pass']}", flush=True)
    for f in (args.out / "run").glob("scenario_*.json"):  # all scenarios run so far, this call or earlier
        s = _load(f)["summary"]
        summaries[s["scenario"]] = s
    gate = gate_overall(summaries, truth)
    _dump(args.out / "run" / "gate.json", gate)
    print(f"S1 gate: {gate['status']} ({gate['gated_scenarios']})", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("tune", cmd_tune), ("truth", cmd_truth), ("run", cmd_run)):
        s = sub.add_parser(name)
        s.add_argument("--scenarios", default="all")
        if name == "run":
            s.add_argument("--reps", type=int, default=N_REPLICATIONS)
        s.set_defaults(fn=fn)
    b = sub.add_parser("benchmark")
    b.add_argument("--scenarios", default="1,10")
    b.add_argument("--reps", type=int, default=10)
    b.set_defaults(fn=cmd_benchmark)
    args = ap.parse_args(argv)
    threadpool_limits(1)
    args.fn(args)


if __name__ == "__main__":
    main()
