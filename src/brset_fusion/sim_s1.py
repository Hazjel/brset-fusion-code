"""Simulation gate S1 of the phase-2 SAP (docs/analysis-plan-phase2.md, section 7). Synthetic data only, CPU.

    python -m brset_fusion.sim_s1 tune       # sigma, kappa, tau, beta0 per scenario -> sim/s1/params.json
    python -m brset_fusion.sim_s1 truth      # unconditional truth with Monte Carlo SE -> sim/s1/truth.json
    python -m brset_fusion.sim_s1 benchmark  # 10 replications of scenarios 1 and 9, CPU time -> sim/s1/benchmark.json
    python -m brset_fusion.sim_s1 run        # gate replications (S1b) -> sim/s1/run/
    python -m brset_fusion.sim_s1 feasibility  # reachable gain under the frozen generator -> sim/s1/feasibility.json

Seed streams (section 7): tuning 10,000-10,999 (draw i of round k: seed [10,000 + i, k]); truth 20,000 onward
(draw i of attempt a: 20,000 + 2,000a + i, shared by all scenarios) with the evaluation population at 29,999;
validation replication i of scenario s: 100,000 s + i, split by `Generator.spawn` into data, partition, fits and
bootstrap. Each process computes its own replications from these seeds, so results do not depend on worker order.

Implementation choices that the SAP leaves open (stated here, not decided silently; see the task report):
the tuning stream evaluates on the frozen seed-29,999 population; LR inputs (x and metadata) are all
standardised on train, as in the phase-1 LR pipeline; the training-instability noise perturbs all 8 standardised
metadata coefficients (4 values + 4 indicators); tuning targets the centre of each truth window."""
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .inference import Fold, auroc, clopper_pearson_upper, corrected_cv_t, fold_deltas, h1_supported, paired_patient_bootstrap

DELTA = 0.02  # D1
DESIGNS = {"D": dict(n_patients=1346, repeats=5, prevalence=0.23, missing={"m1": 0.33, "m3": 0.26, "m4": 0.34}),
           "F": dict(n_patients=8524, repeats=1, prevalence=0.057, missing={"m1": 0.33, "m3": 0.88, "m4": 0.89})}
FOLDS = 5
P_TWO_IMAGES = 0.91
RHO_BASE, RHO_STRESS = 0.5, 0.9
IMAGE_AUROC = 0.97
MISSING_SLOPE = 1.5  # P(miss) = logistic(beta0 - 1.5 u)
DELTA_SD = 0.019  # target SD of per-fit population delta under training instability
N_BOOT = 2000
POP_PATIENTS, POP_SEED = 200_000, 29_999
TUNING_SEED, TRUTH_SEED, VALIDATION_SEED = 10_000, 20_000, 100_000
TRUTH_BLOCK, TRUTH_MAX, TRUTH_SE_MAX = 400, 2000, 0.0005
N_META = 8  # m1-m4 + 4 missing indicators
OUT = Path("sim/s1")


@dataclass(frozen=True)
class Scenario:
    index: int
    design: str
    truth: str  # boundary | interior | zero
    rho: float = RHO_BASE
    dd_missing: bool = False
    instability: bool = False

    @property
    def gated(self):
        return self.truth != "zero"

    def window(self, delta):
        return {"boundary": (delta - 0.001, delta), "interior": (delta + 0.009, delta + 0.011),
                "zero": (-0.001, 0.001)}[self.truth]

    def target(self, delta):
        lo, hi = self.window(delta)
        return (lo + hi) / 2


_ALL = dict(rho=RHO_STRESS, dd_missing=True, instability=True)
_SETTINGS = [("boundary", {}), ("boundary", dict(rho=RHO_STRESS)), ("boundary", dict(dd_missing=True)),
             ("boundary", dict(instability=True)), ("boundary", _ALL), ("interior", {}), ("interior", _ALL), ("zero", {})]
SCENARIOS = {i + 1 + 8 * d: Scenario(i + 1 + 8 * d, design, truth, **kw)
             for d, design in enumerate("DF") for i, (truth, kw) in enumerate(_SETTINGS)}


@dataclass
class Params:
    sigma: float
    kappa: float
    tau: float = 0.0
    beta0: dict | None = None  # disease-dependent missingness intercepts for m3, m4
    diagnostics: dict = field(default_factory=dict)


# --- generator -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Base:
    """Parameter-free random draws for one cohort; `realise` turns them into data for given parameters."""
    patient: np.ndarray  # image -> patient index
    u: np.ndarray  # patient latent disease
    e: np.ndarray  # image latent noise
    eps: np.ndarray  # image feature noise
    m1: np.ndarray
    m2: np.ndarray
    n3: np.ndarray
    n4: np.ndarray
    u_miss: np.ndarray  # (3, n_patients) uniforms for m1, m3, m4 missingness

    @property
    def n_patients(self):
        return len(self.u)


@dataclass(frozen=True)
class Cohort:
    y: np.ndarray
    X: np.ndarray  # columns: x, m1, m2, m3, m4, miss1, miss2, miss3, miss4 (nan where missing)
    patient: np.ndarray
    n_patients: int

    @property
    def y_patient(self):
        return np.bincount(self.patient, self.y, self.n_patients) > 0


def draw_base(rng, n_patients) -> Base:
    n_img = np.where(rng.random(n_patients) < P_TWO_IMAGES, 2, 1)
    n = int(n_img.sum())
    return Base(np.repeat(np.arange(n_patients), n_img), rng.normal(size=n_patients), rng.normal(size=n),
                rng.normal(size=n), rng.normal(size=n_patients), (rng.random(n_patients) < 0.5).astype(float),
                rng.normal(size=n_patients), rng.normal(size=n_patients), rng.random((3, n_patients)))


def threshold(prevalence) -> float:
    """c with P(z > c) = prevalence for z ~ N(0, 1)."""
    return NormalDist().inv_cdf(1 - prevalence)


def missing_intercept(rate, slope=MISSING_SLOPE, n_nodes=80) -> float:
    """beta0 with E_u[logistic(beta0 - slope u)] = rate, u ~ N(0, 1) (Gauss-Hermite quadrature + bisection)."""
    x, w = hermegauss(n_nodes)
    w = w / w.sum()
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (w * expit(mid - slope * x)).sum() < rate else (lo, mid)
    return (lo + hi) / 2


def realise(base: Base, sc: Scenario, p: Params) -> Cohort:
    d = DESIGNS[sc.design]
    z = np.sqrt(sc.rho) * base.u[base.patient] + np.sqrt(1 - sc.rho) * base.e
    y = (z > threshold(d["prevalence"])).astype(float)
    x = z + p.sigma * base.eps
    m3 = p.kappa * base.u + np.sqrt(1 - p.kappa ** 2) * base.n3
    m4 = (p.kappa * base.u + np.sqrt(1 - p.kappa ** 2) * base.n4 > 0).astype(float)
    rates = [np.full(base.n_patients, d["missing"]["m1"])] + [
        expit(p.beta0[k] - MISSING_SLOPE * base.u) if sc.dd_missing else np.full(base.n_patients, d["missing"][k])
        for k in ("m3", "m4")]
    miss1, miss3, miss4 = (base.u_miss[i] < rates[i] for i in range(3))
    meta = np.column_stack([np.where(miss1, np.nan, base.m1), base.m2, np.where(miss3, np.nan, m3),
                            np.where(miss4, np.nan, m4), miss1, np.zeros(base.n_patients), miss3, miss4])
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
        score = (X with nan -> medians) @ w + b. Used for the large evaluation population."""
        b = self._pipeline_score(arm, np.zeros((1, 1 + N_META)))[0]
        return self._pipeline_score(arm, np.eye(1 + N_META)) - b, b, self.fusion[0].statistics_

    def score(self, arm, X) -> np.ndarray:
        w, b, med = self.linear(arm)
        return np.where(np.isnan(X), med, X) @ w + b


def fit_arms(c: Cohort, part, tau=0.0, rng=None, late=True) -> Fit:
    """Image only: LR on x. Fusion: LR on [x, metadata imputed + standardised on train, indicators], with
    N(0, tau^2) noise on its standardised metadata coefficients. Late-like: LR on [image logit, metadata] on val_a."""
    tr = part[c.patient] == 0
    fit = Fit(_lr().fit(c.X[tr, :1], c.y[tr]), _lr().fit(c.X[tr], c.y[tr]))
    if tau:
        fit.fusion[-1].coef_[0, 1:] += tau * rng.normal(size=N_META)
    if late:
        va = part[c.patient] == 1
        fit.late = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)).fit(
            np.column_stack([fit.score("image", c.X[va]), fit._meta(c.X[va])]), c.y[va])
    return fit


# --- evaluation population -------------------------------------------------------------------------------------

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


def oracle_delta(base: Base, sc: Scenario, p: Params) -> float:
    """Ceiling of the fusion gain: AUROC of the Bayes-optimal score given x and the patient latent u itself
    (kappa = 1, nothing missing), minus the image-only AUROC, on the population `base`."""
    c = realise(base, sc, p)
    score = c.X[:, 0] / p.sigma ** 2 + np.sqrt(sc.rho) * base.u[base.patient] / (1 - sc.rho)
    return auroc(score, c.y) - auroc(c.X[:, 0], c.y)


# --- one training draw and one replication ---------------------------------------------------------------------

def one_fit(sc: Scenario, p: Params, rng, late=False, noise_sign=1.0) -> Fit:
    """A fresh cohort, one partition and one fit (the unit of the tuning and truth streams)."""
    r_data, r_part, r_fit = rng.spawn(3)
    c = realise(draw_base(r_data, DESIGNS[sc.design]["n_patients"]), sc, p)
    part = partition(r_part, c.y_patient, 1)[0]
    return fit_arms(c, part, noise_sign * p.tau, r_fit, late)


def replicate(sc: Scenario, p: Params, pop: Population, seed: int, delta=DELTA, n_boot=N_BOOT) -> dict:
    """One validation replication: cohort, J fits, intervals (a) and (b) for the fusion (gated) and late-like arms,
    the decision outcomes and the conditional truth (mean population delta of the J fits)."""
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
        s = {"false_exclusion_count": int(x_err), "clopper_pearson_upper": clopper_pearson_upper(x_err, n),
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


# --- tuning (tuning stream) ------------------------------------------------------------------------------------

def _bisect(f, lo, hi, n_iter):
    """Root of an increasing f on [lo, hi]; the bracket must change sign."""
    if not (f(lo) <= 0 <= f(hi)):
        raise RuntimeError(f"bisection bracket [{lo}, {hi}] does not change sign")
    for _ in range(n_iter):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def tune_sigma(pop_base: Base, design, n_iter=40) -> float:
    """sigma with image-only population AUROC = 0.97 on the frozen population (depends on the prevalence only)."""
    sc, c = Scenario(0, design, "zero"), threshold(DESIGNS[design]["prevalence"])
    z = np.sqrt(sc.rho) * pop_base.u[pop_base.patient] + np.sqrt(1 - sc.rho) * pop_base.e
    y = (z > c).astype(float)
    return _bisect(lambda s: IMAGE_AUROC - auroc(z + s * pop_base.eps, y), 0.0, 3.0, n_iter)


def tuning_deltas(sc: Scenario, p: Params, pop: Population, n_draws, round_):
    """Population delta of `n_draws` independent fits from the tuning stream (common random numbers across calls
    with the same round). Under training instability each draw is evaluated with +noise and -noise (antithetic);
    returns (mean estimates per draw, all per-fit deltas)."""
    means, all_ = [], []
    for i in range(n_draws):
        rng = np.random.default_rng([TUNING_SEED + i % 1000, round_, i // 1000])
        if sc.instability and p.tau:
            state = rng.bit_generator.state
            d1 = pop.delta(one_fit(sc, p, rng, noise_sign=1.0), "fusion")
            rng.bit_generator.state = state
            d2 = pop.delta(one_fit(sc, p, rng, noise_sign=-1.0), "fusion")
            means.append((d1 + d2) / 2)
            all_ += [d1, d2]
        else:
            d1 = pop.delta(one_fit(sc, p, rng), "fusion")
            means.append(d1)
            all_.append(d1)
    return np.array(means), np.array(all_)


def tune_scenario(sc: Scenario, pop_base: Base, n_draws=1000, round_=0, n_iter=14, delta=DELTA) -> Params:
    d = DESIGNS[sc.design]
    p = Params(tune_sigma(pop_base, sc.design), 0.0,
               beta0={k: missing_intercept(d["missing"][k]) for k in ("m3", "m4")} if sc.dd_missing else None)
    target = sc.target(delta)
    log = []

    def mean_at(kappa):
        p.kappa = kappa
        m, _ = tuning_deltas(sc, p, population(pop_base, sc, p), n_draws, round_)
        log.append({"kappa": kappa, "tau": p.tau, "mean": float(m.mean()), "se": float(m.std(ddof=1) / np.sqrt(len(m)))})
        return float(m.mean()) - target

    def sd_at(tau):
        p.tau = tau
        _, a = tuning_deltas(sc, p, population(pop_base, sc, p), n_draws, round_)
        log.append({"kappa": p.kappa, "tau": tau, "sd": float(a.std(ddof=1))})
        return float(a.std(ddof=1)) - DELTA_SD

    p.kappa = _bisect(mean_at, 0.0, 0.999, n_iter)
    if sc.instability:
        for _ in range(3):  # alternate tau (SD target) and kappa (mean target) until both hold
            p.tau = _bisect(sd_at, 0.0, 2.0, n_iter)
            p.kappa = _bisect(mean_at, max(p.kappa - 0.2, 0.0), min(p.kappa + 0.2, 0.999), n_iter)
            if abs(sd_at(p.tau)) < 0.0005:
                break
    p.diagnostics = {"target": target, "n_draws": n_draws, "round": round_, "n_evaluations": len(log),
                     "final_mean": [x for x in log if "mean" in x][-1], "final_sd": ([x for x in log if "sd" in x] or [None])[-1]}
    return p


# --- truth (truth stream) --------------------------------------------------------------------------------------

def estimate_truth(sc: Scenario, p: Params, pop: Population, attempt=0, delta=DELTA, block=TRUTH_BLOCK,
                   max_draws=TRUTH_MAX, se_max=TRUTH_SE_MAX) -> dict:
    """Mean population delta over independent training draws of one fit, in blocks of `block` draws until the
    Monte Carlo SE is <= se_max, up to `max_draws`; then the window check of section 7."""
    t0 = time.process_time()
    vals = []
    for i in range(max_draws):
        rng = np.random.default_rng(TRUTH_SEED + 2000 * attempt + i)
        vals.append(pop.delta(one_fit(sc, p, rng), "fusion"))
        if len(vals) % block == 0 and np.std(vals, ddof=1) / np.sqrt(len(vals)) <= se_max:
            break
    v = np.array(vals)
    est, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    lo, hi = sc.window(delta)
    return {"scenario": sc.index, "attempt": attempt, "estimate": est, "mc_se": se, "n_draws": len(v),
            "fit_sd": float(v.std(ddof=1)), "window": [lo, hi], "se_ok": se <= se_max,
            "in_window": lo <= est <= hi, "meets_tolerance": se <= se_max and lo <= est <= hi, "cpu_s": time.process_time() - t0}


# --- parallel driver -------------------------------------------------------------------------------------------

_W = {}  # per-worker state: population base and realised populations


def _init():
    threadpool_limits(1)
    _W["base"] = draw_base(np.random.default_rng(POP_SEED), POP_PATIENTS)
    _W["pop"] = {}


def _pop(sc: Scenario, p: Params) -> Population:
    key = (sc.index, p.sigma, p.kappa, p.tau)
    if key not in _W["pop"]:
        _W["pop"] = {key: population(_W["base"], sc, p)}  # one cached population per worker
    return _W["pop"][key]


def _tune_job(index, n_draws, round_):
    p = tune_scenario(SCENARIOS[index], _W["base"], n_draws, round_)
    return index, asdict(p)


def _truth_job(index, params, attempt):
    sc, p = SCENARIOS[index], Params(**params)
    return index, estimate_truth(sc, p, _pop(sc, p), attempt)


def _rep_job(index, params, i):
    sc, p = SCENARIOS[index], Params(**params)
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


def cmd_tune(args):
    out = _load(args.out / "params.json")
    with _pool(args.workers) as ex:
        idx = _scenarios(args.scenarios)
        for index, p in ex.map(_tune_job, idx, [args.draws] * len(idx), [args.round] * len(idx)):
            out[str(index)] = p
            print(f"scenario {index}: {p}", flush=True)
            _dump(args.out / "params.json", out)


def cmd_truth(args):
    params, out = _load(args.out / "params.json"), _load(args.out / "truth.json")
    idx = _scenarios(args.scenarios)
    with _pool(args.workers) as ex:
        for index, t in ex.map(_truth_job, idx, [params[str(i)] for i in idx], [args.attempt] * len(idx)):
            out[str(index)] = t
            print(f"scenario {index}: {t}", flush=True)
            _dump(args.out / "truth.json", out)


def _run(ex, params, indices, reps):
    jobs = [(i, params[str(i)], r) for i in indices for r in reps]
    results = {i: [] for i in indices}
    for index, rep in ex.map(_rep_job, *zip(*jobs), chunksize=1):
        results[index].append(rep)
    return results


TIMING_KAPPA = 0.999


def _timing_params(index) -> dict:
    """Fixed, untuned parameters for a timing-only benchmark: tuned sigma, kappa = 0.999, no stress."""
    _init()
    return asdict(Params(tune_sigma(_W["base"], SCENARIOS[index].design), TIMING_KAPPA))


def cmd_feasibility(args):
    """Reachable fusion gain under the frozen generator: oracle ceiling and the LR arm at kappa = 0.999."""
    _init()
    base = _W["base"]
    out = {"note": "Feasibility of the frozen S1 generator (SAP section 7), measured on the frozen seed-29,999 population "
                   "of 200,000 patients; synthetic aggregates only. oracle = Bayes-optimal score given x and the patient "
                   "latent u (kappa = 1, nothing missing); lr_fusion = mean population delta of the fusion LR arm at "
                   "kappa = 0.999 over independent training draws from the tuning stream (base missingness).",
           "delta": DELTA, "designs": {}}
    for design in "DF":
        sigma = tune_sigma(base, design)
        d = {"sigma": sigma, "c": threshold(DESIGNS[design]["prevalence"]), "rho": {}}
        for rho in (RHO_BASE, RHO_STRESS):
            sc = Scenario(0, design, "boundary", rho=rho)
            p = Params(sigma, TIMING_KAPPA)
            m, _ = tuning_deltas(sc, p, population(base, sc, p), args.draws, 0)
            d["rho"][str(rho)] = {"oracle_ceiling_delta": oracle_delta(base, sc, p),
                                  "lr_fusion_delta_at_kappa_0.999": float(m.mean()),
                                  "lr_fusion_delta_mc_se": float(m.std(ddof=1) / np.sqrt(len(m))), "n_draws": len(m)}
            print(design, rho, d["rho"][str(rho)], flush=True)
        out["designs"][design] = d
    out["conclusion"] = ("No scenario can reach the boundary truth delta = 0.02 or the interior truth 0.03: the kappa "
                         "bisection has no root, so S1 is inconclusive under the frozen generator (PI decision 2026-11-15).")
    _dump(args.out / "feasibility.json", out)


def cmd_benchmark(args):
    idx = _scenarios(args.scenarios)
    params = {str(i): _timing_params(i) for i in idx} if args.timing_only else _load(args.out / "params.json")
    truth = _load(args.out / "truth.json")
    reps = range(1, args.reps + 1)
    out = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count_logical": os.cpu_count(),
                       "workers": args.workers or os.cpu_count()}, "n_replications_per_scenario": args.reps,
           "n_bootstrap": N_BOOT, "scenarios": {}}
    if args.timing_only:
        out["note"] = ("TIMING ONLY, NOT AN S1 RESULT: fixed kappa = 0.999 and tuned sigma, no stress, no tuned "
                       "parameters; decision outcomes are not recorded. Measures the cost of one replication (cohort, "
                       "J fits, both intervals with B = 2,000, conditional truth on the 200,000-patient population).")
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
            entry = {"design": sc.design, "wall_s": wall, "cpu_s_per_replication": cpu,
                     "cpu_s_per_replication_sd": float(np.std([r["cpu_s"] for r in res], ddof=1)),
                     "wall_s_per_replication": float(np.mean([r["wall_s"] for r in res])),
                     "extrapolated_cpu_hours_full_design": full, "scenarios_in_design": n_design,
                     "replication_seeds": [r["seed"] for r in res]}
            if not args.timing_only:
                entry["summary"] = summarise(sc, res, truth.get(str(index), {}).get("estimate"))
                entry["replications"] = res
            out["scenarios"][str(index)] = entry
            print(f"scenario {index}: {cpu:.2f} CPU-s per replication, {wall:.1f} s wall for {args.reps}", flush=True)
    out["extrapolated_cpu_hours_full_s1"] = total
    out["extrapolated_cpu_hours_full_s1_note"] = ("16 scenarios x 1,000 replications (14 gated + 2 descriptive); "
                                                  "excludes the tuning and truth streams")
    if truth:
        out["truth_cpu_hours"] = sum(t.get("cpu_s", 0) for t in truth.values()) / 3600
    _dump(args.out / "benchmark.json", out)
    print(f"full S1 (16 scenarios x 1,000 replications): about {total:.1f} CPU-hours", flush=True)


def cmd_run(args):
    params, truth = _load(args.out / "params.json"), _load(args.out / "truth.json")
    with _pool(args.workers) as ex:
        for index in _scenarios(args.scenarios):
            res = _run(ex, params, [index], range(1, args.reps + 1))[index]
            s = summarise(SCENARIOS[index], res, truth.get(str(index), {}).get("estimate"))
            _dump(args.out / "run" / f"scenario_{index:02d}.json", {"summary": s, "replications": res})
            print(f"scenario {index}: x = {s['arms']['fusion']['false_exclusion_count']} / {len(res)}, "
                  f"CP upper = {s['arms']['fusion']['clopper_pearson_upper']:.4f}, pass = {s['gate_pass']}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--scenarios", default="all")
    t.add_argument("--draws", type=int, default=1000)
    t.add_argument("--round", type=int, default=0, help="tuning-stream round (fresh draws for a retune)")
    t.set_defaults(fn=cmd_tune)
    u = sub.add_parser("truth")
    u.add_argument("--scenarios", default="all")
    u.add_argument("--attempt", type=int, default=0, help="truth-stream attempt (fresh seeds after a retune)")
    u.set_defaults(fn=cmd_truth)
    b = sub.add_parser("benchmark")
    b.add_argument("--scenarios", default="1,9")
    b.add_argument("--reps", type=int, default=10)
    b.add_argument("--timing-only", action="store_true", help="fixed kappa = 0.999 instead of params.json; not an S1 result")
    b.set_defaults(fn=cmd_benchmark)
    f = sub.add_parser("feasibility")
    f.add_argument("--draws", type=int, default=200)
    f.set_defaults(fn=cmd_feasibility)
    r = sub.add_parser("run")
    r.add_argument("--scenarios", default="all")
    r.add_argument("--reps", type=int, default=1000)
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    threadpool_limits(1)
    args.fn(args)


if __name__ == "__main__":
    main()
