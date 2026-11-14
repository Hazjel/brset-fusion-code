"""The two H1 intervals of the phase-2 SAP (docs/analysis-plan-phase2.md, section 7), the joint decision rule
and the exact binomial bound of simulation gate S1. Phase 2 and S1 call the same code.

A "fold" is one test fold (r, k) of the repeated CV: labels, the scores of two arms and the patient index of
every image. Patient indices are 0..n_patients-1 over the whole cohort, so one bootstrap resample of patients
applies to every fold of every repeat (arms and repeats stay paired)."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, t as student_t

TEST_TRAIN_RATIO = 0.20 / 0.60  # n_test / n_train of the 60/10/10/20 partition (section 7, interval b)


@dataclass(frozen=True)
class Fold:
    y: np.ndarray
    score_a: np.ndarray  # arm whose gain is tested (fusion)
    score_b: np.ndarray  # reference arm (image only)
    patient: np.ndarray  # integer patient index per image


@dataclass(frozen=True)
class Interval:
    point: float
    lower: float
    upper: float


@dataclass(frozen=True)
class BootstrapInterval(Interval):
    n_skipped: int  # resamples where some test fold lacked one class
    flagged: bool  # more than 1% skipped


def weighted_auroc(score, y, w) -> np.ndarray:
    """AUROC of `score` for labels `y` under each row of integer weights `w` (shape (B, n)); ties count 1/2.
    Returns nan for a row where one class has zero total weight."""
    order = np.argsort(score)
    s, y, w = np.asarray(score)[order], np.asarray(y)[order], np.asarray(w)[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])  # groups of tied scores
    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w, starts, axis=1) - pos
    below = np.cumsum(neg, axis=1) - neg
    w1, w0 = pos.sum(1), neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (below + 0.5 * neg)).sum(1) / (w1 * w0)


def auroc(score, y) -> float:
    """Unweighted AUROC (ties count 1/2); the one-row case of `weighted_auroc`, without the weight matrix."""
    order = np.argsort(score)
    s, y = np.asarray(score)[order], np.asarray(y, float)[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos = np.add.reduceat(y, starts)
    neg = np.diff(np.r_[starts, len(s)]) - pos
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def fold_deltas(folds) -> np.ndarray:
    """Delta_rk = AUROC(a) - AUROC(b) per test fold."""
    return np.array([auroc(f.score_a, f.y) - auroc(f.score_b, f.y) for f in folds])


def paired_patient_bootstrap(folds, n_patients, n_boot=2000, seed=0, chunk=250, flag_at=0.01) -> BootstrapInterval:
    """Interval (a): B patient-level resamples drawn once from the whole cohort and applied to every fold of every
    repeat; a patient drawn m times enters their test fold m times. Delta-hat (mean over folds) is recomputed per
    resample; the interval is the 2.5th and 97.5th percentiles. Resamples where any fold lacks one class are
    skipped and counted; more than `flag_at` skipped flags the interval."""
    rng = np.random.default_rng(seed)
    deltas = []
    for b0 in range(0, n_boot, chunk):
        w = rng.multinomial(n_patients, np.full(n_patients, 1 / n_patients), size=min(chunk, n_boot - b0))
        d = np.mean([weighted_auroc(f.score_a, f.y, w[:, f.patient]) - weighted_auroc(f.score_b, f.y, w[:, f.patient])
                     for f in folds], axis=0)
        deltas.append(d)
    deltas = np.concatenate(deltas)
    kept = deltas[~np.isnan(deltas)]
    n_skipped = int(n_boot - len(kept))
    lo, hi = np.percentile(kept, [2.5, 97.5])
    return BootstrapInterval(float(fold_deltas(folds).mean()), float(lo), float(hi), n_skipped, n_skipped > flag_at * n_boot)


def corrected_cv_t(deltas, ratio=TEST_TRAIN_RATIO, level=0.95) -> Interval:
    """Interval (b): corrected repeated-CV t-interval (Bouckaert & Frank 2004, section 3.3).
    SE = sqrt((1/J + n_test/n_train) * S^2), S^2 the sample variance of the J fold deltas, df = J - 1."""
    d = np.asarray(deltas, float)
    j = len(d)
    se = np.sqrt((1 / j + ratio) * d.var(ddof=1))
    half = student_t.ppf(1 - (1 - level) / 2, j - 1) * se
    return Interval(float(d.mean()), float(d.mean() - half), float(d.mean() + half))


def h1_supported(a: Interval, b: Interval, delta: float) -> bool:
    """Joint rule (D16): a gain of delta or more is excluded only when both upper limits are below +delta."""
    return a.upper < delta and b.upper < delta


def clopper_pearson_upper(x: int, n: int, level=0.95) -> float:
    """One-sided exact binomial upper confidence bound on a probability from x events in n trials
    (the `level` quantile of Beta(x + 1, n - x))."""
    return 1.0 if x >= n else float(beta.ppf(level, x + 1, n - x))
