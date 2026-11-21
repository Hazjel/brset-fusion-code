"""Stage 4 on the frozen embeddings of one backbone (stage4.backbone): image-quality labels inside the model (K1)
and fusion of a patient's images (K2) for referable DR, with hyperparameters tuned inside every CV fold.

    python -m brset_fusion.stage4 --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # or fm_all_full.yaml

Development rows only (train + val_a + val_b): the rows of test-split patients are dropped from the raw label file
before the schema check, exactly as in probe.cv, and their quality labels, eyes and cached embeddings are not read.
The folds are those of probe.cv (same splitter, seed and rows), so the reference row S3 (probe.fit_predict with the
stage-3 settings) reproduces fm_cv.json for the same backbone.

K1, per image:  Q0 embedding only (baseline) | Q1 + 5 quality flags as features | Q2 smaller sample weight for images
                with an inadequate quality label | Q3 trained on adequate images only. All are scored on every image.
K2, per patient (label = any image referable):  F0 max of the Q0 image probabilities (baseline) | F1 their mean |
                F2 logistic regression on per-eye mean embeddings | F3 attention pooling (secondary, several seeds).
QF: the best non-baseline K1 variant combined with the best of F1/F2, per patient, against F0.
C and class_weight (and the Q2 weight) are picked by unweighted AUROC over grouped inner folds of the fitting rows;
the scaler and the class weights are fitted inside each inner fold. Embeddings must already be in the cache.
`decide` applies DECISION_RULE; the final model list goes to stage4_selection.json. Only aggregates are written."""
import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import probe
from .config import load_config
from .data import _lower, _norm, read_labels
from .data import _show as _values
from .embed import check_ids, embed_dir, extract
from .evaluate import suppress, suppress_margins
from .inference import Fold, auroc, paired_patient_bootstrap
from .probe import DEV, check_split
from .run import _counts, _with_split, disclosure_gate
from .samples import QUALITY
from .train import device_of

FLAGS = (*(f"{c}_inadequate" for c in QUALITY), "focus_zero")
SPECIFICITY = 0.90
K1, K2 = ("Q0", "Q1", "Q2", "Q3"), ("F0", "F1", "F2")  # baseline first; F3 is reported but takes no part in the rule
DESCRIPTION = {
    "S3": "embedding only with the stage-3 procedure (fm.Cs, no class weights, scaler fitted before the inner folds); "
          "reference, must reproduce fm_cv.json",
    "Q0": "embedding only, tuned with the stage-4 procedure (baseline of K1)",
    "Q1": "embedding + 5 quality flags as features",
    "Q2": "embedding only; images with an inadequate quality label get a smaller sample weight in training",
    "Q3": "embedding only; trained on the images whose four quality labels are adequate",
    "F0": "max of the patient's Q0 image probabilities (baseline of K2)",
    "F1": "mean of the patient's Q0 image probabilities",
    "F2": "logistic regression on [right-eye mean embedding, left-eye mean embedding, missing-eye indicators]",
    "F3": "attention pooling over the patient's image embeddings (secondary; fixed hyperparameters, several seeds)",
}
DECISION_RULE = ("Fixed before any result, for K1 (baseline Q0, candidates Q1-Q3) and K2 (baseline F0, candidates F1-F2) "
                 "separately: the variant with the highest mean CV AUROC enters the final model list only if the 95% CI "
                 "of its ΔAUROC against the baseline (paired patient bootstrap) lies above 0; otherwise the baseline "
                 "enters. F3 and QF are reported and take no part in the rule.")


def quality_flags(raw: pd.DataFrame, cfg) -> np.ndarray:
    """(n, 5) of 0/1: one "not adequate" flag per quality label, then focus == 0. Adequate is a value of
    schema.quality_adequate; anything else, including the undocumented focus = 0, counts as not adequate."""
    q = raw[list(QUALITY)].apply(_norm)
    bad = ~q.isin(_lower(cfg["schema"]["quality_adequate"]))
    return np.column_stack([bad.to_numpy(), q["focus"] == "0"]).astype(float)


def eyes(raw: pd.DataFrame, cfg) -> np.ndarray:
    """0 = right, 1 = left (schema.exam_eye). Any other value stops the run: F2 needs the eye of every image."""
    v, m = _norm(raw["exam_eye"]), cfg["schema"]["exam_eye"]
    right, left = v.isin(_lower(m["right"])), v.isin(_lower(m["left"]))
    if not (right | left).all():
        other = _values(set(v[~(right | left)]), cfg["schema"]["low_cardinality_max"])
        raise SystemExit(f"exam_eye has values not in schema.exam_eye: {other}; edit schema.exam_eye in your config")
    return left.to_numpy().astype(int)


def extras(df, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Quality flags and eye of the rows of df, in its order. Only those rows of the label file are looked at."""
    raw = read_labels(cfg["paths"]["labels_csv"], cfg)
    raw = raw.set_index(raw["image_id"].str.strip()).loc[df["image_id"]]
    return quality_flags(raw, cfg), eyes(raw, cfg)


def patient_labels(y, pidx, n) -> np.ndarray:
    """A patient is referable when any of their images is."""
    out = np.zeros(n, int)
    np.maximum.at(out, pidx, y)
    return out


def patient_features(X, pidx, eye, n) -> np.ndarray:
    """One row per patient 0..n-1: [mean of the right-eye rows, mean of the left-eye rows, right missing, left
    missing]; a missing eye is filled with the patient's other eye. Each row uses that patient's rows only; a patient
    without any row gets NaN."""
    mean = [pd.DataFrame(X[eye == s]).groupby(pidx[eye == s]).mean().reindex(range(n)).to_numpy() for s in (0, 1)]
    miss = [np.isnan(m[:, 0]) for m in mean]
    return np.hstack([np.where(miss[0][:, None], mean[1], mean[0]), np.where(miss[1][:, None], mean[0], mean[1]),
                      np.column_stack(miss).astype(float)])


def bags(X, pidx, n) -> tuple[np.ndarray, np.ndarray]:
    """(patients, max images per patient, dim) zero-padded embeddings and the mask of real images."""
    order, cnt = np.argsort(pidx, kind="stable"), np.bincount(pidx, minlength=n)
    pos = np.arange(len(pidx)) - np.repeat(np.cumsum(cnt) - cnt, cnt)  # place of each image within its patient
    B, M = np.zeros((n, cnt.max(), X.shape[1]), np.float32), np.zeros((n, cnt.max()), bool)
    B[pidx[order], pos], M[pidx[order], pos] = X[order], True
    return B, M


def _guard(fit_groups, out_groups):
    if set(fit_groups) & set(out_groups):
        raise SystemExit("a model would be fitted on a patient it is evaluated on")


def search(X, y, g, cfg, sw=None) -> GridSearchCV:
    """Grid search of C and class_weight for standardise + L2 logistic regression over grouped inner folds. The whole
    pipeline is fitted inside every inner fold, so the scaler statistics and the balanced class weights come from
    that fold's inner fitting rows only (probe.fit_predict standardises once, before its inner folds). sw is sliced
    per inner fold and weights the fits only: the inner AUROC counts every row equally. Refitted on all rows."""
    s4, seed = cfg["stage4"], cfg["split"]["seed"]
    inner = list(StratifiedGroupKFold(cfg["fm"]["inner_folds"], shuffle=True, random_state=seed).split(X, y, g))
    grid = {"logisticregression__C": s4["Cs"], "logisticregression__class_weight": s4["class_weight"]}
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), grid, scoring="roc_auc", cv=inner)
    return gs.fit(X, y, **({} if sw is None else {"logisticregression__sample_weight": sw}))


def fit(X, y, g, X_out, g_out, cfg, bad=None) -> tuple[np.ndarray, dict]:
    """Tuned logistic regression fitted on (X, y), probabilities for X_out, and the chosen hyperparameters.
    bad (0/1 per image, or a patient's share of such images): one search per w in stage4.quality_weights with the
    sample weights 1 - (1 - w) * bad, on the same inner folds; the best inner AUROC wins. Ties go to the earlier
    grid entry (weight 1, smaller C, no class weights)."""
    _guard(g, g_out)
    best, weight = None, None
    for w in ([None] if bad is None else cfg["stage4"]["quality_weights"]):
        gs = search(X, y, g, cfg, None if w is None else 1 - (1 - w) * bad)
        if best is None or gs.best_score_ > best.best_score_:
            best, weight = gs, w
    params = {k.split("__")[1]: v for k, v in best.best_params_.items()}
    return best.predict_proba(X_out)[:, 1], {**params, **({} if bad is None else {"quality_weight": weight})}


def fit_image(name, X, Q, bad, y, g, tr, te, cfg) -> tuple[np.ndarray, dict]:
    """One K1 variant on one fold: probabilities of every test-fold image, and the chosen hyperparameters."""
    if name == "Q1":
        X = np.hstack([X, Q])
    rows = tr[~bad[tr]] if name == "Q3" else tr  # Q3 drops inadequate images from the fitting rows only
    return fit(X[rows], y[rows], g[rows], X[te], g[te], cfg, bad[rows].astype(float) if name == "Q2" else None)


class AttnPool(torch.nn.Module):
    """One attention layer over a patient's images (Ilse et al. 2018), then a linear classifier on the pooled vector."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.score = torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
        self.out = torch.nn.Linear(dim, 1)

    def forward(self, x, mask):
        a = self.score(x).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(1)
        return self.out((a[..., None] * x).sum(1)).squeeze(-1)


def fit_attn(B, M, yp, tr, te, cfg, seed) -> np.ndarray:
    """F3 on one fold: fitted on the patients tr, probabilities for the patients te. Fixed hyperparameters
    (stage4.f3), so no inner CV; embeddings are standardised on the images of the fitting patients."""
    _guard(tr, te)
    f3, dev = cfg["stage4"]["f3"], device_of(cfg)
    torch.manual_seed(seed)
    x = B[tr][M[tr]]
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1
    Xtr, Xte = (torch.as_tensor((B[i] - mu) / sd).to(dev) for i in (tr, te))
    Mtr, Mte = (torch.as_tensor(M[i]).to(dev) for i in (tr, te))
    ytr = torch.as_tensor(yp[tr], dtype=torch.float32).to(dev)
    model = AttnPool(B.shape[2], f3["attn_dim"]).to(dev)
    # Adam's weight_decay is an L2 penalty in the loss, the counterpart of the probes' C; AdamW's decoupled decay at
    # this strength left the 768-d linear layer unregularised on synthetic data
    opt = torch.optim.Adam(model.parameters(), lr=f3["lr"], weight_decay=f3["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    for _ in range(f3["epochs"]):
        for b in torch.randperm(len(tr), generator=gen).split(f3["batch_size"]):
            b = b.to(dev)
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(model(Xtr[b], Mtr[b]), ytr[b]).backward()
            opt.step()
    with torch.inference_mode():
        return torch.sigmoid(model(Xte, Mte)).cpu().numpy().astype(float)


def _agg(p, idx, how) -> np.ndarray:
    """Image scores -> one score per patient of np.unique(idx), in that order."""
    u, inv = np.unique(idx, return_inverse=True)
    if how == "mean":
        return np.bincount(inv, p) / np.bincount(inv)
    out = np.full(len(u), -np.inf)
    np.maximum.at(out, inv, p)
    return out


def sens_at_spec(y, p, spec=SPECIFICITY) -> float:
    """Highest sensitivity at a threshold whose specificity is at least `spec` (read off this fold's ROC curve)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= 1 - spec + 1e-12].max())


def _summary(scores, ys) -> dict:
    out = {"auroc_folds": [auroc(p, y) for p, y in zip(scores, ys)]}
    for key, fn in (("auroc", auroc), ("auprc", lambda p, y: average_precision_score(y, p)),
                    ("sens_at_spec90", lambda p, y: sens_at_spec(y, p))):
        v = [float(fn(p, y)) for p, y in zip(scores, ys)]
        out[f"{key}_mean"], out[f"{key}_sd"] = float(np.mean(v)), float(np.std(v, ddof=1))
    return out


def _delta(a, b, ys, pats, n_patients, e) -> dict:
    """Mean fold ΔAUROC of a - b with the paired patient bootstrap of probe.cv. a, b, ys, pats: one entry per fold."""
    bi = paired_patient_bootstrap([Fold(*f) for f in zip(ys, a, b, pats)], n_patients, e["n_bootstrap"],
                                  e["bootstrap_seed"])
    return {"delta": bi.point, "ci95": [bi.lower, bi.upper], "n_skipped": bi.n_skipped, "flagged": bi.flagged}


def decide(auc: dict, ci: dict, baseline: str) -> tuple[str, str]:
    """DECISION_RULE for one contribution. auc: variant -> mean CV AUROC, baseline first; ci: variant -> 95% CI of
    its ΔAUROC against the baseline. Returns the variant for the final model list and the reason."""
    best = max(auc, key=auc.get)  # a tie with the baseline stays with the baseline (first key)
    if best == baseline:
        return baseline, f"the baseline {baseline} has the highest mean CV AUROC"
    lo, hi = ci[best]
    head = f"{best} has the highest mean CV AUROC; the 95% CI of its ΔAUROC against {baseline} [{lo:+.4f}, {hi:+.4f}]"
    return (best, f"{head} lies above 0") if lo > 0 else (baseline, f"{head} does not lie above 0, so {baseline} stays")


def _show(k, total, min_cell):
    """A count, hidden when it or its complement within `total` is a small cell."""
    return "suppressed" if min(k, total - k) < min_cell else int(k)


def quality_subgroups(y, bad, folds, img: dict, min_cell) -> dict:
    """Mean fold AUROC among the adequate / inadequate images of each test fold, per variant (img: variant -> one
    score array per fold). Folds where the cell lacks one class are left out (folds_used). Scores are not pooled
    over folds: the fold models differ in class_weight, so their probabilities are not on one scale. Small-cell rule
    of the subgroup tables: a cell with hidden counts has hidden metrics."""
    cells = {"adequate": ~bad, "inadequate": bad}
    n, pos = {k: int(m.sum()) for k, m in cells.items()}, {k: int(y[m].sum()) for k, m in cells.items()}
    hide_n, hide_pos = suppress_margins(n, pos, min_cell)
    out = {}
    for k, m in cells.items():
        use = [(i, m[te]) for i, (_, te) in enumerate(folds) if len(set(y[te][m[te]])) == 2]
        au = {v: float(np.mean([auroc(s[i][mk], y[folds[i][1]][mk]) for i, mk in use])) if use else None
              for v, s in img.items()}
        hidden = k in hide_pos
        out[k] = {"n": "suppressed" if k in hide_n else n[k], "n_pos": "suppressed" if hidden else pos[k],
                  "folds_used": "suppressed" if hidden else len(use), "auroc": "suppressed" if hidden else au}
    return out


def image_counts(pidx, eye, min_cell) -> dict:
    """Patients with 1 / at least 2 / exactly 2 / more than 2 images, and with images of both eyes. The 2 vs >2
    split and the both-eyes count are hidden when they would reveal a count under min_cell by subtraction."""
    cnt = np.bincount(pidx)
    one, two, more = (int(v) for v in ((cnt == 1).sum(), (cnt == 2).sum(), (cnt > 2).sum()))
    both = int(((np.bincount(pidx, eye == 0) > 0) & (np.bincount(pidx, eye == 1) > 0)).sum())
    hidden = suppress({"1": one, ">=2": two + more}, min_cell)
    split = bool(hidden) or min(two, more) < min_cell
    return {"1": "suppressed" if hidden else one, ">=2": "suppressed" if hidden else two + more,
            "2": "suppressed" if split else two, ">2": "suppressed" if split else more,
            "both_eyes": "suppressed" if hidden or two + more - both < min_cell else _show(both, len(cnt), min_cell)}


def fit_combined(q, f, X, Q, bad, eye, pidx, yp, pfolds, probs, cfg) -> tuple[list, list, str]:
    """QF: the K1 variant q carried into the K2 variant f. probs: per fold, q's image probabilities and the patient
    index of those images. Returns one score array per fold (the test-fold patients), the hyperparameters chosen per
    fold (F2 only) and a description."""
    if f == "F1":
        return [_agg(p, i, "mean") for p, i in probs], [], f"mean of the patient's {q} image probabilities"
    n = len(yp)
    Z = np.hstack([X, Q]) if q == "Q1" else X
    PZ = patient_features(Z, pidx, eye, n)
    PZfit = patient_features(Z[~bad], pidx[~bad], eye[~bad], n) if q == "Q3" else PZ
    share = np.bincount(pidx, bad, n) / np.bincount(pidx, minlength=n)  # of the patient's images that are inadequate
    out = []
    for ptr, pte in pfolds:
        ptr = ptr[np.isfinite(PZfit[ptr, 0])]  # Q3: a patient without an adequate image has no fitting row
        out.append(fit(PZfit[ptr], yp[ptr], ptr, PZ[pte], pte, cfg, share[ptr] if q == "Q2" else None))
    return [p for p, _ in out], [c for _, c in out], {
        "Q1": "F2 on per-eye means of [embedding, quality flags]",
        "Q2": "F2 with a patient sample weight: the mean of the patient's Q2 image weights",
        "Q3": "F2 fitted on per-eye means over adequate images only (patients without one leave the fitting rows); "
              "scored on all images"}[q]


def _variants(scores: dict, ys, chosen: dict) -> dict:
    return {n: {"description": DESCRIPTION[n], **_summary(s, ys), **({"chosen": chosen[n]} if n in chosen else {})}
            for n, s in scores.items()}


def cv(df, E, Q, eye, cfg) -> dict:
    s4, fm, e, seed = cfg["stage4"], cfg["fm"], cfg["eval"], cfg["split"]["seed"]
    dev = np.flatnonzero(df["split"].isin(DEV).to_numpy())
    y, g = df["y"].to_numpy()[dev], df["patient_id"].to_numpy()[dev]
    X, Q, eye = E[dev], Q[dev], eye[dev]
    bad = Q[:, :len(QUALITY)].any(axis=1)  # at least one of the four quality labels is not adequate
    pidx = pd.factorize(g)[0]
    n_pat = int(pidx.max()) + 1
    yp = patient_labels(y, pidx, n_pat)
    folds = list(StratifiedGroupKFold(fm["n_folds"], shuffle=True, random_state=seed).split(dev, y, g))  # probe.cv's
    pfolds = [(np.unique(pidx[tr]), np.unique(pidx[te])) for tr, te in folds]
    for (tr, te), (ptr, pte) in zip(folds, pfolds):
        _guard(g[tr], g[te])
        _guard(ptr, pte)
        if len(set(y[te])) < 2 or len(set(yp[pte])) < 2:
            raise SystemExit("a CV test fold lacks one class: use more patients or fewer folds")
        if fm["export"]:
            disclosure_gate(y[te], e["min_cell"], "a CV test fold")
            disclosure_gate(yp[pte], e["min_cell"], "a CV test fold (patients)")
    PF, (B, M) = patient_features(X, pidx, eye, n_pat), bags(X, pidx, n_pat)
    seeds = range(s4["f3"]["n_seeds"])
    img, pat, f3 = {k: [] for k in ("S3", *K1)}, {k: [] for k in K2}, [[] for _ in seeds]
    chosen = {k: [] for k in (*K1, "F2")}
    for k, (tr, te) in enumerate(folds):
        t0, (ptr, pte) = time.perf_counter(), pfolds[k]
        img["S3"].append(probe.fit_predict(X[tr], y[tr], g[tr], X[te], fm, seed))
        for name in K1:
            p, c = fit_image(name, X, Q, bad, y, g, tr, te, cfg)
            img[name].append(p)
            chosen[name].append(c)
        pat["F0"].append(_agg(img["Q0"][k], pidx[te], "max"))
        pat["F1"].append(_agg(img["Q0"][k], pidx[te], "mean"))
        p, c = fit(PF[ptr], yp[ptr], ptr, PF[pte], pte, cfg)
        pat["F2"].append(p)
        chosen["F2"].append(c)
        for s in seeds:
            f3[s].append(fit_attn(B, M, yp, ptr, pte, cfg, s))
        print(f"fold {k + 1}/{len(folds)} done in {time.perf_counter() - t0:.0f} s", flush=True)

    ys, pi = [y[te] for _, te in folds], [pidx[te] for _, te in folds]
    yps, ppi = [yp[pte] for _, pte in pfolds], [pte for _, pte in pfolds]
    res = {"n_folds": fm["n_folds"], "decision_rule": DECISION_RULE}
    k1 = {"unit": "image", "baseline": "Q0", "deltas": {}, "variants": _variants(img, ys, chosen)}
    for a, b in (*((n, "Q0") for n in K1[1:]), ("Q0", "S3")):
        k1["deltas"][f"{a} - {b}"] = _delta(img[a], img[b], ys, pi, n_pat, e)
    k1["subgroups"] = quality_subgroups(y, bad, folds, img, e["min_cell"])
    k1["selected"], k1["reason"] = decide({n: k1["variants"][n]["auroc_mean"] for n in K1},
                                          {n: k1["deltas"][f"{n} - Q0"]["ci95"] for n in K1[1:]}, "Q0")

    k2 = {"unit": "patient", "baseline": "F0", "deltas": {}, "variants": _variants(pat, yps, chosen)}
    for n in K2[1:]:
        k2["deltas"][f"{n} - F0"] = _delta(pat[n], pat["F0"], yps, ppi, n_pat, e)
    per_seed = [_summary(s, yps) for s in f3]
    k2["variants"]["F3"] = {"description": DESCRIPTION["F3"], "n_seeds": len(f3), "per_seed": per_seed, **{
        f"{m}_mean": float(np.mean([r[f"{m}_mean"] for r in per_seed])) for m in ("auroc", "auprc", "sens_at_spec90")},
        "auroc_sd_seeds": float(np.std([r["auroc_mean"] for r in per_seed], ddof=1)) if len(f3) > 1 else None}
    # every seed is a repeat on the same folds: one patient resample applies to all of them (inference.py)
    k2["deltas"]["F3 - F0"] = _delta([p for s in f3 for p in s], pat["F0"] * len(f3), yps * len(f3), ppi * len(f3), n_pat, e)
    k2["selected"], k2["reason"] = decide({n: k2["variants"][n]["auroc_mean"] for n in K2},
                                          {n: k2["deltas"][f"{n} - F0"]["ci95"] for n in K2[1:]}, "F0")

    # QF: the best non-baseline K1 variant with the best of F1/F2. Exploratory: picked on these same folds.
    q = max(K1[1:], key=lambda n: k1["variants"][n]["auroc_mean"])
    f = max(K2[1:], key=lambda n: k2["variants"][n]["auroc_mean"])
    qf, picked, how = fit_combined(q, f, X, Q, bad, eye, pidx, yp, pfolds, list(zip(img[q], pi)), cfg)
    res["QF"] = {"k1": q, "k2": f, "exploratory": True, "description": how, **_summary(qf, yps), "chosen": picked,
                 "delta_vs_F0": _delta(qf, pat["F0"], yps, ppi, n_pat, e)}
    res["K1"], res["K2"] = k1, k2
    res["final_models"] = [{"contribution": c, "variant": r["selected"], "unit": r["unit"], "reason": r["reason"]}
                           for c, r in (("K1", k1), ("K2", k2))]
    return res


def _variant(name):
    """'squash' / 'pad' for the DINOv2-B preprocessing variants (embed.BACKBONES, preproc.py), otherwise None."""
    return name.removeprefix("dinov2_b_") if name.startswith("dinov2_b_") else None


def require_cache(name, image_ids, cfg):
    """Stage 4 runs on the embeddings stage 3 cached (preproc, for a preprocessing variant) and extracts none: stops
    unless every image has a file in the cache folder of the current settings (backbone, image size, fp16/fp32,
    preprocessing version, image source). File names only; no backbone, image or embedding is read here."""
    ids = [str(i) for i in image_ids]
    check_ids(ids)
    d = embed_dir(cfg, name)
    missing = sum(not (d / f"{i}.npy").is_file() for i in ids)
    if missing:
        first = ("run the preprocessing check, which extracts this variant, with this --config/--preset first (python "
                 "-m brset_fusion.preproc ...)" if _variant(name) else
                 "finish the stage-3 embedding run with this --config/--preset first (python -m brset_fusion.probe ... "
                 "--stage embed)")
        raise SystemExit(f"{missing} of {len(ids)} development images have no cached `{name}` embedding in {d} (the "
                         "folder name carries the image size, fp16/fp32, preprocessing version and image source). "
                         f"Stage 4 does not extract embeddings: {first}.")


def selection_inputs(cfg) -> dict:
    return {**probe.selection_inputs(cfg), "stage4": cfg["stage4"]}


def config_hash(cfg) -> str:
    return hashlib.sha256(json.dumps(selection_inputs(cfg), sort_keys=True).encode()).hexdigest()


def dev_inputs(df, Q, eye, cfg) -> dict:
    """probe.dev_inputs plus a hash of the quality flags and eye of the development rows. Hashes only."""
    d = pd.DataFrame(Q, columns=list(FLAGS)).assign(image_id=df["image_id"].to_numpy(), eye=eye)
    d = d[df["split"].isin(DEV).to_numpy()].sort_values("image_id")
    return {**probe.dev_inputs(df, cfg),
            "quality_eye_sha256": hashlib.sha256(d.to_csv(index=False, lineterminator="\n").encode()).hexdigest()}


def _pm(v, key) -> str:
    return f"{v[f'{key}_mean']:.3f} ± {v[f'{key}_sd']:.3f}"


def _d(d) -> str:
    return f"{d['delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"


def _chosen(c) -> str:
    """Hyperparameters picked per fold, as counts: 'C: 0.01 x3, 0.1 x2; class_weight: None x5'."""
    return "; ".join(f"{k}: " + ", ".join(f"{v} x{n}" for v, n in Counter(str(f[k]) for f in c).items()) for k in c[0])


def results_md(res) -> str:
    h, k1, k2, qf = res["header"], res["K1"], res["K2"], res["QF"]
    s4 = h["stage4"]
    lines = [f"# Stage 4 (CV): quality labels (K1) and two-eye fusion (K2), cohort `{h['cohort']}`, target `{h['target']}`",
             "", h["backbone_note"], "", "| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {c['images']} | {c['patients']} | {c['positives']} |" for s, c in h["counts"].items()]
    p, ipp = h["patients"], h["patients"]["images_per_patient"]
    lines += ["", "The test split is not read at this stage. Development data only (train + val_a + val_b), "
              f"{res['n_folds']}-fold CV grouped by patient, the folds of stage 3. Bootstrap {h['n_bootstrap']} patient "
              "resamples.", "",
              f"Hyperparameters picked inside every fold by {h['inner_folds']} grouped inner folds of its fitting rows "
              "(scaler and class weights fitted on the inner fitting rows; unweighted AUROC): "
              f"C in {s4['Cs']}, class_weight in {json.dumps(s4['class_weight'])}, Q2 weight in {s4['quality_weights']}. "
              f"F3: {json.dumps(s4['f3'])}, not tuned.", "",
              f"Embeddings `{h['backbone']}`: {h['embeddings']['n_reused']} reused from the cache, "
              f"{h['embeddings']['n_extracted']} extracted. Run time {h['seconds']} s.", "",
              "## Data", "",
              f"Patients: {p['n']} ({p['positives']} referable: any image with the target). Images per patient: "
              f"1 image {ipp['1']}; 2 or more {ipp['>=2']} (exactly 2: {ipp['2']}; more than 2: {ipp['>2']}); images of "
              f"both eyes {ipp['both_eyes']}. `suppressed` = the count, or one it would reveal by subtraction, is under "
              f"{h['min_cell']} (both eyes: also when it is within {h['min_cell']} of the count of patients with 2 or "
              "more images).", "",
              "| quality flag | images flagged |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in h["quality"].items()]
    table = ["| variant | what | AUROC mean ± SD over folds | AUPRC | sensitivity at 90% specificity | "
             "ΔAUROC vs baseline [95% CI] | chosen per fold |", "|---|---|---|---|---|---|---|"]

    def row(n, v, d):
        return (f"| {n} | {v['description']} | {_pm(v, 'auroc')} | {_pm(v, 'auprc')} | {_pm(v, 'sens_at_spec90')} | "
                f"{_d(d) if d else 'n/a'} | {_chosen(v['chosen']) if v.get('chosen') else 'n/a'} |")

    lines += ["", "## K1: quality labels, per image (baseline Q0)", "", *table]
    lines += [row(n, v, k1["deltas"].get(f"{n} - Q0")) for n, v in k1["variants"].items()]
    lines += ["", f"Q0 - S3: {_d(k1['deltas']['Q0 - S3'])}. This is the effect of the tuning procedure: the wider grid "
              "(C, class_weight) and the scaler and class weights fitted inside each inner fold. S3 must equal the "
              "stage-3 CV AUROC of this backbone in `fm_cv.json`.", "",
              "AUROC by image quality (mean over the test folds where the cell has both classes; every variant is "
              "scored on all images):", "",
              "| images | n | positives | folds used | " + " | ".join(k1["variants"]) + " |",
              "|---|---|---|---|" + "---|" * len(k1["variants"])]
    for name, c in k1["subgroups"].items():
        cells = (["suppressed"] * len(k1["variants"]) if c["auroc"] == "suppressed" else
                 ["n/a" if a is None else f"{a:.3f}" for a in c["auroc"].values()])
        lines.append(f"| {name} | {c['n']} | {c['n_pos']} | {c['folds_used']} | " + " | ".join(cells) + " |")
    lines += ["", "## K2: fusion of a patient's images, per patient (baseline F0)", "", *table]
    lines += [row(n, v, k2["deltas"].get(f"{n} - F0")) for n, v in k2["variants"].items() if n != "F3"]
    v = k2["variants"]["F3"]
    sd = "n/a" if v["auroc_sd_seeds"] is None else f"{v['auroc_sd_seeds']:.3f}"
    lines += [f"| F3 | {v['description']} | {v['auroc_mean']:.3f} ± {sd} (SD over {v['n_seeds']} seeds) | "
              f"{v['auprc_mean']:.3f} | {v['sens_at_spec90_mean']:.3f} | {_d(k2['deltas']['F3 - F0'])} | n/a |",
              "", f"## QF (exploratory): {qf['k1']} + {qf['k2']}, per patient", "",
              f"{qf['description']}. AUROC {_pm(qf, 'auroc')}, AUPRC {_pm(qf, 'auprc')}, sensitivity at 90% specificity "
              f"{_pm(qf, 'sens_at_spec90')}; ΔAUROC vs F0 {_d(qf['delta_vs_F0'])}. Exploratory: the two variants were "
              "picked on these same folds, so the row is optimistic, its CI is not a test, and it is not part of the rule.",
              "", "## Final model list (for the holdout, evaluated once)", "", res["decision_rule"], ""]
    lines += [f"- **{m['contribution']}: {m['variant']}** (per {m['unit']}): {m['reason']}." for m in res["final_models"]]
    lines += ["", "## Checks", "", f"- {json.dumps(h['checks'])}"]
    return "\n".join(lines) + "\n"


def variant_note(name, out, s3) -> str:
    """backbone_note for a preprocessing variant of DINOv2-B. It says which input stage4.backbone uses and quotes what
    the preprocessing check in this folder (preproc_selection.json) selected, or that there is none; it does not
    claim on its own that the variant was selected. s3: the sentence about the stage-3 selection."""
    f = out / "preproc_selection.json"
    pre = json.loads(f.read_text()) if f.exists() else None
    note = (f"Backbone: `{name}` (stage4.backbone): DINOv2-B with the `{_variant(name)}` input (the whole photo instead "
            "of the centre crop). DINOv2-B is a supervisor decision (Pak Rifki, 2026-11-21) made before the test split "
            "was used. The input is what the preprocessing check compares (crop vs squash vs pad; rule fixed in "
            "advance, decided on the whole diabetes cohort). "
            + (f"This folder's `preproc_selection.json` ({pre['role']} analysis) selected `{pre['backbone']}`. " if pre
               else "No `preproc_selection.json` is in this folder, so no preprocessing check backs this input here. ")
            + s3)
    if pre and pre["role"] == "primary" and pre["backbone"] != name:
        note += f" NOTE: the primary preprocessing check in this folder did not select `{name}`."
        print(f"WARNING: {f} (primary analysis) selected `{pre['backbone']}`, not `{name}`; the reports say so")
    return note


def write(res, df, Q, eye, meta, cfg, checks, seconds):
    """stage4_cv.json / .md and stage4_selection.json: aggregates and hashes only, no id."""
    out, e, name = probe._out(cfg), cfg["eval"], cfg["stage4"]["backbone"]
    f = out / "fm_selection.json"
    stage3, held_out = json.loads(f.read_text())["selected"] if f.exists() else None, (out / "fm_holdout.json").exists()
    s3 = (f"The stage-3 selection rule chose `{stage3}`." if stage3 else
          "No stage-3 selection (`fm_selection.json`) is in this folder.")
    note = (f"Backbone: `{name}` (stage4.backbone), a supervisor decision (Pak Rifki, 2026-11-21) made before the test "
            "split was used. " + s3)
    if _variant(name):
        note = variant_note(name, out, s3)
    if held_out:
        note += " NOTE: a stage-3 holdout report (`fm_holdout.json`) exists in this folder, so the test split has been read."
        print(f"WARNING: {out / 'fm_holdout.json'} exists: the test split was read before this stage-4 selection; "
              "the reports say so")
    pidx = pd.factorize(df["patient_id"])[0]
    n_pat = int(pidx.max()) + 1
    n_pos = int(patient_labels(df["y"].to_numpy(), pidx, n_pat).sum())
    flagged = {**dict(zip(FLAGS, Q.sum(axis=0))), "any of the four labels inadequate": Q[:, :len(QUALITY)].any(axis=1).sum()}
    header = {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}", "backbone": name,
              "stage3_selected": stage3, "backbone_note": note, "subset_patients": cfg["subset_patients"],
              "n_bootstrap": e["n_bootstrap"], "min_cell": e["min_cell"], "inner_folds": cfg["fm"]["inner_folds"],
              "stage3_Cs": cfg["fm"]["Cs"], "stage4": cfg["stage4"], "counts": _counts(df, e["min_cell"]),
              "patients": {"n": n_pat, "positives": _show(n_pos, n_pat, e["min_cell"]),
                           "images_per_patient": image_counts(pidx, eye, e["min_cell"])},
              "quality": {k: _show(int(v), len(df), e["min_cell"]) for k, v in flagged.items()},
              "embeddings": {k: meta[k] for k in ("dim", "image_size", "device", "fp16", "n_reused", "n_extracted")},
              "seconds": round(seconds), "checks": checks}
    res = {"header": header, **res}
    sel = {"final_models": res["final_models"], "decision_rule": DECISION_RULE, "backbone": name,
           "backbone_note": note, "config_hash": config_hash(cfg), "config": selection_inputs(cfg),
           "split_sha256": probe._split_hash(cfg), "dev_inputs": dev_inputs(df, Q, eye, cfg),
           "git_commit": probe._git_commit(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "fm_holdout_report_existed": held_out}
    (out / "stage4_cv.json").write_text(json.dumps(res, indent=2))
    (out / "stage4_cv.md").write_text(results_md(res), encoding="utf-8")
    (out / "stage4_selection.json").write_text(json.dumps(sel, indent=2))
    print(f"stage4_cv.json / .md and stage4_selection.json written to {out}")
    print("final model list: " + ", ".join(f"{m['contribution']} = {m['variant']}" for m in sel["final_models"]))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.stage4")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml or fm_all_full.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    t0 = time.perf_counter()
    rows = _with_split(cfg, DEV)  # test patients' raw rows are dropped before the schema check and the targets
    checks = check_split(rows, DEV)
    Q, eye = extras(rows, cfg)
    require_cache(cfg["stage4"]["backbone"], rows["image_id"], cfg)  # refuses before a backbone or image is loaded
    E, meta = extract(cfg["stage4"]["backbone"], rows["image_id"], cfg)  # development images only, all from the cache
    res = cv(rows, E, Q, eye, cfg)
    write(res, rows, Q, eye, meta, cfg, checks, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
