"""Test-set metrics, paired patient-level bootstrap, subgroups with small-cell suppression, Grad-CAM."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

AGE_ORDER = {"<50": 0, "50-64": 1, ">=65": 2}
METRICS = ("auroc", "auprc", "sensitivity", "specificity", "brier", "ece", "threshold")


def model_columns(seeds) -> dict:
    """Model name -> prediction columns in predictions.csv (metadata LR is deterministic: one column)."""
    return {"metadata_lr": ["meta_lr"], **{name: [f"{p}_s{s}" for s in seeds] for name, p in
            (("image_only", "image"), ("late_fusion", "late"), ("intermediate_fusion", "inter"))}}


def ece(y, p, n_bins=15) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((b == k).sum() * abs(y[b == k].mean() - p[b == k].mean()) for k in np.unique(b)) / len(y))


def youden(y, p) -> float:
    """Youden-optimal threshold for `p >= thr`. An all-negative optimum stays above max(p) (never capped at 1)."""
    fpr, tpr, thr = roc_curve(y, p)
    t = thr[np.argmax(tpr - fpr)]
    return float(t) if np.isfinite(t) else float(np.nextafter(np.max(p), np.inf))


def metrics(y, p, thr, n_bins=15) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= thr
    both = len(set(y)) == 2
    return {
        "auroc": float(roc_auc_score(y, p)) if both else None,
        "auprc": float(average_precision_score(y, p)) if both else None,
        "sensitivity": float(pred[y == 1].mean()) if (y == 1).any() else None,
        "specificity": float((~pred[y == 0]).mean()) if (y == 0).any() else None,
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p, n_bins),
        "threshold": float(thr),
    }


def paired_bootstrap_delta(y, p_a, p_b, groups, n_boot=2000, seed=0):
    """AUROC(a) - AUROC(b) with a 95% percentile CI, resampling whole patients with replacement."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    codes, uniq = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    rows_of = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        rows = np.concatenate([rows_of[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if y[rows].min() == y[rows].max():
            continue
        deltas.append(roc_auc_score(y[rows], p_a[rows]) - roc_auc_score(y[rows], p_b[rows]))
    point = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def suppress(counts: dict, min_cell: int, hidden=()) -> set:
    """Cells to hide: count < min_cell, plus complementary cells so a hidden count cannot be
    recovered by subtracting the visible ones from a known total."""
    hidden = set(hidden) | {g for g, n in counts.items() if n < min_cell}
    while hidden and len(hidden) < len(counts) and (len(hidden) < 2 or sum(counts[g] for g in hidden) < min_cell):
        hidden.add(min((g for g in counts if g not in hidden), key=counts.get))
    return hidden


def suppress_margins(n: dict, pos: dict, min_cell: int) -> tuple[set, set]:
    """Hidden totals and hidden class counts per cell. A cell's class counts (and any metric built on them)
    are hidden when n, positives or negatives < min_cell, when its total is hidden, or as a complement,
    so no small positive/negative cell can be recovered by subtraction from published totals."""
    neg = {g: n[g] - pos[g] for g in n}
    hide_n = suppress(n, min_cell)
    hide_pos = hide_n | {g for g in n if min(n[g], pos[g], neg[g]) < min_cell}
    while (new := suppress(pos, min_cell, hide_pos) | suppress(neg, min_cell, hide_pos)) != hide_pos:
        hide_pos = new
    return hide_n, hide_pos


def subgroup_table(y, test, cols, thr, groups, min_cell) -> dict:
    y, groups = np.asarray(y), np.asarray(groups)
    names = sorted(set(groups), key=lambda g: (g == "missing", AGE_ORDER.get(g, 0), g))
    n = {g: int((groups == g).sum()) for g in names}
    pos = {g: int(y[groups == g].sum()) for g in names}
    hide_n, hide_pos = suppress_margins(n, pos, min_cell)
    out = {}
    for g in names:
        m = groups == g
        cell = {"n": "suppressed" if g in hide_n else n[g], "n_pos": "suppressed" if g in hide_pos else pos[g]}
        if g in hide_pos:  # includes complementary cells: their rates would let hidden counts be solved for
            cell["models"] = "suppressed"
        else:
            cell["models"] = {}
            for name, cs in cols.items():
                per = [metrics(y[m], test[c].to_numpy()[m], thr[c]) for c in cs]
                cell["models"][name] = {k: float(np.mean([r[k] for r in per])) for k in ("auroc", "sensitivity", "specificity")}
                cell["models"][name]["auroc_sd"] = float(np.std([r["auroc"] for r in per], ddof=1)) if len(per) > 1 else None
        out[str(g)] = cell
    return out


def age_band(age: pd.Series) -> pd.Series:
    b = pd.cut(age, [-np.inf, 50, 65, np.inf], right=False, labels=["<50", "50-64", ">=65"])
    return b.cat.add_categories("missing").fillna("missing").astype(str)


def _agg(per: list[dict], keys, fn) -> dict:
    out = {}
    for k in keys:
        v = [r[k] for r in per]
        out[k] = None if None in v else float(fn(v))
    return out


def _summary(per: list[dict], keys) -> tuple[dict, dict | None]:
    """Mean and SD (ddof=1) over seeds; SD is None for a single run."""
    return _agg(per, keys, np.mean), (_agg(per, keys, lambda v: np.std(v, ddof=1)) if len(per) > 1 else None)


def evaluate(preds: pd.DataFrame, cfg) -> dict:
    e, seeds = cfg["eval"], cfg["train"]["seeds"]
    val, test = preds[preds["split"] == "val_b"], preds[preds["split"] == "test"]  # thresholds: val_b only
    yv, yt = val["y"].to_numpy(), test["y"].to_numpy()
    cols = model_columns(seeds)
    thr = {c: youden(yv, val[c]) for cs in cols.values() for c in cs}
    res = {"models": {}, "delta_auroc_vs_image_only": {}, "subgroups": {}}
    for name, cs in cols.items():
        per = [metrics(yt, test[c], thr[c], e["ece_bins"]) for c in cs]
        mean, sd = _summary(per, METRICS)
        res["models"][name] = {"per_seed": per, "mean": mean, "sd": sd}
    for name, cs in cols.items():
        if name == "image_only":
            continue
        per = []
        for i, ref in enumerate(cols["image_only"]):
            d, lo, hi = paired_bootstrap_delta(yt, test[cs[i if len(cs) > 1 else 0]], test[ref],
                                               test["patient_id"], e["n_bootstrap"], e["bootstrap_seed"])
            per.append({"image_seed": seeds[i], "delta": d, "ci95": [lo, hi]})
        mean, sd = _summary(per, ("delta",))
        res["delta_auroc_vs_image_only"][name] = {"per_seed": per, "mean": mean["delta"], "sd": sd and sd["delta"]}
    groups = {"sex": test["female"].map({1.0: "female", 0.0: "male"}).fillna("missing"),
              "age_band": age_band(test["age"]), "camera": test["camera"].fillna("missing")}
    for var, g in groups.items():
        res["subgroups"][var] = subgroup_table(yt, test, cols, thr, g, e["min_cell"])
    return res


def gradcam(model, x: torch.Tensor) -> np.ndarray:
    """Grad-CAM on the last EfficientNet feature block for one image tensor (1, 3, H, W) -> (H, W) in [0, 1]."""
    acts = {}
    hook = model.backbone.features[-1].register_forward_hook(lambda m, i, o: acts.setdefault("a", o))
    try:
        model.eval()
        logit = model(x.requires_grad_(True))
        a = acts["a"]
        g = torch.autograd.grad(logit.sum(), a)[0]
    finally:
        hook.remove()
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
