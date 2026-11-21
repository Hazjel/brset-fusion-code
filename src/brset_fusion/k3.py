"""K3: how much two evaluation choices found in BRSET papers with AUROC >= 0.99 raise the AUROC of our own pipeline.

    python -m brset_fusion.k3 --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # K3a (primary group)
    python -m brset_fusion.k3 --config config.local.yaml --preset configs/fm_all_full.yaml        # K3a + K3b

Not a replication of anyone's model. The pipeline is ours (cached frozen embeddings of k3.backbone + probe.fit_predict)
and one thing is changed at a time. Descriptive only: no selection rule, and nothing here selects or tunes our model.

K3a (Ribeiro et al. 2024 type: images randomised without regard to the patient). Scheme P: probe.cv's folds, whole
    patients (StratifiedGroupKFold), inner folds by patient. Scheme I: StratifiedKFold per image, patients ignored,
    inner folds per image as well. Repeated for every seed of k3.fold_seeds; the first one is the primary analysis.
K3b (Rispoli et al. 2026 type: diabetes status as a model input), all-patients cohort only, on probe.cv's folds:
    M0 embedding | M1 + age, sex | M2 + age, sex, diabetes status | D diabetes status alone. Missing values are filled
    with the median of the fold's fitting rows and get a missing indicator (the inner folds that pick C see that
    median, as they see stage 3's scaler). M2 - M1 is the primary difference. The age-missing indicator can stand in
    for the diabetes status, so the pair M1' / M2' repeats M1 / M2 without any missing indicator (sensitivity), and
    row A (age-missing indicator alone) shows how much that indicator knows.
K3c (InSight, Raghu et al. 2025): not done.

Every image gets one out-of-fold (OOF) probability per scheme / variant. AUROC is taken on the pooled OOF
probabilities, and a difference is taken on the same images with a patient bootstrap CI
(evaluate.paired_bootstrap_delta); the mean and SD over folds are given too. Development rows only (train + val_a +
val_b), loaded as probe's default stage loads them: the label rows, images and cached embeddings of test-split
patients are not read. No embedding is extracted (stage4.require_cache). Writes k3_cv.json / .md next to the other
reports, which are read at most (fm_cv.json) and never written. Aggregates only."""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import probe
from .config import load_config
from .embed import extract
from .evaluate import paired_bootstrap_delta, suppress_margins
from .inference import auroc
from .probe import DEV, check_split
from .run import _counts, _with_split, disclosure_gate
from .stage4 import _d, require_cache

SCHEMES = {"P": "folds of whole patients (StratifiedGroupKFold, the folds of stage 3 for the stage-3 seed); inner "
                "folds by patient",
           "I": "folds of single images, patients ignored (StratifiedKFold), so the two eyes of a patient can sit on "
                "both sides of a fit; inner folds per image as well"}
# K3b, name: (embedding, metadata columns of the prepared frame, imputed values, missing indicators). diabetes_time and
# insulin_use are left out of M1 on purpose: they are recorded for diabetic patients only, so their missing indicators
# carry the diabetes status. The age-missing indicator may do the same; M1' / M2' drop every missing indicator (age
# and sex alike, so they are not an ablation of the age indicator alone) and A shows the age one alone.
VARIANTS = {"M0": (True, (), True, True),
            "M1": (True, ("age", "female"), True, True), "M2": (True, ("age", "female", "diabetes"), True, True),
            "M1'": (True, ("age", "female"), True, False), "M2'": (True, ("age", "female", "diabetes"), True, False),
            "D": (False, ("diabetes",), True, True), "A": (False, ("age",), False, True)}
WHAT = {"M0": "embedding only (the stage-3 probe)",
        "M1": "embedding + age + sex, each with a missing indicator (no diabetes field; the age-missing indicator may "
              "still be related to the diabetes status)",
        "M2": "M1 + diabetes status",
        "M1'": "embedding + age + sex, no missing indicator for either (sensitivity)",
        "M2'": "M1' + diabetes status, no missing indicator for any of the three (sensitivity)",
        "D": "diabetes status alone, no image",
        "A": "age-missing indicator alone, no image and no age value"}
# difference -> its role in the report; the first is the primary one, the second its sensitivity analysis
DELTAS = {"M2 - M1": "primary: adding diabetes status, missing indicators in both models",
          "M2' - M1'": "sensitivity: the same without any missing indicator",
          "M1 - M0": "adding age and sex, with missing indicators",
          "M1' - M0": "adding age and sex, without missing indicators"}
PRIMARY = ("M2 - M1 is the primary difference: the pair with missing indicators was fixed before any result, and it is "
           "the usual way to give incomplete metadata to a model. It is the effect of the explicit diabetes status on "
           "top of everything M1 has, the age-missing indicator included. When that indicator carries information about "
           "the diabetes status (or about where a patient was examined), M1 already holds part of it and M2 - M1 can "
           "be smaller than against a baseline without it; the direction and the size are for the two results to "
           "show and are not assumed. M2' - M1' is the sensitivity analysis: the same images, folds and probe, with "
           "all missing indicators dropped from both models (age and sex, and diabetes status in M2'), not the age "
           "one only. It is therefore not an ablation of the age indicator alone, and a gap between the two "
           "differences cannot be put down to that indicator if another one varies. Row A shows how much the "
           "age-missing indicator knows on its own. An imputed age can still mark a missing age for a model, so M1' "
           "is not guaranteed to be free of every proxy.")
NOTE = ("This re-evaluates two evaluation choices on our own pipeline (frozen embeddings + logistic regression), "
        "changing one thing at a time. It is not a replication of the models of Ribeiro et al. 2024 or Rispoli et al. "
        "2026, and the differences below are not estimates of the bias in their published numbers. Descriptive only: "
        "there is no selection rule, and nothing here selects or tunes our model.")
K3C = "their rule for editing the diabetes field has not been confirmed from the paper or its repository"
LIMITATIONS = [
    "The differences are descriptive estimates for this pipeline (a linear probe on frozen embeddings), with their CI "
    "and, for K3a, the range over fold seeds. Effects in other models (a fine-tuned CNN, an AutoML model) are not "
    "measured here.",
    "K3b uses diabetes status only. Hypertension, which Rispoli et al. also use, is not a structured column of BRSET "
    "v1.0.2 (free text in `comorbidities` only); that column is excluded from every feature path and is not parsed.",
    "In the diabetes cohort the diabetes status is constant, so its effect there is zero by construction; K3b runs "
    "on all patients only.",
    "M1 and M2 carry a missing indicator for age; whatever that indicator encodes is part of the M1 baseline, so "
    "M2 - M1 is conditional on it. M1' / M2' drop every missing indicator (age and sex, not age alone), but the "
    "relation between a missing age and the diabetes status or the source of a patient in the real data is not known, "
    "and an imputed age may keep part of it.",
    "The pooled AUROC puts the probabilities of the fold models on one scale; the mean over folds is given next to it.",
    f"K3c (InSight, Raghu et al. 2025) is not done: {K3C}.",
]


def folds_of(scheme, y, g, n_folds, seed) -> list:
    """P: probe.cv's splitter, so the same seed gives its folds. I: stratified per image, patients ignored."""
    if scheme == "P":
        return list(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(y, y, g))
    return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(y, y))


def check_folds(folds, y, g, cfg, grouped):
    for tr, te in folds:
        if grouped and set(g[tr]) & set(g[te]):
            raise SystemExit("a CV fold shares a patient between its fitting and test rows")
        if len(set(y[te])) < 2:
            raise SystemExit("a CV test fold lacks one class: use more patients or fewer folds")
        if cfg["fm"]["export"]:
            disclosure_gate(y[te], cfg["eval"]["min_cell"], "a CV test fold")


def oof(features, y, inner_groups, folds, fm, seed) -> np.ndarray:
    """One out-of-fold probability per row. features(tr): the feature matrix of all rows for the fold fitted on tr."""
    p = np.full(len(y), np.nan)
    for tr, te in folds:
        X = features(tr)
        p[te] = probe.fit_predict(X[tr], y[tr], inner_groups[tr], X[te], fm, seed)
    if not np.isfinite(p).all():
        raise SystemExit("an image has no out-of-fold prediction: the folds do not cover every development image")
    return p


def summary(p, y, folds) -> dict:
    au = [auroc(p[te], y[te]) for _, te in folds]
    ap = [float(average_precision_score(y[te], p[te])) for _, te in folds]
    return {"auroc_oof": auroc(p, y), "auprc_oof": float(average_precision_score(y, p)), "auroc_folds": au,
            "auroc_mean": float(np.mean(au)), "auroc_sd": float(np.std(au, ddof=1)),
            "auprc_mean": float(np.mean(ap)), "auprc_sd": float(np.std(ap, ddof=1))}


def delta(y, a, b, g, e) -> dict:
    """AUROC(a) - AUROC(b) on the pooled OOF probabilities of the same images, with the patient bootstrap CI."""
    d, lo, hi = paired_bootstrap_delta(y, a, b, g, e["n_bootstrap"], e["bootstrap_seed"])
    return {"delta": d, "ci95": [lo, hi]}


def patients_split(folds, pidx, min_cell) -> dict:
    """Patients whose images fall in more than one test fold: in some fold the model is fitted on one of their images
    and tested on another. Counts only. The number with 2 or more images is hidden when it or the number with one
    image is under min_cell; the number split is hidden when it, its complement, or (next to a visible number with 2
    or more images) the number kept together is under min_cell."""
    fold = np.empty(len(pidx), int)
    for k, (_, te) in enumerate(folds):
        fold[te] = k
    n = int(pidx.max()) + 1
    multi = int((np.bincount(pidx) > 1).sum())
    split = int((pd.Series(fold).groupby(pidx).nunique() > 1).sum())
    hide_multi = min(multi, n - multi) < min_cell
    hide = min(split, n - split) < min_cell or (not hide_multi and multi - split < min_cell)
    return {"patients": n, "with_2_or_more_images": "suppressed" if hide_multi else multi,
            "split": "suppressed" if hide else split,
            "pct_of_patients": "suppressed" if hide else 100 * split / n,
            "pct_of_patients_with_2_or_more_images": "suppressed" if hide or hide_multi else 100 * split / multi}


def _range(values) -> list | None:
    v = [x for x in values if x != "suppressed"]
    return [float(min(v)), float(max(v))] if v else None


def k3a(X, y, g, cfg) -> dict:
    fm, e, seeds = cfg["fm"], cfg["eval"], cfg["k3"]["fold_seeds"]
    pidx, image = pd.factorize(g)[0], np.arange(len(y))
    per_seed, primary = {}, None
    for seed in seeds:
        t0, p, r = time.perf_counter(), {}, {}
        for scheme, inner in (("P", g), ("I", image)):
            folds = folds_of(scheme, y, g, fm["n_folds"], seed)
            check_folds(folds, y, g, cfg, grouped=scheme == "P")
            p[scheme] = oof(lambda tr: X, y, inner, folds, fm, seed)
            r[scheme] = summary(p[scheme], y, folds)
            if scheme == "I":
                r["patients_split"] = patients_split(folds, pidx, e["min_cell"])
        r["delta_oof"] = r["I"]["auroc_oof"] - r["P"]["auroc_oof"]
        if primary is None:  # the first seed is the primary analysis: only it gets the bootstrap CI
            primary = delta(y, p["I"], p["P"], g, e)
        per_seed[str(seed)] = r
        print(f"K3a fold seed {seed}: done in {time.perf_counter() - t0:.0f} s", flush=True)
    rows = per_seed.values()
    return {"schemes": SCHEMES, "estimand": "AUROC(I) - AUROC(P) on the pooled OOF probabilities of the same images",
            "primary_seed": seeds[0], "delta": primary, "per_seed": per_seed,
            "range_over_seeds": {"auroc_oof_P": _range(r["P"]["auroc_oof"] for r in rows),
                                 "auroc_oof_I": _range(r["I"]["auroc_oof"] for r in rows),
                                 "delta_oof": _range(r["delta_oof"] for r in rows),
                                 "pct_of_patients_split": _range(r["patients_split"]["pct_of_patients"] for r in rows)}}


def meta_features(M: pd.DataFrame, tr, values=True, indicators=True) -> np.ndarray:
    """[the columns of M with missing values filled by the median of the rows tr, one missing indicator per column];
    `values` / `indicators` keep or drop each half. A column without any value among tr is filled with 0, as
    data.MetaFeatures does."""
    med = M.iloc[tr].median().fillna(0.0)
    return np.hstack([*([M.fillna(med).to_numpy(float)] if values else []),
                      *([M.isna().to_numpy(float)] if indicators else [])])


def class_table(status, names, y, min_cell) -> tuple[dict, bool]:
    """Images and positives per value of `status` (in the order of `names`) with the small-cell rule of the subgroup
    tables, and whether a class count is hidden. The AUROC of a model that sees only this variable gives, together
    with these margins, the positives per value, so that model's row is hidden then."""
    n = {k: int((status == k).sum()) for k in names if (status == k).any()}
    pos = {k: int(y[status == k].sum()) for k in n}
    hide_n, hide_pos = suppress_margins(n, pos, min_cell)
    return {k: {"n": "suppressed" if k in hide_n else n[k],
                "n_pos": "suppressed" if k in hide_pos else pos[k]} for k in n}, bool(hide_pos)


def diabetes_table(d, y, min_cell) -> tuple[dict, bool]:
    status = np.where(np.isnan(d), "missing", np.where(d == 1, "yes", "no"))
    return class_table(status, ("yes", "no", "missing"), y, min_cell)


def age_table(age, y, min_cell) -> tuple[dict, bool]:
    return class_table(np.where(np.isnan(age), "missing", "recorded"), ("recorded", "missing"), y, min_cell)


def k3b(X, meta, y, g, cfg) -> dict:
    """meta: the age / female / diabetes columns of the development rows, in the row order of X."""
    fm, e, seed = cfg["fm"], cfg["eval"], cfg["split"]["seed"]
    folds = folds_of("P", y, g, fm["n_folds"], seed)  # probe.cv's folds, so M0 is the stage-3 probe
    check_folds(folds, y, g, cfg, grouped=True)
    p, t0 = {}, time.perf_counter()
    for name, (emb, cols, values, indicators) in VARIANTS.items():
        M, parts = meta[list(cols)].astype(float), [X] if emb else []
        p[name] = oof(lambda tr: np.hstack([*parts, *([meta_features(M, tr, values, indicators)] if cols else [])]),
                      y, g, folds, fm, seed)
        print(f"K3b {name}: done ({time.perf_counter() - t0:.0f} s so far)", flush=True)
    tables = {"D": diabetes_table(meta["diabetes"].to_numpy(float), y, e["min_cell"]),
              "A": age_table(meta["age"].to_numpy(float), y, e["min_cell"])}
    variants = {n: {"what": WHAT[n], **summary(p[n], y, folds)} for n in VARIANTS}
    for n, (_, hidden) in tables.items():  # a model of one variable is hidden with that variable's class counts
        if hidden:
            variants[n] = {"what": WHAT[n], "suppressed": True}
    primary, sensitivity = list(DELTAS)[:2]
    return {"run": True, "estimand": "AUROC(M2) - AUROC(M1) on the pooled OOF probabilities of the same images",
            "primary_delta": primary, "sensitivity_delta": sensitivity, "primary_note": PRIMARY,
            "fold_seed": seed, "variants": variants,
            "deltas": {k: {"role": role, **delta(y, *(p[n] for n in k.split(" - ")), g, e)} for k, role in DELTAS.items()},
            "images_by_diabetes_status": tables["D"][0], "images_by_age": tables["A"][0]}


def cv(df, E, cfg) -> dict:
    """df may hold test rows (they are not used); E in the row order of df."""
    dev = np.flatnonzero(df["split"].isin(DEV).to_numpy())
    y, g, X = df["y"].to_numpy()[dev], df["patient_id"].to_numpy()[dev], E[dev]
    res = {"n_folds": cfg["fm"]["n_folds"], "K3a": k3a(X, y, g, cfg)}
    if cfg["cohort"] == "all":
        res["K3b"] = k3b(X, df.iloc[dev][["age", "female", "diabetes"]], y, g, cfg)
    else:
        res["K3b"] = {"run": False, "reason": "the diabetes status is constant in the diabetes cohort, so adding it "
                                              "changes nothing; K3b runs with configs/fm_all_full.yaml"}
    res["K3c"] = {"run": False, "reason": K3C}
    return res


def _pm(v, key) -> str:
    return f"{v[f'{key}_mean']:.3f} ± {v[f'{key}_sd']:.3f}"


def _pct(v) -> str:
    return v if v == "suppressed" else f"{v:.1f}"


def _span(r, fmt) -> str:
    return "n/a" if r is None else f"{r[0]:{fmt}} to {r[1]:{fmt}}"


def results_md(res) -> str:
    h, a, b = res["header"], res["K3a"], res["K3b"]
    lines = [f"# K3 (CV): effect of evaluation choices on AUROC, cohort `{h['cohort']}`, target `{h['target']}`", "",
             NOTE, "", "| split | images | patients | positives |", "|---|---|---|---|"]
    lines += [f"| {s} | {c['images']} | {c['patients']} | {c['positives']} |" for s, c in h["counts"].items()]
    lines += ["", "The test split is not read. Development data only (train + val_a + val_b), "
              f"{res['n_folds']}-fold CV, {h['inner_folds']} inner folds, the stage-3 probe (C in {h['Cs']}). AUROC and "
              "AUPRC `pooled` are taken on the out-of-fold probabilities of all development images together (one per "
              f"image); differences are on the same images, 95% CI from {h['n_bootstrap']} patient resamples.", "",
              f"Embeddings `{h['backbone']}`: {h['embeddings']['n_reused']} reused from the cache, "
              f"{h['embeddings']['n_extracted']} extracted. Run time {h['seconds']} s.", "",
              "## K3a: image-level split (I) against patient-level split (P)", "",
              "The choice of Ribeiro et al. 2024: the images of diabetic patients were randomised 80/10/10 per image, so "
              "the two eyes of a patient can be in the training and the test data (our reading; the paper's wording on "
              "this is ambiguous, see `docs/literature/`).", ""]
    lines += [f"- **{k}**: {v}." for k, v in a["schemes"].items()]
    lines += ["", "| fold seed | AUROC pooled P | AUROC pooled I | ΔAUROC I − P | AUROC over folds P | AUROC over folds I | "
              "AUPRC pooled P | AUPRC pooled I | patients split by I (% of all / % of those with 2+ images) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for seed, r in a["per_seed"].items():
        s = r["patients_split"]
        lines.append(f"| {seed}{' (primary)' if int(seed) == a['primary_seed'] else ''} | {r['P']['auroc_oof']:.4f} | "
                     f"{r['I']['auroc_oof']:.4f} | {r['delta_oof']:+.4f} | {_pm(r['P'], 'auroc')} | {_pm(r['I'], 'auroc')} | "
                     f"{r['P']['auprc_oof']:.3f} | {r['I']['auprc_oof']:.3f} | {_pct(s['pct_of_patients'])} / "
                     f"{_pct(s['pct_of_patients_with_2_or_more_images'])} |")
    rg = a["range_over_seeds"]
    lines += ["", f"**Primary (fold seed {a['primary_seed']}): ΔAUROC I − P = {_d(a['delta'])}.** Over the "
              f"{len(a['per_seed'])} fold seeds the difference ranges from {_span(rg['delta_oof'], '+.4f')} (AUROC P "
              f"{_span(rg['auroc_oof_P'], '.4f')}; I {_span(rg['auroc_oof_I'], '.4f')}); "
              f"{_span(rg['pct_of_patients_split'], '.1f')} % of the patients have images on both sides of a fit under I "
              "and none under P. `suppressed` = the count or its complement is under "
              f"{h['min_cell']}.", ""]
    if h["stage3_auroc_mean"] is None or h["p_reproduces_stage3"] is None:
        lines += ["No stage-3 row (`fm_cv.json`) for this backbone and fold seed is available to compare scheme P with."]
    else:
        lines += [f"Stage-3 CV AUROC of `{h['backbone']}` in `fm_cv.json`: {h['stage3_auroc_mean']:.6f}; scheme P, fold "
                  f"seed {h['split_seed']}, mean over folds: {a['per_seed'][str(h['split_seed'])]['P']['auroc_mean']:.6f} ("
                  + ("reproduced" if h["p_reproduces_stage3"] else "NOT reproduced: check the config, split and cache")
                  + ")."]
    lines += ["", "## K3b: diabetes status as an input", "",
              "The choice of Rispoli et al. 2026 (read from the abstract only): age, sex, diabetes status and "
              "hypertension are model inputs for DR.", ""]
    if not b["run"]:
        lines += [f"Not run: {b['reason']}."]
    else:
        lines += [f"Folds of stage 3 (whole patients, seed {b['fold_seed']}). Missing metadata is filled with the median "
                  "of the fold's fitting rows and, except in M1' and M2', flagged by an indicator.", "",
                  "| variant | what | AUROC pooled | AUROC over folds | AUPRC pooled | AUPRC over folds |", "|---|---|---|---|---|---|"]
        for n, v in b["variants"].items():
            lines.append(f"| {n} | {v['what']} | " + ("suppressed | suppressed | suppressed | suppressed |" if v.get("suppressed")
                         else f"{v['auroc_oof']:.4f} | {_pm(v, 'auroc')} | {v['auprc_oof']:.3f} | {_pm(v, 'auprc')} |"))
        lines += ["", "| difference | role | ΔAUROC [95% CI] |", "|---|---|---|"]
        for k, d in b["deltas"].items():
            bold = "**" if k == b["primary_delta"] else ""
            lines.append(f"| {bold}{k.replace(' - ', ' − ')}{bold} | {d['role']} | {bold}{_d(d)}{bold} |")
        lines += ["", b["primary_note"], "", "M0 is scheme P of K3a at this fold seed.", "",
                  "| diabetes status | images | positives |", "|---|---|---|"]
        lines += [f"| {k} | {c['n']} | {c['n_pos']} |" for k, c in b["images_by_diabetes_status"].items()]
        lines += ["", "| age | images | positives |", "|---|---|---|"]
        lines += [f"| {k} | {c['n']} | {c['n_pos']} |" for k, c in b["images_by_age"].items()]
        lines += ["", f"Counts under {h['min_cell']}, and counts that would reveal one by subtraction, are `suppressed`; "
                  "the D row (diabetes table) or the A row (age table) is then hidden too, because its AUROC and these "
                  "counts give the positives per value."]
    lines += ["", "## K3c: InSight (Raghu et al. 2025)", "", f"Not done: {res['K3c']['reason']}.", "",
              "## Limitations", "", *(f"- {s}" for s in LIMITATIONS)]
    if h["fm_holdout_report_existed"]:
        lines += ["", "NOTE: a stage-3 holdout report (`fm_holdout.json`) exists in this folder, so the test split has "
                  "been read before this analysis (it is not read here)."]
    lines += ["", "## Checks", "", f"- {json.dumps(h['checks'])}"]
    return "\n".join(lines) + "\n"


def write(res, df, meta, cfg, checks, seconds):
    """k3_cv.json / .md: aggregates only, no id. fm_cv.json is read for the comparison; nothing else is touched."""
    out, e, name, seed = probe._out(cfg), cfg["eval"], cfg["k3"]["backbone"], cfg["split"]["seed"]
    f = out / "fm_cv.json"
    stage3 = json.loads(f.read_text())["models"].get(name) if f.exists() else None
    stage3 = stage3 and stage3["auroc_mean"]
    ref = res["K3a"]["per_seed"].get(str(seed))
    same = None if stage3 is None or ref is None else abs(ref["P"]["auroc_mean"] - stage3) < 1e-6
    if same is False:
        print(f"WARNING: scheme P does not reproduce the `{name}` row of {f}; the report says so")
    header = {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}", "backbone": name, "note": NOTE,
              "subset_patients": cfg["subset_patients"], "n_bootstrap": e["n_bootstrap"], "min_cell": e["min_cell"],
              "inner_folds": cfg["fm"]["inner_folds"], "Cs": cfg["fm"]["Cs"], "k3": cfg["k3"], "split_seed": seed,
              "counts": _counts(df, e["min_cell"]), "stage3_auroc_mean": stage3, "p_reproduces_stage3": same,
              "embeddings": {k: meta[k] for k in ("dim", "image_size", "device", "fp16", "n_reused", "n_extracted")},
              "fm_holdout_report_existed": (out / "fm_holdout.json").exists(), "git_commit": probe._git_commit(),
              "seconds": round(seconds), "checks": checks, "limitations": LIMITATIONS}
    res = {"header": header, **res}
    (out / "k3_cv.json").write_text(json.dumps(res, indent=2))
    (out / "k3_cv.md").write_text(results_md(res), encoding="utf-8")
    print(f"k3_cv.json / .md written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.k3")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml (K3a) or fm_all_full.yaml (K3a + K3b)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    t0, name = time.perf_counter(), cfg["k3"]["backbone"]
    rows = _with_split(cfg, DEV)  # test patients' raw rows are dropped before the schema check and the targets
    checks = check_split(rows, DEV)
    require_cache(name, rows["image_id"], cfg)  # refuses before a backbone or image is loaded
    E, meta = extract(name, rows["image_id"], cfg)  # development images only, all from the cache
    write(cv(rows, E, cfg), rows, meta, cfg, checks, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
