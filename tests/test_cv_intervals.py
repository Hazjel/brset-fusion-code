"""cv_intervals: the corrected interval by hand, what cannot be computed, and the committed reports."""
import json
from pathlib import Path

import numpy as np
import pytest

from brset_fusion import cv_intervals
from brset_fusion.inference import corrected_cv_t

ROOT = Path(__file__).resolve().parents[1]
RUNS = [ROOT / "reports" / r for r in ("diabetes_icdr2_fm_full", "all_icdr2_fm_full")]
A = [0.96, 0.97, 0.95, 0.94, 0.97]
B = [0.95, 0.95, 0.94, 0.94, 0.95]


def toy(tmp_path):
    ci = {"delta": 0.012, "ci95": [0.002, 0.02]}
    m = lambda f: {"auroc_folds": f, "auroc_mean": float(np.mean(f))}  # noqa: E731
    files = {"fm_cv": {"header": {"cohort": "toy", "target": "DR_ICDR >= 2"}, "n_folds": 5, "selected": "dinov2_s",
                       "tied_with_best": ["dinov2_b"], "models": {"dinov2_b": m(A), "dinov2_s": m(B)},
                       "pairs": {"dinov2_b - dinov2_s": ci}},
             "stage4_cv": {k: {"unit": u, "selected": base, "deltas": {f"{x} - {base}": ci for x in rest},
                               "variants": {base: m(B), **{x: m(A) for x in rest[:2]},
                                            **({rest[2]: {"per_seed": [m(A), m(B)]}} if k == "K2" else {rest[2]: m(A)})}}
                           for k, u, base, rest in (("K1", "image", "Q0", ("Q1", "Q2", "Q3")), ("K2", "patient", "F0", ("F1", "F2", "F3")))},
             "k3_cv": {"K3a": {"delta": ci}, "K3b": {"run": False}}}
    for name, d in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(d))
    return tmp_path


def test_interval_b_by_hand_with_the_ratio_of_a_5_fold_cv(tmp_path):
    res = cv_intervals.analyse(toy(tmp_path))
    rows = res["contrasts"]
    d = np.array(A) - np.array(B)  # mean 0.012, S = 0.0083666
    half = 2.776445 * np.sqrt((1 / 5 + 1 / 4) * d.var(ddof=1))
    b = rows["backbone: dinov2_b - dinov2_s"]["b"]
    assert b["delta"] == pytest.approx(0.012) and b["ci95"] == pytest.approx([0.012 - half, 0.012 + half], abs=1e-6)
    assert res["header"]["ratio_test_train"] == 0.25 and res["header"]["df"] == 4
    # not the default ratio of inference.corrected_cv_t (0.2/0.6, the partition of the archived phase-2 plan)
    assert corrected_cv_t(d).upper > b["ci95"][1]
    assert rows["backbone: dinov2_b - dinov2_s"]["excludes_0"] == {"a": True, "b": False}
    # F3: the training seeds are averaged within a fold, so J stays 5
    f3 = rows["K2: F3 - F0"]["b"]
    assert f3["fold_deltas"] == pytest.approx(list(d / 2)) and f3["delta"] == pytest.approx(0.006)
    # the rules with (b): the best backbone is no longer apart, so the lighter one; the candidates do not replace the baselines
    assert res["rules"]["backbone"]["b"] == {"selected": "dinov2_s", "tied_with_best": ["dinov2_b", "dinov2_s"]}
    assert res["rules"]["K1"]["b"]["selected"] == "Q0" and res["rules"]["K2"]["b"]["selected"] == "F0"


def test_k3a_is_reported_as_not_computable_not_made_up(tmp_path):
    res = cv_intervals.analyse(toy(tmp_path))
    k3a = res["contrasts"]["K3a: I - P"]
    assert k3a["b"] is None and "different folds" in k3a["not_computable"] and k3a["excludes_0"] == {"a": True, "b": None}
    md = cv_intervals.markdown(res)
    assert "| K3a | I - P | `k3_cv.json` | image | +0.0120 [+0.0020, +0.0200] | not computable | yes | n/a |" in md
    assert "Not computable, K3a I - P" in md


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.name)
def test_committed_reports_are_what_the_command_writes_and_match_the_reviewer(run):
    res = cv_intervals.analyse(run)
    assert json.loads((run / "cv_intervals.json").read_text(encoding="utf-8")) == json.loads(json.dumps(res))
    assert (run / "cv_intervals.md").read_text(encoding="utf-8") == cv_intervals.markdown(res)
    assert res["review_m5"] and all(r["agree_to_4_decimals"] for r in res["review_m5"])
    for r in res["contrasts"].values():  # (a) is copied, and (b) has the point of (a) where (a) is a fold mean
        if r["b"] and r["a"]["estimand"] == cv_intervals.FOLD_MEAN:
            assert r["b"]["delta"] == pytest.approx(r["a"]["delta"], abs=1e-12), r["contrast"]
    assert sum(len(r) for r in map(cv_intervals.REVIEW_M5.get, ("diabetes", "all"))) == 5
