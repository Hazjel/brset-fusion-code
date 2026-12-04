"""python -m brset_fusion.split_audit --config config.local.yaml --preset configs/<preset>.yaml
                                      [--runs-root DIR] [--phase1-split FILE]

Run by the data owner. Are the test patients of this run (phase 2) the test patients of phase 1? Phase 1 is the image +
metadata study kept in the tag arsip-2026-11-17; it evaluated its test split on 2026-11-15, so an identical set means
that the test patients of this run had been evaluated before this study was designed.

Reads the patient ids of the two split.csv files (local only) and the label file (to count images; for a split that is
made again also cohort and target). No model is fitted or scored and no prediction is read. Writes aggregate counts
only, to reports/<run>/split_audit.json and .md: test patients and test images of each phase, how many test patients
are in both, how many are in one only, identical yes or no, and what the phase-1 side was. No id is written or printed.

Phase-1 side: `runs/<cohort>_icdr<threshold>/split.csv`, the run folder of the archived config, or --phase1-split.
--runs-root DIR: the folder that holds the run folders of both phases, when the command is not started in the checkout
that has them (a git worktree: --runs-root C:/brset-fusion/runs). The reports go to reports/<run>/ under the current folder.
If that file is gone, the phase-1 split is made again from the label file with the frozen phase-1 function and settings
(split_phase1.py), and the report says so. A split made again shows what the phase-1 code gives on today's label file;
it is the phase-1 split only if the label file and the list of unreadable images are those of phase 1.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import load_config
from .run import _cohort
from .split_phase1 import PHASE1, split_patients


def _show(path: Path) -> str:
    """Run folder and file name only: the report does not hold local paths."""
    return f"{path.parent.name}/{path.name}"


def _read(path) -> pd.Series:
    return pd.read_csv(path, dtype=str).set_index("patient_id")["split"]


def audit(cfg, phase1_split=None, runs_root=None) -> dict:
    run_dir = Path(cfg["paths"]["run_dir"])
    p1_dir = Path(PHASE1["run_dir"].format(cohort=cfg["cohort"], threshold=cfg["target_threshold"]))
    if runs_root:  # same folder names, under another root
        run_dir, p1_dir = Path(runs_root) / run_dir.name, Path(runs_root) / p1_dir.name
        cfg = {**cfg, "paths": {**cfg["paths"], "run_dir": str(run_dir)}}  # _cohort reads its list of unreadable images there
    p2_file = run_dir / "split.csv"
    p1_file = Path(phase1_split) if phase1_split else p1_dir / "split.csv"
    if not p2_file.exists():
        raise SystemExit(f"{p2_file} not found: this run has no split to audit")
    if p1_file.resolve() == p2_file.resolve():
        raise SystemExit(f"{p2_file} is the phase-1 file itself: pass the preset of a phase-2 run (configs/fm_*_full.yaml)")
    if phase1_split and not p1_file.exists():
        raise SystemExit(f"{p1_file} not found")
    df, p2 = _cohort(cfg), _read(p2_file)
    if p1_file.exists():
        p1, source, what = _read(p1_file), "file", f"the phase-1 split file `{_show(p1_file)}`"
    else:  # phase-1 cohort: no patient subset, and the phase-1 list of unreadable images if it is still there
        cfg1 = {**cfg, "subset_patients": None, "paths": {**cfg["paths"], "run_dir": str(p1_dir)}}
        p1 = split_patients(_cohort(cfg1), PHASE1["seed"], PHASE1["fractions"], PHASE1["val_b_fraction"])
        source = "recreated"
        what = (f"`{_show(p1_file)}` was not found, so the split was made again from the label file with the "
                f"phase-1 function (split_phase1.py, copy of {PHASE1['tag']}), seed {PHASE1['seed']}, fractions "
                f"{list(PHASE1['fractions'])}, val_b fraction {PHASE1['val_b_fraction']}")
    t1, t2 = (set(s.index[s == "test"]) for s in (p1, p2))
    side = lambda t: {"test_patients": len(t), "test_images": int(df["patient_id"].isin(t).sum()),  # noqa: E731
                      "test_patients_without_a_row_in_the_cohort": len(t - set(df["patient_id"]))}
    from .probe import _git_commit  # imported here: probe pulls in torch

    return {"header": {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {cfg['target_threshold']}",
                       "phase1": f"{PHASE1['tag']}; its test split was evaluated on 2026-11-15 (results commit d9f11fd)",
                       "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": _git_commit(),
                       "note": "Aggregate counts only. Image counts are rows of this run's cohort table that belong "
                               "to the test patients of a phase."},
            "phase1": {"source": source, "what": what, **side(t1)},
            "phase2": {"what": f"`{_show(p2_file)}`", **side(t2)},
            "test_patients_in_both": len(t1 & t2), "test_patients_in_one_phase_only": len(t1 ^ t2),
            "test_patients_identical": t1 == t2, "all_four_parts_identical": p1.to_dict() == p2.to_dict()}


def markdown(res: dict) -> str:
    h, a, b = res["header"], res["phase1"], res["phase2"]
    yes = {True: "yes", False: "no"}
    return "\n".join([
        f"# Test-split audit, phase 1 against phase 2: cohort `{h['cohort']}`, target `{h['target']}`", "",
        f"- Phase 1: {h['phase1']}.", f"- Compared with: {a['what']} (source: **{a['source']}**).",
        f"- Phase 2: {b['what']}.", f"- {h['note']}", "",
        "| | phase 1 | phase 2 |", "|---|---|---|",
        f"| test patients | {a['test_patients']} | {b['test_patients']} |",
        f"| test images | {a['test_images']} | {b['test_images']} |",
        f"| test patients without a row in the cohort table | {a['test_patients_without_a_row_in_the_cohort']} | "
        f"{b['test_patients_without_a_row_in_the_cohort']} |", "",
        f"- Test patients in both phases: {res['test_patients_in_both']}.",
        f"- Test patients in one phase only (symmetric difference): {res['test_patients_in_one_phase_only']}.",
        f"- **Test patients identical: {yes[res['test_patients_identical']]}.**",
        f"- Train, val_a, val_b and test all identical: {yes[res['all_four_parts_identical']]}.",
        *(["- The phase-1 side was made again, not read from the phase-1 file: this is what the phase-1 code gives "
           "on today's label file. It is the phase-1 split only if the label file and the list of unreadable images "
           "are those of phase 1."] if a["source"] == "recreated" else []),
        "", f"Written {h['created_utc']}, commit `{h['git_commit'][:12]}`."]) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--config", default=None)
    ap.add_argument("--preset", required=True, help="the phase-2 run, e.g. configs/fm_diabetes_full.yaml")
    ap.add_argument("--runs-root", help="folder with the run folders of both phases, if not ./runs (e.g. C:/brset-fusion/runs)")
    ap.add_argument("--phase1-split", help="phase-1 split.csv, if it is not in runs/<cohort>_icdr<threshold>/")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    res, rep = audit(cfg, a.phase1_split, a.runs_root), Path(cfg["paths"]["reports_dir"])
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "split_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    (rep / "split_audit.md").write_text(markdown(res), encoding="utf-8", newline="\n")
    print(markdown(res))
    print(f"wrote {rep / 'split_audit.json'} and .md")


if __name__ == "__main__":
    main()
