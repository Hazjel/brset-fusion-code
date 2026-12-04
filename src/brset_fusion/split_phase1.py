"""Phase-1 patient split, frozen. Used by split_audit.py only, to make the phase-1 split again when its file is gone.

Provenance: everything below the marker line is a verbatim copy of
`refs/tags/arsip-2026-11-17:src/brset_fusion/split.py` (git blob c93693b4446d5352188056abc6794e53c0766357), the
function that made the split of the phase-1 runs (results committed 2026-11-15, `d9f11fd`). On 2026-12-04 the current
split.py was the same blob; this copy keeps the audit independent of later edits to split.py.
tests/test_split_audit.py compares the copy with the tag.

Phase-1 settings, from `refs/tags/arsip-2026-11-17:configs/default.yaml`:
- cohort `diabetes` (rows with diabetes recorded as yes) or `all`; rows without an ICDR grade are dropped;
- target per image: DR_ICDR >= target_threshold (2 for the runs compared here); a patient is positive when any image is;
- split.seed 42, split.fractions [0.70, 0.15, 0.15], split.val_b_fraction 0.5, subset_patients null;
- run folder `runs/<cohort>_icdr<threshold>` (split.csv and, when the schema stage found any, unreadable_images.txt).
Cohort and target are built by data.prepare, which on 2026-12-04 was also the blob of the tag
(a1a0fd7d70f15bd2df998f466fd3c5cb0b920ad3); the test fails if any top-level statement of that blob other than the
imports and FundusDataset (changed later for the mBRSET run, read by no split) moves away from it.
"""
PHASE1 = {"tag": "refs/tags/arsip-2026-11-17", "seed": 42, "fractions": (0.70, 0.15, 0.15), "val_b_fraction": 0.5,
          "run_dir": "runs/{cohort}_icdr{threshold}", "split_blob": "c93693b4446d5352188056abc6794e53c0766357",
          "data_blob": "a1a0fd7d70f15bd2df998f466fd3c5cb0b920ad3"}
# ---- verbatim copy from the tag below this line ----
import pandas as pd
from sklearn.model_selection import train_test_split


def split_patients(df: pd.DataFrame, seed: int, fractions=(0.70, 0.15, 0.15), val_b_fraction=0.5) -> pd.Series:
    """patient_id -> 'train'|'val_a'|'val_b'|'test', stratified on the patient-level target (any image positive).

    val_a: early stopping, checkpoint selection, late-fusion fit. val_b: decision thresholds for every model."""
    f_train, f_val, f_test = fractions
    pat = df.groupby("patient_id")["y"].max()
    try:
        return _split(pat, seed, f_train, f_val, f_test, val_b_fraction)
    except ValueError as err:  # sklearn: a class has too few members for a stratified split
        raise SystemExit(f"Cannot make a stratified train/val_a/val_b/test split: too few patients per class "
                         f"({int(pat.sum())} positive, {int((pat == 0).sum())} negative patients). val_a, val_b and "
                         "test each need at least 2 patients of each class. Use more patients (raise "
                         f"subset_patients) or a larger validation fraction. sklearn: {err}") from None


def _split(pat, seed, f_train, f_val, f_test, val_b_fraction) -> pd.Series:
    ids = pat.index.to_numpy(dtype=object)  # plain array: sklearn cannot index pandas' arrow-backed strings
    train, rest = train_test_split(ids, train_size=f_train, stratify=pat.values, random_state=seed)
    val, test = train_test_split(rest, train_size=f_val / (f_val + f_test), stratify=pat[rest].values,
                                 random_state=seed)
    val_a, val_b = train_test_split(val, test_size=val_b_fraction, stratify=pat[val].values, random_state=seed)
    s = pd.concat([pd.Series(name, index=ids) for name, ids in
                   (("train", train), ("val_a", val_a), ("val_b", val_b), ("test", test))])
    s.index.name, s.name = "patient_id", "split"
    return s.sort_index()
