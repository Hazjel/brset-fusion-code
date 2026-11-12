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
