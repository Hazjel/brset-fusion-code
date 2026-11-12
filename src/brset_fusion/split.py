import pandas as pd
from sklearn.model_selection import train_test_split


def split_patients(df: pd.DataFrame, seed: int, fractions=(0.70, 0.15, 0.15)) -> pd.Series:
    """patient_id -> 'train'|'val'|'test', stratified on the patient-level target (any image positive)."""
    f_train, f_val, f_test = fractions
    pat = df.groupby("patient_id")["y"].max()
    ids = pat.index.to_numpy(dtype=object)  # plain array: sklearn cannot index pandas' arrow-backed strings
    train, rest = train_test_split(ids, train_size=f_train, stratify=pat.values, random_state=seed)
    val, test = train_test_split(rest, train_size=f_val / (f_val + f_test), stratify=pat[rest].values,
                                 random_state=seed)
    s = pd.concat([pd.Series("train", index=train), pd.Series("val", index=val), pd.Series("test", index=test)])
    s.index.name, s.name = "patient_id", "split"
    return s.sort_index()
