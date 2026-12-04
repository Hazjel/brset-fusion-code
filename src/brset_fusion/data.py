"""Label loading, schema checks, cohort/target preparation, metadata features, image dataset."""
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

# BRSET v1.0.2, 33 columns (public PhysioNet page).
COLUMNS = [
    "image_id", "patient_id", "camera", "patient_age", "comorbidities", "diabetes_time",
    "insulin_use", "patient_sex", "exam_eye", "diabetes", "nationality", "optic_disc", "vessels",
    "macula", "DR_SDRG", "DR_ICDR", "focus", "illumination", "image_field", "artifacts",
    "diabetic_retinopathy", "macular_edema", "scar", "nevus", "amd", "vascular_occlusion",
    "hypertensive_retinopathy", "drusens", "hemorrhage", "retinal_detachment", "myopic_fundus",
    "increased_cup_disc", "other",
]
ID_COLS = ("image_id", "patient_id")
EXCLUDED = ("comorbidities", "nationality")  # never reach any feature path
META = ("age", "female", "diabetes_time", "insulin")  # columns of the prepared frame used as features
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def read_labels(path, cfg) -> pd.DataFrame:
    """Raw labels with schema.rename applied, so every later step sees documented column names only."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rename = cfg["schema"].get("rename") or {}
    if not isinstance(rename, dict):
        raise SystemExit("schema.rename must be a mapping {header: documented name}")
    bad = [v for v in rename.values() if v not in COLUMNS]
    if bad:  # checked by name before any value is read; renaming cannot bypass the allowlist
        raise SystemExit(f"schema.rename targets outside the 33 documented BRSET columns: {bad}")
    rename = {k: v for k, v in rename.items() if k in df.columns}  # absent sources are ignored
    dup = [v for v in rename.values() if v in df.columns or list(rename.values()).count(v) > 1]
    if dup:
        raise SystemExit(f"schema.rename would create duplicate column(s) {dup}: the target already exists in the "
                         "label file, or two headers map to the same target. Remove the rename or the extra column; "
                         "config.local.yaml merges over the defaults, so set schema.rename: null to disable the "
                         "default renames (schema.rename: {} keeps them)")
    return df.rename(columns=rename)


def _norm(s: pd.Series) -> pd.Series:
    """strip + lower-case; a pure decimal-comma number (`0,5`) becomes `0.5`; `10.00` / `10,00` become `10`."""
    return (s.astype(str).str.strip().str.lower()
            .str.replace(r"^(-?\d+),(\d+)$", r"\1.\2", regex=True)
            .str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True))


def _lower(values) -> set:
    return {_norm(pd.Series([v])).iloc[0] for v in values}


def _missing(s: pd.Series, cfg) -> pd.Series:
    return _norm(s).isin(_lower(cfg["schema"]["missing_markers"]))


def _show(values, k) -> str:
    values = sorted(map(str, values))
    return f"{values}" if len(values) <= k else f"{len(values)} distinct values"


def schema_report(df: pd.DataFrame, cfg) -> tuple[dict, list[str]]:
    """Aggregate facts per column + list of broken assumptions. Never returns row-level data."""
    sc, k = cfg["schema"], cfg["schema"]["low_cardinality_max"]
    errors, cols = [], {}
    for c in [c for c in df.columns if c in COLUMNS]:  # allowlist: unexpected columns are never read
        v = _norm(df[c])
        miss = _missing(df[c], cfg)
        vals = v[~miss]
        num = pd.to_numeric(vals, errors="coerce")
        info = {"dtype": "numeric" if len(vals) and num.notna().all() else "text",
                "n_missing": int(miss.sum()), "n_distinct": int(vals.nunique())}
        if c not in ID_COLS and c not in EXCLUDED:
            if num.notna().any():
                info["min"], info["max"] = float(num.min()), float(num.max())
            if info["n_distinct"] <= k:
                info["values"] = sorted(vals.unique().tolist())
        cols[c] = info
    report = {"n_rows": len(df), "n_columns": df.shape[1], "columns": cols}

    absent = [c for c in COLUMNS if c not in df.columns]
    if absent:
        errors.append(f"missing columns: {absent}")
    extra = [str(c) for c in df.columns if c not in COLUMNS]
    if extra:  # listed even when columns are missing: a missing column is usually an extra one under another name
        report["extra_columns"] = {"count": len(extra), "names": extra}  # names only, never values
        if not sc.get("allow_extra_columns", False):
            errors.append(f"{len(extra)} unexpected column(s) {extra}: not in the 33 documented BRSET columns; "
                          "map renamed ones with schema.rename, remove the rest or set "
                          "schema.allow_extra_columns: true (their contents are never read)")
    if absent:
        return report, errors

    if df["image_id"].str.strip().duplicated().any():
        errors.append("image_id is not unique")
    if _missing(df["patient_id"], cfg).any() or _missing(df["image_id"], cfg).any():
        errors.append("image_id / patient_id has missing values")

    icdr = _norm(df["DR_ICDR"])[~_missing(df["DR_ICDR"], cfg)]
    bad = set(icdr) - {"0", "1", "2", "3", "4"}
    if bad:
        errors.append(f"DR_ICDR has values outside 0-4: {_show(bad, k)}")

    for col, keys in (("diabetes", ("positive", "negative")), ("insulin_use", ("positive", "negative")),
                      ("patient_sex", ("male", "female"))):
        known = set().union(*(_lower(sc[col][key]) for key in keys))
        seen = set(_norm(df[col])[~_missing(df[col], cfg)])
        if seen - known:
            errors.append(f"{col} has values not in schema.{col} {keys}: {_show(seen - known, k)}; "
                          f"edit schema.{col} in your config")

    undocumented = [c for c in sc["numeric"] if c not in COLUMNS]
    if undocumented:  # checked by name before any value is read
        errors.append(f"schema.numeric names columns outside the 33 documented BRSET columns: {undocumented}; "
                      "remove them from schema.numeric")
    for col in [c for c in sc["numeric"] if c in COLUMNS]:
        vals = _norm(df[col])[~_missing(df[col], cfg)]
        bad = set(vals[pd.to_numeric(vals, errors="coerce").isna()])
        if bad:
            report.setdefault("unparseable_numeric", {})[col] = int(vals.isin(bad).sum())
            if sc["numeric_unparseable"] == "fail":
                errors.append(f"{col} has non-numeric values {_show(bad, k)}; map them in the label file, "
                              "or set schema.numeric_unparseable: missing")

    p = cfg["paths"]
    if p.get("image_dir"):
        d = Path(p["image_dir"])
        n_missing = sum(not (d / f"{i}{p['image_ext']}").exists() for i in df["image_id"].str.strip())
        report["images"] = {"n_expected": len(df), "n_missing": n_missing}
        if n_missing:
            errors.append(f"{n_missing} image files not found under paths.image_dir with paths.image_ext")
    return report, errors


def unreadable_images(image_ids, cfg) -> list[str]:
    """image_ids whose file exists but cannot be fully decoded (truncated/corrupt). Missing files are reported
    by schema_report instead. Ids are identifiers: keep them in run_dir, send only the count."""
    p, bad = cfg["paths"], []
    for i in image_ids:
        f = Path(p["image_dir"]) / f"{i}{p['image_ext']}"
        if f.exists():
            try:
                with Image.open(f) as im:
                    im.load()
            except Exception:  # OSError, UnidentifiedImageError, SyntaxError... depending on the damage
                bad.append(i)
    return bad


def _binary(s: pd.Series, mapping: dict, one: str, zero: str) -> pd.Series:
    v = _norm(s)
    out = pd.Series(np.nan, index=s.index)
    out[v.isin(_lower(mapping[one]))] = 1.0
    out[v.isin(_lower(mapping[zero]))] = 0.0
    return out


def _numeric(s: pd.Series, cfg) -> pd.Series:
    return pd.to_numeric(_norm(s).where(~_missing(s, cfg)), errors="coerce")


def prepare(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Cohort + target + the only columns any model sees. Excluded columns are never copied."""
    sc = cfg["schema"]
    out = pd.DataFrame({
        "image_id": df["image_id"].str.strip(),
        "patient_id": df["patient_id"].str.strip(),
        "camera": df["camera"].str.strip().where(~_missing(df["camera"], cfg), "missing"),
        "dr_icdr": _numeric(df["DR_ICDR"], cfg),
        "diabetes": _binary(df["diabetes"], sc["diabetes"], "positive", "negative"),
        "age": _numeric(df["patient_age"], cfg),
        "female": _binary(df["patient_sex"], sc["patient_sex"], "female", "male"),
        "diabetes_time": _numeric(df["diabetes_time"], cfg),
        "insulin": _binary(df["insulin_use"], sc["insulin_use"], "positive", "negative"),
    })
    out = out[out["dr_icdr"].notna()]
    if cfg["cohort"] == "diabetes":
        out = out[out["diabetes"] == 1]
    out = out.assign(y=(out["dr_icdr"] >= cfg["target_threshold"]).astype(int))
    return out.reset_index(drop=True)


class MetaFeatures:
    """Median impute + missing indicators + standardise. Fit on the training split only."""

    names = [*META, *(f"{c}_missing" for c in META)]

    def fit(self, df: pd.DataFrame):
        X = df[list(META)].astype(float)
        self.median = X.median().fillna(0.0)
        filled = X.fillna(self.median)
        self.mean, self.std = filled.mean(), filled.std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[list(META)].astype(float)
        Z = (X.fillna(self.median) - self.mean) / self.std
        return np.hstack([Z.to_numpy(), X.isna().to_numpy(float)]).astype(np.float32)


CACHE_JPEG = {"format": "JPEG", "quality": 95}  # how the pre-resize cache (paths.cache_dir) stores a crop


def from_cache(img: Image.Image) -> Image.Image:
    """The crop as a read of the pre-resize cache returns it: encoded with CACHE_JPEG and decoded again, in memory."""
    buf = io.BytesIO()
    img.save(buf, **CACHE_JPEG)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class FundusDataset(Dataset):
    """paths.cache_dir: every crop is stored as a JPEG on its first read and read from there afterwards.
    paths.cache_in_memory (external.py, with no cache_dir): no file is written, and every crop goes through the same
    JPEG encoding in memory, for a network that was trained and thresholded on cached crops."""

    def __init__(self, image_ids, meta, y, cfg, train: bool):
        p, self.size = cfg["paths"], cfg["train"]["image_size"]
        self.ids = list(image_ids)
        self.meta = torch.tensor(np.asarray(meta, dtype=np.float32))
        self.y = torch.tensor(np.asarray(y, dtype=np.float32))
        self.image_dir, self.ext = Path(p["image_dir"]), p["image_ext"]
        self.cache = Path(p["cache_dir"]) / str(self.size) if p.get("cache_dir") else None
        self.recode = bool(p.get("cache_in_memory")) and not self.cache
        aug = [T.RandomHorizontalFlip(), T.RandomRotation(10), T.ColorJitter(0.1, 0.1, 0.1)] if train else []
        self.tf = T.Compose([*aug, T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.ids)

    def load(self, i) -> Image.Image:
        iid = self.ids[i]
        if self.cache and (c := self.cache / f"{iid}.jpg").exists():
            return Image.open(c).convert("RGB")
        img = Image.open(self.image_dir / f"{iid}{self.ext}").convert("RGB")
        img = TF.center_crop(TF.resize(img, self.size), self.size)
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
            tmp = self.cache / f"{iid}.{os.getpid()}.tmp"
            img.save(tmp, **CACHE_JPEG)
            os.replace(tmp, self.cache / f"{iid}.jpg")
        return from_cache(img) if self.recode else img

    def __getitem__(self, i):
        return self.tf(self.load(i)), self.meta[i], self.y[i]
