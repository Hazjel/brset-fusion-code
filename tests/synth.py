"""Synthetic BRSET-schema labels + images. No real data involved.

    python tests/synth.py   # regenerates tests/fixtures/synthetic_labels.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from brset_fusion.data import COLUMNS

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_labels.csv"
BINARY = ["diabetic_retinopathy", "macular_edema", "scar", "nevus", "amd", "vascular_occlusion",
          "hypertensive_retinopathy", "drusens", "hemorrhage", "retinal_detachment", "myopic_fundus",
          "increased_cup_disc", "other"]
EYES = [[1, 2], [1, 2], [1, 2], [1], [1, 2, 1]]  # mostly both eyes; some 1 or 3 images


def make_labels(n_patients=60, seed=0) -> pd.DataFrame:
    """Mostly two eyes per patient (some one or three images), ~5-10% missing metadata, empty string = missing."""
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for p in range(n_patients):
        diabetic = rng.random() < 0.75
        age = int(rng.integers(20, 90))
        dtime = int(rng.integers(0, 30)) if diabetic else None
        insulin = bool(rng.random() < 0.4) if diabetic else None
        risk = -2.5 + (0.12 * dtime + 1.0 * insulin if diabetic else -1.5)
        grade = int(np.clip(np.round(rng.normal(2.2, 0.6)), 0, 4)) if rng.random() < 1 / (1 + np.exp(-risk)) else int(rng.random() < 0.2)
        sex, camera = int(rng.integers(1, 3)), rng.choice(["Canon CR", "NIKON NF5050"], p=[0.8, 0.2])
        for eye in EYES[rng.integers(len(EYES))]:
            k += 1
            g = int(np.clip(grade + rng.integers(-1, 2) * (rng.random() < 0.2), 0, 4))
            r = {c: str(int(rng.random() < 0.05)) for c in BINARY}
            r.update({c: str(int(rng.integers(1, 3) if rng.random() < 0.1 else 1))
                      for c in ("optic_disc", "vessels", "macula", "focus", "illumination", "image_field", "artifacts")})
            r.update({
                "image_id": f"img{k:05d}", "patient_id": f"P{1000 + p}", "camera": camera,
                "patient_age": "" if rng.random() < 0.05 else str(age),
                "comorbidities": rng.choice(["diabetes1", "SAH, diabetes", "", "dislipidemia"]),
                "diabetes_time": "" if dtime is None or rng.random() < 0.1 else str(dtime),
                "insulin_use": "" if insulin is None or rng.random() < 0.05 else ("yes" if insulin else "no"),
                "patient_sex": str(sex), "exam_eye": str(eye), "diabetes": "yes" if diabetic else "no",
                "nationality": "Brazil", "DR_SDRG": str(g), "DR_ICDR": str(g),
                "diabetic_retinopathy": str(int(g > 0)),
            })
            rows.append(r)
    return pd.DataFrame(rows)[COLUMNS]


def write_images(df: pd.DataFrame, out: Path, size=96, ext=".jpg", seed=0):
    """Dark background + orange disc; more red spots with higher DR_ICDR, so models have a signal."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    for iid, g in zip(df["image_id"], df["DR_ICDR"].astype(int)):
        img = Image.new("RGB", (int(size * 1.3), size))  # non-square, like real fundus photos
        d = ImageDraw.Draw(img)
        cx, r = img.width // 2, size // 2 - 2
        d.ellipse([cx - r, 2, cx + r, 2 + 2 * r], fill=(190, 90, 40))
        for _ in range(int(g * 4 + rng.integers(0, 3))):
            x, y = rng.integers(cx - r // 2, cx + r // 2), rng.integers(size // 4, 3 * size // 4)
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(110, 0, 0))
        img.save(out / f"{iid}{ext}", quality=90)


if __name__ == "__main__":
    FIXTURE.parent.mkdir(exist_ok=True)
    make_labels(40, seed=0).to_csv(FIXTURE, index=False)
    print(f"wrote {FIXTURE}")
