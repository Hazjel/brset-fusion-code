"""python -m brset_fusion.samples --config config.local.yaml --preset configs/<preset>.yaml

Owner-run export of a few example fundus photos (train split, one per ICDR grade) to figures/samples/, for the
owner's local use only. The photos are credentialed BRSET data: they are never committed or shared, .gitignore
ignores the whole folder, and --out is refused when git would not ignore it (docs/HISTORY_REWRITE.md). The
sample -> image_id mapping stays in the run directory."""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_config
from .data import _lower, _norm, read_labels
from .run import _with_split

QUALITY = ("focus", "illumination", "image_field", "artifacts")
MEANING = {0: "No diabetic retinopathy", 1: "Mild NPDR (mild non-proliferative diabetic retinopathy)",
           2: "Moderate NPDR", 3: "Severe NPDR", 4: "PDR (proliferative diabetic retinopathy)"}


def train_rows(cfg) -> pd.DataFrame:
    """Train-split rows with `grade` and `ok` (all four quality labels hold a schema.quality_adequate value)."""
    df = _with_split(cfg, ("train",))  # the other patients' rows are dropped from the raw label file first
    assert (df["split"] == "train").all()
    raw = read_labels(cfg["paths"]["labels_csv"], cfg)
    q = raw.set_index(raw["image_id"].str.strip()).loc[df["image_id"], list(QUALITY)]
    good = q.apply(_norm).isin(_lower(cfg["schema"]["quality_adequate"]))  # e.g. focus = 0 (unknown) is not adequate
    for c in QUALITY:
        print(f"{c}: {int(good[c].sum())} of {len(df)} train images adequate")
    return df.assign(grade=df["dr_icdr"].astype(int), ok=good.all(axis=1).to_numpy())


def pick(df: pd.DataFrame, per_grade: int, seed: int, quality: bool = True) -> pd.DataFrame:
    """Up to per_grade rows per ICDR grade, at most one per patient over the whole selection; adds `file`."""
    pool = df.sort_values("image_id").sample(frac=1, random_state=seed)  # fixed order, then a seeded shuffle
    cands = {}
    for g in MEANING:
        c = pool[pool["grade"] == g]
        good = c[c["ok"]]
        print(f"ICDR {g}: {len(c)} train images, {len(good)} with all four quality labels adequate")
        if quality and good.empty and len(c):
            print(f"ICDR {g}: FALLBACK, no quality-adequate candidate; choosing among all {len(c)} train images "
                  "of this grade. Check that photo with extra care.")
        cands[g] = good if quality and len(good) else c
    # One image per (grade, patient): the patient's first image of that grade in the shuffled order.
    first = {g: c.drop_duplicates("patient_id").set_index("patient_id") for g, c in cands.items()}
    owner = _match({g: list(f.index) for g, f in first.items()}, per_grade)
    out = []
    for g in MEANING:
        ps = [p for p, (_, grade) in sorted(owner.items(), key=lambda kv: kv[1]) if grade == g]
        if len(ps) < per_grade:
            why = ("the train split has no image of this grade" if first[g].empty else
                   "no unused patient was left for this grade (a patient gives at most one sample)")
            print(f"ICDR {g}: only {len(ps)} of {per_grade} sample(s): {why}")
        out.append(first[g].loc[ps].reset_index().assign(file=[f"icdr{g}_{k + 1}.png" for k in range(len(ps))]))
    return pd.concat(out).sort_values("file")


def _match(adj: dict, per_grade: int) -> dict:
    """Maximum bipartite matching of sample slots to patients (augmenting paths), so a patient shared by two grades
    never costs a grade that another patient could not fill. adj: grade -> its patients in preference order (the
    seeded shuffle; ties go to the earlier patient). Returns patient -> (k, grade)."""
    owner = {}

    def place(slot, seen) -> bool:
        for p in adj[slot[1]]:
            if p not in seen:
                seen.add(p)
                if p not in owner or place(owner[p], seen):  # free, or its current slot can move to another patient
                    owner[p] = slot
                    return True
        return False

    for k in range(per_grade):  # a placed slot stays placed, so every grade gets its first sample before any second
        for g in adj:
            place((k, g), set())
    return owner


def export(src: Path, dst: Path, long_side: int):
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((long_side, long_side))  # keeps the aspect ratio; never enlarges
        # A new image from the pixel array: no EXIF, ICC profile, comment or other metadata is carried over.
        Image.fromarray(np.asarray(im)).save(dst, format="PNG")


def committable(out: Path) -> bool:
    """True when `out` is inside a git work tree whose ignore rules do not cover every file of it."""
    out = out.resolve()
    inside = next(d for d in (out, *out.parents) if d.is_dir())
    try:  # git check-ignore: 0 = ignored, 1 = not ignored, 128 = not a git repository
        return subprocess.run(["git", "check-ignore", "-q", str(out / "README.md")], cwd=inside,
                              capture_output=True).returncode == 1
    except OSError:  # no git on this machine: nothing can be committed from here
        return False


def readme(files) -> str:
    """files: (file name, grade) pairs. Nothing else may reach this text: no ids, camera, age or sex."""
    rows = "".join(f'| <img src="{f}" width="240"> | `{f}` | {g} | {MEANING[g]} |\n' for f, g in files)
    return ("# Example BRSET fundus photos per ICDR grade\n\n"
            "Written by `python -m brset_fusion.samples`; do not edit by hand. The photos are drawn at random (fixed "
            "seed) from the training data, resized, and saved again from the pixels without metadata. Referable DR = "
            "ICDR 2 or higher.\n\n"
            "Source: BRSET v1.0.2 (PhysioNet Credentialed Health Data License 1.5.0). For the data owner to look at "
            "on this computer only: these photos are credentialed data and must not be committed or shared.\n\n"
            "| Photo | File | ICDR grade | Meaning |\n|---|---|---|---|\n" + rows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.samples")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", help="the preset whose runs/<run>/split.csv is used, e.g. configs/fm_all_full.yaml")
    ap.add_argument("--per-grade", type=int, default=1)
    ap.add_argument("--long-side", type=int, default=768, help="output size in px (long side)")
    ap.add_argument("--no-quality-filter", action="store_true",
                    help="also consider images whose focus/illumination/image_field/artifacts label is not adequate")
    ap.add_argument("--seed", type=int, help="default: split.seed; change it to draw other images after a failed check")
    ap.add_argument("--out", default="figures/samples")
    ap.add_argument("--overwrite", action="store_true", help="replace the whole --out folder")
    a = ap.parse_args(argv)
    if a.long_side < 1 or a.per_grade < 1:
        raise SystemExit("--long-side and --per-grade must be at least 1")
    cfg = load_config(a.config, preset=a.preset)
    p, out = cfg["paths"], Path(a.out)
    mapping = Path(p["run_dir"]) / "samples_map.txt"  # image ids: run dir only
    if out.resolve() in mapping.resolve().parents:
        raise SystemExit(f"--out ({out}) must not contain the run directory: the id mapping would sit next to the samples")
    if committable(out):
        raise SystemExit(f"--out ({out}) is in a git repository and not ignored there: nothing written. The photos are "
                         "credentialed data and are never committed; use the default figures/samples or a folder "
                         "outside the repository.")
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        raise SystemExit(f"{out} already contains files: nothing written. Pass --overwrite to replace the samples.")
    if not p.get("image_dir"):
        raise SystemExit("paths.image_dir is not set")

    picks = pick(train_rows(cfg), a.per_grade, cfg["split"]["seed"] if a.seed is None else a.seed,
                 quality=not a.no_quality_filter)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Everything is written to a staging folder next to out (same filesystem) and to samples_map.txt.new, then
    # installed as one folder swap. Any failure puts the previous samples and their mapping back as they were.
    tmp = Path(tempfile.mkdtemp(dir=out.parent, prefix=f".{out.name}-"))
    old, new_map = tmp.with_name(tmp.name + "-old"), mapping.with_name(mapping.name + ".new")
    backed_up = installed = False
    try:
        for r in picks.itertuples():
            export(Path(p["image_dir"]) / f"{r.image_id}{p['image_ext']}", tmp / r.file, a.long_side)
        (tmp / "README.md").write_text(readme(zip(picks["file"], picks["grade"])), encoding="utf-8")
        new_map.write_text("".join(f"{r.file}\t{r.image_id}\n" for r in picks.itertuples()))
        if out.exists():
            os.replace(out, old)
            backed_up = True
        os.replace(tmp, out)
        installed = True
        os.replace(new_map, mapping)
    except BaseException:  # roll back whatever part of the swap happened
        if installed:
            os.rename(out, tmp)  # the new folder, not the original; removed below
        if backed_up:
            os.rename(old, out)
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        new_map.unlink(missing_ok=True)
    shutil.rmtree(old, ignore_errors=True)  # only after the swap succeeded; a failure here leaves the result alone
    if old.exists():
        print(f"note: could not remove the previous samples in {old}; delete that folder by hand")
    print(f"\n{len(picks)} sample(s) written to {out}; mapping (local only, never commit) in {mapping}\n"
          "LOCAL USE ONLY: these photos are credentialed BRSET data. Never commit, push or share them. To draw other "
          "images, run again with --overwrite --seed <other number>.")


if __name__ == "__main__":
    main()
