"""python -m brset_fusion.eda --config config.local.yaml --preset configs/<preset>.yaml

Descriptive statistics of the patient group of one preset (Table 1), written as aggregates only to
reports/<run>/eda.json and eda.md. Run it after `--stage split` and after the holdout of that preset. No model is
fitted and no existing report is read for its numbers or changed.

- Sections 1 to 5 describe the development data (train + val_a + val_b). One more column, "semua", also counts the
  test split. Section 6 gives images, patients and referable share per split, the test split included (owner decision
  2026-11-23). The rows of the test split are read only once holdout_lock.json says the holdout is completed.
- Small cells: a count under eval.min_cell is written `<10` and its percentages are left out. A second cell is
  written `tersembunyi` where the small one could otherwise be computed from a published total (evaluate.suppress).
- Nothing row-level: no ids, file names, dates or single ages (age: bands, and median / min / max in whole years)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import read_labels, _norm
from .evaluate import age_band, suppress, suppress_margins
from .probe import DEV
from .run import SPLITS, _with_split, disclosure_gate
from .samples import QUALITY
from .stage4 import eyes, quality_flags

LOCK = "holdout_lock.json"  # read, never written
HIDDEN = "tersembunyi"
AGE = {"<50": "< 50", "50-64": "50–64", ">=65": "≥ 65", "missing": "kosong"}  # evaluate.age_band -> label
NOTE_TEST = ("Angka split test dibaca setelah holdout selesai ({lock}: attempt terakhir `completed`, {when}). Angka itu "
             "deskriptif saja dan tidak dipakai untuk memilih model, threshold atau pengaturan apa pun.")


def holdout_completed(rep: Path) -> str:
    """When the holdout of this run finished. Stops the run otherwise: the test split is described only afterwards."""
    f = rep / LOCK
    attempts = json.loads(f.read_text())["attempts"] if f.exists() else []
    if not attempts or attempts[-1]["status"] != "completed":
        raise SystemExit(f"{f}: no completed holdout attempt. This command also counts the rows of the test split, "
                         "which is allowed only after the holdout of this preset is completed. Nothing was read.")
    return attempts[-1].get("finished_utc") or attempts[-1]["started_utc"]


def table(cat, dev, y, min_cell, order=None, blocks=None) -> dict:
    """One variable as {category: cells}. cat: the category of every unit (image or patient), test split included;
    dev: which units are development data; y: their 0/1 class, or None for a table without class columns.

    Cells: n, pct (development; pct = share of the column total), n_all, pct_all (development + test), and with y:
    n_ref / n_nonref with their column shares and ref_rate (share of the category that is referable).
    blocks: groups of categories whose subtotals are published elsewhere (ICDR grades below / from the referable
    threshold); complements are then chosen inside each block. A category that occurs in no unit is left out.

    Hidden: development totals and class counts by evaluate.suppress_margins. In the "semua" column a cell is also
    hidden when the test count (n_all - n) would be a small cell and n is visible, with complements, so no
    per-category count of the test split can be computed either."""
    cat, dev = np.asarray(cat, dtype=object), np.asarray(dev, bool)
    cats = [c for c in (order or sorted(set(cat))) if (cat == c).any()]
    A = {c: int((cat == c).sum()) for c in cats}
    T = {c: int((dev & (cat == c)).sum()) for c in cats}
    R = None if y is None else {c: int(np.asarray(y)[dev & (cat == c)].sum()) for c in cats}
    hide_t, hide_c, hide_a = set(), set(), set()
    for block in blocks or [cats]:
        b = [c for c in block if c in A]
        t, a, test = ({c: d[c] for c in b} for d in (T, A, {c: A[c] - T[c] for c in b}))
        ht, hc = (suppress(t, min_cell),) * 2 if R is None else suppress_margins(t, {c: R[c] for c in b}, min_cell)
        ha = suppress(a, min_cell)
        # a test count cannot be computed when n or n_all is hidden; where it must not be and n is visible, hide n_all
        while (new := suppress(a, min_cell, ha | (suppress(test, min_cell, ha | ht) - ht))) != ha:
            ha = new
        hide_t, hide_c, hide_a = hide_t | ht, hide_c | hc, hide_a | ha

    def cell(n, total, hidden):
        return (f"<{min_cell}" if n < min_cell else HIDDEN, None) if hidden else (n, round(100 * n / total, 1) if total else None)

    nT, nA, nR = sum(T.values()), sum(A.values()), sum((R or {}).values())
    out = {}
    for c in cats:
        (n, pct), (n_all, pct_all) = cell(T[c], nT, c in hide_t), cell(A[c], nA, c in hide_a)
        out[str(c)] = {"n": n, "pct": pct, "n_all": n_all, "pct_all": pct_all}
        if R is not None:
            h = c in hide_c
            (n_ref, pct_ref), (n_non, pct_non) = cell(R[c], nR, h), cell(T[c] - R[c], nT - nR, h)
            out[str(c)].update(n_ref=n_ref, pct_ref=pct_ref, n_nonref=n_non, pct_nonref=pct_non,
                               ref_rate=cell(R[c], T[c], h)[1])
    return out


def _few(values, cfg, what) -> np.ndarray:
    """Category labels are printed, so a column with many distinct values (free text, an id) stops the run."""
    if len(set(values)) > cfg["schema"]["low_cardinality_max"]:
        raise SystemExit(f"{what} has more than schema.low_cardinality_max distinct values: not tabulated, nothing written")
    return np.asarray(values, dtype=object)


def summarise(df: pd.DataFrame, raw: pd.DataFrame, cfg, when: str) -> dict:
    """df: run._with_split (every split); raw: the label rows of df, in its order (quality labels and eye)."""
    mc, thr = cfg["eval"]["min_cell"], cfg["target_threshold"]
    df = df.reset_index(drop=True)
    y, dev = df["y"].to_numpy(), df["split"].isin(DEV).to_numpy()
    Q = quality_flags(raw, cfg)  # the definition of "not adequate" of stage 4, per label
    eye = np.where(eyes(raw, cfg) == 1, "kiri", "kanan")
    g = df.assign(eye=eye).groupby("patient_id", sort=False)
    pat = pd.DataFrame({"images": g.size(), "y": g["y"].max(), "grade": g["dr_icdr"].max(), "eyes": g["eye"].nunique(),
                        "split": g["split"].first()})  # a patient is referable when any image is (split.py)
    pdev = pat["split"].isin(DEV).to_numpy()
    for s in SPLITS:  # every class of every split is at least min_cell patients, so all column totals can be shown
        disclosure_gate(pat.loc[pat["split"] == s, "y"], mc, f"the {s} split (patients, EDA)")

    def per_image(cat, with_class=True, **kw):
        return table(cat, dev, y if with_class else None, mc, **kw)

    def per_patient(cat, with_class=True, **kw):
        return table(cat, pdev, pat["y"].to_numpy() if with_class else None, mc, **kw)

    grades = [str(k) for k in range(5)]
    blocks = [[k for k in grades if int(k) < thr], [k for k in grades if int(k) >= thr]]
    ref = {1: "referable", 0: "tidak referable"}
    quality = {c: per_image(_few([f"{v or 'kosong'} ({'kurang' if bad else 'memadai'})"
                                  for v, bad in zip(_norm(raw[c]), Q[:, j])], cfg, c)) for j, c in enumerate(QUALITY)}
    quality["minimal satu label kurang"] = per_image(
        np.where(Q[:, :len(QUALITY)].any(axis=1), "ya", "tidak"), order=["ya", "tidak"])
    ages = df.loc[dev, "age"].dropna()
    splits = {}
    for s in SPLITS:
        m, pm = (df["split"] == s).to_numpy(), (pat["split"] == s).to_numpy()
        splits[s] = {"images": int(m.sum()), "patients": int(pm.sum()),
                     "referable_images": int(y[m].sum()), "pct_referable_images": round(100 * y[m].mean(), 1),
                     "referable_patients": int(pat["y"][pm].sum()),
                     "pct_referable_patients": round(100 * pat["y"][pm].mean(), 1)}
    return {
        "header": {"cohort": cfg["cohort"], "target": f"DR_ICDR >= {thr}", "min_cell": mc,
                   "development_splits": list(DEV), "holdout_completed_utc": when,
                   "notes": [
                       NOTE_TEST.format(lock=LOCK, when=when),
                       "Kolom tanpa akhiran `_all` hanya menghitung data pengembangan (train + val_a + val_b). Kolom "
                       "`n_all` / `pct_all` (\"semua\") juga menghitung split test. Hanya `splits.test` dan kolom "
                       "\"semua\" yang memakai baris split test.",
                       f"Sel dengan jumlah di bawah {mc} ditulis `<{mc}` tanpa persentase. Sel lain ditulis "
                       f"`{HIDDEN}` kalau sel kecil itu bisa dihitung balik dari total, juga lewat selisih kolom "
                       "\"semua\" dan kolom pengembangan.",
                       "Pasien referable = pasien dengan minimal satu gambar referable. ICDR per pasien = derajat "
                       "tertinggi di antara gambar pasien itu.",
                       "Usia, jenis kelamin, kamera, mata dan label kualitas dihitung per gambar. Kategori yang tidak "
                       "muncul sama sekali tidak ditampilkan.",
                       "Label kualitas \"memadai\" = nilai di schema.quality_adequate (definisi tahap 4, "
                       "stage4.quality_flags); nilai lain, termasuk kosong, dihitung \"kurang\".",
                   ]},
        "counts": {"images": {"dev": int(dev.sum()), "dev_referable": int(y[dev].sum()), "all": len(df)},
                   "patients": {"dev": int(pdev.sum()), "dev_referable": int(pat["y"][pdev].sum()), "all": len(pat)}},
        "patients": {
            "gambar per pasien": per_patient(np.select([pat["images"] == 1, pat["images"] == 2], ["1", "2"], "lebih dari 2"),
                                             order=["1", "2", "lebih dari 2"]),
            "kedua mata difoto": per_patient(np.where(pat["eyes"] == 2, "ya", "tidak"), order=["ya", "tidak"]),
            "ICDR tertinggi": per_patient(pat["grade"].astype(int).astype(str), False, order=grades, blocks=blocks),
            "referable": per_patient(pat["y"].map(ref), False, order=list(ref.values())),
        },
        "images": {
            "ICDR": per_image(df["dr_icdr"].astype(int).astype(str), False, order=grades, blocks=blocks),
            "referable": per_image(df["y"].map(ref), False, order=list(ref.values())),
            "usia": per_image(age_band(df["age"]).map(AGE), order=list(AGE.values())),
            "jenis kelamin": per_image(df["female"].map({1.0: "perempuan", 0.0: "laki-laki"}).fillna("kosong"),
                                       order=["perempuan", "laki-laki", "kosong"]),
            "kamera": per_image(_few(df["camera"], cfg, "camera")),
            "mata": per_image(eye, order=["kanan", "kiri"]),
        },
        "quality": quality,
        "missing": {"diabetes_time": per_image(np.where(df["diabetes_time"].isna(), "kosong", "terisi")),
                    "insulin_use": per_image(np.where(df["insulin"].isna(), "kosong", "terisi"))},
        # whole years; from the development images whose age is recorded (their number is the usia table)
        "age_years": {k: int(round(v)) for k, v in (("median", ages.median()), ("min", ages.min()), ("max", ages.max()))}
        if len(ages) >= mc else None,
        "splits": splits,
    }


def _cell(n, pct) -> str:
    return str(n) if pct is None else f"{n} ({pct:.1f}%)"


def _rows(title, t: dict, with_class=True) -> list[str]:
    out = [f"| **{title}** | | | | |"]
    for c, r in t.items():
        cls = [_cell(r["n_nonref"], r["pct_nonref"]), _cell(r["n_ref"], r["pct_ref"])] if "n_ref" in r and with_class else ["–", "–"]
        out.append(f"| {c} | {_cell(r['n'], r['pct'])} | {cls[0]} | {cls[1]} | {_cell(r['n_all'], r['pct_all'])} |")
    return out


def results_md(res: dict) -> str:
    h, c = res["header"], res["counts"]
    head = ["| Karakteristik | Total | Tidak referable | Referable | Semua (dengan test) |", "|---|---|---|---|---|"]

    def block(unit, k):
        return f"| **Jumlah {unit}** | {k['dev']} | {k['dev'] - k['dev_referable']} | {k['dev_referable']} | {k['all']} |"

    lines = [f"# EDA: karakteristik data, kelompok pasien `{h['cohort']}`, target `{h['target']}`", "",
             "Dibuat oleh `python -m brset_fusion.eda`; jangan diedit manual. Agregat saja: tidak ada id, nama file, "
             "tanggal atau usia per orang.", "", *[f"- {n}" for n in h["notes"]], "",
             "## Tabel 1. Karakteristik data pengembangan (train + val_a + val_b)", "",
             "Isi sel: jumlah (persen dari jumlah di kolom itu). Kolom \"Tidak referable\" dan \"Referable\" membagi "
             "kolom \"Total\". Kolom \"Semua\" = data pengembangan + split test.", "",
             "### Per pasien", "", *head, block("pasien", c["patients"]),
             *_rows("Gambar per pasien", res["patients"]["gambar per pasien"]),
             *_rows("Kedua mata difoto", res["patients"]["kedua mata difoto"]),
             *_rows("Derajat ICDR tertinggi", res["patients"]["ICDR tertinggi"]), "",
             "### Per gambar", "", *head, block("gambar", c["images"]),
             *_rows("Derajat ICDR", res["images"]["ICDR"]),
             *_rows("Usia (tahun)", res["images"]["usia"]),
             *_rows("Jenis kelamin", res["images"]["jenis kelamin"]),
             *_rows("Kamera", res["images"]["kamera"]),
             *_rows("Mata", res["images"]["mata"]),
             *[x for k, t in res["quality"].items() for x in _rows(f"Kualitas: {k}", t)],
             *[x for k, t in res["missing"].items() for x in _rows(f"Data kosong: {k}", t)], ""]
    a = res["age_years"]
    lines += ["Data kosong untuk usia: baris \"kosong\" pada Usia. "
              + (f"Usia pada gambar yang usianya tercatat: median {a['median']}, terkecil {a['min']}, terbesar "
                 f"{a['max']} tahun (dibulatkan ke tahun)." if a else "Ringkasan usia disembunyikan (sel kecil)."), "",
              "## Proporsi referable DR (data pengembangan)", "",
              "| Unit | Referable | Tidak referable | Semua (dengan test): referable |", "|---|---|---|---|"]
    for unit, key in (("Per gambar", "images"), ("Per pasien", "patients")):
        t = res[key]["referable"]
        r, n = t["referable"], t["tidak referable"]
        lines.append(f"| {unit} | {_cell(r['n'], r['pct'])} | {_cell(n['n'], n['pct'])} | {_cell(r['n_all'], r['pct_all'])} |")
    lines += ["", "## Per split", "",
              "Split dibuat per pasien dan distratifikasi menurut status referable pasien, jadi proporsi referable "
              "seharusnya hampir sama di semua split. " + h["notes"][0], "",
              "| Split | Gambar | Pasien | Gambar referable | Pasien referable |", "|---|---|---|---|---|"]
    lines += [f"| {s} | {v['images']} | {v['patients']} | {_cell(v['referable_images'], v['pct_referable_images'])} | "
              f"{_cell(v['referable_patients'], v['pct_referable_patients'])} |" for s, v in res["splits"].items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.eda", description="Aggregate descriptive statistics.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", required=True, help="configs/fm_diabetes_full.yaml or fm_all_full.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, preset=a.preset)
    out = Path(cfg["paths"]["reports_dir"])
    when = holdout_completed(out)  # before any label row is read
    df = _with_split(cfg)
    raw = read_labels(cfg["paths"]["labels_csv"], cfg)
    raw = raw.set_index(raw["image_id"].str.strip()).loc[df["image_id"]]  # only the rows of this patient group
    res = summarise(df, raw, cfg, when)
    (out / "eda.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "eda.md").write_text(results_md(res), encoding="utf-8")
    print(f"eda.json / eda.md written to {out}")


if __name__ == "__main__":
    main()
