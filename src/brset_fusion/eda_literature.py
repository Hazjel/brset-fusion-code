"""python -m brset_fusion.eda_literature

How the 90 studies of docs/literature/brset-papers.csv (public, no patient data) were run and reported:
docs/literature/eda_literature.json. Every free-text cell is put in a group by the explicit tables below, text for
text; nothing is matched by pattern or guessed, and a text that is in no table stops the run.
`nr` in the CSV means "not found in the sections that were read" (docs/literature/2026-11-17-brset-literature.md),
and `yes (flag)` means the term appears somewhere in the paper but was not confirmed for the BRSET result."""
import argparse
import json
from pathlib import Path

import pandas as pd

LIT = Path("docs/literature")
PAPERS, AUROC, OUT = "brset-papers.csv", "auroc_referable.csv", "eda_literature.json"
COUNTED = ("year", "venue_type", "topic_group", "brset_version")
NR, NA, UNCLEAR, FLAG = "tidak dilaporkan", "tidak berlaku", "tidak jelas", "disebut saja (belum dikonfirmasi)"

# split_strategy text -> group. "Per gambar atau tidak dikelompokkan": a split is described, by image or without
# saying that a patient's images stay together. A text that says neither is "tidak jelas".
SPLIT = {
    "per pasien": [
        "patient-level", "three patient-wise folds", "patient-level, mutually exclusive train / validation / test (30%)",
        "patient-disjoint 60/15/10/15 (train/val/calibration/test)", "patient-level 6:2:2 stratified by referable DR",
        "patient-level partitions throughout", "patient-disjoint", "patient-level multi-label stratification 70/15/15",
        "patient-level 70/15/15", "patient-level using patient identifier", "70/30 stratified at the patient level",
        "patient-grouped 5-fold on development data", "patient-wise train/val/test (80/10/10 per repo review)",
        "patient-wise 75/25", "90:10 stratified at patient level within training sources", "patient-level random 80/20"],
    "per gambar atau tidak dikelompokkan": [
        "train/val/test, grouping not stated", "stratified 5-fold CV + independent test; grouping not stated",
        "0.5 / 0.25 / 0.25; grouping not stated",
        "stratified 70% train (20% of it validation) / 30% test; no patient grouping stated",
        '"evaluated using 60% of the data fo[r ...]" (rest of sentence not captured); grouping not stated',
        "random 80/20", "random 70/30", "random 20% (no official split)", "10-fold CV, image-level [Inference]",
        "80/20 by sample count [Inference: image-level]", "80:10:10", "70/30", "pooled 34,032 / 3,813 / 3,267 images"],
    NR: ["nr"],
    NA: ["n/a", "n/a (evaluation only), image-by-image", "n/a for BRSET (external)"],
    UNCLEAR: [
        "BRSET in train/val", "BRSET = pretraining client", "class-disjoint",
        'images randomized 80/10/10 (training / optimization-validation / testing); authors state "we chose not to '
        'divide eyes from the same patient into different subsets, although it could introduce bias into our '
        'findings" (wording ambiguous)'],
}
# Reporting columns: text -> group. "ya": the cell says yes or names what was reported.
REPORTING = {
    "ci_reported": {
        "ya": ["yes", "yes (5 seeds; bootstrap 2,000; DeLong)", "95% bootstrap", "bootstrap",
               "conditional patient-cluster intervals"],
        FLAG: ["yes (flag)"],
        "tidak": ["no", "no (mean ± SD)", "no (mean ± SD, 5 seeds)", "no (mean ± SD over 5-fold CV)"],
        NR: ["nr"],
        UNCLEAR: ["p-values"]},
    "calibration": {
        "ya": ["yes", "yes (central)", "calibrated posteriors", "ECE, calibration plots", "Brier", "external calibration"],
        FLAG: ["yes (flag)", "mentioned"],
        "tidak": ["no"],
        NR: ["nr"],
        UNCLEAR: ["confidence"]},
    "subgroup_fairness": {
        "ya": ["yes", "central", "camera", "image-attribute bias indices", "sex", "pigmentation",
               "group-specific thresholds", "demographics, quality", "age", "age 40-60 vs 60+, sex"],
        "tidak": ["no", "proposed, not reported"],
        NR: ["nr"],
        UNCLEAR: ["diabetes subset", "T1D"]},
    "explainability": {
        "ya": ["yes", "saliency maps", "heatmaps", "Grad-CAM, IG, LIME, SHAP", "central", "case-based", "grounding",
               "rule-based", "explainable-by-design", "attention + GAT coefficients", "Grad-CAM++", "Grad-CAM",
               "expert-compared maps (50 HR images)", "saliency", "modality contribution metric",
               "platform feature attribution", "region grounding"],
        "tidak": ["no"],
        NR: ["nr"],
        UNCLEAR: ["qualitative error review", "UMAP (exploratory)", "probes", "positioning", "representation plots",
                  "qualitative"]},
    "external_validation": {
        "ya": ["yes", "yes (BRSET is external)", "yes (BRSET held out)", "BRSET", "BRSET external", "BRSET unseen",
               "mBRSET", "mBRSET, APTOS", "mBRSET (separate)", "mBRSET, DeepDRiD", "OOD sets", "six external datasets",
               "MoDRIA", "cross-dataset", "APTOS", "RFMiD", "RIADD, JSIEC", "transportability IDRiD/BRSET/Messidor2",
               "IDRiD"],
        "tidak": ["no"],
        NR: ["nr"],
        NA: ["n/a"],
        UNCLEAR: ["749 annotated images", "Nikon subset", "3 sources", "mBRSET (joint training)"]},
    "code_weights": {
        "ya": ["github.com/Alxchirayath/OpthoAI", "github.com/Anisha234/InSight", "github.com/Anisha234/SureSight",
               "github.com/ChristianGappGit/MC_MMD", "github.com/DopamineLcy/BenchReAD",
               "github.com/HORIZONHealthcare/RAG-RTM", "github.com/HUANGLIZI/MGLL", "github.com/HUANGLIZI/VisionUnite",
               "github.com/Lewislou/conceptVLM", "github.com/MeteorElf/FundusExpert", "github.com/Mr-Talon/MedKCO",
               "github.com/PKUTHM/EyeVQA", "github.com/PolskieStronk/synthetic-fundus-scaling",
               "github.com/Qaisar256/Opthom-CAD", "github.com/berenslab/pmo-experiments",
               "github.com/chrisnielsen/foundation-distributed-learning", "github.com/cm090999/ocularbench",
               "github.com/dewigould/BRESTMultiLabelOpthalmology", "github.com/gabjp/FSL-retina",
               "github.com/gabjp/few-shot-BRSET", "github.com/hulmanlab/brset_mlcp", "github.com/jusiro/FLAIR",
               "github.com/justinengelmann/RETFound_Green", "github.com/luisnakayama/BRSET",
               "github.com/mbzuai-oryx/UniMed-CLIP", "github.com/penway/FunPiQ", "github.com/pramath-haritz/dr-xai",
               "github.com/proshanto-c/ca-mlc-refactor", "github.com/thanhst/Fuzzy-Knowledge-Graph",
               "github.com/tsilvaaraujo/sbac-pad2025", "github.com/victor-nasc/SimpleFewShot"],
        "tidak": ["no", "no (platforms)"],
        NR: ["nr", "nr (cites third-party RETFound repo)", "links to datasets / third-party code; own code nr",
             "third-party FM repos listed; own repo nr in text read"],
        UNCLEAR: ["reproducibility materials", "Zenodo record of patient ids", "ultralytics"]},
}
# label_definition texts that name a referable-DR target: the candidates for the AUROC comparison. Each such study is
# one row of auroc_referable.csv, with the text that shows its endpoint (endpoint_quote, copied from label_definition
# or metrics_exact). A candidate is comparable only if that quote states the ICDR threshold itself, in one of the
# forms of ICDR2_QUOTES, and metrics_exact holds an AUROC on BRSET. "Referable DR" alone is not taken as ICDR >= 2.
REFERABLE_LABELS = [
    "ICDR >= 2", "ICDR {0,1} vs {2,3,4} (DR_ICDR >= 2)", "binary referable DR", "rDR", "referable DR",
    "NRDR vs RDR (referable) [label column not stated in excerpt]",
    "referable endpoint; patient positive if any graded image positive", "referable per three-ophthalmologist decision"]
ICDR2_QUOTES = ("ICDR >= 2", "DR_ICDR >= 2")
MIN_COMPARABLE = 3  # fewer comparable studies: a table instead of a chart
AUROC_NOTES = [
    "Angka paper lain memakai split dan kelompok pasien yang berbeda dari penelitian ini, sehingga tidak bisa "
    "dibandingkan langsung.",
    "Sebuah studi masuk himpunan sebanding hanya kalau (1) kutipan dari label_definition atau metrics_exact "
    "menyatakan batas ICDR >= 2 sendiri, dan (2) metrics_exact memuat AUROC pada BRSET. Istilah \"referable DR\" "
    "tanpa batas ICDR tidak dianggap sama dengan ICDR >= 2.",
    "Kandidat yang tidak memenuhi kedua syarat tetap dicatat dengan alasannya. Itu berarti kesamaannya belum "
    "terkonfirmasi dari CSV literatur, bukan bahwa endpoint studi itu pasti berbeda.",
    "Paper menulis \"AUC\" atau \"AUROC\"; keduanya dibaca sebagai luas di bawah kurva ROC. Angka disalin dari "
    "kolom metrics_exact CSV literatur, tidak dibaca ulang dari PDF.",
]


def group(table: dict, text: str) -> str:
    """The group of one cell text, by exact match only."""
    hits = [g for g, texts in table.items() if text in texts]
    if len(hits) != 1:
        raise SystemExit(f"literature text {text!r} is in {len(hits)} groups of the table: add it to exactly one")
    return hits[0]


def _grouped(d: pd.DataFrame, col: str, table: dict) -> dict:
    g = d[col].map(lambda v: group(table, v))
    return {k: {"n": int((g == k).sum()), "studies": d.loc[g == k, "study_id"].tolist()} for k in table}


def auroc_candidates(d: pd.DataFrame, lit: Path) -> list[dict]:
    """auroc_referable.csv, checked against the CSV of studies. Every study with a referable-DR label has one row;
    its endpoint_quote is text of its own label_definition or metrics_exact; an AUROC is quoted from its
    metrics_exact and the quote holds the number as written; a row that is not comparable says why."""
    rows = pd.read_csv(lit / AUROC, dtype=str, keep_default_na=False)
    by_id = d.set_index("study_id")
    if sorted(rows["study_id"]) != sorted(d.loc[d["label_definition"].isin(REFERABLE_LABELS), "study_id"]):
        raise SystemExit(f"{AUROC} must have exactly one row for every study with a referable-DR label")
    out = []
    for r in rows.itertuples():
        s = by_id.loc[r.study_id]
        confirmed = r.endpoint_quote in ICDR2_QUOTES
        comparable = confirmed and bool(r.auroc)
        ok = (r.endpoint_quote and any(r.endpoint_quote in s[c] for c in ("label_definition", "metrics_exact"))
              and bool(r.auroc) == bool(r.quote) and (not r.auroc or (r.quote in s["metrics_exact"] and r.auroc in r.quote))
              and (comparable or r.reason))
        if not ok:
            raise SystemExit(f"{AUROC}: {r.study_id} does not match {PAPERS} (endpoint quote, AUROC quote, number or reason)")
        out.append({"study_id": r.study_id, "study": s["citation"].split("). ")[0] + ")",
                    "endpoint_quote": r.endpoint_quote, "icdr2_confirmed": confirmed, "comparable": comparable,
                    "auroc": float(r.auroc) if r.auroc else None, "quote": r.quote,
                    "label_definition": s["label_definition"], "cohort": s["cohort_inclusion"],
                    "split_group": group(SPLIT, s["split_strategy"]), "split_note": r.split_note, "reason": r.reason})
    return out


def summarise(lit: Path = LIT) -> dict:
    d = pd.read_csv(lit / PAPERS, dtype=str, keep_default_na=False)
    res = {
        "source": f"{LIT.as_posix()}/{PAPERS}", "n_studies": len(d),
        "counts": {c: {k: int(v) for k, v in d[c].value_counts().sort_index().items()} for c in COUNTED},
        "split_strategy": _grouped(d, "split_strategy", SPLIT),
        "reporting": {c: _grouped(d, c, t) for c, t in REPORTING.items()},
        "mapping": {"split_strategy": SPLIT, **REPORTING},
    }
    candidates = auroc_candidates(d, lit)
    res["auroc_referable"] = {"rows": [c for c in candidates if c["comparable"]], "candidates": candidates,
                              "min_comparable": MIN_COMPARABLE, "notes": AUROC_NOTES}
    return res


def main(argv=None):
    argparse.ArgumentParser(prog="python -m brset_fusion.eda_literature").parse_args(argv)
    (LIT / OUT).write_text(json.dumps(summarise(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{OUT} written to {LIT}")


if __name__ == "__main__":
    main()
