# BRSET literature map 2023–2026: what has been done, and how to beat it

Date: 2026-11-17 · Scope: every public study that trains or evaluates on BRSET (Brazilian Multilabel Ophthalmological Dataset, PhysioNet v1.0.0–1.0.2), 2023–2026 · Companion files: [`brset-papers.csv`](brset-papers.csv) (one row per included study, 28 extraction fields), [`brset-excluded.csv`](brset-excluded.csv), [`search-log.md`](search-log.md).

Labels used below: **[Evidence]** = stated in the paper; **[Inference]** = this reviewer's reading. Study IDs (S001…S090) refer to `brset-papers.csv`.

## Summary

- **90 studies** use BRSET (68 read in full text, 22 abstract-only), out of 1,229 retrieved records, 175 screened and 109 assessed in full. 48 are from 2026, 20 from 2025, 22 from 2024; 33 are preprints.
- BRSET is used in four ways: (a) BRSET-centred DR / multi-label / fusion studies (about 45), (b) one of many datasets in foundation-model, VLM and MLLM benchmarks or pretraining corpora (about 25), (c) an external test set (oculomics, retinal age, commercial DR tools, cross-dataset transfer), (d) quality, calibration, camera and fairness audits.
- **Headline numbers are high and mostly not comparable.** Binary any-DR AUROC is reported at 0.97–0.99, referable DR at 0.97–0.994, ICDR accuracy up to 98.8%. The highest values come with an image-level or unstated split, or with inputs that carry label information.
- **Only 17 of 90 studies state a patient-level split for BRSET**, about 8 give a confidence interval for a BRSET estimate, about 5 treat calibration seriously, about 5 report variation over seeds or folds, 1 fuses both eyes of a patient, 1 uses an ordinal loss, 2 study the Canon→Nikon camera shift, and none models the disagreement between `DR_SDRG` and `DR_ICDR`.
- Of the 11 studies that fuse clinical data with images, at least four give the model inputs derived from the label (an edited diabetes field, grader labels, label-generated text, or diabetes status for a DR task). The cleanest fusion studies (S029 Chanda 2026, S068 Gapp 2025, our own repository) find a gain near zero.
- **Best bets for this project** (section 5): (1) both-eyes patient-level fusion, (2) quality-aware training using `focus`, `illumination`, `image_field` and `artifacts`, (3) a frozen retinal foundation-model image branch, all evaluated with the patient-level, paired-bootstrap protocol this repository already has, plus the logit-only recalibration control.

## 1. Method

**Search** (details and every query with its hit count: [`search-log.md`](search-log.md)). Forward citations of the dataset paper (Nakayama et al., PLOS Digital Health 2024, `10.1371/journal.pdig.0000454`) and of the PhysioNet record (OpenAlex, Semantic Scholar, PhysioNet "cited by"); keyword searches for "BRSET", "Brazilian Multilabel Ophthalmological Dataset", "Brazilian ophthalmological dataset fundus" and "mBRSET" in OpenAlex (metadata and full-text index), Europe PMC (full text), PubMed and arXiv; GitHub; six web searches. Years 2023–2026.

**Eligibility.** Included: any report (journal, conference, preprint, thesis, conference abstract) whose own experiments train, fine-tune, pretrain on, or evaluate on BRSET images or labels. Excluded: reviews, works that only cite BRSET, mBRSET-only works, code/data deposits without a report, protocols, and records whose full text was inaccessible and whose abstract does not say BRSET was used (listed as "unverifiable"; several are probably BRSET users, marked [Inference] in the excluded file).

**Extraction.** One row per study with the fields requested in the brief. Full texts were read in a keyword-guided way (windows around BRSET, split, metric, calibration, seed and code terms), so `nr` means "not found in the sections searched", not a guarantee that the paper is silent. `yes (flag)` in the CI or calibration columns means the terms appear somewhere in the paper (automated check) but were not confirmed to apply to the BRSET result. Metric values are copied with their unit and as the paper words them. Where this repository's own literature review (`docs/literature-review.md`) had already read a paper in full (S029, S053, S062, S074), its findings are reused and marked "repo review".

**PRISMA-style counts.**

| Stage | n |
|---|---|
| Records retrieved | 1,229 |
| Unique, 2023–2026, relevance pre-filter | 211 |
| Removed (full-text-index false positives) | 36 |
| Screened (title/abstract) | 175 |
| Excluded at screening | 66 |
| Assessed (full text, or abstract if inaccessible) | 109 |
| Excluded after assessment | 19 |
| **Included** | **90** |

**Dataset facts used below** [Evidence, dataset paper and PhysioNet page]: 16,266 images from 8,524 patients, three São Paulo centres 2010–2020, Canon CR-2 (65.1%) and Nikon NF5050 (34.9%), one retinal specialist grader, ICDR and SDRG grades, 13 pathology flags, anatomy and quality labels. DR in 15.8% of patients. `diabetes_time` and `insulin_use` recorded only for people with diabetes. Versions: 1.0.0 (Mar 2023), 1.0.1 (Aug 2024), 1.0.2 (Jul 2026). The PhysioNet DR labelling protocol (OSF 2023) describes the lesion definitions. Only S040 (Li et al. 2026) and S042 (Sait & Alkhurayyif 2026) state they used v1.0.2; most papers do not state a version.

## 2. Leaderboards per task

The tables give the best reported results. "Comparable to us?" means the same task, label, cohort and a patient-level split. None of these rows is directly comparable with another without re-running.

### 2.1 Binary any-DR (normal vs any DR, roughly `DR_ICDR >= 1` or `diabetic_retinopathy`)

| Rank | Study | Result as reported | Split | Caveats |
|---|---|---|---|---|
| 1 | S010 Rispoli et al. 2026 (MAKE) | DINOv3 ViT-L + LoRA, late fusion: ROC-AUC 0.9943, AUC-PR 0.9700, F1 0.9326 | three patient-wise folds | abstract-only. Inputs include diabetes status, and removing it lowers F1 to 0.9228, so part of the gain is target-related context. Image-only AUROC not given in the abstract. |
| 2 | S062 Raghu et al. 2025 (InSight) | DR AUC 0.99 | 0.5/0.25/0.25, grouping not stated | Diabetes field edited to agree with the DR label (repo review); metadata-only BA 0.94 exceeds image BA 0.87. **Probably inflated.** |
| 3 | S011 Li et al. 2026 (medRxiv) | DINOv3 full fine-tuning AUROC 0.98 [0.97, 0.99]; RETFound 0.95 [0.93, 0.96] | patient-level; test 30% | **Most credible top result**: CI, calibration, external mBRSET. |
| 3 | S057 Alooghareh et al. 2025 | Swin-L AUC 0.98, weighted F1 0.95 | patient-wise 75/25 | one seed, no CI |
| – | S076 Gould et al. 2024 | multi-label model, DR AUC 0.972, F1 0.821 | not found | 5,000 normal images removed in that variant |
| – | S073 Nakayama et al. 2024 (dataset paper) | ConvNeXt V2 AUC 97, macro-F1 89 | stratified 70/30, no patient grouping | the reference baseline; image-level split [Inference: optimistic] |
| – | S009 Leite et al. 2026 | ConvNeXtV2 accuracy 0.981, F1 0.848, kappa 0.838 | stratified 5-fold + test, grouping not stated | |
| – | S038 Raghu et al. 2026 | balanced accuracy 97% at 70% coverage (selective prediction, both eyes) | patient-level 70/15/15 | not full-coverage; not comparable |

### 2.2 Referable DR (`DR_ICDR >= 2`)

| Rank | Study | Result as reported | Split | Caveats |
|---|---|---|---|---|
| 1 | S072 Ribeiro et al. 2024 (Sci Rep, AutoML) | Google Vertex: F1 0.963, AUC 0.994 | images randomized 80/10/10; authors state "we chose not to divide eyes from the same patient into different subsets, although it could introduce bias into our findings" (wording ambiguous) | Diabetic patients only ("Only images from diabetic patients were included from BRSET"; 2,693 images, 30% referable), i.e. the same target and cohort as this project. **Probably inflated** [Inference: image-level split, AutoML tuning]. |
| 2 | S020 Mwavu et al. 2026 (Information) | EfficientNetB3 AUROC 0.9892 (95% CI 0.9841–0.9934), sensitivity 0.9573, Brier 0.0168 | not in abstract | abstract-only; external MoDRIA accuracy drops to 0.8821 |
| 3 | S070 dos Reis et al. 2024 | AUC 0.98 (95% CI 0.97–0.98) | 70/30, grouping not stated | four Brazilian databases pooled (BRSET via reference [31], [Inference]); 26.5% any-DR prevalence |
| – | S019 Kim et al. 2026 (Research Square) | median AUROC 0.979 (0.948–0.997) over 3 models × 4 internal datasets | patient-level 6:2:2 | BRSET-specific value not separated in the text read |
| – | S014 Schapotschnikow et al. 2026 | commercial retina.help, AUROC 0.97 on BRSET (external) | n/a | image-level evaluation |
| – | S043 / S064 / S012 Araújo et al. 2025–2026 | MobileNet AUC 0.93 (diabetic subset, 2,579 images / 1,252 patients) | patient-level 70/30 | efficiency study; same cohort definition as our primary run |
| – | **This repository** (`reports/diabetes_icdr2`) | image-only AUROC 0.968 ± 0.003; full cohort 0.975 ± 0.003 | patient-level 70/15/15, 3 seeds, paired patient bootstrap | for reference |

S015 Tabibu & Abhyankar 2026 (Sci Rep) is the best-designed referable-DR transfer study (patient-disjoint 60/15/10/15, five seeds, bootstrap + DeLong CIs), but the in-domain AUROC was not in the text read. Its key results: zero-shot mBRSET AUROC 0.890 ± 0.025 / 0.895 ± 0.014, ECE 0.009 in-domain vs 0.109 / 0.096 on mBRSET, with only 19–22% of the calibration break attributed to the acquisition device and the rest to the prevalence shift.

### 2.3 DR severity grading (ICDR 5-class, 3-class, SDRG)

| Rank | Study | Result as reported | Caveats |
|---|---|---|---|
| 1 | S003 Alshehri & Basbrain 2026 | DenseNet121 5-level: accuracy 0.9877, F1 0.9883 | abstract-only; SMOTE on the training set; split grouping not stated. [Inference] Implausibly high for 5-class DR; treat as **probably inflated**. |
| 2 | S053 Samanta et al. 2025 (Beyond CLIP) | ICDR accuracy 97.97%, SDRG 97.05% (vision-only 93.80%) | text modality generated from the disease flags (label leakage, repo review); accuracy on a 5-class problem dominated by grade 0 |
| 3 | S057 Alooghareh et al. 2025 | 3-class macro AUC 0.98, weighted F1 0.95 | patient-wise; one seed |
| – | S073 dataset paper | 3-class AUC 97, macro-F1 82 | image-level split |
| – | S058 Men et al. 2025 | BRSET as held-out domain: kappa 0.777, MC-ACC 0.796, AUC 0.979 | honest out-of-domain estimate |
| – | S062 InSight | DR grading BA 0.85 (DR images only) | |

### 2.4 Multi-label pathologies (13 flags)

| Rank | Study | Result as reported | Caveats |
|---|---|---|---|
| 1 | S028 Mishra 2026 (Zenodo preprint) | DINOv2 fine-tuned macro AUROC 0.937 (RETFound-MAE 0.911); linear probe 0.897 vs 0.822 | abstract-only; patient-disjoint; Canon/Nikon shift studied |
| 2 | S076 Gould et al. 2024 | frequency-weighted AUC 0.92, F1 0.70 | first BRSET multi-label baseline |
| 3 | S068 Gapp et al. 2025 | mean AUC: multimodal ResNetMLP 0.907 vs vision ResNet 0.899; clinical MLP 0.669 | fusion +0.008 without CI |
| – | S029 Chanda et al. 2026 | macro-AUPRC 76.1% (7 conditions) vs image-only 75.9%; ME +3.5 pp, DR +2.1 pp | patient-level 70/15/15, 5 seeds |
| – | S034 Zhang et al. 2026 | RFMiD→BRSET zero-shot: macro-AUC 0.836, macro-F1 0.598, mAP 0.659 | cross-dataset transfer |

### 2.5 Other tasks

| Task | Best reported | Caveats |
|---|---|---|
| Macular edema | S072 AUC 0.986, F1 0.967 (AutoML); S062 AUC 0.98 | same caveats as above |
| Sex | S073 abstract: AUC 87, F1 70 | dataset paper text attributes "AUC of 0.87 and a Macro F1-score of 0.70" to diabetes, while the abstract gives diabetes AUC 91, F1 83; inconsistent |
| Age | S072 age grouping AUC 0.942; S030 retinal age RMSE 9.37 years (external) | |
| Diabetes from fundus | S057 Swin-L AUC 0.88; S073 AUC 91 (abstract) | |
| Hypertensive retinopathy | S010 late fusion ROC-AUC 0.8970, AUC-PR 0.4441; S057 AUC 0.81 | 284 positives |
| Increased cup-disc | S071 DeiT accuracy 0.94 | accuracy only, abstract-only |
| Image quality | S062 "near-100%" on synthetic blur; S027 FunPiQ pixel-level benchmark (EFIQA-CP best on BRSET) | no study predicts BRSET's own quality labels with a reported AUROC |
| Fairness | S080 Queiroz et al. 2024: supervised min-group AUC ≤ 0.6 for age and gender, smaller gap with RETFound; S007 Li et al. 2026 worst-group accuracy 79.0 ± 1.7 | small balanced subset (1,416 images) in S080 |
| Calibration / transport | S015 (above); S011 lowest external ECE 0.05 [0.05, 0.06]; S040 Li et al. 2026 Brier improved in 8/8 comparisons but patient-level net benefit fell in mBRSET | |

## 3. Pattern map

| Component | Studies (IDs) | Count of 90 | Comment |
|---|---|---|---|
| Patient-level split stated | S007, S010, S011, S015, S019, S026, S028, S029, S038, S040, S042, S043, S046, S053, S057, S058, S066 | 17 | S072 and S073 explicitly do not group by patient |
| CI for a BRSET estimate (DR or other) | S011, S015, S019, S020, S026, S030, S040, S070 | ~8 | 28 rows mention CIs or bootstrap somewhere (automated flag) |
| CI for a fusion-minus-image difference | none found | 0 | S010 mentions paired comparisons (abstract) |
| Multiple training seeds | S015 (5), S029 (5), S038 (checkpoints), S062 (5-fold CV) | ~4–5 | |
| Calibration (ECE, Brier, slope, recalibration) | S011, S015, S019, S020, S040; mentioned in ~13 more | ~5 substantive | |
| Clinical/tabular fusion | S006, S007, S010, S024, S029, S039, S053, S061, S062, S068, S074 | 11 | label-derived inputs in S010 (partly), S053, S062, S074 |
| Missingness of `diabetes_time` / `insulin_use` handled explicitly | none (S062 imputes age by median) | 0 | |
| Diabetes-only cohort | S043, S066 (as a subset), S012/S064 (same group) | 2–3 | |
| Camera as variable | S015 (cross-device), S026 (Canon→Nikon), S028, S041 (prompt) | 4 | |
| Quality labels used | filter: S019, S038; target: S027, S059, S062; covariate: S026 | ~7 | never used as a training weight or conditioning input |
| Both eyes / multi-image per patient | S038 | 1 | |
| Ordinal treatment of ICDR | S008 (ordinal regression) | 1 | kappa / QWK reported by S009, S046, S058 |
| `DR_SDRG` used | S053 | 1 | never compared with `DR_ICDR` as label noise |
| Multi-task with pathology flags | S029, S062, S068, S076 | 4 | none uses them as auxiliary heads for a DR endpoint |
| Retinal foundation models | RETFound (S011, S028, S061, S066, S080, S040, S019), RETFound-Green (S038, S066), DINOv2/v3 (S010, S011, S019, S028, S040, S074), VisionFM (S011), FLAIR and VLMs (S069, S090, S044, S039) | ~25 | general-purpose DINOv2/v3 beat retina-specific FMs on BRSET in S011, S025, S028 |
| External validation | mBRSET most often (S011, S015, S040, S038, S007, S018), APTOS, IDRiD, MoDRIA, DeepDRiD | 35 | BRSET itself is the external set in ~10 |
| Explainability | Grad-CAM, saliency, attention, SHAP | common | S013 and S016 test faithfulness against lesion masks |
| Code released | | ~40 | |

**Never tried (in the 90 studies):** using quality labels as loss weights or conditioning; patient-level aggregation for referable DR; label-noise modelling between SDRG and ICDR; ordinal losses under a patient-level split with calibrated P(ICDR ≥ 2); camera-conditioned normalisation or adversarial domain adaptation within BRSET; fusion with a negative control that separates recalibration from metadata signal; conformal referral at patient level; decision-curve analysis on BRSET alone (S040 does it for transport).

## 4. Weaknesses across the literature

1. **Leakage through the split.** About 2 images per patient (both eyes); the dataset paper's 70/30 split is image-level, and most papers do not say how they split. Image-level results are optimistic [Inference].
2. **Leakage through inputs.** S062 edits the diabetes field to agree with the DR label; S074 uses grader labels as "metadata"; S053 writes the disease flags into the text modality; S010 gives diabetes status to a DR model. Metadata gains in these papers cannot be read as gains from routine clinical data.
3. **No uncertainty for comparisons.** About 8 studies give a CI for any BRSET estimate; none gives a CI or a paired test for a model-vs-model or fusion-vs-image difference; most use one seed.
4. **Calibration is rare,** although S015 and S040 show that it is what breaks under transport and prevalence change.
5. **Metadata ignored or misused.** The structural missingness of `diabetes_time` and `insulin_use` (only filled for diabetics) is never handled; in mixed cohorts it encodes diabetes status.
6. **Camera shift under-studied.** Nikon images are more than twice as likely to have inadequate quality (S026), but only S026 and S028 test Canon→Nikon.
7. **Quality labels under-used.** `focus`, `illumination`, `image_field` and `artifacts` are used only to filter images, never as weights, auxiliary targets or covariates in the DR model. S059 finds `image_field` labels do not always match the protocol's geometric rule.
8. **Patients are not the unit of decision.** Screening refers patients, but only S038 combines both eyes.
9. **Ordinal structure discarded.** ICDR is treated as nominal (accuracy on 5 classes dominated by grade 0) or binarised.
10. **One grader, two scales, no noise model.** `DR_SDRG` and `DR_ICDR` are graded by the same specialist; their disagreement is unused.
11. **Metrics mismatched to prevalence.** Accuracy is reported for problems with 5.7–15.8% positives; few report AUPRC, sensitivity at fixed specificity (S044 is an exception) or net benefit.
12. **Reporting errors.** The dataset paper's abstract and text disagree on the diabetes/sex numbers; S082 FairMedFM describes BRSET as "breast ultrasound images" in its appendix; S072 gives two different AWS F1 values; versions are rarely stated.

## 5. "What if…" ideas

Columns use v1.0.2 names (the owner's copy spells `diabetes_time_y`, `insulin`, `drusen`, mapped in `configs/default.yaml`; v1.0.2 also has an extra `quality` column). Feasibility is for one RTX 3060 laptop GPU with 6 GB. **Fair-comparison protocol (FCP)** for every idea unless stated: same task and label as the challenged paper (or `DR_ICDR >= 2` in the diabetes cohort for our project), the patient-level 70/15/15 split from `configs/default.yaml` (seed 42), ≥ 3 training seeds, test set evaluated once, paired patient-level bootstrap (2,000 resamples) of the difference against a re-implemented baseline on the same split, and AUROC, AUPRC, ECE and calibration slope reported.

| # | Idea (one line) | What if we instead… | Beats / fixes | Columns | 6 GB feasibility | Risk |
|---|---|---|---|---|---|---|
| 1 | Patient-level re-benchmark | …re-ran the dataset-paper ConvNeXt V2 and an EfficientNet-B0 under patient-level vs image-level splits on identical images? | S073, S009, S072, S087 (quantifies the leakage gap) | `patient_id`, `image_id`, `DR_ICDR`, `diabetic_retinopathy` | yes (ConvNeXt V2-Tiny at 384 px, batch 8, AMP) | low; the result may be a small gap |
| 2 | Both-eyes patient fusion | …scored the patient, not the image: max / noisy-OR / small attention pooling over left and right embeddings? | S038 (any DR, selective) → referable DR at full coverage; all image-level papers | `patient_id`, `exam_eye`, `DR_ICDR` | yes (cache B0 embeddings; tiny pooling head) | medium: many patients have one image; evaluation must be patient-level for both arms |
| 3 | Quality-aware training | …weighted the loss by image quality, or fed the four quality flags as a FiLM conditioning input, instead of discarding poor images? | S019, S038 (filtering); S026 (Nikon quality gap) | `focus`, `illumination`, `image_field`, `artifacts` (`quality`) | yes | medium: quality labels are themselves noisy (S059) |
| 4 | Frozen retinal FM branch | …replaced the trained B0 image branch with cached DINOv2-S/B, DINOv3 or RETFound-Green embeddings plus a linear head, then repeated the fusion test? | S011, S028 (FM rankings); our fusion question | `DR_ICDR` + fusion fields | yes for inference (ViT-B fp16 at 224 px); no for full ViT-L fine-tuning | low; checks whether fusion gain depends on backbone strength |
| 5 | Ordinal ICDR with derived referral | …trained a CORAL/CORN or cumulative-link head on 5-grade ICDR and read referral as P(ICDR ≥ 2)? | S053, S003, S057 (nominal grading); our binary head | `DR_ICDR` | yes | low; grade 3 is rare (78 images in S008's table) |
| 6 | Recalibration control | …fitted logistic regression on the image logit alone (no metadata) as a control for late fusion? | resolves README open point (ECE 0.008 vs 0.050); S062, S010 gains | `DR_ICDR` | trivial | none |
| 7 | SDRG–ICDR label-noise model | …used disagreement between `DR_SDRG` and `DR_ICDR` as soft labels or a noise-transition matrix? | single-grader limitation in all papers | `DR_SDRG`, `DR_ICDR`, `diabetic_retinopathy` | yes | medium: same grader, so disagreement is mapping rather than noise [Inference] |
| 8 | Auxiliary pathology heads | …trained the DR model with the 13 pathology flags and anatomy labels as auxiliary outputs (image-only at inference)? | S029, S068, S076 (multi-label without a DR endpoint) | 13 pathology columns, `optic_disc`, `vessels`, `macula` | yes | low–medium; negative transfer for rare flags |
| 9 | Leakage-free, missingness-aware fusion | …restricted fusion to fields known at screening (age, sex, diabetes duration, insulin) in the diabetes cohort, with a metadata-shuffle negative control? | S062, S074, S053, S010 | `patient_age`, `patient_sex`, `diabetes_time`, `insulin_use`, `diabetes` | already in our pipeline | low; likely null result (already ours) |
| 10 | Camera-conditioned normalisation | …conditioned BatchNorm/FiLM on `camera` or added a gradient-reversal camera head, and tested Canon→Nikon? | S026, S028 | `camera` | yes | medium: camera correlates with quality and maybe with period/centre |
| 11 | Subgroup audit with CIs + worst-group training | …reported age, sex, camera, duration and insulin subgroups with patient bootstrap CIs, and tried GroupDRO on the worst group? | S080, S007; our README (no subgroup CIs) | `patient_age`, `patient_sex`, `camera`, `diabetes_time`, `insulin_use` | yes | low; small cells (n < 10 suppression rule) |
| 12 | Patient-level conformal referral | …issued "refer / don't refer / unsure" with split-conformal guarantees at patient level? | S038 (heuristic confidence) | `patient_id`, `DR_ICDR` | yes | low |
| 13 | Prevalence-shift correction | …applied test-time prior correction (EM / black-box shift estimation) before transport to mBRSET? | S015 (break is prevalence-driven), S040 | `DR_ICDR` (+ mBRSET, separate licence) | yes | low |
| 14 | Screening-relevant operating points | …reported specificity at 95% sensitivity and net benefit at realistic referral thresholds? | almost all accuracy/AUROC-only papers | `DR_ICDR` | trivial | none |
| 15 | Resolution and crop study | …compared 512 vs 768 px, circular crop and CLAHE, since microaneurysms are tiny? | dataset paper and most CNN papers (224–512 px) | images only | 768 px B0 needs batch 4–8 + gradient checkpointing | medium: slower epochs |
| 16 | Seed/checkpoint ensembles + TTA | …averaged 3 seeds and flips at test time and counted the gain under paired bootstrap? | single-seed papers | images only | yes | low |
| 17 | Comorbidity text features | …parsed the `comorbidities` free text into hypertension, nephropathy etc. for systemic tasks (not for DR, to avoid label proxies)? | S010 (hypertension input), S057, S050 | `comorbidities`, `hypertensive_retinopathy` | yes (rule-based parsing) | high leakage risk for hypertensive retinopathy |
| 18 | Distillation from a large FM | …distilled cached RETFound/DINOv3 embeddings into EfficientNet-B0 for deployment? | S012/S043 efficiency line | images | yes (teacher run once offline) | medium |
| 19 | Diffusion-based minority augmentation | …added synthetic grade-3/4 images from a LoRA diffusion model? | S041 (FM pretraining) | `DR_ICDR` | marginal on 6 GB (SDXL LoRA training is borderline) | high: synthetic artefacts, data-licence questions |

**Ranking** (expected credible gain for this project ÷ cost): 1 → #2 both-eyes fusion; 2 → #3 quality-aware training; 3 → #4 frozen FM branch; 4 → #6 recalibration control (cheapest, settles an open point); 5 → #5 ordinal head; 6 → #1 re-benchmark (strong paper value, no model gain); 7 → #11 subgroup CIs; 8 → #10 camera conditioning; 9 → #14 operating points; 10 → #12 conformal referral; 11 → #8 auxiliary heads; 12 → #7 SDRG–ICDR; 13 → #16 ensembles; 14 → #13 prevalence correction; 15 → #15 resolution; 16 → #9 (already done); 17 → #18 distillation; 18 → #17 comorbidity text; 19 → #19 diffusion.

## 6. Positioning against this repository

This repository (README, `configs/default.yaml`): fundus + metadata fusion; EfficientNet-B0 (ImageNet) at 512 px; primary label `DR_ICDR >= 2` in the diabetes cohort; patient-level 70/15/15 split (seed 42) with `val_a`/`val_b`; three training seeds; paired patient-level bootstrap; ECE; subgroup tables with n < 10 suppression. On that design it is already in the top group for rigour: of the 92 studies, only a handful (S011, S015, S019, S026, S029, S040) combine a patient-level split with multiple seeds or CIs, and none reports a CI for the fusion difference. Its image-only AUROC (0.968 diabetes cohort, 0.975 full) is in the range of the credible studies (S011 0.98 any-DR; S019 median 0.979 referable).

**Fits the current pipeline with small changes:** #6 recalibration control (one extra LR fit on `val_a`), #14 operating points (evaluation only), #11 subgroup CIs (bootstrap already exists), #5 ordinal head (loss/head change), #16 ensembles (evaluation only).

**Needs new code:** #2 both-eyes fusion (patient-level dataset, pooling head, patient-level metrics), #3 quality-aware training (quality fields through the loader, weighting or FiLM conditioning; the FiLM block planned for phase 2 can be reused), #4 FM branch (embedding extraction and caching, new image-branch option), #10 camera conditioning, #12 conformal referral.

**Three strongest bets:**

1. **Both-eyes patient-level fusion (#2).** It uses information that 89 of 90 studies throw away, it matches the clinical decision (patients are referred, not images), it is cheap on 6 GB with cached embeddings, and it can be compared fairly with the existing image-level model by scoring both at patient level on the same split.
2. **Quality-aware training (#3).** BRSET has four quality labels and an explicit camera-quality imbalance (S026), and nobody uses them inside the model. Quality-conditioned FiLM reuses the phase-2 fusion code, and a gain or null is informative either way.
3. **Frozen foundation-model image branch (#4).** Several studies (S011, S025, S028) show general-purpose DINOv2/v3 features beat retina-specific ones on BRSET. Re-running our fusion comparison on a stronger image branch tests whether the null fusion result depends on the backbone, at low GPU cost.

Any of these must stay outside the confirmatory analysis frozen in `docs/analysis-plan-phase2.md`: report them as exploratory, on the same patient split, with the FCP above.

## 7. References

All 90 included studies, with links, are in [`brset-papers.csv`](brset-papers.csv). Studies cited in this document:

- S003 Alshehri & Basbrain 2026, CVIPPR — https://doi.org/10.1109/cvippr69607.2026.11604490
- S007 Li et al. 2026, ACM MM (CAPRA) — https://doi.org/10.1145/3767308.3836496
- S008 Menezes et al. 2026, IJCAI (DRDME-Net) — https://doi.org/10.24963/ijcai.2026/819
- S009 Leite et al. 2026, SBCAS — https://doi.org/10.5753/sbcas.2026.21542
- S010 Rispoli et al. 2026, Mach Learn Knowl Extr — https://doi.org/10.3390/make8100299
- S011 Li et al. 2026, medRxiv — https://doi.org/10.64898/2026.04.17.26351092
- S012 / S043 / S064 Araújo et al. 2025–2026 — https://doi.org/10.1016/j.jpdc.2026.105371 ; https://doi.org/10.5753/sbcas_estendido.2026.21203 ; https://doi.org/10.1109/sbac-pad66369.2025.00036
- S013 Murphy & Armitage 2026, medRxiv — https://doi.org/10.64898/2026.06.19.26356040
- S014 Schapotschnikow et al. 2026, Physiol Meas — https://doi.org/10.1088/1361-6579/aea2ee
- S015 Tabibu & Abhyankar 2026, Sci Rep — https://doi.org/10.1038/s41598-026-78618-8
- S016 Haritz & Seelamantula 2026, arXiv — https://doi.org/10.48550/arxiv.2611.11547
- S019 Kim et al. 2026, Research Square — https://doi.org/10.21203/rs.3.rs-9848475/v1
- S020 Mwavu et al. 2026, Information — https://doi.org/10.3390/info17060552
- S025 Restrepo et al. 2026, arXiv (FOCUS) — https://doi.org/10.48550/arxiv.2609.33158
- S026 Tang 2026, arXiv — https://arxiv.org/abs/2610.29104
- S027 Wang et al. 2026, LNCS (FunPiQ) — https://doi.org/10.1007/978-3-032-38470-6_11
- S028 Mishra 2026, Zenodo preprint — https://doi.org/10.5281/zenodo.23702744
- S029 Chanda et al. 2026, arXiv — https://arxiv.org/abs/2611.09309
- S030 Zhou et al. 2026, Research Square — https://doi.org/10.21203/rs.3.rs-10157626/v1
- S034 Zhang et al. 2026, Int J Imaging Syst Technol — https://doi.org/10.1002/ima.70461
- S038 Raghu et al. 2026, arXiv — https://arxiv.org/abs/2607.03643
- S040 Li et al. 2026, medRxiv — https://doi.org/10.64898/2026.10.23.26366103
- S042 Sait & Alkhurayyif 2026, Life — https://doi.org/10.3390/life16091577
- S053 Samanta et al. 2025, arXiv (Beyond CLIP) — https://arxiv.org/abs/2512.19663
- S057 Alooghareh et al. 2025, Bioengineering — https://doi.org/10.3390/bioengineering12080840
- S058 Men et al. 2025, Physiol Meas — https://doi.org/10.1088/1361-6579/ada86a
- S059 Michelassi & Hirata 2025, SIBGRAPI — https://doi.org/10.5753/sibgrapi.est.2025.38309
- S062 Raghu et al. 2025, arXiv (InSight) — https://arxiv.org/abs/2507.12669
- S066 Engelmann & Bernabéu 2025, Nat Commun (RETFound-Green) — https://doi.org/10.1038/s41467-025-62123-z
- S068 Gapp et al. 2025, IJCARS — https://doi.org/10.1007/s11548-025-03523-w
- S070 dos Reis et al. 2024, Diabetol Metab Syndr — https://doi.org/10.1186/s13098-024-01447-0
- S071 Ferreira et al. 2024, DSAI — https://doi.org/10.1145/3696593.3696633
- S072 Ribeiro et al. 2024, Sci Rep — https://doi.org/10.1038/s41598-024-60807-y
- S073 Nakayama et al. 2024, PLOS Digit Health (dataset paper) — https://doi.org/10.1371/journal.pdig.0000454 ; PhysioNet v1.0.2 https://doi.org/10.13026/mysn-8b26
- S074 Restrepo et al. 2024 (DF-DM) — https://doi.org/10.21203/rs.3.rs-4277992/v1 ; https://arxiv.org/abs/2404.12278
- S076 Gould et al. 2024, medRxiv — https://doi.org/10.1101/2024.02.12.24302676
- S080 Queiroz et al. 2024, arXiv — https://arxiv.org/abs/2408.16154
- S082 Jin et al. 2024, NeurIPS (FairMedFM) — https://doi.org/10.52202/079017-3535
- S087 Restrepo et al. 2024, medRxiv — https://doi.org/10.1101/2024.06.03.24308401
- DR labelling protocol: Nakayama et al. 2023, OSF — https://doi.org/10.31219/osf.io/puznm
