# Phase-2 protocol and statistical analysis plan (SAP)

Version 0.1 (draft), 2026-11-15. Status: **awaiting PI approval**. Nothing in phase 2 runs on real data until the PI approves this file (section 10).

Purpose: fix every phase-2 analysis choice before any phase-2 result exists, so that the claims of a TMLR submission rest on pre-specified evidence. TMLR asks for claims supported by accurate, convincing evidence and for some audience interest; novelty is not required ([TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)).

Honesty note: the author of this plan has read all phase-1 results (`reports/`, README "Results"). The plan is pre-specified relative to phase-2 results only. Phase 2 re-analyses the same BRSET v1.0.2 data, so it is a stricter and better-powered re-test, not an independent replication. Only the optional mBRSET analysis (section 3) would be independent data. Open choices are marked **(D*n*)** and listed in section 12.

Phase-1 figures below come from `reports/{diabetes_icdr2,diabetes_icdr1,all_icdr2}/results.md`, `metrics.json` and `schema_report.json`. Anything not from those files is labelled as an estimate with its assumption, or tagged [verify].

## 1. Research question, primary claim and estimand

**Question.** In BRSET v1.0.2, does adding routinely recorded clinical metadata (age, sex, diabetes duration, insulin use) to a fundus-photo model improve detection of referable diabetic retinopathy (ICDR ≥ 2) by a meaningful amount over the same image model alone?

**Why it is worth a paper.** Phase 1 found that the image carries almost all the signal (metadata LR 0.20–0.26 AUROC below image only in every run) and that fusion gave no convincing gain (mean ΔAUROC −0.022 to +0.012). Several preprints fuse BRSET images and metadata (InSight, [arXiv 2507.12669](https://arxiv.org/abs/2507.12669); Chanda et al., [arXiv 2611.09309](https://arxiv.org/abs/2611.09309); DF-DM, [arXiv 2404.12278](https://arxiv.org/abs/2404.12278); Samanta et al., [arXiv 2512.19663](https://arxiv.org/abs/2512.19663)). We have read their abstracts only; what each one reports, and whether they use patient-level splits, CIs or an equivalence margin, is [verify] and must be checked from full texts before the paper is written. A pre-specified, well-controlled answer to "does fusion help, and if it seems to, why?" is the audience-interest case, whatever the answer.

**Primary claim (falsifiable).** On the primary cohort (diabetes = yes, target ICDR ≥ 2), none of the three fusion designs (late fusion, intermediate concatenation fusion, FiLM fusion; section 5) raises image-level AUROC over the image-only model with the same backbone by δ = 0.02 or more (D1).

**Estimand.**

| Attribute | Definition |
|---|---|
| Population | Images of patients in the BRSET v1.0.2 diabetes cohort with a non-missing ICDR grade (section 3). Internal population only; mBRSET is a separate, secondary estimand. |
| Variable | Reference-standard label `DR_ICDR ≥ 2` per image (secondary: `≥ 1`). |
| Treatments compared | Fusion design *d* vs image only, same backbone, same training recipe, same split and same training seed. |
| Summary measure | Δ*d* = AUROC(*d*) − AUROC(image only), on the absolute AUROC scale, image-level, patients treated as clusters. |
| What it averages over | Patient-level train/test partitions and training seeds of the fixed procedure in section 4 (so it estimates the expected gain of the procedure, not of one trained model). |
| Missing predictors | Handled inside the procedure (median imputation + missing indicators fitted on the training part); not a reason to drop images. |

Secondary estimands use the same structure per cohort, backbone, target and metric (section 2).

## 2. Hypotheses, margin and decision rule

**Primary hypothesis H1 (non-superiority, one-sided equivalence bound).** For each fusion design *d* ∈ {late, concat, FiLM} on EfficientNet-B0, diabetes cohort, ICDR ≥ 2:

- H0*d*: Δ*d* ≥ +δ (fusion helps meaningfully). H1*d*: Δ*d* < +δ.
- **Margin δ = 0.02 AUROC** (D1). The stricter δ = 0.01 is reported alongside but does not decide H1.
- **Decision rule:** H1*d* is supported when the upper limit of the two-sided 95% CI of Δ*d* (section 7) is below +0.02. This is a one-sided test at α = 0.025, stricter than the usual 90% CI equivalence rule.
- **Primary claim** is made only if H1*d* holds for all three designs (intersection-union test: each test at full α, no adjustment needed, because the claim requires every one to pass) [verify: Berger 1982, intersection-union tests].

**Margin rationale (δ = 0.02).**

1. *Reproducibility floor.* In phase 1, a single trained pipeline on a single split moved by more than this between training seeds: the SD of ΔAUROC over 3 seeds was up to 0.019 (intermediate fusion, `diabetes_icdr1`), and per-seed 95% CIs on the 202-patient test set had half-widths of 0.011–0.015 (intermediate fusion, `diabetes_icdr2`). Gains below 0.02 are not reliably reproducible with one model on data of this size.
2. *Achievable precision.* The expected 95% CI half-width under the section-4 design is about 0.007 for the primary target (ICDR ≥ 2) and 0.012 for ICDR ≥ 1 (estimate; derivation in section 4). On the primary target, δ = 0.02 can be met if the true Δ is below roughly +0.013; δ = 0.01 only if it is below roughly +0.003, so even a near-null result could fail.
3. *Counter-argument, stated openly.* With image-only AUROC around 0.97, a +0.02 gain would remove two thirds of the remaining 1 − AUROC. That is why δ = 0.02 is the largest margin we consider defensible, why δ = 0.01 is also reported, and why every CI is shown in full so readers can apply their own margin.

**Outcome classes reported for every comparison** (the same table appears in the paper; the first matching row applies):

| Class | 95% CI of Δ | Wording allowed |
|---|---|---|
| Meaningful gain | lower limit ≥ +δ | "fusion improves AUROC by at least δ" |
| Possible meaningful gain | upper ≥ +δ, lower < +δ | "inconclusive; a gain of δ is not excluded" |
| Small detectable gain | lower > 0, upper < +δ | "statistically detectable but below δ" |
| Worse | upper < 0 | "worse than image only" (adding "by less than δ" if lower > −δ) |
| Equivalent | −δ < lower, upper < +δ | "equivalent within ±δ" |
| No meaningful gain, possibly worse | lower ≤ −δ, upper < +δ | "no meaningful gain; may be worse" |

**Secondary hypotheses** (each with its own 95% CI; none is confirmatory; section 7 covers multiplicity):

| ID | Statement | Rule |
|---|---|---|
| H2a | H1 holds on the full cohort (`all_icdr2`), metadata set M0 (D12) | upper 95% limit < +0.02 for each design |
| H2b | H1 holds for ICDR ≥ 1 on the diabetes cohort | as H2a |
| H3 | H1 holds with a stronger, retina-specific frozen backbone (RETFound, D5) on the primary cohort, for late and concat fusion | as H2a |
| H4 | Equivalence (two-sided): for each design in H1, −0.02 < Δ < +0.02 | 95% CI inside (−0.02, +0.02) |
| H5 | Calibration: the full-cohort Brier/ECE advantage of late fusion over image only (phase 1: ECE 0.008 vs 0.050) is mostly recalibration, not metadata | the 95% CI of ΔBrier(late fusion − image-logit LR, control C1) includes 0, and its point estimate is at most half the size of ΔBrier(late fusion − image only, uncalibrated) |
| H6 | Missingness proxy: on the full cohort, metadata AUROC is inflated by the `diabetes_time` / `insulin_use` missing indicators | metadata-LR AUROC drop from M0 to M1 (section 6) has a 95% CI above 0 |
| H7 | Architecture-only negative control: concat fusion trained and tested with shuffled metadata is equivalent to image only | 95% CI of Δ inside (−0.02, +0.02) |
| H8 | Metadata contribution net of architecture: concat fusion (real metadata) − concat fusion (shuffled metadata) | estimation only, CI reported |

## 3. Data

**Source.** BRSET v1.0.2 on PhysioNet ([BRSET v1.0.2](https://physionet.org/content/brazilian-ophthalmological/1.0.2/) [verify]; the v1.0.0 page and DOI 10.13026/xcxw-8198 are recorded in the research report: [BRSET v1.0.0](https://physionet.org/content/brazilian-ophthalmological/1.0.0/)). License: PhysioNet Credentialed Health Data License 1.5.0 ([DUA 1.5.0](https://physionet.org/about/licenses/physionet-credentialed-health-data-license-150/)). Only the PI (the credentialed owner) holds and processes the data; only aggregate outputs enter the repo (README "Data rules"). No third-party online service ever receives data ([PhysioNet LLM guidance](https://physionet.org/news/post/llm-responsible-use/)).

**Cohorts and targets** (unchanged from phase 1; sizes are sums of the four split rows in `results.md`):

| Run | Cohort | Target | Patients | Images | Role |
|---|---|---|---|---|---|
| `diabetes_icdr2` | diabetes = yes | ICDR ≥ 2 | 1,346 | 2,579 | primary (H1) |
| `diabetes_icdr1` | diabetes = yes | ICDR ≥ 1 | 1,346 | 2,579 | secondary (H2b) |
| `all_icdr2` | everyone | ICDR ≥ 2 | 8,524 | 16,266 | secondary (H2a, H5, H6) |

**Inclusion.** Every image with a non-missing `DR_ICDR`; for the diabetes cohort, `diabetes` = yes. A patient enters a fold if they have at least one eligible image.

**Exclusion.** Images that cannot be decoded (`images.n_unreadable`; 0 in v1.0.2 per `schema_report.json`). No exclusion by image quality (D11). Columns `comorbidities`, `nationality`, `patient_id`, `image_id` never reach a feature path; `camera` is used for subgroups only; `exam_eye` is not used.

**Predictors.** `patient_age`, `patient_sex`, `diabetes_time`, `insulin_use`, each with a missing indicator; median imputation and standardisation fitted on the training part of each fit only. Full-cohort control sets M1 and M2 are defined in section 6.

**Reference standard.** The `DR_ICDR` grade as released in BRSET. Grading procedure and grader agreement are taken from the BRSET documentation [verify] and reported as given; phase 2 does not regrade.

**Known v1.0.2 quirks** (all handled by the phase-1 pipeline; `--stage schema` must reproduce these counts before a phase-2 run, and any difference is logged in section 10):

| Quirk | Handling |
|---|---|
| Three headers differ from the documented names | `schema.rename`: `diabetes_time_y` → `diabetes_time`, `insulin` → `insulin_use`, `drusen` → `drusens` |
| Extra column `quality` (34 columns, 33 documented) | listed by name only, never read |
| Decimal commas in `diabetes_time` (e.g. `0,5`) | parsed as numbers |
| 3 non-numeric `diabetes_time` values | treated as missing |
| Missing image files / unreadable images | 0 / 0 in v1.0.2 |

Missingness for context (all 16,266 rows, `schema_report.json`): `patient_age` 5,446 missing, `diabetes_time` 14,356, `insulin_use` 14,552.

**Optional external test: mBRSET** (D7). A separate PhysioNet dataset of smartphone fundus photos from Brazil ([mBRSET](https://physionet.org/content/mbrset/) [verify]). It needs the PI's own, separate credentialed access and DUA; nobody else may access it. Before any mBRSET result is looked at, the PI confirms which of the four metadata fields exist with the same definitions [verify] and the plan is updated (logged in section 10). Pre-specified analysis if included: apply each of the 25 `diabetes_icdr2` fits (image only and each fusion design, with their BRSET-fitted recalibration and thresholds; nothing is refitted on mBRSET) to all eligible mBRSET images; report AUROC, Δ with the section-7 CI, calibration intercept and slope, and sensitivity/specificity at the BRSET threshold. A metadata field missing from mBRSET is set to missing for every image (its indicator = 1), and this is stated as a limitation of the external fusion comparison. No confirmatory claim rests on mBRSET.

## 4. Validation design

**Repeated patient-level stratified cross-validation** replaces the single split (D2):

| Run | Repeats × folds | Fits | Split seeds | Training seed per fit |
|---|---|---|---|---|
| `diabetes_icdr2` | 5 × 5 | 25 | 1–5 | 10·r + k (repeat r, fold k), shared by all arms of that fit |
| `diabetes_icdr1` | 5 × 5 (D8) | 25 | 1–5 | as above |
| `all_icdr2` | 1 × 5 | 5 | 1 | as above |

The full cohort gets one repeat because its folds are already large (about 1,700 patients per test fold) and its networks cost about 6× more per fit.

**Partition within each fit** (all by `patient_id`, stratified on the patient-level target, i.e. positive if any image is positive):

| Part | Share of patients | Used for |
|---|---|---|
| test | 20% (one fold) | evaluated once, after everything in the fit is locked |
| train | 60% | network training; imputer and scaler fit |
| val_a | 10% | second-stage fits: late-fusion LR, image-logit LR control |
| val_b | 10% | recalibration of every model (section 6) and the decision threshold (Youden) of every model |

Every patient is in a test fold exactly once per repeat, so each repeat evaluates on all 1,346 diabetes patients instead of 202. Thresholds are never chosen on data used to fit the model they apply to. Recalibration and threshold can share val_b because recalibration is monotone and leaves the threshold's operating point unchanged.

**Replacing the noisy early stopping on val_a** (D3). Phase 1 stopped on val_a AUROC with 101 patients, where validation AUROC moved by several points between epochs. Phase 2 removes early stopping: every network trains for a fixed number of epochs *E* with the phase-1 optimizer and learning rate, and the final checkpoint is used. The same *E* applies to every arm within a cohort, so the training budget is equal across arms. *E* is fixed before the first phase-2 run: the median best epoch of the phase-1 networks of that cohort (an integer the PI reads from the local phase-1 console logs, if kept), otherwise *E* = 10 (assumption).

**Expected precision** (estimate; TRIPOD+AI sample-size justification). Phase-1 per-seed 95% CI half-widths for Δ (intermediate fusion, 202 test patients) averaged 0.013 for ICDR ≥ 2 and 0.023 for ICDR ≥ 1. Scaling the test-sampling part by √(202/1,346) gives about 0.005 and 0.009. Adding the fit-to-fit term of section 7, built from a 269-patient test fold plus the phase-1 seed SD of Δ (0.009 and 0.019), gives total half-widths of about 0.007 (ICDR ≥ 2) and 0.012 (ICDR ≥ 1). The more conservative Nadeau–Bengio interval (section 7) would be about 0.014 and 0.027. Assumptions: phase-1 seed SDs carry over; fold-to-fold variation is no larger than seed-to-seed variation; the training set shrinking from 70% to 60% does not change variability much.

**Compute estimate (GPU-hours, single RTX 3060 6 GB).** Phase-1 reference: README estimates (rough, not measured) 2–5 h per diabetes run of 6 networks and about 3× that for the full cohort. Assuming those estimates assume every network runs the 20-epoch cap, they imply 0.97 (diabetes) and 0.46 (full) GPU-minutes per 1,000 training image-epochs; we use 0.46–0.98 for both cohorts. Each network costs (*E* + 1) × training images (the +1 covers the final predictions on val_a, val_b and test, and the first-epoch cache build). Training images per fit: 60% of images, about 1,547 (diabetes) and 9,760 (full). The phase-1 runs did not record epoch counts in `reports/` (they were printed to the console only), so these figures should be replaced by measured epoch times once available (D3, D13).

| Block | Fits | B0 networks per fit | GPU-h, *E* = 10 | GPU-h, *E* = 20 |
|---|---|---|---|---|
| `diabetes_icdr2` | 25 | 4: image only, concat, FiLM, concat with shuffled metadata | 13–28 | 25–53 |
| `diabetes_icdr1` | 25 | 3: image only, concat, FiLM | 10–21 | 19–40 |
| `all_icdr2` | 5 | 5: the four above + concat with metadata set M1 | 21–44 | 39–84 |
| RETFound embeddings | 1 pass over 16,266 images | – | ≤ 2 (assumption: ≥ 2.5 images/s) | ≤ 2 |
| **Total** | | | **≈ 45–95** | **≈ 85–180** |

All LR-based models, recalibration, permutation tests and bootstraps run on the CPU and are not counted. At *E* = 10 this is roughly 2–4 days of continuous GPU time. If it is too much, cut in this order (D13): `diabetes_icdr1` to 1 × 5 fits; drop the full-cohort M1 network (keep the cheap LR version of that control); drop `diabetes_icdr2` to 3 × 5 fits.

## 5. Models

All arms share data, partitions, training seed per fit, preprocessing, augmentation (phase 1: flip, ±10° rotation, colour jitter), 512 px input for EfficientNet-B0, class-weighted BCE, AdamW (lr 3e-4, weight decay 1e-4), batch 16, AMP and *E* epochs.

| # | Model | Status | Notes |
|---|---|---|---|
| 1 | Metadata LR | phase 1 | standardised LR on the 8 metadata features, fit on train |
| 2 | Image only, EfficientNet-B0 (ImageNet) | phase 1 | reference arm for every Δ |
| 3 | Late fusion | phase 1 | LR on [image logit of #2, metadata], fit on val_a |
| 4 | Intermediate (concat) fusion | phase 1 | image embedding ⊕ metadata MLP (width 32), end to end |
| 5 | FiLM fusion | **new** (D4) | metadata MLP outputs per-channel scale and shift applied to an intermediate feature map, end to end |
| 6 | RETFound image only, frozen | **new backbone** (D5) | LR on the frozen embedding |
| 7 | RETFound late fusion | new backbone | LR on [image logit of #6, metadata], fit on val_a |
| 8 | RETFound concat fusion | new backbone | LR on [frozen embedding ⊕ metadata features] |

**FiLM design (#5).** FiLM conditioning ([verify]: Perez et al., AAAI 2018) applied after an intermediate EfficientNet stage (proposed: the output of `features[6]`, before the last two stages), initialised to identity (scale 1, shift 0) so training starts from the image-only network. It is not applied to the pooled vector: an affine change before global average pooling equals an affine change after it, which would make FiLM another form of late fusion. This tests a multiplicative, earlier interaction, which concatenation cannot express. Alternatives in D4.

**Stronger backbone options (#6–8)** (D5):

| Option | Cost on 6 GB GPU | For | Against |
|---|---|---|---|
| RETFound, frozen, linear probe (**recommended**) | one embedding pass, then CPU | retina-specific foundation model ([verify]: Zhou et al., Nature 2023); answers "does fusion help when the image representation is strong?"; cheap enough for all 25 fits | frozen features at 224 px [verify] instead of fine-tuned at 512 px; no FiLM arm |
| RETFound, fine-tuned | very high (ViT-L [verify]); likely needs gradient checkpointing and small batches | strongest image arm | compute and memory risk; more tuning pressure |
| Larger ImageNet CNN fine-tuned (e.g. EfficientNet-B3 or ConvNeXt-T [verify]) | roughly 2–4× B0 (estimate) | same recipe as phase 1, isolates scale | not domain-specific; doubles the main cost |
| DINOv2, frozen [verify] | similar to RETFound frozen | general-purpose foundation model | not retina-specific |

Conditions for any foundation model: the pretraining corpus must be documented and must not include BRSET or mBRSET images (otherwise test images may have been seen in pretraining) [verify for the chosen weights]; the weights' license must permit this research use [verify]; weights run locally only.

**Tuning budget: zero, equal for every arm.** No hyperparameter search in phase 2. B0 arms use the phase-1 settings above; FiLM and concat share the metadata MLP width (32) and head; RETFound heads use the phase-1 LR settings (standardisation + L2 LR, sklearn defaults). Any later tuning would be a deviation (section 10) and would have to give every arm the same number of configurations, chosen on val_a only.

## 6. Controls and ablations

| ID | Control | Question it answers | How | Cohorts |
|---|---|---|---|---|
| C1 | Image-logit-only LR (Platt-type) | Is late fusion's calibration (and any AUROC change) metadata, or just a second-stage LR? | LR on [image logit] alone, fit on val_a; same AUROC as #2 by construction, so it isolates calibration (H5) | all |
| C2a | Shuffled metadata, trained | Does the fusion architecture help without metadata information? (H7, H8) | concat fusion trained and evaluated with metadata rows permuted across patients within each part (marginals kept) | `diabetes_icdr2`, `all_icdr2` (D9) |
| C2b | Shuffled metadata, test time | How much does each trained fusion model rely on metadata? | permute metadata across test patients, 20 permutations, mean ΔAUROC | all, every fusion arm |
| C3 | Per-feature ablation | Which feature carries the metadata signal? | LR models (#1, #3, #7, #8): refit without each feature group (age, sex, diabetes_time, insulin, each with its indicator). Networks (#4, #5): test-time permutation of each group as in C2b | all |
| C4 | Missingness on the full cohort | Do the `diabetes_time` / `insulin_use` missing indicators encode diabetes status? (H6) | metadata sets: M0 = phase-1 set; M1 = age + sex (+ age indicator) only; M2 = M1 + explicit `diabetes` status. #1 and #3 for M0–M2; one concat network for M1. Aggregate cross-table of diabetes status × `diabetes_time` missing, with min_cell suppression | `all_icdr2` |
| C5 | Recalibration of every model | Fair calibration comparison | every model's test probabilities recalibrated on val_b before calibration metrics (D6); uncalibrated values also reported | all |

**C5 detail.** The image and fusion networks use class-weighted BCE, which shifts their logits by a constant. Temperature scaling (one parameter, logit/T [verify]: Guo et al., ICML 2017) cannot remove a constant shift. Logistic recalibration (slope and intercept, Platt-type [verify]) can. Recommended primary: logistic recalibration for every model, with temperature scaling also reported (D6). Both are monotone, so AUROC and threshold operating points do not change.

## 7. Metrics, confidence intervals and multiplicity

**Primary metric.** AUROC, image-level, per test fold.

**Secondary metrics.** AUPRC; sensitivity and specificity at the Youden threshold chosen on val_b; Brier score; ECE (15 bins, as phase 1) after recalibration (C5); calibration intercept and slope (calibration alongside discrimination, as [Collins et al., BMJ 2024](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10772854/fullTextXML) recommend; the specific measures [verify]); uncalibrated Brier/ECE for transparency.

**Point estimate.** For fit (r, k): Δ*rk* = AUROC(*d*) − AUROC(image only) on test fold (r, k). Δ̂ = mean over folds, then over repeats (the plain mean of the 5R values).

**CI: combining test sampling and fit-to-fit variability.**

1. *Test sampling (bootstrap).* B = 2,000 patient-level resamples (seed 0), drawn once from the whole cohort and applied to every fold of every repeat, so all arms and repeats stay paired. A patient drawn m times enters their test fold m times in each repeat. Recompute Δ̂ per resample; V_boot = variance of the resampled Δ̂. A resample where any fold lacks one class is skipped (phase-1 rule) and the count of skipped resamples is reported.
2. *Fit-to-fit (training seed and partition).* V_fit = sample variance of the 5R values Δ*rk*, divided by 5R.
3. **95% CI = Δ̂ ± 1.96 · √(V_boot + V_fit).** This counts test-sampling noise partly twice (V_fit contains some), so it is deliberately conservative; no unbiased variance estimator exists for cross-validation ([verify]: Bengio & Grandvalet, JMLR 2004).
4. *Sensitivity analyses, reported next to the primary CI:* (a) the percentile interval of the bootstrap alone; (b) the Nadeau–Bengio corrected repeated-CV t-interval on the 5R values Δ*rk* ([verify]: Nadeau & Bengio, Machine Learning 2003), which is more conservative. If H1 holds under the primary CI but not under (b), the result is reported as "not robust to the variance method".

The same machinery gives CIs for every secondary metric and for differences in Brier/ECE.

**Multiplicity.**

| Family | Handling |
|---|---|
| H1 (3 designs, primary claim) | intersection-union test: every design must pass at α = 0.025 one-sided; no adjustment |
| Superiority statements (lower limit > 0) in H1–H3 | Holm adjustment across all such comparisons ([verify]: Holm, 1979); only Holm-surviving ones may be called "statistically detectable" |
| H2–H8, all secondary metrics, controls | unadjusted 95% CIs, labelled secondary, with the number of comparisons stated; no confirmatory claims |
| Subgroups (section 8) | descriptive only, unadjusted, no tests |

## 8. Subgroups

Variables: sex; age band (< 50, 50–64, ≥ 65); age missing (its own band, as in phase 1); camera (Canon CR, NIKON NF5050; not a model input).

- *Estimate.* Within each repeat, test-fold predictions (after per-fit recalibration) are pooled over the 5 folds, so every cohort patient contributes once; subgroup AUROC and Δ are computed on the pool and averaged over repeats. (The pool mixes 5 models; recalibration puts them on a common scale. The primary analysis does not pool.)
- *CI.* Patient-level bootstrap as in section 7, restricted to the subgroup, plus the fit-to-fit term computed from per-repeat values (for `all_icdr2`, from per-fold values).
- *Suppression.* The existing rules apply unchanged (`eval.min_cell: 10`): a cell with n < 10, or with fewer than 10 positives or negatives, is written as `suppressed`, complementary cells are hidden so a hidden count cannot be recovered by subtraction, and any cell with hidden counts has its metrics hidden. Counts are per repeat (= cohort counts), never summed over repeats.
- *Interpretation.* Exploratory. Phase-1 observations (Nikon 0.956 vs Canon 0.982 and missing age 0.955 on the full cohort; < 50 at 0.855 for ICDR ≥ 1) are re-estimated with CIs, not tested. Camera and age-missing overlap is described with an aggregate cross-table (suppressed as above), because the two may be confounded.

## 9. What would change the conclusion, and how null or negative results are reported

**Falsification criteria (decided now).**

| Result | Conclusion |
|---|---|
| Any H1 design has lower 95% limit ≥ +0.02 | Phase-1 conclusion refuted: fusion gives a meaningful gain. The paper reports that as its main result. |
| Any H1 design has upper limit ≥ +0.02 (but lower < +0.02) | Primary claim not supported; reported as inconclusive. No "fusion does not help" statement. |
| All H1 designs below +0.02, and H3 also holds | Strongest form of the claim: no meaningful gain across fusion designs and two backbones. |
| H1 holds but H3 fails | Claim limited to EfficientNet-B0; the backbone result is reported as a counterexample. |
| H7 fails (shuffled metadata ≠ image only) | Any fusion gain may come from architecture or training differences; H1 Δs are interpreted against H8 instead. |
| C2b shows a fusion model barely uses metadata (permutation Δ ≈ 0) | Equivalence there is "the model ignored metadata", not "metadata carries no extra signal"; worded accordingly. |
| H5 fails (late fusion still better calibrated than recalibrated image only) | The phase-1 calibration observation becomes a metadata effect and is reported as a finding. |
| H6 fails | The missingness-proxy hypothesis is dropped from the paper. |

**Reporting rules.**

- Every pre-specified comparison is reported in one main-text table with point estimate, 95% CI and outcome class (section 2), whatever the direction. Nothing is moved to the appendix because it is null or unfavourable.
- "No effect" is never written. "No meaningful gain" requires the decision rule; otherwise the wording is "inconclusive".
- Every run, including failed or aborted ones, gets its aggregate report committed and a line in section 10.
- Secondary or post-hoc analyses are labelled as such in the text and in tables.

## 10. Deviations policy

- **Freeze.** This plan becomes binding when the PI approves it: the approval is recorded below with date and the commit hash of this file, and the commit is tagged `sap-phase2-v1`. A public, timestamped registration is recommended (TRIPOD+AI items 18c protocol and 18d registration; D10).
- **First phase-2 run** = the first execution of any phase-2 training or evaluation on real BRSET data. Before it, only `--stage schema` may run on real data, and the phase-2 code is checked on synthetic data only. A real-data smoke run (1 epoch, 128 px) is allowed after the freeze as a pipeline check only; its metrics are not used for any decision, and any change after it is a deviation.
- **Any change after the first phase-2 run** (a design, metric, margin, model, cohort, exclusion, seed, number of fits, or code change that affects results) is added to the log below with date, section, what changed, why, and which results had been seen at that point. Deviations are listed in the paper. The approved plan text is not edited; changes are appended. Recording and explaining deviations from a final SAP follows the Edinburgh CTU SAP SOP ([ECTU SOP ST_04](https://edwebcontent.ed.ac.uk/sites/default/files/atoms/files/ectu_sop_st_04_statistical_analysis_plans_v7.0.pdf)).
- Changes before the first phase-2 run are ordinary edits with a new version number.

**Approval**

| Role | Name | Date | Commit |
|---|---|---|---|
| PI | | | |

**Deviation log**

| Date | Section | Change | Reason | Results seen at the time |
|---|---|---|---|---|
| – | – | none yet | – | – |

## 11. Reporting map and limitations

Guidelines: TRIPOD+AI ([Collins et al., BMJ 2024;385:e078378](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/)) for the prediction model; CLAIM 2024 ([Tejani et al., Radiology: AI](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/)) for the imaging AI parts; PROBAST+AI ([Moons et al., BMJ 2025;388:e082505](https://ora.ox.ac.uk/objects/uuid:8b15c087-459b-43fa-ad03-1f66ed6ba370)) is the lens for the reviewer, not a reporting checklist. Item numbers confirmed in the research report: TRIPOD+AI 12–13, 18c, 18d; CLAIM 20. All others are tagged [verify] and must be checked against the published checklists.

| Plan section | TRIPOD+AI items | CLAIM 2024 items |
|---|---|---|
| 1 Question, estimand | 3 background, 4 objectives [verify] | objectives and hypotheses [verify] |
| 2 Hypotheses, margin | 4 [verify]; 12 analytical methods | hypotheses; statistical measures [verify] |
| 3 Data | 5 data sources, 6 participants, 7 data preparation, 8 outcome, 9 predictors, 11 missing data [verify] | data sources, eligibility, reference standard, missing data [verify] |
| 4 Validation design | 10 sample size, 16 training vs evaluation [verify]; 12 | 20 partitions disjoint by patient; partition sizes [verify] |
| 5 Models | 12, 13 class imbalance; 22 model specification [verify] | model description, initialisation, training details [verify] |
| 6 Controls | 12 | robustness / sensitivity analysis [verify] |
| 7 Metrics, CIs | 12; 23 performance with CIs [verify] | metrics, CIs [verify] |
| 8 Subgroups | 14 fairness [verify] | subgroup and failure analysis [verify] |
| 9 Falsification, null results | 25 interpretation [verify] | interpretation [verify] |
| 10 Deviations | 18c protocol, 18d registration | protocol, registration [verify] |
| 3 (mBRSET), 11 | 26 limitations [verify] | external testing; limitations [verify] |
| (paper) code release | 18f code [verify] | code availability [verify]; also a DUA requirement for code tied to a publication (research report) |
| (paper) ethics | 17 ethical approval [verify] (D15) | – |

**Limitations (known now).**

- One dataset. Phase 2 re-uses the data that generated the phase-1 hypotheses; only mBRSET would be independent, and external validation is best done by independent investigators ([Collins et al., BMJ 2024](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10772854/fullTextXML)).
- The plan's author has seen the phase-1 results; there is no second statistician who has not (D14).
- Four metadata variables only; `comorbidities` is excluded by design. The claim is about these routinely recorded fields, not about all clinical information.
- Image-level analysis with patient clustering; eye- and patient-level decisions are not analysed.
- Fixed hyperparameters (zero tuning): a tuned fusion model might do better. The same holds for every arm, which is the point.
- The RETFound arm, if frozen, is evaluated at its native resolution [verify], so backbone and resolution are confounded.
- No quality-based exclusion (D11): ungradable images, if any, stay in.
- The prior-work comparison rests on abstracts so far (section 1, [verify]).
- Compute figures are estimates from README estimates, not measurements (section 4).

## 12. Decisions for the PI

Each item is a question with the Methodologist's recommendation. Every open choice in this plan points here.

| ID | Question | Recommendation |
|---|---|---|
| D1 | Equivalence margin δ for H1? | **δ = 0.02 AUROC** as the decision margin; report δ = 0.01 alongside (section 2 rationale). |
| D2 | Validation design: how many splits and seeds? | **5 × 5-fold patient-level CV (25 fits) for both diabetes runs, 1 × 5 (5 fits) for the full cohort; one training seed per fit, shared across arms.** |
| D3 | How long to train, now that early stopping goes? | **Fixed *E* epochs, final checkpoint, same *E* for all arms**; *E* = median best epoch per cohort from the phase-1 console logs (please send one integer per cohort if the logs exist), else *E* = 10. Please also send the measured time per epoch, so section 4 can be updated. |
| D4 | Which additional fusion design? | **FiLM at an intermediate stage** (over gated or attention fusion, or cross-attention): a different mechanism from concatenation, cheap, and starts from the image-only network. |
| D5 | Which stronger backbone? | **RETFound, frozen, linear probe**, provided its pretraining data excludes BRSET/mBRSET and its license allows the use. Keep EfficientNet-B0 as the H1 backbone; RETFound is H3 (not co-primary). |
| D6 | Recalibration before calibration metrics? | **Logistic recalibration (slope + intercept) on val_b for every model as primary; temperature scaling also reported**, because temperature alone cannot undo the class-weighting shift. |
| D7 | Include mBRSET as external test? | **Yes, as secondary, if you obtain mBRSET access before the first phase-2 run** and confirm its metadata fields; otherwise it stays a stated limitation. |
| D8 | Full scope for `diabetes_icdr1`? | **Yes, 25 fits with image only, concat and FiLM**; it is the first thing to cut if compute is short (D13). |
| D9 | Where to run the trained shuffled-metadata control (C2a)? | **`diabetes_icdr2` and `all_icdr2`**; test-time permutation (C2b) everywhere. |
| D10 | How to timestamp the plan? | **Git tag `sap-phase2-v1` plus an embargoed OSF registration of this file** [verify: OSF embargo option] before the first phase-2 run. The file holds no data. |
| D11 | Exclude images by quality? | **No** (keeps phase-1 comparability; the extra `quality` column stays unread). State as a limitation. |
| D12 | Metadata set for the full-cohort fusion comparison (H2a)? | **M0 (phase-1 set) for H2a**, with M1 and M2 as control C4, so the proxy effect is shown rather than hidden. |
| D13 | Compute budget? | **Approve ≈ 45–95 GPU-h at *E* = 10 on the RTX 3060** (estimate). If too much, cut in the order given in section 4. |
| D14 | Independent check of the plan? | **Reviewer ML (methodology, PROBAST+AI) and the Citation & Reporting Checker review this plan before your approval**; note in the paper that no statistician blind to phase 1 was available. |
| D15 | Ethics determination? | **Record your institution's decision (IRB or non-human-subjects) for this secondary use of restricted data before submission**; it is not an analysis choice but TRIPOD+AI asks for it. |
