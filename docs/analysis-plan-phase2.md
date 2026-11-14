# Phase-2 protocol and statistical analysis plan (SAP)

Version 0.2 (draft), 2026-11-15. Status: **awaiting PI approval**. Nothing in phase 2 runs on real data until the PI approves this file (section 10). v0.2 addresses review round 1 (Reviewer ML and the Citation & Reporting Checker); it is a pre-freeze version change, not a deviation.

Purpose: fix every phase-2 analysis choice before any phase-2 result exists, so that the claims of a TMLR submission rest on pre-specified evidence. TMLR asks for claims supported by accurate, convincing evidence and for some audience interest; novelty is not required ([TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)).

Honesty note: the author of this plan has read all phase-1 results (`reports/`, README "Results"). The Edinburgh CTU SAP SOP says a SAP "should not be written by anyone with unblinded access to the data" (§4.6.1, [ECTU SOP ST_04 v7.0](https://edwebcontent.ed.ac.uk/sites/default/files/atoms/files/ectu_sop_st_04_statistical_analysis_plans_v7.0.pdf)); this plan departs from that and says so (D14). The plan is pre-specified relative to phase-2 results only. Phase 2 re-analyses the same BRSET v1.0.2 data, so it is a stricter re-test, not an independent replication. Only the optional mBRSET analysis (section 3) uses other data. Open choices are marked **(D*n*)** and listed in section 12.

Phase-1 figures below come from `reports/{diabetes_icdr2,diabetes_icdr1,all_icdr2}/results.md`, `metrics.json` and `schema_report.json`. Anything else is labelled as an estimate with its assumption, or tagged [verify] with the reason it is still open.

## 1. Research question, primary claim and estimand

**Question.** In BRSET v1.0.2, does adding four routinely recorded clinical fields (age, sex, diabetes duration, insulin use) to a fundus-photo model raise detection of referable diabetic retinopathy (ICDR ≥ 2) over the same image model alone, and can a gain of a stated size be excluded?

**Why it is worth a paper.** Phase 1 found that the image carries almost all the signal (metadata LR 0.20–0.26 AUROC below image only in every run) and no convincing fusion gain (mean ΔAUROC −0.022 to +0.012). Four preprints fuse BRSET images with metadata: InSight ([arXiv 2507.12669](https://arxiv.org/abs/2507.12669)), Chanda et al. ([arXiv 2611.09309](https://arxiv.org/abs/2611.09309)), DF-DM ([arXiv 2404.12278](https://arxiv.org/abs/2404.12278); BRSET is named in its full text, not its abstract) and Samanta et al. ([arXiv 2512.19663](https://arxiv.org/abs/2512.19663)). A keyword search of their full texts by the Citation Checker found: Chanda et al. and Samanta et al. split by patient; DF-DM and InSight do not state patient-level splitting; none mentions an equivalence or non-inferiority margin, and no confidence intervals were found. Chanda et al. report a near-null overall fusion gain on BRSET while using comorbidities, which this plan excludes; InSight and Samanta et al. use diabetes status as an input [verify on full read: the four papers have been keyword-searched, not read in full; for Samanta et al., whether label-derived text is used at test time is still open]. A pre-specified, controlled answer with stated uncertainty is the audience-interest case, whatever the result.

**Primary claim (falsifiable).** On the primary cohort (diabetes = yes, target ICDR ≥ 2), with EfficientNet-B0, an image-level AUROC gain of δ or more over image only is excluded for each of the three fusion designs: late fusion, intermediate concatenation fusion and FiLM fusion (section 5). δ is a PI decision (D1); the claim says nothing about gains smaller than δ.

**Estimand.**

| Attribute | Definition |
|---|---|
| Population | Images of patients in the BRSET v1.0.2 diabetes cohort with a non-missing ICDR grade (section 3). Internal population only; mBRSET is a separate, descriptive estimand. |
| Variable | Reference-standard label `DR_ICDR ≥ 2` per image (secondary: `≥ 1`). |
| Comparison | Fusion design *d* vs image only: same backbone, recipe, partition and training seed. |
| Summary measure | Δ*d* = AUROC(*d*) − AUROC(image only), absolute AUROC scale, image-level, patients as clusters, computed on raw model scores. |
| Two targets of inference | (a) conditional: the mean Δ of the 5R fitted models on new patients from the same population; (b) unconditional: the expected Δ of the training procedure over training sets of this size. The primary claim needs both (section 7, D16). |
| Missing predictors | Handled inside the procedure (median imputation + missing indicators fitted on the training part); never a reason to drop images. |

Secondary estimands use the same structure per cohort, backbone, target and metric (section 2).

## 2. Hypotheses, margin and decision rule

**Margin δ (D1).** Proposed δ = 0.02 AUROC; alternative δ = 0.01. No clinical justification has been given yet. The numbers below describe what each option means and what it permits; they do not show that a gain below δ is unimportant.

| | δ = 0.01 | δ = 0.02 |
|---|---|---|
| 1 − AUROC at the phase-1 image-only AUROC 0.968 (`diabetes_icdr2`) | 0.032 → 0.022, a 31% reduction | 0.032 → 0.012, a 62.5% reduction |
| Claim permitted if the rule is met | "Under this procedure, an AUROC gain of 0.01 or more from adding these four fields is excluded." | "Under this procedure, an AUROC gain of 0.02 or more from adding these four fields is excluded; smaller gains are not excluded." |
| Feasibility (estimate, section 4) | The binding interval's expected half-width is about 0.014, so the rule can be met only if the observed Δ is about −0.004 or lower. In practice: inconclusive unless fusion is worse. | Can be met if the observed Δ is about +0.006 or lower. |

The arithmetic is pairwise ranking error, not a clinical effect estimate. Feasibility is a precision statement, not an importance statement.

**Primary hypothesis H1 (one-sided bound on benefit).** For each fusion design *d* ∈ {late, concat, FiLM}, EfficientNet-B0, diabetes cohort, ICDR ≥ 2:

- H0*d*: Δ*d* ≥ +δ. H1*d*: Δ*d* < +δ.
- **Decision rule (D16):** H1*d* is supported when the upper limit of **both** 95% intervals of section 7 is below +δ: (a) the conditional paired patient bootstrap and (b) the corrected repeated-CV t-interval. Each is a one-sided test at α = 0.025.
- **Primary claim** only if H1*d* holds for all three designs. This is an intersection-union test: each component at level α gives a global test at level α, so no adjustment is needed ([Berger RL, Technometrics 1982;24(4):295–300](https://doi.org/10.1080/00401706.1982.10487790) [verify: full text not reached; the property is confirmed by secondary sources]). The level holds only if the component intervals have their stated coverage, hence the simulation requirement in section 7.

**Three states per contrast.** Every fusion-vs-image contrast (H1, H2a, H2b, H3) gets exactly one of:

| State | Rule (both interval methods must agree) | Wording |
|---|---|---|
| Gain of δ or more shown | lower limit ≥ +δ, and the Holm-adjusted test of Δ ≤ δ rejects (section 7) | "fusion raises AUROC by at least δ" |
| Gain of δ or more excluded | upper limit < +δ | "a gain of δ or more is excluded under this procedure" |
| Inconclusive | neither | "inconclusive: a gain of δ is neither shown nor excluded" |

Two further attributes are reported for every contrast, separately from the state (not as competing labels):

- *Direction:* "higher than image only" or "lower than image only" when the Holm-adjusted one-sided test (section 7) rejects under both methods; otherwise "direction not established".
- *Equivalence (H4):* "within ±δ" when both limits of both intervals lie inside (−δ, +δ); otherwise "equivalence not established".

**Secondary hypotheses** (none is confirmatory; section 7 covers multiplicity):

| ID | Contrast | States |
|---|---|---|
| H2a | H1 contrasts on the full cohort (`all_icdr2`), metadata set M0 (D12) | three states as above |
| H2b | H1 contrasts for ICDR ≥ 1, diabetes cohort | three states |
| H3 | Frozen foundation-model probe (RETFound, D5): late and concat fusion vs RETFound image only, primary cohort. This is a different representation and training regime, not necessarily a stronger baseline; it is reported as such whatever its AUROC. | three states |
| H4 | Equivalence within ±δ for each H1 design | "within ±δ" / "not established" |
| H5 | Calibration (full cohort): ΔBrier = Brier(late fusion, recalibrated) − Brier(C1 image-logit LR, recalibrated); negative favours late fusion. Also reported: the same contrast with uncalibrated predictions, and ΔECE. | "late fusion calibrates better than recalibrated image only" if the upper limit < 0 under both methods; otherwise "inconclusive". No bounded state, because no Brier margin is justified (D18). Estimation only: no claim about why. |
| H6 | Incremental contribution of the whole duration/insulin feature groups (values + missing indicators) on the full cohort: AUROC(M0) − AUROC(M1), metadata LR and late fusion (section 6, C4) | "contribution shown" if the lower limit > 0 under both methods; otherwise "inconclusive". The aggregate cross-table shows association with diabetes status only, not a mechanism. Optional indicator-specific contrasts: D12. |
| H7 | Shuffled-metadata negative control: concat fusion trained and tested with shuffled metadata (C2a) − image only | "difference shown" (an interval excludes 0 under both methods), "within ±δ", or "inconclusive" |
| H8 | Concat fusion (real metadata) − concat fusion (shuffled metadata) | estimation only, intervals reported |

## 3. Data

**Source.** BRSET v1.0.2 (Nakayama LF, Goncalves M, Zago Ribeiro L, et al. A Brazilian Multilabel Ophthalmological Dataset (BRSET), version 1.0.2. PhysioNet, 2026. [doi:10.13026/mysn-8b26](https://doi.org/10.13026/mysn-8b26); [project page](https://physionet.org/content/brazilian-ophthalmological/1.0.2/)). The paper also cites the original publication (Nakayama LF et al., PLOS Digit Health 2024;3(7):e0000454, [doi:10.1371/journal.pdig.0000454](https://doi.org/10.1371/journal.pdig.0000454)) and the PhysioNet standard citation as shown on the project page (Pollard T et al., Nature Health 2026;1(8):792–795, [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z)). The v1.0.0 DOI 10.13026/xcxw-8198 is not the version used. Per the project page, images come from three São Paulo centres, 2010–2020, and the dataset's own ethics approval is UNIFESP IRB CAAE 33842220.7.0000.5505 with consent waived.

**Access.** PhysioNet Credentialed Health Data License 1.5.0 ([DUA 1.5.0](https://physionet.org/about/licenses/physionet-credentialed-health-data-license-150/)). Only the PI (the credentialed owner) holds and processes the data; only aggregate outputs enter the repo (README "Data rules"). Project rule, stricter than the PhysioNet guidance ([PhysioNet LLM guidance, 24 Sep 2025](https://physionet.org/news/post/llm-responsible-use/), which allows zero-retention services under conditions): no online service ever receives data.

**Cohorts and targets** (unchanged from phase 1; sizes are sums of the four split rows in `results.md`):

| Run | Cohort | Target | Patients | Images | Role |
|---|---|---|---|---|---|
| `diabetes_icdr2` | diabetes = yes | ICDR ≥ 2 | 1,346 | 2,579 | primary (H1) |
| `diabetes_icdr1` | diabetes = yes | ICDR ≥ 1 | 1,346 | 2,579 | secondary (H2b) |
| `all_icdr2` | everyone | ICDR ≥ 2 | 8,524 | 16,266 | secondary (H2a, H5, H6) |

**Inclusion.** Every image with a non-missing `DR_ICDR`; for the diabetes cohort, `diabetes` = yes. A patient enters a fold if they have at least one eligible image.

**Exclusion.** Images that cannot be decoded (`images.n_unreadable`; 0 in v1.0.2 per `schema_report.json`). No exclusion by image quality (D11). `comorbidities`, `nationality`, `patient_id`, `image_id` never reach a feature path; `camera` is used for subgroups only; `exam_eye` is not used.

**Predictors.** `patient_age`, `patient_sex`, `diabetes_time`, `insulin_use`, each with a missing indicator; median imputation and standardisation fitted on the training part of each fit only. Metadata sets M0–M4 are defined in section 6 (C4).

**Within-patient metadata.** Metadata are stored per image. Where a permutation needs one tuple per patient (section 6), the tuple of the patient's first image in `image_id` order is used for all their images. Before the first run, the schema stage reports (aggregate only) how many patients have images that disagree on any of the four fields.

**Reference standard.** Per the project page and the PLOS paper, every image was labelled by a single retinal specialist ophthalmologist under criteria set by the dataset authors (ICDR and SDRG scales); no grader-agreement statistics are published. Phase 2 does not regrade. This is a limitation (section 11).

**Known v1.0.2 quirks** (handled by the phase-1 pipeline; `--stage schema` must reproduce these counts before a phase-2 run, and any difference is logged in section 10):

| Quirk | Handling |
|---|---|
| Headers `diabetes_time_y`, `insulin`, `drusen` differ from the documented names (observed in this repo's `schema_report.json`; the PhysioNet release notes mention the `insulin` and `drusen` renames, not `diabetes_time_y`) | `schema.rename` maps them to `diabetes_time`, `insulin_use`, `drusens` |
| Extra column `quality` (34 columns, 33 documented) | listed by name only, never read |
| Decimal commas in `diabetes_time` (e.g. `0,5`) | parsed as numbers |
| 3 non-numeric `diabetes_time` values | treated as missing |
| Missing image files / unreadable images | 0 / 0 in v1.0.2 |

Missingness for context (all 16,266 rows, `schema_report.json`): `patient_age` 5,446 missing, `diabetes_time` 14,356, `insulin_use` 14,552. Cameras: column values `Canon CR` and `NIKON NF5050` in tables; device names in the paper text: Canon CR-2 and Nikon NF505.

**Optional external test: mBRSET** (D7). mBRSET v1.0 (Nakayama LF, Zago Ribeiro L, Restrepo D, et al. mBRSET, a Mobile Brazilian Retinal Dataset, version 1.0. PhysioNet, 2024. [doi:10.13026/qxpd-1y65](https://doi.org/10.13026/qxpd-1y65); [project page](https://physionet.org/content/mbrset/1.0/)). It needs the PI's own credentialed access under the same DUA. The public page describes 1,291 patients and 5,164 images, all with diabetes, from a handheld smartphone camera (Phelcom Eyer), macula- or disc-centred, graded by two retina specialists with adjudication by a third; metadata came from interviews (BRSET: records). Everything below is locked now, before any mBRSET data is seen:

| Item | Locked choice |
|---|---|
| Cohort / target | all mBRSET images with a non-missing `final_icdr`; target `final_icdr ≥ 2`; compared with the `diabetes_icdr2` models |
| Harmonisation | `age` → `patient_age`; `sex` 0 = female, 1 = male → the pipeline's female indicator (BRSET codes 1 = male, 2 = female); `dm_time` (years) → `diabetes_time`; `insulin` 0/1 → `insulin_use` [verify: field names and codes are from the public page; the PI confirms them against the actual file before any evaluation, and a mismatch is fixed and logged before results are seen] |
| Missing fields | a field absent or unparseable for an image is set to missing (indicator = 1), as in BRSET |
| Exclusions | none by quality (`final_quality` unread), consistent with D11; images that cannot be decoded are excluded and counted |
| Image handling | the same resize/crop as BRSET (512 px for B0; RETFound preprocessing for H3); centring differences are a stated limitation, no centring subgroup |
| Participant overlap | the two datasets use separate ID spaces, so overlap cannot be checked from IDs; the PI records what the two project pages say about sites and collection periods; overlap is stated as not excluded unless the documentation rules it out |
| Estimand | for each of the 25 `diabetes_icdr2` fits, AUROC and Δ on all mBRSET images, using that fit's BRSET-fitted recalibration and threshold (nothing refitted on mBRSET); point estimate = mean over fits |
| Inference | paired patient-level bootstrap over mBRSET patients (B = 2,000, seed 0), conditional on the 25 fits; the SD of the 25 per-fit Δ is reported alongside. The corrected t-interval is not used, because the test set is shared by all fits. Estimation only: no confirmatory claim. |
| Other outputs | calibration-in-the-large and slope; sensitivity and specificity at the BRSET threshold |

## 4. Validation design

**Repeated patient-level stratified cross-validation** replaces the single split (D2):

| Run | Repeats × folds | Fits (J) | Split seeds | Training seed per fit |
|---|---|---|---|---|
| `diabetes_icdr2` | 5 × 5 | 25 | 1–5 | 10·r + k (repeat r, fold k), shared by every arm of that fit |
| `diabetes_icdr1` | 5 × 5 (D8) | 25 | 1–5 | as above |
| `all_icdr2` | 1 × 5 | 5 | 1 | as above |

The full cohort gets one repeat because its test folds are already large (about 1,700 patients) and its networks cost about 6× more per fit. Each fit changes partition and seed together, so seed and partition variability are not separated; claims are about the average procedure over this fixed schedule. An optional crossed seed block (D17) estimates seed variability separately: training seeds 101 and 102 on all five folds of repeat 1 of `diabetes_icdr2`, for image only, concat and FiLM, fixed now and not chosen from results. It is descriptive and does not enter the H1 intervals.

**Partition within each fit** (all by `patient_id`, stratified on the patient-level target, i.e. positive if any image is positive):

| Part | Share of patients | Used for |
|---|---|---|
| test | 20% (one fold) | evaluated once, after everything in the fit is locked |
| train | 60% | network training; imputer and scaler; RETFound image and concat probes |
| val_a | 10% | second-stage fits: late-fusion LR (B0 and RETFound), image-logit LR (C1) |
| val_b | 10% | recalibration of every model and the decision threshold (Youden) of every model |

Every patient is in a test fold exactly once per repeat, so each repeat evaluates on all 1,346 diabetes patients instead of 202. No network, probe or second-stage LR sees val_b. Recalibration and threshold selection share val_b; this is acceptable because the recalibration map is strictly increasing (section 6, C5), so the available threshold decisions are unchanged, and the whole calibrated decision rule (model, recalibration, threshold) is evaluated on test patients.

**Replacing the noisy early stopping on val_a** (D3). Phase 1 stopped on val_a AUROC with 101 patients, where validation AUROC moved by several points between epochs. Phase 2 removes early stopping: every network trains for a fixed number of epochs *E* with the phase-1 optimizer and learning rate, and the final checkpoint is used. The same *E* applies to every arm within a cohort. Test folds are not inspected between fits, and scope is not changed on the basis of any fit's results.

**Expected precision** (estimate; TRIPOD+AI sample-size item 10). Phase-1 per-seed 95% CI half-widths for Δ (intermediate fusion) averaged 0.013 for ICDR ≥ 2 and 0.023 for ICDR ≥ 1 on 202 test patients, and 0.014 on the full cohort's 1,279. Assumptions: those half-widths scale with 1/√(test patients); a fit's Δ varies by the test-fold sampling term plus the phase-1 seed SD of Δ (0.009, 0.019, 0.005); training on 60% instead of 70% changes little. These assumptions have not been checked, which is one reason for the simulation in section 7.

| Run | (a) bootstrap half-width | (b) corrected t half-width (binding) |
|---|---|---|
| `diabetes_icdr2` | ≈ 0.005 | ≈ 0.014 |
| `diabetes_icdr1` | ≈ 0.009 | ≈ 0.027 |
| `all_icdr2` | ≈ 0.005 | ≈ 0.016 |

More repeats barely narrow interval (b): its variance has a floor of (n_test/n_train)·S² that does not shrink with J. Three repeats instead of five would widen it by roughly 8% (estimate) and save about 40% of the diabetes-cohort compute (D2).

**Compute estimate (GPU-hours, single RTX 3060 6 GB).** Phase-1 reference: README estimates (rough, not measured) 2–5 h per diabetes run of 6 networks and about 3× that for the full cohort. Assuming those estimates assume every network runs the 20-epoch cap, they imply 0.97 (diabetes) and 0.46 (full) GPU-minutes per 1,000 training image-epochs; we use 0.46–0.98 for both cohorts and apply the same rate to inference images (conservative). A network costs (*E* + 1) × training images (the +1 covers final predictions and the first-epoch cache build); FiLM is assumed to cost the same as B0 (unmeasured). Training images per fit: about 1,547 (diabetes) and 9,760 (full); test images per fit about 516 and 3,253. Phase-1 epoch counts were printed to the console only and are not in `reports/`, so these figures should be replaced by measured epoch times (D3, D13). A throughput-only benchmark after the freeze may update the cost figures; it may not change scope or select models.

| Block | What | GPU-h, *E* = 10 | GPU-h, *E* = 20 |
|---|---|---|---|
| Training: `diabetes_icdr2` | 25 fits × 4 networks (image only, concat, FiLM, C2a shuffled) | 13–28 | 25–53 |
| Training: `diabetes_icdr1` | 25 fits × 3 (image only, concat, FiLM) | 10–21 | 19–40 |
| Training: `all_icdr2` | 5 fits × 5 (the four above + concat on M1) | 21–44 | 39–84 |
| RETFound embedding extraction | 1 pass over 16,266 images (assumption: ≥ 2.5 images/s) | ≤ 2 | ≤ 2 |
| Permutation inference (C2b, C3) | FiLM only: 30 test passes per fit (10 + 4 groups × 5) over the last two stages and head, assumed to cost a full forward pass; concat and RETFound permute from cached embeddings (negligible) | 10–21 | 10–21 |
| Crossed seed block (D17, optional) | 30 networks | 4–8 | 8–16 |
| **Total, without mBRSET** | | **≈ 59–123** | **≈ 102–215** |
| mBRSET (D7, optional) | 75 B0 networks × 5,164 images, plus RETFound extraction (≈ 0.6 h) | 4–7 | 4–7 |

LR models, recalibration, the bootstraps and the section-7 simulation run on the CPU. At *E* = 10 the total is roughly 2.5–5 days of continuous GPU time. If it is too much, cut in this order and record the chosen scope in D13 before the first run (a cut after that is a deviation): the crossed seed block; `diabetes_icdr1` to 1 × 5 fits; the full-cohort M1 network (keep the LR version of C4); `diabetes_icdr2` to 3 × 5 fits.

## 5. Models

All B0 arms share data, partitions, training seed per fit, preprocessing, augmentation (phase 1: flip, ±10° rotation, colour jitter), 512 px input, class-weighted BCE, AdamW (lr 3e-4, weight decay 1e-4), batch 16, AMP and *E* epochs. EfficientNet ([Tan & Le, ICML 2019](https://arxiv.org/abs/1905.11946)) is used through torchvision's `efficientnet_b0` with ImageNet weights, as in phase 1.

| # | Model | Status | Where fitted |
|---|---|---|---|
| 1 | Metadata LR | phase 1 | train |
| 2 | Image only, EfficientNet-B0 | phase 1 | train; reference arm for every B0 Δ |
| 3 | Late fusion | phase 1 | LR on [image logit of #2, metadata], val_a |
| 4 | Intermediate (concat) fusion | phase 1 | end to end on train |
| 5 | FiLM fusion | **new** (D4) | end to end on train |
| 6 | RETFound image-only probe, frozen | **new** (D5) | LR on the frozen embedding, train |
| 7 | RETFound late fusion | new | LR on [logit of #6, metadata], val_a |
| 8 | RETFound concat probe | new | LR on [frozen embedding ⊕ metadata features], train |

**FiLM (#5), frozen specification.** FiLM conditioning ([Perez et al., AAAI 2018](https://doi.org/10.1609/aaai.v32i1.11671)) on the output of torchvision `efficientnet_b0` `features[6]` (C channels, C read from the model), before the last two stages (`features[7]`, `features[8]`). Metadata MLP: Linear(8, 32) → ReLU → Linear(32, 32) → ReLU, the same as concat fusion, then Linear(32, 2C) giving (Δγ, β); the feature map becomes (1 + Δγ) ⊙ F + β per channel. That last Linear layer is initialised to zero, so training starts from the image-only network. Head: Dropout(0.2) → Linear(1280, 1), the same as image only. FiLM is not applied to the pooled vector, because an affine change before global average pooling equals an affine change after it, which would make it another late fusion. Alternatives are in D4.

**RETFound (#6–8), frozen specification.** Weights: `RETFound_mae_natureCFP` from the RETFound repository ([Zhou et al., Nature 2023;622:156–163](https://doi.org/10.1038/s41586-023-06555-x); [code](https://github.com/rmaphoh/RETFound_MAE)). Its colour-fundus pretraining set (904,170 images: MEH-MIDAS and Kaggle EyePACS, per the Nature Methods) contains no BRSET or mBRSET images. ViT-large encoder (24 blocks, 1,024-dimensional embedding). Preprocessing and embedding extraction follow the repository's code at 224 px; the exact transform and pooling are recorded in D5 when the artifact is downloaded, before the first run. Embeddings are extracted once per image without augmentation. Probe settings: standardisation fitted on train, then the phase-1 LR (L2, sklearn defaults); late fusion uses the phase-1 late-fusion LR on val_a. The repository code is CC BY-NC 4.0 (non-commercial research use) [verify: the gated HuggingFace weight terms are not shown publicly; the PI checks them at access]. No FiLM arm: the frozen backbone has no trainable intermediate stage.

**Other backbone options** (D5):

| Option | Cost on 6 GB GPU | For | Against |
|---|---|---|---|
| RETFound MAE (natureCFP), frozen probe (**recommended**) | one embedding pass, then CPU | retina-specific; cheap enough for all 25 fits; pretraining corpus documented and BRSET-free | 224 px frozen features vs 512 px fine-tuned; no FiLM arm |
| RETFound, fine-tuned | very high (ViT-L, about 300M parameters) | strongest image arm | memory and compute risk; more tuning pressure |
| Retina-pretrained DINOv2 weights from the RETFound repository (`RETFound_dinov2_meh`, `RETFound_dinov2_shanghai`), frozen | similar to RETFound frozen | newer pretraining method | [verify: pretraining corpus not checked for BRSET/mBRSET] |
| General DINOv2 ([Oquab et al.](https://arxiv.org/abs/2304.07193)), frozen | similar | general-purpose foundation model | not retina-specific |
| Larger ImageNet CNN fine-tuned (EfficientNet-B3, or ConvNeXt-T, [Liu et al., CVPR 2022](https://arxiv.org/abs/2201.03545)) | roughly 2–4× B0 (estimate) | same recipe as phase 1 | not domain-specific; doubles the main cost |

Every weight runs locally only.

**Tuning budget: zero, equal for every arm.** No hyperparameter search in phase 2. B0 arms use the phase-1 settings; FiLM and concat share the metadata MLP; RETFound probes use the phase-1 LR settings. Any later tuning is a deviation (section 10), must give every arm the same number of configurations chosen on val_a only, and cannot turn a result into a confirmatory one.

## 6. Controls and ablations

Permutations always move a whole patient: the patient's metadata tuple (all feature values and missing indicators together, section 3) is reassigned to another patient of the same part, and all their images receive it.

| ID | Control | Question | How | Cohorts |
|---|---|---|---|---|
| C1 | Image-logit LR | Is late fusion's calibration a metadata effect or a second-stage LR effect? (H5) | LR on [image logit] alone, fitted on val_a with the slope constrained positive (C5 procedure, unpenalised); its AUROC then equals #2's. If the slope hits its lower bound, this is reported. | all |
| C2a | Shuffled-metadata negative control, trained | Does the concat architecture differ from image only when its metadata carries no patient information? (H7, H8) | concat fusion trained and evaluated with one patient-level permutation per part (seed 1000 + training seed), fixed across epochs. Results are conditional on that one shuffle; this is a negative control, not a clean isolation of architecture. | `diabetes_icdr2`, `all_icdr2` (D9) |
| C2b | Test-time permutation | How much does each trained fusion model use metadata? | 10 permutations of test patients (seeds 0–9), mean ΔAUROC vs unpermuted | all fusion arms, all runs |
| C3 | Per-feature ablation | Which feature group carries the metadata signal? | LR models (#1, #3, #7, #8): refit without each group (age, sex, diabetes_time, insulin, each with its indicator). Networks (#4, #5): test-time permutation of one group, 5 permutations per group (seeds 0–4) | all |
| C4 | Metadata sets on the full cohort | Incremental value of the duration/insulin groups (H6) | metadata LR (#1) and late fusion (#3) for M0, M1, M2 (and M3, M4 if D12 = yes); one concat network on M1. Aggregate cross-table of diabetes status × `diabetes_time` missing, with min_cell suppression | `all_icdr2` |
| C5 | Recalibration of every model | Fair calibration comparison | below | all |

**Metadata sets (C4).** Every set keeps age and sex with their missing indicators, coded as in phase 1.

| Set | Contents | Role |
|---|---|---|
| M0 | age, sex, diabetes_time, insulin_use + 4 indicators (phase 1) | H2a metadata (D12) |
| M1 | age, sex + 2 indicators | H6 reference |
| M2 | M1 + explicit `diabetes` status | context: what the explicit status gives |
| M3 (optional) | M1 + the `diabetes_time` and `insulin_use` missing indicators, no values | indicators alone vs M1 (D12) |
| M4 (optional) | M2 + the same two indicators | indicators beyond explicit diabetes status: M4 vs M2 (D12) |

H6 (M0 vs M1) measures the whole feature groups, so a drop cannot be attributed to the indicators alone. M3 and M4 contain no imputed values, so imputation cannot leak missingness there. In M0, a median-imputed value can still reveal missingness; that residual limitation is stated.

**C5: recalibration, frozen specification (D6).**

- *Raw score* s: the network logit (before the sigmoid); for LR models, the fitted log-odds (decision function).
- *Primary: logistic recalibration*, p = σ(a + b·s) with b > 0. It is fitted on val_b by unpenalised maximum likelihood (image-level binary cross-entropy) with L-BFGS-B, b bounded to [1e-3, 1e3], a unbounded, starting at a = 0, b = 1.
- *Also reported: temperature scaling*, p = σ(s / T) with T in [1e-3, 1e3]; same objective and optimizer, start T = 1. It is a one-parameter variant of Platt scaling ([Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html)); logistic recalibration follows Platt (Platt JC, in *Advances in Large Margin Classifiers*, MIT Press [verify: checked through secondary records only; the year is given as 1999 or 2000]). Temperature alone cannot remove the constant logit shift that class-weighted BCE introduces, which is why logistic recalibration is primary.
- *Deterministic fallback:* if val_b has one class, the optimizer does not converge, or b ends at its lower bound, refit the intercept a alone with b = 1; if that fails, use the identity (a = 0, b = 1). The same applies to T (fallback T = 1). Fallback counts are reported per model.
- *Which predictions are used where (frozen):* discrimination (AUROC, AUPRC, every Δ) uses raw scores. Calibration metrics, sensitivity, specificity and thresholds use recalibrated predictions. Uncalibrated Brier and ECE are reported for transparency. Because b > 0 and T > 0, recalibration never changes AUROC or the ordering of threshold choices.
- *Late fusion* keeps the phase-1 multi-input LR (standardised, L2, sklearn defaults) on val_a; monotonicity does not apply to it, and its log-odds are then recalibrated on val_b like every other model.

## 7. Metrics, confidence intervals and multiplicity

**Primary metric.** AUROC, image-level, per test fold, on raw scores.

**Secondary metrics.** AUPRC; sensitivity and specificity at the Youden threshold chosen on val_b; Brier score; ECE (15 bins, as phase 1); calibration-in-the-large and calibration slope with a smoothed calibration plot ([Collins et al., BMJ 2024;384:e074819](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854/), part 1); uncalibrated Brier and ECE.

**Point estimate.** For fit (r, k): Δ*rk* = AUROC(*d*) − AUROC(image only) on test fold (r, k). Δ̂ = the mean of the J = 5R values.

**Inference: two pre-specified intervals; the primary claim needs both (D16).**

(a) *Conditional paired patient bootstrap.* Target: the mean Δ of these J fitted models on new patients from the same population, conditional on the fits. B = 2,000 patient-level resamples (seed 0), drawn once from the whole cohort and applied to every fold of every repeat, so arms and repeats stay paired; a patient drawn m times enters their test fold m times in each repeat. Recompute Δ̂ per resample; the interval is the 2.5th and 97.5th percentiles. A resample where any test fold lacks one class is skipped; the count is reported, and if more than 1% are skipped, the interval is flagged. Limit: models are not refitted, so it says nothing about retraining variability.

(b) *Corrected repeated-CV t-interval.* Target: the expected Δ of the training procedure over training sets of this size. With S² the sample variance of the J values Δ*rk*: SE = √((1/J + n_test/n_train) · S²), with n_test/n_train = 0.20/0.60 = 1/3 (network training share; using the 80% non-test share would give 0.25 and a narrower interval, so 1/3 is the more conservative choice). Interval: Δ̂ ± t(0.975, J − 1) · SE (df 24 for the diabetes runs, 4 for the full cohort). This is the Nadeau–Bengio correction for random resampled splits ([Nadeau & Bengio, Machine Learning 2003;52:239–281](https://doi.org/10.1023/A:1024068626366)) in the form usually applied to repeated k-fold CV (Bouckaert & Frank, PAKDD 2004, LNCS 3056 [verify: primary text not checked; attribution from secondary sources]). Limit: it is an approximation, and no universal unbiased estimator of the variance of k-fold CV exists ([Bengio & Grandvalet, JMLR 2004;5:1089–1105](https://www.jmlr.org/papers/v5/grandvalet04a.html)). Its coverage is not established for clustered images, AUROC, or this multi-stage procedure.

Neither interval's coverage can be justified from a primary source for this design. The primary claim therefore requires both, and a coverage simulation must pass before the first phase-2 run.

**Pre-run code task S1: synthetic coverage simulation** (described here; implemented separately, synthetic data only, CPU):

- *Data generator.* Synthetic cohorts the size of the diabetes cohort (1,346 patients) and of a 5-fold full-cohort design. Each patient has 1–2 images with a patient-level latent disease score, so labels and image signals correlate within a patient. Prevalence matches phase 1. The image "score" is a noisy function of the latent score. The four metadata fields have phase-1-like missingness and a tunable association with the label.
- *Procedure.* The full plan logic with cheap learners: 5 × 5 (and 1 × 5) patient-level stratified CV; train/val_a/val_b/test roles; LR "image-only" and "fusion" arms; late-fusion stacking on val_a; C5 recalibration on val_b; intervals (a) and (b).
- *Truth.* The metadata effect is tuned so the procedure's true Δ equals δ (null boundary) or 0. The truth is computed on an independent synthetic population of 200,000 patients, averaged over at least 200 independent training draws (unconditional), and per fit (conditional).
- *Runs.* 1,000 replications per scenario (δ ∈ {0.01, 0.02} × true Δ ∈ {0, δ} × the two designs).
- *Pass criterion.* At the boundary (true Δ = δ), the joint rule (both upper limits < δ) wrongly supports H1 in at most 3.5% of replications (2.5% plus about 2 Monte Carlo SEs). Interval (b)'s coverage of the unconditional truth at true Δ = 0 is reported.
- *If it fails.* Before the first run, the rule is replaced by interval (b) at the level whose simulated error is at most 2.5%, as a new pre-freeze version, or the plan is escalated to the PI.
- *Limit.* LR learners vary less across fits than networks do, so passing S1 is necessary, not sufficient.

The same two intervals are computed for every secondary metric and for differences in Brier and ECE.

**Multiplicity.**

| Family | Handling |
|---|---|
| H1 global claim (3 designs) | intersection-union test, each design at one-sided α = 0.025 under both methods; no adjustment |
| Superiority family F, enumerated now: the 11 fusion-vs-image contrasts in H1 (late, concat, FiLM; `diabetes_icdr2`), H2a (same 3; `all_icdr2`), H2b (same 3; `diabetes_icdr1`) and H3 (RETFound late, concat) | Holm ([Holm, Scand J Stat 1979;6(2):65–70](https://bibbase.org/network/publication/holm-asimplesequentiallyrejectivemultipletestprocedure-1979)) across all 11, whatever their results, separately for three one-sided nulls at α = 0.025: Δ ≤ 0 ("higher" direction), Δ ≥ 0 ("lower" direction), Δ ≤ δ ("gain of δ or more shown"). Per-contrast p = the larger of the two methods' p-values: bootstrap p = (1 + #{replicates on the null side of θ0}) / (B + 1); t p from (Δ̂ − θ0)/SE with J − 1 df. |
| H4–H8, all secondary metrics, controls | both intervals reported unadjusted, labelled secondary, number of comparisons stated; no confirmatory claims |
| Subgroups (section 8) | descriptive only, no tests |

## 8. Subgroups

Variables: sex; age band (< 50, 50–64, ≥ 65); age missing (its own band, as in phase 1); camera (not a model input).

- *Estimate, primary rule (within fold).* For each fit, subgroup AUROC and Δ are computed on that fit's test fold when the subgroup has at least 10 positive and 10 negative images there; eligible folds are averaged with equal weight, and the number of eligible fits is reported.
- *Fallback (pooled, descriptive).* If fewer than half the fits are eligible, the recalibrated test-fold predictions of each repeat are pooled over its 5 folds and AUROC is computed on the pool, then averaged over repeats. This is a different estimand (cross-fitted predictions from different models, compared across folds); it is labelled "pooled, descriptive", and a gap between it and the overall AUROC is not read as evidence of disparity.
- *Uncertainty.* The two section-7 methods restricted to the subgroup: the bootstrap as in (a) (a replicate where an eligible fold-subgroup lacks a class is skipped and counted; more than 5% skipped flags the interval); the corrected t over the eligible fits' Δ (not computed for the pooled fallback).
- *Support and suppression.* Effective patient and positive/negative counts are reported, subject to the existing rules (`eval.min_cell: 10`): a cell with n < 10, or with fewer than 10 positives or negatives, is written as `suppressed`, complementary cells are hidden so a hidden count cannot be recovered by subtraction, and a cell with hidden counts has its metrics hidden. Counts are per repeat (= cohort counts), never summed over repeats.
- *Interpretation.* Exploratory. Phase-1 observations (Nikon 0.956 vs Canon 0.982 and missing age 0.955 on the full cohort; < 50 at 0.855 for ICDR ≥ 1) are re-estimated with intervals, not tested. Camera and age missingness may overlap, so their aggregate cross-table (suppressed as above) is shown.

## 9. What would change the conclusion, and how null or negative results are reported

**Pre-specified readings** (states as defined in section 2; "both methods" throughout):

| Result | Reading |
|---|---|
| Any H1 design in state "gain of δ or more shown" | The phase-1 conclusion is refuted for that design; this becomes the paper's main result. |
| Any H1 design "inconclusive" | The primary claim is not made. The paper reports "inconclusive" with the intervals; it does not say that fusion does not help. |
| All H1 designs "gain of δ or more excluded" | The primary claim is made with the wording of D1, limited to these designs, the four fields, this recipe and BRSET v1.0.2. |
| H3 "inconclusive" | Reported as inconclusive for the frozen probe; not a counterexample. |
| H3 "gain of δ or more shown" | Reported as a gain under the frozen-probe regime; the H1 claim is then explicitly limited to EfficientNet-B0. |
| H7 "difference shown" | The concat fusion's behaviour differs from image only even with shuffled metadata (for this shuffle); H1 concat results are then also read against H8. |
| H7 "inconclusive" | Reported as inconclusive; no architectural conclusion is drawn. |
| C2b permutation Δ near 0 for a fusion model | Its result is described as "this model makes little use of the metadata", not as "the metadata carries no extra signal". |
| H5 "late fusion calibrates better than recalibrated image only" | Reported as a calibration difference after recalibration, without claiming a cause. |
| H5 "inconclusive" | Reported as inconclusive; the phase-1 observation is not called recalibration. |
| H6 "contribution shown" or "inconclusive" | Reported either way; the feature groups' contribution is not attributed to missingness unless the optional M3/M4 contrasts (D12) support it. |

**Reporting rules.**

- Every pre-specified analysis is reported in the paper whatever its result, with point estimate, both intervals, state and attributes, in one main-text table for H1–H3 and a full table in the appendix for the rest. No pre-specified analysis is dropped.
- "No effect" and "no meaningful gain" are never written. The only bounded wording is that of D1.
- Every run, including failed or aborted ones, gets its aggregate report committed and a line in section 10.
- Secondary and post-hoc analyses are labelled as such in text and tables.

## 10. Deviations policy

- **Freeze.** This plan becomes binding when the PI approves it: the approval is recorded below with date and the commit hash of this file, and the commit is tagged `sap-phase2-v1`. A public, timestamped registration is recommended (D10; TRIPOD+AI 18c protocol, 18d registration).
- **Pre-run requirements, after approval and before the first phase-2 run:** S1 passes (section 7); the D5 RETFound transform is recorded; the schema stage reproduces the section-3 counts and reports the within-patient metadata disagreement count; if D7 = yes, the mBRSET harmonisation is confirmed against the file. Changes these steps force are new pre-run versions, logged below.
- **First phase-2 run** = the first execution of any phase-2 training or evaluation on real BRSET data. Before it, only `--stage schema` may run on real data, and phase-2 code is tested on synthetic data only. A real-data smoke run (1 epoch, 128 px) after the freeze is a pipeline check only; its metrics are not used for any decision, and any change after it is a deviation.
- **Any change after the first phase-2 run** (design, metric, margin, model, cohort, exclusion, seed, number of fits, scope cut, or a code change that affects results) is appended to the log below with date, section, what changed, why, and which results had been seen. Deviations are listed in the paper. The approved text is not edited. This follows the Edinburgh CTU SAP SOP ([ECTU SOP ST_04 v7.0](https://edwebcontent.ed.ac.uk/sites/default/files/atoms/files/ectu_sop_st_04_statistical_analysis_plans_v7.0.pdf)): changes before lock get a new SAP version (§4.7.1); changes after lock "should be justified and fully documented" (§4.7.2).

**Approval**

| Role | Name | Date | Commit |
|---|---|---|---|
| PI | | | |

**Deviation and pre-run version log**

| Date | Section | Change | Reason | Results seen at the time |
|---|---|---|---|---|
| – | – | none yet | – | – |

## 11. Reporting map and limitations

Guidelines: TRIPOD+AI ([Collins et al., BMJ 2024;385:e078378](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/), with its correction BMJ 2024;385:q902) for the prediction model; CLAIM 2024 ([Tejani et al., Radiol Artif Intell 2024;6(4):e240300](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/), doi:10.1148/ryai.240300) for the imaging AI parts. PROBAST+AI ([Moons et al., BMJ 2025;388:e082505](https://ora.ox.ac.uk/objects/uuid:8b15c087-459b-43fa-ad03-1f66ed6ba370), doi:10.1136/bmj-2024-082505) is the reviewer's risk-of-bias lens, not a reporting checklist. Item numbers below were checked against both checklists by the Citation & Reporting Checker.

| Plan section | TRIPOD+AI items | CLAIM 2024 items |
|---|---|---|
| 1 Question, estimand | 3a–3c, 4 | 3, 4 |
| 2 Hypotheses, margin | 4, 12e (comparison of models) | 4, 29 |
| 3 Data | 5a, 5b (dates), 6a (setting), 6, 7, 8 (8b assessor), 9 (9a choice of predictors), 11, 18e (data not shareable under the DUA) | 5, 7, 8, 9, 10, 11, 12, 13, 14–18 (reference standard) |
| 3 mBRSET (external) | 16 (differences between development and evaluation data) | 33 |
| 4 Validation design | 10, 12a, 12c | 19, 20, 21 |
| 5 Models | 12b, 12c, 13 (22 in the paper's results) | 22, 23, 24, 25, 26; 27 n/a (no ensembling) |
| 6 Controls | 12c, 12f (recalibration) | 30, 31 |
| 7 Metrics, intervals | 12e, 12f, 15 (output and threshold), 23a | 28, 29, 38 |
| 8 Subgroups | 12d (heterogeneity), 14 (fairness), 23a | 36, 37, 38, 39 |
| 9 Readings, null results | 25, 27c | 40, 41 |
| 10 Deviations, registration | 18c, 18d | 42; 34 n/a (trial registration) |
| 11 Limitations | 26 | 40 |
| Paper only | 17 ethics (D15), 18f code, 19 patient and public involvement (none), 20a/21 flow and numbers, 22 model specification, 24 updating | 43 (software, model, data availability) |

The DUA requires code associated with a publication to be released in an open repository ([DUA 1.5.0](https://physionet.org/about/licenses/physionet-credentialed-health-data-license-150/)).

**Limitations (known now).**

- One dataset. Phase 2 re-uses the data that generated the phase-1 hypotheses; only mBRSET is other data, and its participant overlap with BRSET cannot be checked from IDs. External validation is best done by independent investigators ([Collins et al., BMJ 2024;384:e074819](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854/)).
- Reference standard: a single retinal specialist per image, no published grader agreement.
- The plan's author has seen the phase-1 results (ECTU §4.6.1; D14).
- Interval coverage is approximate and checked only by simulation with simpler learners (section 7).
- Seed and partition variability are not separated in the main design (section 4).
- Four metadata fields only; `comorbidities` is excluded by design. The claim is about these fields, not about clinical information in general.
- Image-level analysis with patient clustering; eye- and patient-level decisions are not analysed.
- Zero tuning: a tuned fusion model might do better; the same holds for every arm.
- The RETFound arm is a frozen 224 px probe, so backbone, resolution and training regime are confounded.
- No quality-based exclusion (D11).
- Prior work is positioned from a keyword search of full texts, not a full read (section 1).
- Compute figures are derived from README estimates, not measurements (section 4).

## 12. Decisions for the PI

Each item is a question with the Methodologist's recommendation. Every open choice in this plan points here.

| ID | Question | Recommendation |
|---|---|---|
| D1 | Margin δ for H1–H3 (0.01 or 0.02)? No clinical justification exists yet. | **0.02, with the wording "an AUROC gain of 0.02 or more is excluded under this procedure; smaller gains are not excluded"**, unless you can justify, from intended use and the burden of collecting these fields, that a smaller gain matters. Then use 0.01 and expect "inconclusive" unless fusion is worse (section 2 table). Either way the paper states that δ was chosen for feasibility, not clinical importance. |
| D2 | Validation design? | **5 × 5-fold patient-level CV (25 fits) for both diabetes runs, 1 × 5 for the full cohort, one training seed per fit shared across arms.** Cheaper option: 3 × 5 for the diabetes runs (interval (b) about 8% wider, about 40% less compute there). |
| D3 | Training length without early stopping? | **Fixed *E*, final checkpoint, same *E* for all arms**; *E* = median best epoch per cohort from the phase-1 console logs (one integer per cohort, if the logs exist), else *E* = 10. Please also send the measured time per epoch. |
| D4 | Additional fusion design? | **FiLM after `features[6]`, as specified in section 5**, rather than gated or attention fusion or cross-attention. |
| D5 | Stronger backbone and its exact artifact? | **RETFound `RETFound_mae_natureCFP`, frozen probe, as H3 (B0 stays the H1 backbone)**; record the repository's transform and pooling and the weight terms at download, before the first run. |
| D6 | Recalibration? | **Constrained logistic recalibration (b > 0) on val_b as primary, temperature scaling also reported, with the section-6 fallback rules.** |
| D7 | Include mBRSET? | **Yes, as descriptive external evaluation, if you obtain access before the first run**, with the section-3 lock and your check of the fields against the file; otherwise a stated limitation. |
| D8 | Full scope for `diabetes_icdr1`? | **Yes, 25 fits with image only, concat and FiLM**; second in the cut order. |
| D9 | Where to run the trained shuffled-metadata control (C2a)? | **`diabetes_icdr2` and `all_icdr2`**; test-time permutation (C2b) everywhere. |
| D10 | How to timestamp the plan? | **Git tag `sap-phase2-v1` plus an OSF registration of this file under embargo** (allowed for up to 4 years; anonymised view-only links suit double-blind review; [OSF Help](https://help.osf.io/article/330-welcome-to-registrations)). The file holds no data. |
| D11 | Exclude images by quality? | **No** (keeps phase-1 comparability; `quality` stays unread). |
| D12 | Full-cohort metadata: set for H2a, and the optional indicator-only controls? | **M0 for H2a; add the optional M3 and M4 LR contrasts** (CPU only), so any attribution to missingness indicators rests on a contrast that isolates them. |
| D13 | Compute budget and scope? | **Approve ≈ 59–123 GPU-h at *E* = 10 without mBRSET (estimate)**; record any cut, in the section-4 order, before the first run. |
| D14 | Independent check of the plan? | **Reviewer ML and the Citation & Reporting Checker review each version before your approval**; the paper states that no statistician blind to phase 1 was available (ECTU §4.6.1). |
| D15 | Ethics determination? | **Record your institution's decision for this secondary use before submission**, citing the dataset's own approval (UNIFESP CAAE 33842220.7.0000.5505). |
| D16 | Inference method for the primary claim? | **Require both intervals of section 7 (conditional bootstrap and corrected repeated-CV t with n_test/n_train = 1/3), and pass simulation S1 before the first run.** Alternative: bootstrap refitting of the whole procedure (statistically cleaner, but hundreds of extra network fits, not feasible on one GPU). |
| D17 | Crossed seed block? | **Yes** (30 networks, about 4–8 GPU-h, folds and seeds fixed in section 4); first to cut if compute is short. |
| D18 | A Brier margin for H5? | **None: H5 stays estimation only** (no justified Brier margin exists). |
