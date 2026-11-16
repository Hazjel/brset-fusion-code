# Phase-2 protocol and statistical analysis plan (SAP)

Version 1.4, 2026-11-16. Status: **design re-approved by the PI (step 1 again, tag `sap-phase2-v4`); S1 v2, the KEP ethics decision and the final operative version (step 2) pending**. S1 v1, run under v1.3 (tag `sap-phase2-v3`), failed its gate; v1.4 changes the H1 decision interval and re-validates it in S1 v2, with a pre-specified fallback to nominal intervals (option B) if S1 v2 does not pass (section 10 log). Earlier history: v1.0 was approved (tag `sap-phase2-v1`), but its S1 generator proved infeasible before any validation replication ran, so S1 was revised in v1.1 and its truth accounting corrected in v1.2 (re-approved, tag `sap-phase2-v2`). S1 under v1.2 was inconclusive (scenario 9), so v1.3 revises the S1 tuning rule (pre-run version changes, section 10 log). The final operative version (step 2) is pending. Nothing in phase 2 runs on real data until the PI has approved this file and then signed off its final operative pre-run version (section 10). v0.2 and v0.3 address review rounds 1 and 2 (Reviewer ML and the Citation & Reporting Checker); they are pre-freeze version changes, not deviations.

Purpose: fix every phase-2 analysis choice before any phase-2 result exists, so that the claims of a TMLR submission rest on pre-specified evidence. TMLR asks for claims supported by accurate, convincing evidence and for some audience interest; novelty is not required ([TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)).

Honesty note: the author of this plan has read all phase-1 results (`reports/`, README "Results"). The Edinburgh CTU SAP SOP says a SAP "should not be written by anyone with unblinded access to the data" (§4.6.1, [ECTU SOP ST_04 v7.0](https://edwebcontent.ed.ac.uk/sites/default/files/atoms/files/ectu_sop_st_04_statistical_analysis_plans_v7.0.pdf)); this plan departs from that and says so (D14). The plan is pre-specified relative to phase-2 results only. Phase 2 re-analyses the same BRSET v1.0.2 data, so it is a stricter re-test, not an independent replication. Only the optional mBRSET analysis (section 3) uses other data. Open choices are marked **(D*n*)** and listed in section 12.

Phase-1 figures below come from `reports/{diabetes_icdr2,diabetes_icdr1,all_icdr2}/results.md`, `metrics.json` and `schema_report.json`. Anything else is labelled as an estimate with its assumption, or tagged [verify] with the reason it is still open.

## 1. Research question, primary claim and estimand

**Question.** In BRSET v1.0.2, does adding four routinely recorded clinical fields (age, sex, diabetes duration, insulin use) to a fundus-photo model raise image-level classification of referable diabetic retinopathy (ICDR ≥ 2; a binary label per image, not lesion localisation or object detection) over the same image model alone, and can a gain of a stated size be excluded?

**Why it is worth a paper.** Phase 1 found that the image carries almost all the signal (metadata LR 0.20–0.26 AUROC below image only in every run) and no convincing fusion gain (mean ΔAUROC −0.022 to +0.012). Four preprints fuse BRSET images with metadata: InSight ([arXiv 2507.12669](https://arxiv.org/abs/2507.12669)), Chanda et al. ([arXiv 2611.09309](https://arxiv.org/abs/2611.09309)), DF-DM ([arXiv 2404.12278](https://arxiv.org/abs/2404.12278); BRSET is named in its full text, not its abstract) and Samanta et al. ([arXiv 2512.19663](https://arxiv.org/abs/2512.19663)). A keyword search of their full texts by the Citation Checker found: Chanda et al. and Samanta et al. split by patient; DF-DM and InSight do not state patient-level splitting; none mentions an equivalence or non-inferiority margin, and no confidence intervals were found. Chanda et al. report a near-null overall fusion gain on BRSET while using comorbidities, which this plan excludes; InSight and Samanta et al. use diabetes status as an input. Samanta et al.'s ablation reports 94.86% ICDR accuracy without the image (text + structured data), consistent with their label-derived text being an input at test time [verify on full read: the four papers have been keyword-searched, not read in full, and Samanta et al. do not state the test-time use explicitly]. A pre-specified, controlled answer with stated uncertainty is the audience-interest case, whatever the result.

**Primary claim (falsifiable).** On the primary cohort (diabetes = yes, target ICDR ≥ 2), with EfficientNet-B0, an image-level AUROC gain of δ or more over image only is excluded for each of the three fusion designs: late fusion, intermediate concatenation fusion and FiLM fusion (section 5). δ is a PI decision (D1); the claim says nothing about gains smaller than δ.

**Estimand.**

| Attribute | Definition |
|---|---|
| Population | Images of patients in the BRSET v1.0.2 diabetes cohort with a non-missing ICDR grade (section 3). Internal population only; mBRSET is a separate, descriptive estimand. |
| Variable | Reference-standard label `DR_ICDR ≥ 2` per image (secondary: `≥ 1`). |
| Comparison | Fusion design *d* vs image only: same backbone, recipe, partition and training seed. |
| Summary measure | Δ*d* = AUROC(*d*) − AUROC(image only), absolute AUROC scale, image-level, patients as clusters, computed on raw model scores. |
| Target of inference | The expected Δ of the training procedure over training sets of this size (unconditional). Since v1.4 the decision uses interval (b) only (section 7; D21). The patient-resampling interval (a), with the fits held fixed, is reported descriptively; its conditional reading (the mean Δ of the 5R fitted models) is secondary interpretation, not a claimed target (D16). |
| Missing predictors | Handled inside the procedure (median imputation + missing indicators fitted on the training part); never a reason to drop images. |

Secondary estimands use the same structure per cohort, backbone, target and metric (section 2).

## 2. Hypotheses, margin and decision rule

**Margin δ (D1).** Proposed δ = 0.02 AUROC; alternative δ = 0.01. No clinical justification has been given yet. The numbers below describe what each option means and what it permits; they do not show that a gain below δ is unimportant.

| | δ = 0.01 | δ = 0.02 |
|---|---|---|
| 1 − AUROC at the phase-1 image-only AUROC 0.968 (`diabetes_icdr2`) | 0.032 → 0.022, a 31% reduction | 0.032 → 0.012, a 62.5% reduction |
| Claim permitted if the rule is met | "Under this procedure, an AUROC gain of 0.01 or more from adding these four fields is excluded." | "Under this procedure, an AUROC gain of 0.02 or more from adding these four fields is excluded; smaller gains are not excluded." |
| Feasibility (estimate; section 4 gives the 95% half-widths, ×1.16 for the v1.4 one-sided 0.0125 level) | The binding upper bound is about 0.016 above Δ̂, so the rule can be met only if the observed Δ is about −0.006 or lower. In practice: inconclusive unless fusion is worse. | Can be met if the observed Δ is about +0.004 or lower (about +0.006 under the v1.3 rule). |

The arithmetic is pairwise ranking error, not a clinical effect estimate. Feasibility is a precision statement, not an importance statement.

**Primary hypothesis H1 (one-sided bound on benefit).** For each fusion design *d* ∈ {late, concat, FiLM}, EfficientNet-B0, diabetes cohort, ICDR ≥ 2:

- H0*d*: Δ*d* ≥ +δ. H1*d*: Δ*d* < +δ.
- **Decision rule (v1.4; D16, D21):** H1*d* is supported when the one-sided 0.0125 upper bound of interval (b), the corrected repeated-CV t-interval (section 7), is below +δ: U*d* = Δ̂*d* + t(0.9875, J − 1) · SE*d* < δ, with t(0.9875, 24) = 2.391 for the diabetes runs (J = 25). For the full cohort (J = 5), t(0.9875, 4) = 3.495. Interval (a), the paired patient bootstrap with fits held fixed, is reported only, descriptively; S1 v1 showed it under-covers its own conditional target (upper-tail error 0.029–0.064 against a nominal 0.025). The certification target is the bound's one-sided upper-tail error: P(U*d* < true Δ) ≤ 0.025. Near δ this equals the boundary error rate at δ only under local location equivariance (the distribution of U − Δ does not change within about ±0.0007 of δ), which is assumed, not proved. The target is not guaranteed by theory; it is supported only by the pre-specified simulation gate S1 v2 (section 7). S1 v2 counts, in each boundary scenario, the replications whose U falls below a conservative upper bound of the scenario's truth, so a truth above or below δ cannot make the gate easier to pass (D22).
  - *Real-data consequence (estimate):* the binding bound is about 16% (diabetes runs) to 26% (full cohort) further above Δ̂ than the v1.3 95% bound (t ratios 2.391 / 2.064 and 3.495 / 2.776). H1 can then be met only if the observed Δ is about +0.004 or lower, instead of about +0.006.
  - *Pre-specified fallback, option B (D23):* if S1 v2 fails or is inconclusive, the analysis automatically follows option B, with no further S1 revision and no choice made from real results. H1*d* is then stated descriptively when the upper limits of **both** nominal 95% intervals, (a) and (b) (t(0.975, J − 1)), are below +δ. The primary claim is worded: "the nominal 95% intervals exclude an AUROC gain of 0.02 for each fusion design". No certified error rate is claimed, and S1 v1 and S1 v2 are reported in full as limitations.
- **Primary claim** only if H1*d* holds for all three designs. This is an intersection-union test: each component at level α gives a global test at level α, so no adjustment is needed ([Berger RL, Technometrics 1982;24(4):295–300](https://doi.org/10.1080/00401706.1982.10487790) [verify: full text not reached (publisher, JSTOR and DTIC refuse automated access); the property is confirmed by secondary sources; someone with library access can clear this]). The global level is only as good as each component's, which S1 v2 checks. Under option B there is no level, and the intersection is descriptive.
- **Only H1 carries a confirmatory error claim, and only if S1 v2 passes.** Every other interval, state, attribute and Holm-adjusted statement in this plan is nominal, and is worded as such in the paper.
- **Which interval decides (v1.4).** Wherever this plan says "both methods" or "both intervals" for a state, attribute or secondary decision, read interval (b) alone. Interval (a) is reported next to it. Under option B, "both intervals" at 95% applies as originally written. Three levels are distinguished:
  - (i) the *primary exclusion bound* U, at one-sided 0.0125 per contrast (H1, and the "excluded" state of H1–H3);
  - (ii) *per-contrast confidence limits* for the other H1–H3 state conditions: the limits of the two-sided 97.5% interval (b);
  - (iii) *family-level Holm thresholds* for the direction attribute and the "gain of δ or more shown" state: family-wise one-sided 0.0125 within each 11-test family (section 7). Under option B these are 0.025 with the larger of both methods' p-values, as in v1.3.
  - H4–H8 and secondary metrics use the two-sided 95% interval (b).

**Three states per contrast.** Every fusion-vs-image contrast (H1, H2a, H2b, H3) gets exactly one of:

| State | Rule (interval (b) at one-sided 0.0125 since v1.4; both 95% intervals under option B) | Wording |
|---|---|---|
| Gain of δ or more shown | lower limit ≥ +δ, and the Holm-adjusted test of Δ ≤ δ rejects (section 7) | "fusion raises AUROC by at least δ" |
| Gain of δ or more excluded | upper limit < +δ | "a gain of δ or more is excluded under this procedure" |
| Inconclusive | neither | "inconclusive: a gain of δ is neither shown nor excluded" |

Two further attributes are reported for every contrast, separately from the state (not as competing labels):

- *Direction:* "higher than image only" or "lower than image only" when the Holm-adjusted one-sided test on interval (b) (section 7) rejects; otherwise "direction not established".
- *Equivalence (H4):* "within ±δ" when both limits of the 95% interval (b) lie inside (−δ, +δ); otherwise "equivalence not established".

**Secondary hypotheses** (none is confirmatory; section 7 covers multiplicity):

| ID | Contrast | States |
|---|---|---|
| H2a | H1 contrasts on the full cohort (`all_icdr2`), metadata set M0 (D12) | three states as above |
| H2b | H1 contrasts for ICDR ≥ 1, diabetes cohort | three states |
| H3 | Frozen foundation-model probe (RETFound, D5): late and concat fusion vs RETFound image only, primary cohort. This is a different representation and training regime, not necessarily a stronger baseline; it is reported as such whatever its AUROC. | three states |
| H4 | Equivalence within ±δ for each H1 design | "within ±δ" / "not established" |
| H5 | Probability accuracy (full cohort): ΔBrier = Brier(late fusion, recalibrated) − Brier(C1 image-logit LR, recalibrated); negative favours late fusion. Also reported: the same contrast with uncalibrated predictions, ΔECE, calibration-in-the-large, calibration slope and calibration plots. | "late fusion has a lower Brier score than the image-logit LR after recalibration" if the upper limit < 0 under both methods; otherwise "inconclusive". Brier also rewards discrimination, so calibration itself is described only from ECE, calibration-in-the-large, slope and plots. No bounded state, because no Brier margin is justified (D18). Estimation only: no claim about why. |
| H6 | Incremental contribution of the whole duration/insulin feature groups (values + missing indicators) on the full cohort: AUROC(M0) − AUROC(M1), metadata LR and late fusion (section 6, C4) | "contribution shown" if the lower limit > 0 under both methods; otherwise "inconclusive". The aggregate cross-table shows association with diabetes status only, not a mechanism. Optional indicator-specific contrasts: D12. |
| H7 | Shuffled-metadata negative control: concat fusion trained and tested with shuffled metadata (C2a) − image only | two independent attributes, both always reported. *Direction:* "higher" or "lower than image only" when both intervals exclude 0 on the same side; otherwise "direction not established". *Equivalence:* "within ±δ" when both limits of both intervals lie inside (−δ, +δ); otherwise "equivalence not established". A narrow interval can carry both, e.g. "lower, and within ±δ". |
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

**Within-patient metadata (D9).** Metadata are stored per image, but permutations (section 6) need one tuple per patient: the tuple of the patient's first image in `image_id` order. To keep every permutation contrast on the same baseline, the rule is fixed now from data structure alone, not from performance. Before the first run, the schema stage reports (aggregate only) how many patients have images that disagree on any of the four fields. If the count is 0, canonicalisation changes nothing, and that is recorded. If it is above 0, **every** phase-2 arm, real and shuffled, uses the canonical tuple for all of a patient's images, so real-vs-shuffled contrasts differ only in the patient-metadata association. The count and the resulting rule go into the final operative version (section 10).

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
| Harmonisation | Label file `mbrset-1.0/labels_mbrset.csv`, 5,164 images. Field names confirmed by the PI's header-only check of the real file (aggregate, 2026-11-15): `patient`, `age`, `sex`, `dm_time`, `insulin`, `file`, `final_quality`, `final_icdr` are present, among 24 columns; the others are never read. Mapping: `patient` → `patient_id`; `file` → image file name; `age` → `patient_age`; `sex` 0 = female, 1 = male → the pipeline's female indicator (BRSET codes 1 = male, 2 = female); `dm_time` (years) → `diabetes_time`; `insulin` 0/1 → `insulin_use` [verify: the value codes (sex 0/1 meaning, insulin coding, `dm_time` units and format) are from the public page; the PI's aggregate value check is pending, and a mismatch is fixed and logged before any mBRSET result is seen] |
| Missing fields | a field absent or unparseable for an image is set to missing (indicator = 1), as in BRSET |
| Exclusions | none by quality (`final_quality` unread), consistent with D11; images that cannot be decoded are excluded and counted |
| Image handling | the same resize/crop as BRSET (512 px for B0; RETFound preprocessing for H3); centring differences are a stated limitation, no centring subgroup |
| Participant overlap | the two datasets use separate ID spaces, so overlap cannot be checked from IDs. Per the public project pages, BRSET comes from three São Paulo centres, 2010–2020, and mBRSET from the Itabuna Diabetes Campaign, Bahia, November 2022: different states and non-overlapping periods. Overlap is therefore unlikely but not excluded, and is stated so. |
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
| Permutation inference (C2b, C3) | FiLM only: 30 test passes per fit (10 + 4 groups × 5) over `features[7]`, `features[8]` and the head, assumed to cost a full forward pass; concat and RETFound permute from cached embeddings (negligible) | 10–21 | 10–21 |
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

**FiLM (#5), frozen specification.** FiLM conditioning ([Perez et al., AAAI 2018](https://doi.org/10.1609/aaai.v32i1.11671)) on the output of torchvision `efficientnet_b0` `features[6]` (C = 192 channels), before the last MBConv stage (`features[7]`) and the final 1×1 convolution (`features[8]`, 320 → 1280). Metadata MLP: Linear(8, 32) → ReLU → Linear(32, 32) → ReLU, the same as concat fusion, then Linear(32, 2C) giving (Δγ, β); the feature map becomes (1 + Δγ) ⊙ F + β per channel. That last Linear layer is initialised to zero, so training starts from the image-only network. Head: Dropout(0.2) → Linear(1280, 1), the same as image only. FiLM is not applied to the pooled vector, because an affine change before global average pooling equals an affine change after it, which would make it another late fusion. Alternatives are in D4.

**RETFound (#6–8), frozen specification.** Weights: `RETFound_mae_natureCFP` from the RETFound repository ([Zhou et al., Nature 2023;622:156–163](https://doi.org/10.1038/s41586-023-06555-x); [code](https://github.com/rmaphoh/RETFound), renamed from `RETFound_MAE`). Its colour-fundus pretraining set (904,170 images: MEH-MIDAS and Kaggle EyePACS, per the Nature Methods) contains no BRSET or mBRSET images. ViT-large encoder (24 blocks, 1,024-dimensional embedding). Preprocessing and embedding extraction follow the repository's code at 224 px; the exact transform and pooling are recorded in D5 when the artifact is downloaded, before the first run. Embeddings are extracted once per image without augmentation. Probe settings: standardisation fitted on train, then the phase-1 LR (L2, sklearn defaults); late fusion uses the phase-1 late-fusion LR on val_a. The repository code is CC BY-NC 4.0 (non-commercial research use) [verify: the HuggingFace weight pages are gated and show no licence publicly; the PI checks the terms at access]. No FiLM arm: the frozen backbone has no trainable intermediate stage.

**Other backbone options** (D5):

| Option | Cost on 6 GB GPU | For | Against |
|---|---|---|---|
| RETFound MAE (natureCFP), frozen probe (**recommended**) | one embedding pass, then CPU | retina-specific; cheap enough for all 25 fits; pretraining corpus documented and BRSET-free | 224 px frozen features vs 512 px fine-tuned; no FiLM arm |
| RETFound, fine-tuned | very high (ViT-L, about 300M parameters) | strongest image arm | memory and compute risk; more tuning pressure |
| Retina-pretrained DINOv2 weights from the RETFound repository (`RETFound_dinov2_meh`, `RETFound_dinov2_shanghai`), frozen | similar to RETFound frozen | newer pretraining method | pretrained on 904K Moorfields (UK) or Shanghai Diabetes Prevention Program (China) fundus images, so no BRSET or mBRSET ([arXiv 2509.03421](https://arxiv.org/abs/2509.03421); [Research Square rs-6080254](https://www.researchsquare.com/article/rs-6080254/v1)); matching the `_meh` / `_shanghai` names to those cohorts relies on the names and the repository README |
| General DINOv2 ([Oquab et al.](https://arxiv.org/abs/2304.07193)), frozen | similar | general-purpose foundation model | not retina-specific |
| Larger ImageNet CNN fine-tuned (EfficientNet-B3, or ConvNeXt-T, [Liu et al., CVPR 2022](https://arxiv.org/abs/2201.03545)) | roughly 2–4× B0 (estimate) | same recipe as phase 1 | not domain-specific; doubles the main cost |

Every weight runs locally only.

**Tuning budget: zero, equal for every arm.** No hyperparameter search in phase 2. B0 arms use the phase-1 settings; FiLM and concat share the metadata MLP; RETFound probes use the phase-1 LR settings. Any later tuning is a deviation (section 10), must give every arm the same number of configurations chosen on val_a only, and cannot turn a result into a confirmatory one.

## 6. Controls and ablations

Permutations always move a whole patient: the patient's metadata tuple (all feature values and missing indicators together, section 3) is reassigned to another patient of the same part, and all their images receive it.

| ID | Control | Question | How | Cohorts |
|---|---|---|---|---|
| C1 | Image-logit LR | Is late fusion's lower Brier score / ECE a metadata effect or a second-stage LR effect? (H5) | LR on [image logit] alone, fitted on val_a with the slope constrained positive (C5 procedure, unpenalised); its AUROC then equals #2's. If the slope hits its lower bound, this is reported. | all |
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

H6 (M0 vs M1) measures the whole feature groups, so a drop cannot be attributed to the indicators alone. M3 and M4 contain no imputed duration/insulin values (age is still imputed, as in every set), so imputation cannot leak duration/insulin missingness there. In M0, a median-imputed value can still reveal missingness; that residual limitation is stated.

**C5: recalibration, frozen specification (D6).**

- *Raw score* s: the network logit (before the sigmoid); for LR models, the fitted log-odds (decision function).
- *Primary: logistic recalibration*, p = σ(a + b·s) with b > 0. It is fitted on val_b by unpenalised maximum likelihood (image-level binary cross-entropy) with L-BFGS-B, b bounded to [1e-3, 1e3], a unbounded, starting at a = 0, b = 1.
- *Also reported: temperature scaling*, p = σ(s / T) with T in [1e-3, 1e3]; same objective and optimizer, start T = 1. It is a one-parameter variant of Platt scaling ([Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html)); logistic recalibration follows Platt (Platt JC, 2000, in Smola A, Bartlett P, Schölkopf B, Schuurmans D (eds), *Advances in Large Margin Classifiers*, MIT Press; citation and method confirmed by Lin, Lin & Weng, [Machine Learning 2007;68:267–276](https://doi.org/10.1007/s10994-007-5018-6)). Temperature alone cannot remove the constant logit shift that class-weighted BCE introduces, which is why logistic recalibration is primary.
- *Deterministic fallback:* if val_b has one class, use the identity (a = 0, b = 1; T = 1) directly. Otherwise, if the optimizer does not converge or b ends at its lower bound, refit the intercept a alone with b = 1 (finite, because both classes are present); if that fails, use the identity. The same applies to T (fallback T = 1). Fallback counts are reported per model.
- *Which predictions are used where (frozen):* every AUROC and AUPRC contrast uses raw scores. Thresholds are chosen and applied on the logit scale (raw logit s; with b > 0 this gives the same decisions as the recalibrated logit a + b·s), never on rounded probabilities: Youden on val_b over the distinct val_b logits, predicted positive if s ≥ t, and among tied maximisers the highest t (the phase-1 rule). Probabilities σ(a + b·s) are used only for Brier, ECE, calibration-in-the-large, slope and plots. Uncalibrated Brier and ECE are reported for transparency.
- *Late fusion* keeps the phase-1 multi-input LR (standardised, L2, sklearn defaults) on val_a; monotonicity does not apply to it, and its log-odds are then recalibrated on val_b like every other model.

## 7. Metrics, confidence intervals and multiplicity

**Primary metric.** AUROC, image-level, per test fold, on raw scores.

**Secondary metrics.** AUPRC; sensitivity and specificity at the Youden threshold chosen on val_b; Brier score; ECE (15 bins, as phase 1); calibration-in-the-large and calibration slope with a smoothed calibration plot ([Collins et al., BMJ 2024;384:e074819](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854/), part 1); uncalibrated Brier and ECE.

**Point estimate.** For fit (r, k): Δ*rk* = AUROC(*d*) − AUROC(image only) on test fold (r, k). Δ̂ = the mean of the J = 5R values.

**Inference: two pre-specified intervals. Since v1.4, (b) decides H1 at one-sided 0.0125 and (a) is descriptive (D16, D21).**

(a) *Paired patient bootstrap, fits held fixed.* B = 2,000 patient-level resamples (seed 0), drawn once from the whole cohort and applied to every fold of every repeat, so arms and repeats stay paired; a patient drawn m times enters their test fold m times in each repeat. Recompute Δ̂ per resample; the interval is the 2.5th and 97.5th percentiles. A resample where any test fold lacks one class is skipped; the count is reported, and if more than 1% are skipped, the interval is flagged. Reading: it approximates the variability of the mean Δ of these J fitted models (a conditional reading). It is not an independent evaluation sample for any one fit, because patients held out for one fit train the others, and models are not refitted, so it says nothing about retraining variability. Its coverage is not claimed. Bootstrap p-values (below) are nominal percentile inversions.

(b) *Corrected repeated-CV t-interval.* Target: the expected Δ of the training procedure over training sets of this size. With S² the sample variance of the J values Δ*rk*: SE = √((1/J + n_test/n_train) · S²), with n_test/n_train = 0.20/0.60 = 1/3 (network training share; using the 80% non-test share would give 0.25 and a narrower interval, so 1/3 is the more conservative choice). Interval: Δ̂ ± t(0.975, J − 1) · SE (df 24 for the diabetes runs, 4 for the full cohort). H1 decision bound (v1.4): U = Δ̂ + t(0.9875, J − 1) · SE, with t(0.9875, 24) = 2.391 and t(0.9875, 4) = 3.495; this is the upper limit of the two-sided 97.5% interval. This is the "corrected repeated k-fold cv test" of Bouckaert & Frank (PAKDD 2004, LNCS 3056, pp. 3–12, [doi:10.1007/978-3-540-24775-3_3](https://doi.org/10.1007/978-3-540-24775-3_3), §3.3), which adapts the Nadeau–Bengio correction for random resampled splits ([Nadeau & Bengio, Machine Learning 2003;52:239–281](https://doi.org/10.1023/A:1024068626366)) to repeated k-fold CV. Limit: it is an approximation, and no universal unbiased estimator of the variance of k-fold CV exists ([Bengio & Grandvalet, JMLR 2004;5:1089–1105](https://www.jmlr.org/papers/v5/grandvalet04a.html)). Its coverage is not established for clustered images, AUROC, or this multi-stage procedure.

Neither interval's coverage can be justified from a primary source for this design. In v1.3 the H1 decision required both intervals at 95%; S1 v1 failed with that rule. Since v1.4 the decision uses (b) at one-sided 0.0125 alone, and its boundary error rate must be bounded by S1 v2 before any confirmatory phase-2 analysis. All other uses of the two intervals are nominal (section 2).

**Pre-run gate S1: synthetic simulation of the H1 decision rule** (frozen here; implemented separately as a pre-run code task, synthetic data only, CPU). The specification below is **S1 v1**, run under v1.3 with the joint 95% rule; its result was FAIL (section 10 log). **S1 v2**, the re-validation of the v1.4 rule, reuses it with the changes listed after it. S1 is simulation evidence for the scenarios below, not a universal coverage guarantee. v1.1 replaces the v1.0 generator, which could not reach the target gains (section 10 log).

*Why the generator has this shape.* With image-only AUROC 0.97, fusion AUROC cannot exceed 1.00, so no generator can give a gain above 0.03. At the H1 boundary (Δ = δ = 0.02), fusion AUROC must be about 0.99: the metadata must remove about two thirds of the image model's remaining ranking error. Any generator that realises the boundary must therefore give the metadata label information the image does not see. That is a property of the null boundary itself, not a convenience. In v1.0 the metadata informed only a latent the image already measured, so the gain had a hard ceiling: 0.0031–0.0206 for an oracle score and 0.0006–0.0115 for the LR fusion arm (Engineer ML measurement, 2026-11-15). In v1.1 a second patient-level component v carries that information. S1 is one pre-specified synthetic surrogate. It matches the aggregate quantities that can be matched (cluster sizes, sample sizes, prevalence, marginal missingness rates, image AUROC). It does not reproduce the real joint distribution of fields, disease and missingness, nor real paired-score dependence, conditional event rates or optimisation variability. Where the signal sits also matters: a field observed in 67% of patients carries different finite-sample information from one observed in about 12%. The placement below is one pre-specified choice, and the achieved structure is recorded (M4).

*Generator (all values frozen).*

| Item | Design D (diabetes run) | Design F (full-cohort run) |
|---|---|---|
| Patients; CV | 1,346; 5 × 5 | 8,524; 1 × 5 |
| Images per patient | 2 with probability 0.91, else 1 | same |
| Image-visible latent | patient u ~ N(0, 1); image w = √ρ·u + √(1 − ρ)·e, e ~ N(0, 1); base ρ = 0.5 | same |
| Image-invisible latent | patient v ~ N(0, 1), independent of u and e | same |
| Label | z* = √(1 − λ²)·w + λ·v (exactly N(0, 1)); y = 1[z* > Φ⁻¹(1 − π)], π = 0.23 (phase 1: 585 / 2,579) | π = 0.057 (phase 1: 925 / 16,266) |
| Image feature | x = w + σ·N(0, 1); x never sees v | same |
| Metadata (per patient) | m1 = κ·v + √(1 − κ²)·N(0, 1); m2 ~ Bernoulli(0.5), no signal; m3 = κ·v + √(1 − κ²)·N(0, 1); m4 = 1[κ·v + √(1 − κ²)·N(0, 1) > 0]; independent noise per field; κ = 0.99 | same |
| Missingness, base | MCAR: m1 33%, m3 26%, m4 34% | m1 33% MCAR. Simulated diabetes status g = 1[v > Φ⁻¹(1 − 0.159)] (0.159 = 2,579 / 16,266, the phase-1 diabetic image share); m3 and m4 are missing whenever g = 0, and otherwise MCAR at 26% / 34%. Marginal rates 88.2% / 89.5%, consistent with the phase-1 88% / 89% by construction (see below). |
| Knobs | λ, tuned to the target Δ, with σ retuned jointly so the image-only population AUROC stays 0.97 (λ is bounded by σ ≥ 0); τ (instability, below) | same |
| Learners | image only: LR on x; fusion (gated arm, concat-like): LR on [x, m1–m4 median-imputed, + missing indicators for m1, m3, m4], all inputs standardised on train as in the phase-1 pipeline; late-like (reported, not gated): LR on [image-only logit, metadata] on val_a. All LR: L2, C = 1, lbfgs, max_iter 1,000. Recalibration is omitted: it is monotone, so it cannot change AUROC. | same |
| Partitions and intervals | as sections 4 and 7: train/val_a/val_b/test 60/10/10/20 by patient, intervals (a) and (b) with B = 2,000 | same |

*Why F carries the signal through disease-dependent missingness.* In BRSET, diabetes duration and insulin use "are exclusively recorded for diabetic patients" ([Nakayama et al., PLOS Digit Health 2024;3(7):e0000454](https://doi.org/10.1371/journal.pdig.0000454)), so their missing indicators encode diabetes status. Diabetes status carries most of the DR risk: 585 of the 925 ICDR ≥ 2 images (63%) come from the diabetic 15.9% of images (phase-1 split rows). F is one structural-missingness surrogate of that mechanism (the one H6 and C4 examine). Its marginal 88% / 89% match the phase-1 rates by construction, not as an independent check: the within-diabetic rates 26% / 34% come from the same data (1 − 1,910 / 2,579 and 1 − 1,714 / 2,579, using the non-missing counts in `schema_report.json`). m1, with 33% missingness, also carries v, so the gain does not hinge on one field that is 88% missing. Because g is a deterministic threshold of v and the signal also sits in m1, F is a deliberately informative regime. It tests the rule at a large true gain; it does not show that the real problem is equally easy or hard for the interval rule.

*Stress settings.* Strong patient correlation: ρ = 0.9. Disease-dependent missingness: the MCAR part of m3 and m4 missingness (D: all of it; F: among g = 1) becomes probability logistic(β0 − 1.5·u), with β0 set to keep the base marginal rates. Training instability: in each fit, Gaussian noise N(0, τ²) is added to all 8 standardised metadata coefficients of the fusion arm (4 values and 4 indicator slots; m2 has no indicator, so its slot is unused), seeded by the fit. At image AUROC 0.97, the per-fit Δ cannot rise above the ceiling, so a large spread at mean δ needs a long lower tail that pulls the mean down. The 0.97 instability scenarios therefore use the largest τ found by the fixed search below for which the target is still reached, and record the achieved mean and per-fit SD (measurement M2). Phase-1-scale variability is tested separately in scenario 9 / 18 at image AUROC 0.93, where there is room for it (D20).

*Scenarios.* δ = 0.02 (D1). Indices 1–9 use design D and 10–18 the same settings with design F.

| Index (D / F) | True Δ | Image AUROC | Settings | Role |
|---|---|---|---|---|
| 1 / 10 | δ (boundary) | 0.97 | base | gated |
| 2 / 11 | δ | 0.97 | ρ = 0.9 | gated |
| 3 / 12 | δ | 0.97 | disease-dependent missingness | gated |
| 4 / 13 | δ | 0.97 | training instability (largest τ found by the fixed search, M2) | gated |
| 5 / 14 | δ | 0.97 | all three stresses | gated |
| 6 / 15 | δ + 0.002 (interior of H0) | 0.97 | base | gated |
| 7 / 16 | δ + 0.002 | 0.97 | all three stresses | gated |
| 8 / 17 | 0 | 0.97 | base | descriptive |
| 9 / 18 | δ | 0.93 | phase-1-scale instability: target per-fit SD of Δ 0.019 (D) / 0.009 (F), labelled by the SD actually achieved (M3) | gated |

The interior offset is δ + 0.002, not δ + 0.01 as in v1.0: δ + 0.01 = 0.03 would need fusion AUROC 1.00, which no noisy generator reaches. The measured LR ceilings below leave about +0.003 to +0.007 above δ without instability, and less with it (D19). This is a weak interior check (0.002 is about a seventh of the expected binding half-width of 0.014) and is reported as such. No least-favourable-boundary argument is claimed.

*Feasibility evidence (Methodologist's scratch calculation, 2026-11-15; synthetic only; LR at the real training size, mean of 10 training draws on a 150,000-patient population; not the S1 implementation, so it is confirmed by measurement M1).* The unseen share λ² can be at most 0.112 (D) or 0.195 (F) before σ = 0 can no longer keep image AUROC at 0.97. Near that maximum, the LR fusion gain reaches:

| Setting (κ = 0.99, τ = 0) | D | F |
|---|---|---|
| ρ 0.5, base missingness | 0.0243 | 0.0235 |
| ρ 0.5, disease-dependent missingness | 0.0249 | 0.0236 |
| ρ 0.9, base missingness | 0.0245 | 0.0231 |
| ρ 0.9, disease-dependent missingness | 0.0272 | 0.0247 |

So the boundary (0.020) and the interior (0.022) are reachable in every 0.97 setting, with 0.001–0.007 to spare. Instability at 0.97 lowers the mean: at mean gain ≥ δ, the largest per-fit SD found was about 0.0015 (D, base) to 0.0037 (D, all stresses) and 0.0015–0.0025 (F). That is below the phase-1 seed SDs (0.009, 0.005), hence scenario 9 / 18. At image AUROC 0.93: for D, λ² = 0.2 with τ = 0.8 gave mean 0.0174 and SD 0.0174, so the scenario-9 target (mean δ, SD 0.019) looks reachable with a slightly larger λ². For F it is not yet shown (λ² = 0.2, τ = 0.5 gave mean 0.011, SD 0.014), so scenario 18 rests on measurement M3.

*Fixed search (frozen before any validation replication; never changed after seeing exclusion rates; revised in v1.3).* In v1.2 the λ bisection accepted a step on a 100-draw tuning mean. At the per-fit SDs of scenario 9 (0.022–0.026) that mean has an SE of about 0.0023, ten times the 0.0002 acceptance tolerance, so the accepted candidates were placed by noise: the tuning means were 0.0188 and 0.0187, the truth means 0.0145 and 0.0157 (Engineer ML report, 2026-11-15). v1.3 separates screening from placement and sizes the placement draws to the SD.

- *λ²_max and σ (unchanged).* λ²_max is the largest λ² for which σ = 0 still gives image-only AUROC ≥ the scenario's level (0.97, or 0.93 for 9 / 18), found by bisection to a tolerance of 0.0005. For a given λ, σ is found by bisection on [0, 3] to a tolerance of 0.001.
- *Common random numbers.* Within a stage, every bisection step and every τ uses the same training-draw seeds, so steps differ through λ and not through fresh noise. This makes λ values comparable; it does not guarantee that the fitted learner's sample-average Δ is smooth or monotone in λ.
- *Stage A (screening, every τ on the grid).* τ grid {0, 0.1, …, 1.2} (13 values; τ = 0 only for non-instability scenarios). For each τ, λ² is bisected on [0, λ²_max] using 400 tuning draws until the tuning mean is within 0.0005 of the target centre, for at most 20 steps. τ is *admissible* if that happens. The tuning-stream per-fit SD of Δ at the final step (SD_A) is recorded.
- *Selection (unchanged rules, on Stage A results).* M2 (0.97 instability scenarios): the largest admissible τ. M3 (9 / 18): the smallest admissible τ with SD_A at least the target (0.019 D, 0.009 F); if none, the largest admissible τ. Remaining admissible τ follow in the same order as further candidates.
- *Stage B (placement, the candidate being confirmed only).* Draw count n_B = max(400, ⌈(SD_A / 0.00015)²⌉), which targets an estimated training-draw SE of 0.00015 based on the Stage-A pilot SD. It is an estimate, not a guarantee: SD can change as λ moves, and every Stage-B draw shares the one tuning population, whose sampling error does not shrink with more draws (independent truth confirmation protects against that). The target is about one fifth of the 0.0007 half-width between the boundary centre (δ − 0.0013) and either end of its band (δ − 0.002, δ − 0.0006). The cap is n_B ≤ 40,000, which covers SD_A up to 0.030. λ² is bisected on [0, λ²_max] with n_B draws until the tuning mean is within 0.0001 of the centre, for at most 16 steps. That tolerance is a numerical root criterion on the Stage-B sample average, not a confidence statement about the population mean. Recorded at the accepted λ: the achieved Stage-B per-fit SD and training-draw SE, and their difference from Stage A. If the cap would be exceeded, or the 16 steps do not reach the tolerance, the candidate is *not placeable*. Being not placeable is a tuning outcome, not a truth failure: it does not use the retune, and the next candidate goes to Stage B. After 3 not-placeable candidates in one scenario, S1 is inconclusive. Counters (not placeable, truth failures) are cumulative within a scenario and never reset; every discarded candidate is logged with its reason; a truth result is never used to call a candidate not placeable afterwards. So at most four candidates finish Stage B in one scenario: the third not-placeable candidate or the second truth failure ends the search.
- *Confirmation and retune (unchanged rules).* The placed candidate is confirmed on the truth stream (truth criteria below). If it fails, the next candidate is placed (Stage B) and confirmed once; that is the one permitted retune. A second truth failure makes S1 inconclusive. Nothing in this search uses the validation stream.
- *Scope.* The rule applies to **all 18 scenarios**, not only the instability ones. One rule avoids a type-dependent search, and its cost for τ = 0 scenarios is small (n_B = 400 there, because SD_A ≈ 0.0003). Every scenario is therefore re-tuned and re-confirmed under v1.3, including the 17 that met their truth criteria under v1.2. The v1.2 tuning and truth results are superseded: they are reported as such and never carried over.
- *Seeds for the v1.3 run* (fresh, so no v1.2 tuning or truth draw is reused). Stage A: 20,000,000 + 100,000·s + i. Stage B: 30,000,000 + 100,000·s + i, with i restarting for each candidate placed. Truth: reference populations 49,200 + r and draws 40,000,000 + 10·j + r; retune populations 49,300 + r and draws 41,000,000 + 10·j + r (j = 0–1,999, so the two ranges cannot overlap). The tuning population stays at seed 19,999. These v1.3 seeds take precedence over the historical v1.2 formulas printed under the truth stream.
- *Cost (estimate).* The v1.2 tuning took 5.2 CPU-h for about 1.7 × 10⁵ training draws (assumption: about 15 bisection steps × 100 draws per τ), i.e. about 0.11 CPU-s per draw, averaged over D and F (Engineer ML timings). Stage A uses 4× the v1.2 draws: about 21 CPU-h. Stage B: scenario 9 at SD_A 0.026 needs n_B ≈ 30,000, so up to 16 × 30,000 draws ≈ 15 CPU-h; scenario 18 (SD_A ≈ 0.012) ≈ 3 CPU-h; the six 0.97 instability scenarios ≈ 0.2–1 CPU-h each; the ten τ = 0 scenarios ≈ 0.2 CPU-h each. Expected total ≈ 45 CPU-h. Adverse-case example ≈ 90 CPU-h: in scenario 9, the counter maximum of four candidates each runs all 16 Stage-B steps at n_B ≈ 30,000 (4 × 14.7 ≈ 59 CPU-h instead of the expected 15). Full-cap example ≈ 115 CPU-h: four cap-sized candidates in one scenario (4 × 16 × 40,000 draws ≈ 78 CPU-h), plus Stage A at its full 20 steps (≈ 28 CPU-h) and the other scenarios' placement (≈ 9 CPU-h). Both are scenario-based examples, not mathematical upper bounds. A candidate over the cap costs nothing, because n_B is known from SD_A before Stage B starts. Truth: see the truth-stream budget (≈ 0.9 CPU-h expected, ≈ 3.3 CPU-h adverse case, ≈ 27 CPU-h count-based ceiling). The validation gate stays about 75 CPU-h (measured benchmark extrapolation). All are aggregate CPU time, not wall time. The per-draw figure is a D/F average, so scenario-specific costs are not guaranteed; the Engineer's timed instability benchmark replaces them before the final operative sign-off.

*Pre-run measurements* (run on the tuning and truth streams before any validation replication; recorded in the final operative version, section 10):

- **M1.** For every scenario: λ²_max, the tuned λ, σ and τ; the image-only population AUROC; the truth estimate, its combined SE, the training-draw and reference-population components, and the clearance (below). If a scenario's target cannot be reached, or its truth criteria cannot be met within the frozen budget, S1 is inconclusive.
- **M2.** For the 0.97 instability scenarios (4, 5, 7 / 13, 14, 16): the τ selected by the fixed search, with the achieved truth-stream mean and per-fit SD of Δ. This is the largest SD found by that search, not a proven maximum. There is no minimum SD at 0.97, for the reason above; the paper states the SD tested.
- **M3.** For scenario 9 / 18: the selected τ, with the achieved truth-stream mean and per-fit SD of Δ. If the target SD (0.019 D, 0.009 F) is not reached, the scenario is labelled by its achieved SD (for example "instability, SD 0.013"), never as the full target. If the truth-stream SD is below the run-matched phase-1 SD (0.009 for D, from `diabetes_icdr2`; 0.005 for F, from `all_icdr2`), S1 is inconclusive.
- **M4 (descriptive structure record).** For every scenario: the achieved within-patient label correlation (two-image patients); class support per test fold (positive and negative images, minimum and median); the correlation of image-only and fusion scores within positives and within negatives; and the SD of population Δ across truth-stream draws. These show how the surrogate differs from the real data; they gate nothing.

*Truth, tuning and seeds (three separate streams).*

- *Tuning stream:* training draws with seeds 10,000,000 + 100,000·s + i in v1.2 (scenario s; i counting up across all tuning steps), and the v1.3 Stage A / Stage B seeds above, evaluated on a separate tuning population of 200,000 patients (seed 19,999). Tuning follows the fixed search above. λ targets the centre: δ − 0.0013 (boundary), δ + 0.002 (interior), 0 (index 8 / 17).
- *Truth stream, independent reference populations.* One shared reference population cannot measure its own sampling error, and more training draws do not remove it (Reviewer ML's synthetic check put that error at about 0.000187 for D and 0.000309 for F with 200,000 patients). The truth therefore uses R = 10 independent reference populations of 200,000 patients each (seeds 39,000 + r, r = 0–9), none used for tuning. Training draw j for population r uses seed 20,000 + 10·j + r (v1.2; the v1.3 seeds under the fixed search take precedence) and is evaluated on population r only. Draws are added in blocks of 40 per population (400 in total) until the combined SE ≤ 0.0003, up to 2,000 per population (20,000 in total) since v1.3; v1.2 allowed 500 per population (5,000 in total).
  - *Estimate and combined SE.* T_r = the mean population Δ over population r's draws; the truth estimate T̂ = mean of the T_r; combined SE = SD(T_r) / √R. Each T_r includes both its population's sampling error and its draws' training error, so this SE contains both components without a model.
  - *Components recorded:* training-draw SE = √(mean of the within-population draw variances / total draws); reference-population SE = √(max(0, SE² − training-draw SE²)).
  - *Truth criteria* (with t = t(0.975, 9) = 2.262):

    | Scenario | Criterion |
    |---|---|
    | Boundary | upper bound U = T̂ + t·SE < δ, and T̂ ≥ δ − 0.002 |
    | Interior | lower bound L = T̂ − t·SE > δ, and T̂ ≤ δ + 0.0027 |
    | Index 8 / 17 | \|T̂\| ≤ 0.0007 |

  - *Clearance recorded:* δ − U (boundary) or L − δ (interior).
  - *Achievability.* With the SE at its cap, the boundary criterion needs T̂ ≤ δ − 0.00068. A correctly centred scenario meets both boundary conditions in about 97% of attempts, by a normal approximation that ignores the noise in the estimated SE; one retune is allowed (above). *Budget (v1.3).* The v1.2 budget of 5,000 draws was too small for the variability Stage B now allows. At per-fit SD 0.0263 (scenario 9 in v1.2), reaching the cap needs about 8,000 draws in expectation, and at SD 0.030 (the largest SD_A Stage B accepts) about 10,400 (Reviewer ML, from the D reference error). With 20,000 draws, the expected combined SE (training and reference components) is: SD 0.019, 0.00015 (D) / 0.00017 (F); SD 0.0263, 0.00020 / 0.00021; SD 0.030, 0.00022 / 0.00023. By a χ²(9) approximation for the ten-replicate SE estimate, the estimated SE meets the cap at the full budget with probability about 0.99 / 0.97 at SD 0.0263 and 0.95 / 0.90 at SD 0.030 (planning figures, using the reference errors 0.000187 D and 0.000309 F, not guarantees). If the cap is not met within 20,000 draws, S1 is inconclusive; the cap is not loosened. Cost: about 0.136 CPU-s per truth draw (v1.2: 0.56 CPU-h for about 14,800 draws). Expected about 0.9 CPU-h: (16 × 400 + 2 × 9,000) draws × 0.136 s, assuming the 16 low-SD scenarios stop at 400 draws and scenarios 9 and 18 at about 9,000. Adverse case about 3.3 CPU-h: scenarios 9 and 18 use the full 20,000 on both attempts and the others 400 once. Count-based ceiling about 27 CPU-h: all 18 scenarios use the full 20,000 on both attempts (720,000 draws), before generation overhead. These rest on the averaged per-draw rate and are replaced by the measured benchmark.
  - *Retune* uses fresh reference populations (seeds 39,100 + r) and fresh draw seeds (25,000 + 10·j + r). These are the v1.2 seeds; the v1.3 run uses the fresh truth seeds listed under the fixed search.
- *Interpretation.* In boundary scenarios the truth is placed just below δ (U < δ), so those replications are not inside H0. Their exclusion count is a **near-boundary exclusion frequency**: a deliberately conservative diagnostic for the boundary error, valid as an upper indication only if the exclusion probability does not rise as the true Δ moves up to δ. That monotonicity is assumed, not proved, and no claim is made about how much the placement below δ inflates the count. In interior scenarios (L > δ) the truth is inside H0, so exclusions there are false exclusions in the simulated setting.
- *Validation stream:* replication i (1–1,000) of scenario s uses seed 100,000·s + i for data, partitions, training, perturbation and bootstrap. (The real phase-2 analysis keeps bootstrap seed 0.) The conditional truth of a replication (the mean population Δ of its J fits on reference population r = 0) is computed for reporting.

*Gate.* For each gated scenario, x = the number of the 1,000 replications in which the joint rule excludes a gain of δ or more (both upper limits < δ for the gated arm). That is the near-boundary exclusion frequency in boundary scenarios and the false-exclusion frequency in interior ones (see *Interpretation*). The one-sided 95% exact binomial (Clopper–Pearson) upper confidence bound on that probability, i.e. the 0.95 quantile of Beta(x + 1, 1,000 − x), must be ≤ 0.025. This holds for x ≤ 16 (16 / 1,000 gives a bound of 0.0242). **S1 passes only if all 16 gated scenarios pass.** The replication count is fixed; it is not extended after seeing results.

*Reported, not gated.* For each interval separately: upper-tail error and two-sided coverage against its own reading ((a) against the conditional truth, (b) against the unconditional truth). Also: the lower-tail rate of a false "gain of δ or more shown" at the boundary, counted when the lower limit is ≥ δ under both intervals (S1 simulates one contrast, so no Holm step); the false "higher" direction rate at index 8 / 17; the late-like arm's rates; interval widths; skipped bootstrap resamples; and M1–M4.

*Cost.* About 540 million fold-level bootstrap contrast evaluations (9 × 1,000 × 2,000 × 25 for D plus 9 × 1,000 × 2,000 × 5 for F) plus the tuning and truth streams. The truth stream's draw count is unchanged from v1.1 (at most 5,000 per scenario, each draw evaluated on one population), so the ten reference populations add generation time and memory (about 3.8 million images per scenario setting), not evaluations. The v1.3 tuning cost is estimated under the fixed search above (about 45 CPU-h expected; scenario-based examples about 90 (adverse case) and about 115 (full cap)). A 10-replication benchmark, plus a timed tuning and truth run for one instability scenario, is run first, and the measured CPU-hours are recorded in the final operative version (section 10). Replications run in parallel.

*Engineer ML's implementation choices (2026-11-15), confirmed or overridden.*

| Choice | Decision in v1.1 (updated in v1.2) |
|---|---|
| (a) Tuning evaluates population quantities on the seed-29,999 population, with training draws from the tuning stream | **Overridden:** tuning uses its own population (seed 19,999); since v1.2 the truth uses ten independent reference populations (seeds 39,000 + r) that tuning never sees |
| (b) LR inputs (x and metadata) standardised on train | **Confirmed** (phase-1 pipeline) |
| (c) Instability noise on all 8 standardised metadata coefficients, seeded per fit; τ tuned after the effect knob, alternating up to 3 rounds | Noise on all 8 slots and per-fit seeding **confirmed**. The alternating 3-round tuning is **overridden in v1.2** by the fixed search (λ bisection per τ on a frozen τ grid, M2/M3 selection rules); the effect knob is λ (κ is fixed at 0.99) |
| (d) The effect knob targets the window centre | **Confirmed, with the centres** δ − 0.0013, δ + 0.002, 0 |
| (e) Truth seeds 20,000 + i shared across scenarios; blocks of 400 until the SE cap; one window check; one retune with fresh tuning and truth seeds; a second miss = inconclusive | **Partly overridden in v1.2:** truth uses ten independent reference populations, a combined SE (cap 0.0003, up to 5,000 draws) and bound-based truth criteria instead of a fixed window. Kept: shared draw seeds across scenarios, blocks of 400, one check, one retune with fresh populations and seeds, and a second miss = inconclusive |
| (f) The "gain shown" lower-tail rate uses lower limit ≥ δ under both intervals, without Holm | **Confirmed** (descriptive; Holm concerns the family of real contrasts) |
| (g) Each replication's bootstrap seed derives from its replication seed; the phase-2 function defaults to seed 0 | **Confirmed** |

*Limit.* LR learners with a pre-specified perturbation are not fundus networks, and the generator is a surrogate that matches aggregate rates only (M4 records how it differs). At image AUROC 0.97, the per-fit variability S1 can test at the boundary is below phase 1's. Phase-1-scale variability is tested only at image AUROC 0.93 (scenario 9 / 18), and not in combination with image AUROC 0.97. Boundary results are near-boundary diagnostics, not exact boundary error rates. Passing S1 supports the rule in these synthetic settings only; the paper says so.

**S1 v2: re-validation of the v1.4 decision rule (D21, D22, D24).** Everything in S1 v1 above holds except as listed here. Every new tuning, truth and validation run in S1 v2 uses fresh, disjoint, pre-specified seed streams; the only reuse is the interior and zero scenarios' v1.3 tunings and truths, stated below. Nothing in S1 v2 is chosen from its validation results.

- *Rule under test.* U_b = Δ̂ + t(0.9875, J − 1) · SE_b (interval (b) only).
- *Gate statistic (D22).* *Interior scenarios:* x = #{U_b < δ}, as in S1 v1; their truth is above δ with confidence (L > δ), so these are false exclusions. *Boundary scenarios:* x = #{U_b < T⁺}, where T⁺ = T̂ + t(0.975, R − 1) · SE_T is the one-sided 97.5% upper bound of the scenario's truth. This counts replications whose bound falls below the truth itself, with the truth's estimation error resolved in the conservative direction. Whether the actual truth is slightly above or below δ, a pass then bounds the upper-tail error P(U_b < true Δ) at that truth. Under the stated local location equivariance it bounds the error at δ. The raw count #{U_b < δ} is reported alongside, descriptively. *Two confidence layers, stated separately:*
  - **Truth layer.** T⁺ is a nominal one-sided 97.5% upper bound of the truth (t(0.975, R − 1)). It is approximate under precision stopping and the retune.
  - **Count layer.** The Clopper–Pearson bound on the count is a one-sided 95% bound, conditional on the threshold T⁺.
  - The certification argument is conditional on T⁺ covering the truth. No single combined level is claimed; under ideal fixed-look coverage a union bound gives at least about 92.5% joint coverage, not 95%.
- *Why not a symmetric reading.* With a truth window around δ alone, a truth above δ lowers #{U_b < δ}, so a rule with 3% error at δ could pass at a truth 0.0004 above δ with probability of about 0.58 (Reviewer ML's counterexample). Counting against T⁺ removes that route. A one-sided window below δ would avoid it too, but on the S1 v1 records it made the gate very sensitive to the placement offset (plug-in pass probability about 0.29 at 0.0006 below δ), so it is not used.
- *Unchanged.* Generator, the 18 scenarios with their stresses and τ grid, interior offset (δ + 0.002), the fixed search and its counters, the gate (x ≤ 16 of 1,000, Clopper–Pearson bound ≤ 0.025 in each of the 16 gated scenarios), and the requirement that all 18 truths are confirmed. The gate is not loosened.
- *Boundary truth at δ (D22).* No generator with exactly known truth is available for fitted LR learners, so the boundary truth is placed by a window centred on δ.
  - *Target and tolerance.* The tuning target centre for the 12 boundary scenarios (1–5, 9, 10–14, 18) moves from δ − 0.0013 to δ. The truth criterion becomes |T̂ − δ| ≤ 0.0004, with the combined SE ≤ 0.00015. The window keeps the truth close to δ, so the local equivariance assumption covers a small neighbourhood; certification no longer depends on the sign of the offset.
  - *Truth precision.* The truth uses R = 40 independent reference populations of 200,000 patients each (t(0.975, 39) = 2.023). Draws are added in blocks of 10 per population (400 in total), up to 2,500 per population (100,000 in total), until the combined SE ≤ 0.00015.
  - *Preflight from the frozen v1.3 truth records.* Single-population reference SDs implied by the v1.3 reference components run up to about 0.00068 (scenarios 14 and 18; noisy, from ten means). Scenario 18 has per-fit SD 0.0183. With R = 40 that gives a reference component of about 0.00011, and with 100,000 draws a training component of about 0.00006, so the combined SE is about 0.00012, under the 0.00015 cap. R = 20 would have left a reference floor of about 0.00015 (Reviewer ML), which is why R and the cap changed now, before any v2 result. If the cap is still not met within 100,000 draws, the truth is unconfirmed, S1 v2 is inconclusive, and option B applies. A larger T⁺ from a larger SE only makes the gate stricter.
  - *Placement precision.* Stage B targets an estimated training-draw SE of 0.0001: n_B = max(400, ⌈(SD_A / 0.0001)²⌉), cap 100,000. Stage-B draw i is evaluated on tuning population i mod 10 of ten tuning populations, so the tuning-population error also averages down. Acceptance: within 0.00005 of δ, at most 16 steps. Stage A is unchanged, with centre δ.
  - *Why this tolerance.* With placement SD about 0.00012 (D) / 0.00014 (F) and truth SE ≤ 0.00015, T̂ − δ has SD at most about 0.0002. A correctly placed scenario lands within ±0.0004 in about 95% of attempts (more for the low-SE stable scenarios), and one retune is allowed (unchanged counters). The true offset is then at most about 0.0004 + 2.023 × 0.00015 ≈ 0.0007 in either direction: the neighbourhood the equivariance assumption has to cover.
  - *Reading.* A pass certifies, in these synthetic scenarios, an upper-tail error of at most 0.025 for the bound against the true Δ, at the two stated levels: a 95% Clopper–Pearson count bound, conditional on the nominal 97.5% truth bound T⁺ covering the truth. It transfers to δ under the stated local equivariance. It is not an exact, assumption-free boundary rate, and it is reported with both levels. Per scenario: T̂ − δ, SE_T, T⁺, the gate count, the raw count #{U_b < δ}, and the count against T̂.
  - *Feasibility (exploratory, on the S1 v1 records; not validation).* Re-scoring S1 v1's interval (b) at one-sided 0.0125 against T⁺ (using the v1.3 truth SEs, capped at 0.00015) gives counts of 0–12 in the 12 boundary scenarios: scenarios 1, 2 and 3 have 11, 12 and 7; all others ≤ 4. The plug-in probability that all 12 pass is about 0.85; this is optimistic, because the same records motivated the rule.
- *Interior and zero scenarios (6, 7, 15, 16; 8, 17).* Their v1.3 tunings and truths are reused. Their targets, generator and truth criteria are unchanged; their tuning and truth streams are independent of every validation replication; and their acceptance did not depend on the decision rule. Their v1.3 validation records were seen and helped motivate v1.4, so they are **not** reused: all 18 scenarios get fresh validation replications.
- *Interval (a) not recomputed (D24).* Interval (a) is no longer part of the rule. Its S1 v1 behaviour (coverage 0.92–0.96 against its conditional target) stands as its descriptive record, and dropping its 2,000-resample bootstrap removes most of the replication cost. Reported per scenario: (b)'s exclusion count and Clopper–Pearson bound, upper-tail error and two-sided 97.5% coverage against the unconditional truth, the lower-tail rate of a false "gain of δ or more shown" (lower 97.5% limit ≥ δ), the false "higher" rate at 8 / 17, widths, the late-like arm, and M1–M4 (M4 without the conditional truth).
- *Seeds (fresh, disjoint from every earlier stream).* Stage A 50,000,000 + 100,000·s + i. Stage B 60,000,000 + 100,000·s + i, with tuning populations 59,000 + q (q = 0–9); the Stage-A tuning population stays 19,999. Truth populations 69,000 + r (r = 0–39), retune 69,100 + r. Truth draws 70,000,000 + 40·j + r, retune 71,000,000 + 40·j + r (j ≤ 2,499). Validation replication i (1–1,000) of scenario s: 200,000,000 + 100,000·s + i.
- *Cost (estimate, from measured v1.3 and S1b timings).*
  - *Re-tuning and truth (12 boundary scenarios).* v1.3 measured 2.6 CPU-h for their Stage A and 17.9 CPU-h for their Stage B and truth together (scenarios 9 and 18: 9.9 and 6.9). Stage B draws scale by 2.25 (SE 0.0001 instead of 0.00015). The high-SD truths (9, 18) may use the full 100,000 draws, at about 0.18 CPU-s per draw (v1.3 scenario 9), or about 5 CPU-h each. Expected about 50 CPU-h; about 95 with a retune in scenarios 9 and 18.
  - *Validation (18 × 1,000).* S1b measured 140.6 CPU-h at 20 concurrent workers on 14 physical cores (contention), against a benchmark extrapolation of 76.5 CPU-h at 10 workers. S1 v2 runs at most 12–14 workers, one per physical core. With the bootstrap the replication cost would be about 80–100 CPU-h; without it, it is lower, and is measured by a 10-replication benchmark recorded before the run.
  - *Total and wall clock.* Expected at most about 150 CPU-h (50 + at most 100); about 195 CPU-h in the adverse tuning case. Wall clock about 3–4 h for tuning and truth plus about 5–7 h for validation, about 8–11 h in total on the current machine.
- *Outcome.* If all 18 truths are confirmed and all 16 gated scenarios pass, the v1.4 rule is the confirmatory H1 decision. Otherwise the fallback below applies.

*If S1 v2 fails or is inconclusive (D23):* the analysis automatically follows option B (section 2). Both intervals are nominal, the primary claim is "the nominal 95% intervals exclude an AUROC gain of 0.02" with no certified error rate, and S1 v1 and S1 v2 are reported in full. There is no further S1 revision, and nothing is chosen from real results. (S1 v1's own failure rule, "revise, review and re-approve", was applied once, producing v1.4; it does not apply again.)

The same two intervals are computed for every secondary metric and for differences in Brier and ECE.

**Multiplicity.**

| Family | Handling |
|---|---|
| H1 global claim (3 designs) | intersection-union test, each design's interval (b) at one-sided 0.0125 against a target error of at most 0.025 (rate bounded by S1 v2); no adjustment. Under option B: descriptive, both 95% intervals |
| Superiority family F, enumerated now: the 11 fusion-vs-image contrasts in H1 (late, concat, FiLM; `diabetes_icdr2`), H2a (same 3; `all_icdr2`), H2b (same 3; `diabetes_icdr1`) and H3 (RETFound late, concat) | Holm ([Holm, Scand J Stat 1979;6(2):65–70](https://bibbase.org/network/publication/holm-asimplesequentiallyrejectivemultipletestprocedure-1979)) across all 11, whatever their results, separately for three one-sided nulls: Δ ≤ 0 ("higher" direction), Δ ≥ 0 ("lower" direction), Δ ≤ δ ("gain of δ or more shown"). The family-wise one-sided level is 0.0125 since v1.4, matching the H1 bound, and 0.025 under option B. Per-contrast p (since v1.4) = the t p-value of interval (b), from (Δ̂ − θ0)/SE with J − 1 df. Under option B, as in v1.3: the larger of (b)'s t p-value and the bootstrap p = (1 + #{replicates on the null side of θ0}) / (B + 1). These are three families of 11 tests, each at its stated family-wise level, not one 33-test family. Because the p-values are nominal (not checked by S1), Holm-surviving statements are worded as nominal. |
| H4–H8, all secondary metrics, controls | both intervals reported unadjusted (interval (b) states the result, (a) descriptive), labelled secondary, number of comparisons stated; no confirmatory claims |
| Subgroups (section 8) | descriptive only, no tests |

## 8. Subgroups

Variables: sex; age band (< 50, 50–64, ≥ 65); age missing (its own band, as in phase 1); camera (not a model input).

- *Estimate, primary rule (within fold).* For each fit, subgroup AUROC and Δ are computed on that fit's test fold when the subgroup has at least 10 positive and 10 negative images there; eligible folds are averaged with equal weight, and the number of eligible fits is reported.
- *Fallback (pooled, descriptive).* If fewer than half the fits are eligible, the recalibrated test-fold predictions of each repeat are pooled over its 5 folds and AUROC is computed on the pool, then averaged over repeats. This is a different estimand (cross-fitted predictions from different models, compared across folds); it is labelled "pooled, descriptive", and a gap between it and the overall AUROC is not read as evidence of disparity.
- *Uncertainty.* The two section-7 methods restricted to the subgroup: the bootstrap as in (a) (a replicate where an eligible fold-subgroup lacks a class is skipped and counted; more than 5% skipped flags the interval); the corrected t over the eligible fits' Δ (not computed for the pooled fallback).
- *Support and suppression.* Effective patient and positive/negative counts are reported, subject to the existing rules (`eval.min_cell: 10`): a cell with n < 10, or with fewer than 10 positives or negatives, is written as `suppressed`, complementary cells are hidden so a hidden count cannot be recovered by subtraction, and a cell with hidden counts has its metrics hidden. Counts are per repeat (= cohort counts), never summed over repeats.
- *Interpretation.* Exploratory. Phase-1 observations (Nikon 0.956 vs Canon 0.982 and missing age 0.955 on the full cohort; < 50 at 0.855 for ICDR ≥ 1) are re-estimated with intervals, not tested. Camera and age missingness may overlap, so their aggregate cross-table (suppressed as above) is shown.

## 9. What would change the conclusion, and how null or negative results are reported

**Pre-specified readings** (states as defined in section 2; interval (b) at the section-2 levels since v1.4, or both 95% intervals under option B):

| Result | Reading |
|---|---|
| Any H1 design in state "gain of δ or more shown" | The phase-1 conclusion is refuted for that design; this becomes the paper's main result. |
| Any H1 design "inconclusive" | The primary claim is not made. The paper reports "inconclusive" with the intervals; it does not say that fusion does not help. |
| All H1 designs "gain of δ or more excluded", S1 v2 passed | The primary claim is made with the wording of D1, limited to these designs, the four fields, this recipe and BRSET v1.0.2, with the S1 v2 error bound stated. |
| Option B in force (S1 v2 failed or inconclusive), and both nominal 95% intervals below +δ for all H1 designs | Worded only as: "the nominal 95% intervals exclude an AUROC gain of 0.02 for each fusion design". No error rate, no "confirmatory", no "excluded under this procedure" without "nominal". |
| H3 "inconclusive" | Reported as inconclusive for the frozen probe; not a counterexample. |
| H3 "gain of δ or more shown" | Reported as a gain under the frozen-probe regime; the H1 claim is then explicitly limited to EfficientNet-B0. |
| H7 direction "higher" or "lower" | The concat fusion differs from image only even with shuffled metadata (for this shuffle); H1 concat results are then also read against H8. If equivalence "within ±δ" also holds, both facts are reported. |
| H7 direction "not established" (with or without "within ±δ") | Reported as such; no architectural conclusion is drawn. |
| C2b permutation Δ near 0 for a fusion model | Its result is described as "this model makes little use of the metadata", not as "the metadata carries no extra signal". |
| H5 "late fusion has a lower Brier score than the image-logit LR after recalibration" | Reported with that wording, without claiming a cause; calibration itself is described from ECE, calibration-in-the-large, slope and plots. |
| H5 "inconclusive" | Reported as inconclusive; the phase-1 observation is not attributed to recalibration. |
| H6 "contribution shown" or "inconclusive" | Reported either way; the feature groups' contribution is not attributed to missingness unless the optional M3/M4 contrasts (D12) support it. |

**Reporting rules.**

- Every pre-specified analysis is reported in the paper whatever its result, with point estimate, both intervals, state and attributes, in one main-text table for H1–H3 and a full table in the appendix for the rest. No pre-specified analysis is dropped.
- "No effect" and "no meaningful gain" are never written. The only bounded wording is that of D1.
- Every run, including failed or aborted ones, gets its aggregate report committed and a line in section 10.
- Secondary and post-hoc analyses are labelled as such in text and tables.
- S1 v1 is reported in full in the paper (per-scenario counts and Clopper–Pearson bounds, both intervals' coverage), together with the fact that v1.4 was designed after those synthetic results, the exploratory diagnostic labelled post hoc, and S1 v2 as the validation of the revised rule.

## 10. Deviations policy

- **Freeze, step 1 (design approval).** The PI approves this plan: the approval is recorded below with date and commit hash, and the commit is tagged (`sap-phase2-v1` for v1.0; `sap-phase2-v2` for the re-approved v1.1; earlier tags are kept, never moved). A public, timestamped registration is recommended (D10; TRIPOD+AI 18c protocol, 18d registration).
- **Pre-run tasks, after step 1:** run S1 (section 7) and record its results and measured CPU-hours; record the D5 RETFound transform, pooling and weight terms; run the schema stage, which must reproduce the section-3 counts, and record the within-patient metadata disagreement count and the resulting canonicalisation rule (section 3, D9); if D7 = yes, confirm the mBRSET harmonisation against the file; record the D3 epoch count *E* and the D13 scope.
- **If S1 fails or is inconclusive, or a pre-run task forces a change to the design or claim:** no confirmatory phase-2 analysis starts. The PI is told; the SAP is revised, reviewed again and re-approved from step 1. This was applied once, after S1 v1 (v1.4). **From v1.4, a failed or inconclusive S1 v2 leads automatically to option B (D23)**, recorded in the log and in the final operative version; there is no further revision.
- **Freeze, step 2 (final operative version).** The version that holds the S1 results and every pre-run record above is signed off by the PI below, tagged `sap-phase2-run` (an immutable tag that is never moved), and the registration of D10 is updated to that version. No phase-2 training or evaluation on real data starts before step 2.
- **Ethics gate (D15, since v1.4).** No phase-2 analysis on real data (BRSET or mBRSET) starts until there is a written decision from Telkom University's Research Ethics Committee (KEP): prospective approval, an exemption, or a statement that the work is outside KEP review. This is in addition to the S1 v2 gate and the step-2 sign-off. Synthetic work (S1 v2, code and tests on synthetic data) may proceed. The KEP decision is recorded in the final operative version and in the log.
- **First phase-2 run** = the first execution of any phase-2 training or evaluation on real BRSET data. Before it, only `--stage schema` may run on real data, and phase-2 code is tested on synthetic data only. A real-data smoke run (1 epoch, 128 px) after step 2 is a pipeline check only; its metrics are not used for any decision, and any change after it is a deviation.
- **Any change after the first phase-2 run** (design, metric, margin, model, cohort, exclusion, seed, number of fits, scope cut, or a code change that affects results) is appended to the log below with date, section, what changed, why, and which results had been seen. Deviations are listed in the paper. The approved text is not edited. This follows the Edinburgh CTU SAP SOP ([ECTU SOP ST_04 v7.0](https://edwebcontent.ed.ac.uk/sites/default/files/atoms/files/ectu_sop_st_04_statistical_analysis_plans_v7.0.pdf)): changes before lock get a new SAP version (§4.7.1); changes after lock "should be justified and fully documented" (§4.7.2).

**Approval**

| Step | Role | Name | Date | Commit | Tag |
|---|---|---|---|---|---|
| 1 Design approval, v1.0 (superseded for S1 by v1.1) | PI | Jian Hazel Sitorus | 2026-11-15 | content reviewed at `352beac` | `sap-phase2-v1` |
| 1 Design re-approval, v1.2 (S1 revised in v1.1, truth accounting corrected in v1.2) | PI | Jian Hazel Sitorus | 2026-11-15 | content reviewed at `b93835e` | `sap-phase2-v2` |
| 1 Design re-approval, v1.3 (S1 tuning rule revised) | PI | Jian Hazel Sitorus | 2026-11-15 | content reviewed at `b1e8194` | `sap-phase2-v3` |
| 1 Design re-approval, v1.4 (decision interval (b) at one-sided 0.0125, S1 v2, fallback B) | PI | Jian Hazel Sitorus | 2026-11-16 | content reviewed at `6b7f389` | `sap-phase2-v4` |
| 2 Final operative version (S1 v2 passed, or option B in force; pre-run records complete) | PI | | | | `sap-phase2-run` |

**Deviation and pre-run version log**

| Date | Section | Change | Reason | Results seen at the time |
|---|---|---|---|---|
| 2026-11-15 | 7 (S1), with references in the header, 3 (mBRSET harmonisation row), 10, 11 and 12 | **v1.1, pre-run version change.** S1 generator replaced: a second patient-level latent v that the image does not see; signal in m1, m3 and m4 with κ = 0.99; in design F, m3/m4 missingness driven by a simulated diabetes status. The effect knob is now λ instead of κ. The interior offset drops from δ + 0.01 to δ + 0.002 (D19). The 0.97 instability scenarios use the largest feasible τ; a new gated scenario 9 / 18 tests phase-1-scale instability at image AUROC 0.93 (D20). Truth windows widened and SE cap tightened (0.0003, up to 5,000 draws). Separate tuning population. Engineer's choices (a)–(g) settled; pre-run measurements M1–M3 added. Section 3 also records the PI's mBRSET header check. | S1 was inconclusive under the v1.0 generator: Engineer ML measured gain ceilings of 0.0031–0.0206 (oracle score) and 0.0006–0.0115 (LR fusion arm) against targets of 0.02 and 0.03 (no κ root), and a truth window the instability stress would hit only about 75% of the time. PI decision 2026-11-15: revise S1; the design must be re-approved (tag `sap-phase2-v2`). | No validation replication of S1 and no phase-2 real-data result. Only the Engineer's synthetic tuning measurements and the PI's mBRSET header check (aggregate) had been seen. |
| 2026-11-15 | 2 (decision-rule wording), 7 (S1), 10, 11, 12 (D16, D19, D20 wording; v1.2 note) and the header | **v1.2, pre-run version change.** Truth accounting: ten independent reference populations, with a combined SE that includes reference-population and training-draw error; bound-based truth criteria (boundary U < δ, interior L > δ); both components and the clearance recorded (M1). Boundary exclusions are reinterpreted as a near-boundary diagnostic, and the "only slightly" inflation claim is removed. The τ / λ search is frozen (grid, brackets, tolerances, selection rules; M2/M3), and fallbacks are labelled by achieved SD. The surrogate is qualified and its structure recorded (M4). Citation fixes: the PLOS source for diabetic-only recording, the 88/89% match stated as by construction, and the v1.0 ceiling ranges reconciled. | Reviewer ML v1.1 review (blocking: truth-window confidence omitted reference-population error, measured at about 0.000187 for D and 0.000309 for F; minor: surrogate fidelity wording, the largest-SD search rule) and the citation check (2 corrections). | No S1 validation replication and no phase-2 real-data result. Only synthetic diagnostics (the Engineer's, the reviewer's and the Methodologist's) and the PI's mBRSET aggregate checks had been seen. |
| 2026-11-15 | 7 (S1 fixed search, tuning-stream and retune seed notes, cost), 10 and the header | **v1.3, pre-run version change.** The S1 tuning rule is revised: common random numbers within each stage; Stage A screens every τ with 400 draws; Stage B places the candidate with n_B = max(400, ⌈(SD_A / 0.00015)²⌉) draws (cap 40,000), so the placement SE is at most 0.00015, within 0.0001 of the centre, in at most 16 steps. A not-placeable candidate does not use the retune; 3 of them make S1 inconclusive. The rule applies to all 18 scenarios, all are re-tuned and re-confirmed with fresh seeds, and the v1.2 results are superseded. Tuning cost about 45 CPU-h expected; scenario-based examples about 90 (adverse case) and about 115 (full cap). The truth criteria, retune rule, gate and scenario set are unchanged. Also removed a duplicated heading line. *Pre-approval revision (same v1.3), after Reviewer ML's v1.3 review:* the truth draw budget is raised from 5,000 to 20,000 (2,000 per population), because SD 0.0263 needs about 8,000 draws and SD 0.030 about 10,400 to reach the 0.0003 cap. Truth draw seeds moved to 40,000,000 / 41,000,000 + 10·j + r so they stay disjoint. Truth cost about 1 CPU-h expected, at most about 13. Stage B precision is worded as an estimate and the achieved Stage-B SD/SE recorded. Counters are cumulative and discarded candidates logged. The 105 CPU-h figure is relabelled an estimated adverse case, with a full-cap figure of about 115 CPU-h for tuning. *Second pre-approval correction (same v1.3), after Reviewer ML's re-review:* cost wording only. The truth cost is restated as about 0.9 CPU-h expected, about 3.3 adverse case and about 27 count-based ceiling, replacing 'at most about 13'. The stale five-candidate adverse case (105 CPU-h) is replaced by the four-candidate counter maximum (about 90 CPU-h). | S1 under v1.2 was inconclusive. In scenario 9 (D, image AUROC 0.93, per-fit SD 0.022–0.026), both the selected candidate (τ 1.0, T̂ 0.01445) and the retune (τ 1.2, T̂ 0.01565) failed the boundary criterion T̂ ≥ 0.018. The 100-draw tuning mean (SE about 0.0023) accepted on noise (Engineer ML report). PI decision 2026-11-15: keep scenario 9 and fix the tuning rule; re-approval needed (tag `sap-phase2-v3`). | No S1 validation replication and no phase-2 real-data result. Seen: the v1.2 S1 tuning and truth records (all synthetic), M4 and the benchmark timings. |
| 2026-11-15 | 1 (Question) | **Editorial clarification, no analysis change.** "raise detection of referable diabetic retinopathy" is reworded as "raise image-level classification of referable diabetic retinopathy (… a binary label per image, not lesion localisation or object detection)". Estimand, data, models, metrics and decision rules are unchanged. | PI request: "detection" could be read as object detection (e.g. YOLO) by an ML audience; the task is image-level binary classification. Recorded by the Manager on the PI's instruction. | S1b gate run in progress (no results seen); no phase-2 real-data result. |
| 2026-11-16 | 1 (target row), 2, 7 (inference, S1 v2, fallback, multiplicity), 9, 10, 11, 12 (D16; new D21–D24) and the header | **v1.4, pre-run version change.** The H1 decision interval becomes (b) alone at one-sided 0.0125 (t(0.9875, 24) = 2.391; t(0.9875, 4) = 3.495); (a) becomes descriptive. S1 v2 re-validates the rule: boundary truths centred on δ (\|T̂ − δ\| ≤ 0.0004, combined SE ≤ 0.0001, 20 reference populations; Stage B to an estimated SE of 0.0001 on ten tuning populations); the 12 boundary scenarios are re-tuned, the interior and zero scenarios' tunings and truths are reused, all 18 get fresh validation; fresh disjoint seeds; (a) not recomputed. Generator, scenarios, stresses and gate unchanged. Pre-specified fallback: if S1 v2 fails or is inconclusive, option B (nominal intervals) applies automatically. Cost: expected at most about 145 CPU-h (about 190 adverse), about 8–11 h wall. *Pre-approval revision (same v1.4), after Reviewer ML's v1.4 review:* with a window symmetric around δ, a truth above δ could let the gate pass while the error at δ exceeds 0.025. The boundary gate now counts U_b < T⁺ (the conservative upper truth bound), the certified quantity is stated as the upper-tail error against the true Δ (transferred to δ under assumed local location equivariance), and the raw count against δ is descriptive. Truth precision: R = 40 reference populations and a combined-SE cap of 0.00015, from the frozen v1.3 reference components (scenarios 14 and 18). Holm direction and "gain shown" families at family-wise one-sided 0.0125 (0.025 under option B), with the three levels distinguished. Exploratory feasibility on S1 v1 records: plug-in pass about 0.85. Cost: expected at most about 150 CPU-h (about 195 adverse). *Final pre-approval edits (same v1.4), PI decision 2026-11-16:* the S1 v2 gate states its two confidence layers separately (nominal 97.5% truth bound; 95% Clopper–Pearson count bound, conditional on it; no combined level claimed), per Reviewer ML. D15 records the KEP exchange of 2026-11-15/16 and adds an ethics gate: no phase-2 analysis on real data before a written KEP decision; synthetic work may proceed. Section 11 states that phase 1 ran before any ethics review and that publication depends on KEP. | **S1 v1 failed** (S1b report, 2026-11-16; outputs at commit 1803460). Gated scenarios 1, 2, 3, 4, 10, 11 and 12 exceeded the bound: x = 53, 74, 52, 20, 32, 19 and 40 of 1,000 (Clopper–Pearson 0.066, 0.089, 0.065, 0.029, 0.043, 0.028, 0.052). Scenarios 5, 6, 7, 9, 13, 14, 15, 16 and 18 passed (x 0–8). All 18 truths were confirmed. The Methodologist's diagnostic (exploratory, on the same records) attributed 70–90% of each failing count to the boundary truth sitting 0.6–1.0 SD below δ, found (b) binding and conservative (coverage 0.974–0.997) and (a) undercovering (upper tail 0.029–0.064), and showed that the 16-scenario gate needs a true error of about 1%. PI decision 2026-11-16: option A with a pre-specified fallback to B. | All S1 v1 synthetic validation records, gate and summaries, and the diagnostic; **v1.4 was designed after seeing them**, so S1 v2 on fresh seeds is the validation. No phase-2 real-data result. |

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
| Paper only | 1 title, 2 abstract, 17 ethics (D15), 18a funding, 18b conflicts of interest, 18f code, 19 patient and public involvement (none), 20a/21 flow and numbers, 20b/20c participant characteristics, 22 model specification, 23b heterogeneity results, 24 updating, 27a/27b | 1, 2, 6 (study goal), 32 (evaluation on internal data), 35 (numbers of patients and examinations), 43 (software, model, data availability), 44 (funding) |

The DUA requires code associated with a publication to be released in an open repository ([DUA 1.5.0](https://physionet.org/about/licenses/physionet-credentialed-health-data-license-150/)).

**Limitations (known now).**

- One dataset. Phase 2 re-uses the data that generated the phase-1 hypotheses; only mBRSET is other data, and its participant overlap with BRSET cannot be checked from IDs. External validation is best done by independent investigators ([Collins et al., BMJ 2024;384:e074819](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854/)).
- Reference standard: a single retinal specialist per image, no published grader agreement.
- The plan's author has seen the phase-1 results (ECTU §4.6.1; D14).
- Ethics. Phase 1 ran on BRSET before any institutional ethics review. On 2026-11-16 Telkom University's KEP replied that an ethics letter cannot be issued retrospectively for research already under way, and that review must be requested before research or data collection begins. Publication therefore depends on KEP's answer to the PI's two questions (D15). If KEP declines both, the work is reported as a non-published portfolio / technical report, or a new prospective study is designed (a PI decision at that point).
- S1 v1 (v1.3 rule: both 95% intervals) failed its gate in 7 of 16 gated scenarios (x = 19–74 of 1,000). The v1.4 rule was designed after seeing those synthetic results; its only validation is S1 v2 on fresh seeds. If S1 v2 fails, the primary result is nominal (option B). The paper reports S1 v1 in full.
- Only the H1 decision can have a bounded error rate, and only if S1 v2 passes, in the simulated scenarios with simpler learners; every other interval is nominal (sections 2 and 7). Interval (a) under-covers its conditional target (S1 v1) and is descriptive only. At image AUROC 0.97, S1 can test only boundary-level per-fit variability below phase 1's; phase-1-scale variability is tested at image AUROC 0.93 only. S1 is a synthetic surrogate matched on aggregate rates. S1 v1's boundary results were near-boundary diagnostics. S1 v2 certifies an upper-tail error against the scenarios' truths (counted against a conservative truth bound); its transfer to the boundary δ rests on an assumed local location equivariance within about ±0.0007.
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

**PI decisions, 2026-11-15 (design approval, step 1):** D1 δ = 0.02, with the excluded-bound wording only. D2–D18 as recommended below. D7: the PI applies for mBRSET access; mBRSET is included as descriptive external evaluation only if access is granted before the first phase-2 run, otherwise it is a stated limitation. D10: the OSF registration is done by the PI. D15: the PI records the institutional ethics decision before submission.

**PI decisions, 2026-11-15 (design re-approval of v1.2, step 1, tag `sap-phase2-v2`):** D19 interior offset δ + 0.002 as recommended. D20 gated scenario 9 / 18 at image AUROC 0.93 as recommended. D1–D18 unchanged; D16 as reworded in v1.2.

**PI decision, 2026-11-15 (design re-approval of v1.3, step 1, tag `sap-phase2-v3`):** the revised S1 tuning rule and truth budget are approved; no D item changes.

**PI decision, 2026-11-16 (design re-approval of v1.4, step 1, tag `sap-phase2-v4`):** D21–D24 as recommended; D15 updated with the KEP ethics gate; D16 as reworded in v1.4.

**v1.4 (pending re-approval):** D15 (ethics gate) and D16 (decision interval and level) are updated. D21–D24 are new. D1–D14 and D17–D20 stand.

**v1.1 and v1.2 (pending re-approval):** D1–D18 stand as decided. D16's decision is unchanged; its wording is updated because the S1 revision forces it (v1.1: 16 gated scenarios instead of 14; v1.2: what S1 bounds is stated as a near-boundary exclusion frequency in synthetic surrogate settings). D19 and D20 are new and need the PI's decision; v1.2 tightens their wording only.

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
| D9 | Where to run the trained shuffled-metadata control (C2a), and how to canonicalise per-image metadata? | **C2a on `diabetes_icdr2` and `all_icdr2`; test-time permutation (C2b) everywhere. If any patient's images disagree on a field, every arm (real and shuffled) uses the first-image tuple** (section 3), decided from the aggregate disagreement count before the first run. |
| D10 | How to timestamp the plan? | **Git tag `sap-phase2-v1` plus an OSF registration of this file under embargo** (allowed for up to 4 years; anonymised view-only links suit double-blind review; [OSF Help](https://help.osf.io/article/330-welcome-to-registrations)). The file holds no data. |
| D11 | Exclude images by quality? | **No** (keeps phase-1 comparability; `quality` stays unread). |
| D12 | Full-cohort metadata: set for H2a, and the optional indicator-only controls? | **M0 for H2a; add the optional M3 and M4 LR contrasts** (CPU only), so any attribution to missingness indicators rests on a contrast that isolates them. |
| D13 | Compute budget and scope? | **Approve ≈ 59–123 GPU-h at *E* = 10 without mBRSET (estimate)**; record any cut, in the section-4 order, before the first run. |
| D14 | Independent check of the plan? | **Reviewer ML and the Citation & Reporting Checker review each version before your approval**; the paper states that no statistician blind to phase 1 was available (ECTU §4.6.1). |
| D15 | Ethics determination? | **Updated in v1.4.** Facts: on 2026-11-15 the PI asked Telkom University's Research Ethics Committee (KEP, via PPM) about an exemption for this secondary-data research. On 2026-11-16 KEP replied that an ethics letter cannot be issued retrospectively for research already under way; review must be requested before research or data collection begins. The PI is now asking KEP (a) whether analysis of de-identified secondary data from a credentialed repository falls within KEP review, and (b) whether phase 2, not yet run on any real data, can be reviewed prospectively. mBRSET has been downloaded and only structurally checked (column names, image count, value domains); it has not been analysed. **Rule: no phase-2 analysis on real data (BRSET or mBRSET) starts until KEP gives a written decision (prospective approval, exemption, or outside KEP review), in addition to the S1 v2 gate and the final operative sign-off (section 10).** Synthetic work may proceed. The dataset's own approval (UNIFESP CAAE 33842220.7.0000.5505) is cited in the paper. If KEP declines both (a) and (b), the work is reported as a non-published portfolio / technical report, or a new prospective study is designed (a PI decision then). Phase 1's run before any ethics review is stated as a limitation (section 11). |
| D16 | Inference for the primary claim, and its gate? | **Updated in v1.4: H1 is decided by interval (b) alone at one-sided 0.0125 (D21); interval (a) is descriptive. The rule's upper-tail error (and, under local location equivariance, its boundary error) is supported only by S1 v2 (D22): 16 gated scenarios × 1,000 fresh replications, Clopper–Pearson bound ≤ 0.025 in each, all 18 truths confirmed. If S1 v2 fails or is inconclusive, option B applies automatically (D23).** All other intervals are nominal. *(v1.3 decision, superseded: both 95% intervals, gated by S1 v1, which failed.)* Remaining alternative: bootstrap refitting of the whole procedure (cleaner, but hundreds of extra network fits, not feasible on one GPU). |
| D17 | Crossed seed block? | **Yes** (30 networks, about 4–8 GPU-h, folds and seeds fixed in section 4); first to cut if compute is short. |
| D18 | A Brier margin for H5? | **None: H5 stays estimation only** (no justified Brier margin exists). |
| D19 | S1 interior offset (new in v1.1), given that δ + 0.01 = 0.03 is unreachable at image AUROC 0.97? | **δ + 0.002 (Δ = 0.022)**, which the scratch ceilings allow in every 0.97 setting without instability; with instability, M1/M2 decide (S1 is inconclusive if the target is not reached). Alternative: drop the interior scenarios and claim a least-favourable boundary instead; not recommended, because no such argument has been shown for these resampling intervals. |
| D20 | How to test phase-1-scale training instability, which the boundary ceiling at image AUROC 0.97 does not allow (new in v1.1)? | **Add gated scenario 9 / 18 at image AUROC 0.93 with target per-fit SD of Δ 0.019 (D) / 0.009 (F)**, selected by the fixed search and labelled by the SD it actually achieves (M3); S1 is inconclusive if the truth-stream SD is below the run-matched phase-1 SD (0.009 D / 0.005 F). This is the only S1 scenario that departs from image AUROC 0.97. Alternative: test instability only at the largest SD feasible at 0.97 (about 0.0015–0.004), and state that phase-1-scale variability is untested. |
| D21 | H1 decision interval and level (new in v1.4)? | **Interval (b), the corrected repeated-CV t-interval, alone, at one-sided 0.0125: U = Δ̂ + t(0.9875, J − 1)·SE, with t = 2.391 (df 24) or 3.495 (df 4).** (b) is the interval that bound the v1.3 rule and was conservative against its target in S1 v1; 0.0125 aims at a true error of about 1%, which the 16-scenario gate can certify. Cost on real data: bound 16–26% further above Δ̂; H1 needs observed Δ ≤ about +0.004 (estimate). Alternatives: keep the joint rule at 0.0125 (no gain, since (a) does not bind); (b) at 0.025 (fails the gate even with the truth at δ, on S1 v1 records). |
| D22 | How to place the S1 v2 boundary truth, and what to count (new in v1.4; revised before approval)? | **Truth window centred on δ (\|T̂ − δ\| ≤ 0.0004; combined SE ≤ 0.00015 from 40 reference populations; Stage B to an estimated SE of 0.0001 on ten tuning populations). The boundary gate counts U_b < T⁺ = T̂ + 2.023·SE_T, a conservative upper truth bound, so a truth above δ cannot ease the gate. The certified quantity is the upper-tail error against the true Δ, transferred to δ under assumed local location equivariance.** Alternatives: a one-sided window below δ (placement-sensitive; plug-in pass about 0.29 at 0.0006 below δ on S1 v1 records); a generator with exactly known truth (not available for fitted LR learners). |
| D23 | What if S1 v2 fails or is inconclusive (new in v1.4)? | **Option B automatically: both intervals nominal; primary claim "the nominal 95% intervals exclude an AUROC gain of 0.02"; no certified error rate; S1 v1 and v2 reported in full; no further S1 revision.** |
| D24 | Compute interval (a) in S1 v2 (new in v1.4)? | **No.** (a) no longer decides anything; its S1 v1 record stands. Dropping its bootstrap removes most of the replication cost. Alternative: keep it for a second descriptive coverage record (up to the S1b replication cost, about 80–100 CPU-h at 12–14 workers). |
