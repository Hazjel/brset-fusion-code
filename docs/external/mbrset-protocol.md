# Protocol: external validation of the locked models on mBRSET

Written 2026-12-04, before any mBRSET file was downloaded or opened by anyone in this project. The command `python -m brset_fusion.external` records the sha256 of this file in its lock, so a later change to the protocol shows in the report and in the git history.

Background on the data set, its licence and its label columns: [`mbrset.md`](mbrset.md).

Amended once, on 2026-12-04, still before any mBRSET file was downloaded or opened: two secondary analyses were added (section 10a: a reference label that includes macular oedema, and descriptive subgroups by sex and age band). The primary analysis, the hypotheses, the margin and the lock are as first written.

Amended a second time on the same day after review, still before any mBRSET file was downloaded or opened: the CNN input reproduces the image cache of the holdout (section 5), the reasons for the margin were corrected (section 10; the margin itself is unchanged), and what H-ext1 can show was stated (sections 10 and 14).

## 1. Aim

To apply the models of the final holdout of the diabetes cohort, unchanged, to a data set that played no part in their development: another camera type (handheld, smartphone-based), another site and campaign, labels by two graders with adjudication. This answers reviewer points M2 (no external validation), M4 (frozen model versus fine-tuned CNN on data never used before) and M7-1 and M7-4 (operating point, ungradable images).

## 2. Data

- mBRSET version 1.0 (PhysioNet, doi:10.13026/qxpd-1y65), label file `labels_mbrset.csv`. Its sha256 goes into the lock.
- All patients and all images are used. Every mBRSET patient has diabetes, which matches the cohort the models were built on. Nothing is filtered by quality, artefacts, laterality or field of view.
- Columns read: `patient`, `file`, `final_icdr`, `final_quality`. For the secondary analyses of section 10a, and only if the file has them: `final_edema`, `sex`, `age`. No other column is read, including the other clinical and demographic columns and any `referable_dr` column.

## 3. Reference standard and label mapping

mBRSET grades diabetic retinopathy on the ICDR scale, 0 to 4, the scale of `DR_ICDR` in BRSET. No conversion between scales is needed.

| `final_icdr` | Meaning in mBRSET | Target |
|---|---|---|
| 0 | no retinopathy | not referable (0) |
| 1 | mild NPDR | not referable (0) |
| 2 | moderate NPDR | referable (1) |
| 3 | severe NPDR | referable (1) |
| 4 | proliferative DR and post-laser status | referable (1) |
| empty (a missing marker of `schema.missing_markers`) | no grade | **no reference standard** |
| anything else | not documented | the command stops before the lock |

Values are compared after trimming, lower-casing and reading `2.0` as `2`, as for BRSET.

Cases that cannot be mapped, and what happens to them:

1. **Image without a grade.** It has no reference standard, so it cannot enter an accuracy metric. It is not removed from the data: every model predicts it, it is counted, it enters the "all images" patient score and the referral rates of section 8, and the report gives the share of these images that carry `final_quality = no`.
2. **Patient with no graded image.** The patient has no reference standard and enters no accuracy metric. The patient is counted and enters the referral rates.
3. **A grade outside 0 to 4.** No rule is invented for it. The command stops before the lock and names the values; the protocol is then amended in git before any prediction is made.
4. **Image whose file is missing or cannot be decoded.** No model can score it. It is left out of every analysis and counted.

A patient is referable when any graded image of the patient is referable, as in BRSET (`stage4.patient_labels`).

`final_quality`: `yes` (or `1`) means adequate for clinical assessment, `no` (or `0`) inadequate, as documented (94.3% `yes`). An empty value counts as "unknown" and is treated as adequate in section 8. Any other value stops the command before the lock.

Not used as a reference standard: `referable_dr` (present in the authors' tables, not defined, and not equal to ICDR ≥ 2). The results are therefore not comparable with baselines that use that column. `final_edema` plays no part in the primary reference standard; it enters one secondary analysis (section 10a).

## 4. Models

No model is fitted, tuned or recalibrated on mBRSET. Everything comes from the completed holdout of `configs/fm_diabetes_full.yaml`:

| Name | Unit | Role | What | Source |
|---|---|---|---|---|
| `Q0` | image | primary | frozen DINOv2-B (crop, CLS) + logistic regression | `runs/<run>/holdout/frozen.joblib` |
| `F1` | patient | primary | mean of the patient's `Q0` probabilities | derived |
| `F0` | patient | secondary | max of the patient's `Q0` probabilities | derived |
| `retfound_green` | image | secondary | frozen RETFound-Green + logistic regression | `frozen.joblib` |
| `CNN` | image | secondary | EfficientNet-B0, every layer fine-tuned on BRSET train | the checkpoint named in `frozen.joblib` |
| `F1-CNN` | patient | secondary | mean of the patient's `CNN` probabilities | derived |

Before any mBRSET label is read, the command checks that:

- `holdout_lock.json` lists its last attempt as `completed`;
- `frozen.joblib` and the CNN checkpoint have the sha256 values recorded in that lock;
- the embedding precision (fp16 on CUDA) is the one of the holdout;
- the snapshot still belongs to this config, `split.csv` and development data (`holdout.thaw`);
- the frozen models, applied to the BRSET `val_b` images, give their stored `val_b` probabilities (`holdout.verify`; tolerance 1e-6, CNN 1e-3). This shows that the weights, the libraries and the preprocessing code are the ones of the holdout.

## 5. Preprocessing

The code path and the settings of the holdout, with only the image folder changed:

- DINOv2-B: short side resized to 392 px, centre crop 392 × 392, ImageNet mean and standard deviation, CLS token.
- RETFound-Green: squash resize to 392 × 392, mean and standard deviation 0.5, mean of the patch tokens.
- CNN: short side resized to 512 px, centre crop 512 × 512, ImageNet mean and standard deviation, no augmentation.
- No retina crop, CLAHE or other fundus-specific step.

The image cache of the CNN. The holdout config sets `paths.cache_dir`. With it, `data.FundusDataset` stores every 512 px crop as a JPEG of quality 95 on its first read and reads that file from then on, so the CNN was trained, early-stopped and given its `val_b` threshold on crops that went through one more JPEG encoding. The external run reproduces this instead of only noting it:

- When the config of the holdout has `paths.cache_dir` (the config of this run, which `holdout.thaw` checks against the snapshot), every mBRSET crop is encoded as that cache encodes it and decoded again, in memory, before it reaches the CNN. The code is the cache's own function (`data.from_cache`, the same JPEG settings as the cache writer), not a copy.
- No cache file is written for an mBRSET image. The cache names its files by image id alone, so files of another data set could collide with BRSET files.
- When the config has no `paths.cache_dir`, the crop goes to the CNN as decoded, as in a holdout without the cache.
- The report states which of the two applied.
- One property of the cache is not reproduced, because it depends on history: an image read for the first time is returned before the encoding and only later reads return the stored file. Every development image had been read before the holdout (the `val_b` probabilities were reproduced exactly from the cache). For the BRSET test images this cannot be told from the reports.

The frozen backbones read the original photo and use no image cache; their embeddings are cached in `runs/<run>/external_mbrset/embeddings/`, apart from the BRSET cache.

mBRSET photos are close to square, BRSET photos are wider than tall. The centre crop that cuts the side edges of a BRSET photo cuts little or nothing of an mBRSET photo, so the retina fills less of the input. This is part of the domain shift under test and is not corrected.

## 6. Units and analysis sets

- **Per image (primary set):** every image with a grade. Bootstrap resamples whole patients.
- **Per patient (primary set):** every patient with at least one graded image. The score is the mean (`F1`, `F1-CNN`) or max (`F0`) over the patient's graded images, and the label is "any graded image referable". This is what the holdout did on BRSET, where every image has a grade.
- **Per patient, all images (sensitivity analysis):** the same patients and labels; the score is taken over all the patient's images, graded or not. A deployed system has no grade to filter on.

## 7. Thresholds

- **Primary:** the Youden thresholds fixed on BRSET `val_b` and recorded in `holdout_lock.json` (`thresholds_val_b`), used as they are.
- **Secondary, declared here (M7-1):** a sensitivity-anchored threshold per model, fixed on BRSET `val_b` alone: the highest threshold t at which the `val_b` sensitivity of `score ≥ t` is at least 0.90 (per image for the image models, per patient for `F0`, `F1`, `F1-CNN`). It is computed from the stored `val_b` probabilities of the snapshot and the `val_b` labels, without the BRSET test split and without mBRSET, and is written into the external lock before any mBRSET prediction. `val_b` has 101 patients, so this threshold rests on few referable patients and is unstable; the report says so.

No threshold is chosen or adjusted on mBRSET. Sensitivity at 90% specificity read off the mBRSET ROC curve is reported as a descriptive, data-chosen point.

## 8. Ungradable images

Images are never dropped for quality. In addition to the primary analysis, the policy "ungradable → refer" is reported, with an ungradable image defined as `final_quality = no`:

- Per image: referred when `score ≥ threshold` or the image is ungradable. Sensitivity and specificity on the graded images; referral rate on all images.
- Per patient: referred when the all-images score is at or above the threshold, or any image of the patient is ungradable. Sensitivity and specificity on the patients with a reference standard; referral rate on all patients. The same row without the policy (all-images score, threshold only) is printed next to it.

Both thresholds of section 7 are used.

## 9. Metrics

For every model, on its primary set:

- AUROC and AUPRC;
- sensitivity, specificity, PPV and NPV at the locked Youden threshold; sensitivity and specificity at the sensitivity-anchored threshold;
- Brier score and ECE (15 bins);
- calibration slope (the slope b of `logit P(y) = a + b · logit(p)`) and calibration-in-the-large (the intercept a with the slope fixed at 1). Probabilities are clipped to [1e-6, 1 − 1e-6] first. A fit that does not converge (classes separated by the score) gives no value; in a bootstrap resample it is left out of that interval, and the report gives the number of such resamples per model. The models were not calibrated for this purpose: `Q0` may use balanced class weights, the CNN uses class-weighted BCE, and the patient scores are aggregates. Calibration is reported and not corrected.

Uncertainty, for AUROC, AUPRC, sensitivity, specificity, Brier score, calibration slope and intercept: 95% percentile intervals from a patient bootstrap with 2,000 resamples and seed 0 (`eval.n_bootstrap`, `eval.bootstrap_seed`), whole patients resampled with replacement. Resamples with one class only are skipped and counted.

## 10. Hypotheses

Stated before the data are opened. One confirmatory test (H-ext2); everything else is descriptive, with no correction for multiple comparisons and no claim built on a single interval.

**H-ext1 (direction of the shift).** The external AUROC of the primary model is lower than its AUROC on the BRSET test split.

- Estimand: AUROC(`F1`, mBRSET patients) − AUROC(`F1`, BRSET test patients). The same difference for `Q0` per image and for `CNN` and `F1-CNN` is reported as secondary.
- Interval: the two samples are independent, so the 95% interval is the difference ± 1.96 · √(SE_ext² + SE_int²), with each SE taken as the width of the model's 95% bootstrap interval divided by 2 · 1.96. The internal values are read from `final_holdout.json`; the BRSET test predictions are not read again. This normal approximation is rough near AUROC = 1 and is named as such in the report.
- Reading: supported when the upper limit is below 0; contradicted when the lower limit is above 0; otherwise not shown.
- What it can show: that the AUROC differs between the two data sets. It cannot show why. mBRSET differs from BRSET in the camera and also in the case mix: the prevalence of referable retinopathy, the distribution of severity among the referable and the non-referable (the AUROC depends on how far apart the grades are, so a set with more grade 1 and grade 2 images is harder at any camera), image quality, fields of view and graders. A drop is therefore reported as a drop on mBRSET, not as the effect of the handheld camera. The report gives the grade distribution of mBRSET; that of the BRSET cohort is in its EDA report (`reports/<run>/eda.md`), so the reader can compare the case mix.

**H-ext2 (frozen model versus fine-tuned CNN).** Per patient, the frozen model is non-inferior to the fine-tuned CNN on mBRSET.

- Estimand: D = AUROC(`F1-CNN`) − AUROC(`F1`), on the same mBRSET patients, each model with its own locked pipeline. Positive D favours the CNN.
- Interval: 95% percentile interval of D from the paired patient bootstrap (`inference.paired_patient_bootstrap`, 2,000 resamples, seed 0).
- **Non-inferiority margin: 0.02 AUROC.**
  - Upper limit of D below +0.02: the frozen model is non-inferior to the CNN.
  - Lower limit of D above +0.02: the frozen model is inferior by more than the margin.
  - Otherwise: inconclusive; reported as "non-inferiority not shown".
  - Whether the interval excludes 0 is reported next to it as a descriptive statement.
- The same contrast per image (`CNN` − `Q0`) and `retfound_green` − `Q0` are secondary and descriptive.

Why 0.02:

1. It was fixed before the data were opened and follows the reviewer's suggestion (M4, "for example ΔAUROC = −0.02").
2. It is of the size of the variation between cross-validation folds on BRSET. The standard deviation of the AUROC over the five folds is 0.012 to 0.013 per image and 0.016 to 0.017 per patient (`cnn_cv.json`: `F1-Q0` 0.016, `F1-CNN` 0.017), the unit of this test. That figure mixes two things, other test patients and another training set, so it is not the variation of retraining alone, which was not measured: the CNN rests on one training seed. It still says that a per-patient difference under about 0.02 is of the size by which the same method differs from one fold to the next.
3. It lies between the two differences seen on the BRSET test split (0.016 per image, 0.026 per patient). A margin of 0.03 or more would call a difference as large as the one already observed "non-inferior". A margin of 0.01 could not be resolved with this sample: the expected half-width of the interval is about 0.010 to 0.012 if the standard error scales from the BRSET test split (0.0135 with 202 patients) to about 1,290 patients, and larger if the external AUROCs are lower.
4. With that expected standard error (about 0.005 to 0.006), the test has roughly 90% power or more when the true difference is 0, and about 40% to 50% when it is 0.01. If the true difference equals the internal 0.026, the expected outcome is "not shown" or "inferior". An inconclusive result is therefore a likely and legitimate outcome, and it is reported as such.

The margin is an AUROC margin. It says nothing about sensitivity at an operating point, which is reported separately (section 9).

## 10a. Secondary analyses

Fixed on 2026-12-04, before the data were opened. They use the predictions, models and thresholds of the primary analysis as they are. No hypothesis is tested, nothing is selected, and no number of sections 6 to 10 depends on them. If the label file lacks a column, the analysis that needs it is left out and the report says so; the run does not stop.

**(a) Referable including macular oedema (M7-3).** Reference label `referable_dme` = `final_icdr` ≥ 2 **or** `final_edema` = yes.

| `final_edema` (after trimming and lower-casing) | Meaning |
|---|---|
| `yes`, `1` | macular oedema |
| `no`, `0` | no macular oedema |
| empty, or any other value | treated like an empty `final_icdr`: no information from this column |

| `final_icdr` | `final_edema` | `referable_dme` |
|---|---|---|
| 2, 3 or 4 | any, also empty | referable (1) |
| any, also empty | yes | referable (1) |
| 0 or 1 | no | not referable (0) |
| 0 or 1 | empty or unknown | no reference standard |
| empty | no, empty or unknown | no reference standard |

So an image is referable when either column says so, not referable when both say no, and without a reference standard when the known values do not settle it. Unlike `final_icdr`, an unknown `final_edema` value does not stop the command; the dry run prints the distinct values.

The analysis sets are built as in section 6 (images with this label; patients with such an image, referable when any is). The metrics, intervals and both thresholds are those of section 9, for every model of section 4. It is left out when a class has fewer than 10 images or 10 patients. The hypotheses and the "ungradable → refer" policy are not repeated for this label.

**(b) Subgroups by sex and age band (M7-5), descriptive.** For the primary patient model `F1`, on the primary patient set and label: the AUROC per group with its 95% bootstrap interval (2,000 resamples of the patients of the group, seed 0).

- Sex: `sex` = 0 is female and 1 is male, as documented. The words `female` and `male` are read as well, in case the file holds text; any other value or an empty one is `missing`.
- The patient's sex and age band are taken from all rows of the patient, graded or not, as in the descriptive tables.
- Age band: `age` in years, in the bands of the EDA report: < 50, 50–64, ≥ 65; an empty or non-numeric value is `missing`.
- A patient whose rows carry different values is `inconsistent`.
- Small cells: categories are merged until every group has at least 10 referable and 10 other patients (`eda.merge_groups`: an age band joins a neighbouring band, `missing` and `inconsistent` join the smallest group). If that cannot be reached, or one group is left, the variable is not printed. The numbers of patients and of referable patients are rounded to multiples of 5.
- No test between groups and no interval for a difference. The groups are small, the intervals are wide, and a difference between groups is not a finding of this study.

## 11. Small cells and what leaves the machine

mBRSET is under the same credentialed licence as BRSET. The report holds aggregates and hashes only: no patient id, image id, file name or row.

- Descriptive counts follow the rule of the EDA report: categories are merged until every printed row stands for at least 10 patients (`eda.merge_groups`), and every count is then rounded to the nearest multiple of 5. Percentages are computed from the rounded counts. A table that still has a small cell with everything merged, or that is left with one category, is not printed.
- Accuracy metrics are written only when the analysis set has at least 10 positives and 10 negatives, per image and per patient (`run.disclosure_gate`). Otherwise the command stops before the lock.
- The number of image files that are missing or unreadable is a property of the download, not of a patient, and is printed as it is.
- Per-image probabilities stay in `runs/<run>/external_mbrset/` and are never sent.

## 12. Lock and order of a run

1. Refuse when `external_mbrset_lock.json` already lists a completed run. After a failed run, only `--resume-after-failure` continues, as a further attempt in the lock and in the report, and only with the same label file, protocol, snapshot, checkpoint and thresholds.
2. The checks of section 4, before any mBRSET label is read.
3. The label file is read, mapped (section 3) and counted. `--dry-run` stops here and prints the column names, the distinct values of `final_icdr`, `final_quality`, `final_edema` and `sex`, and the rounded counts. It writes nothing and can be repeated. Of the checks of section 4 it runs the first three (lock, sha256, precision); the last two need the GPU and belong to the run.
4. `external_mbrset_lock.json` is written: attempt id, time, git commit, sha256 of the label file, of this protocol, of the snapshot, of the CNN checkpoint and of `holdout_lock.json`, the two sets of thresholds and the margin.
5. Only then the models see mBRSET images: embeddings, predictions, metrics, report. The lock is set to `completed` last.

The label counts of step 3 are seen before the lock. They cannot change a model, a threshold, the mapping or the margin, all of which are fixed by hashes and by this file before step 3.

## 13. Not planned

- No fine-tuning, recalibration or threshold search on mBRSET.
- No subgroup analysis beyond section 10a (b), and no label beyond section 10a (a). Anything added after the data are opened is post hoc and is labelled so.
- No use of `final_artifacts`, `laterality` or the clinical columns other than `sex` and `age`.
- No other external data set. Messidor-2 and IDRiD are described in `mbrset.md` as fallbacks and need their own protocol.

## 14. Limitations known in advance

- mBRSET comes from the group that released BRSET and follows the same labelling protocol. It is external in camera, site, time and graders, not in institution.
- Images without a grade are probably not missing at random. Accuracy on graded images is an upper bound on performance in use; section 8 reports the policy that a screening programme would apply.
- Grade 4 includes post-laser status.
- A difference from the BRSET test split (H-ext1) mixes the camera with the case mix (prevalence, severity, image quality, fields of view, graders). This design cannot separate them; that would need the same patients photographed with both cameras.
- The CNN input reproduces the JPEG re-encoding of the holdout's image cache (section 5). For the BRSET test images of the holdout it is not known whether they were read before or after that encoding.
- One training seed for the CNN, one checkpoint, one snapshot.
- Any deviation from this protocol is listed in the report with its reason.
