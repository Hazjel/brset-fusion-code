# Final holdout (test split, evaluated once): cohort `all`, target `DR_ICDR >= 2`

Second analysis. The primary analysis is the whole diabetes cohort.

The test split was evaluated once, after `holdout_lock.json` was written.

The model list, every hyperparameter and every threshold were fixed on the development data before the lock. Before the lock no test-split value was used, and no test image, embedding or prediction was read or made. The label file is shared by all splits: it is read whole and the rows of test-split patients are dropped right after reading, unused, as in every stage since the split. The numbers are reported as they came out; nothing here selects or changes a model. Report of attempt 1, id `04823570fced452f840661090e98ca5c`.

| split | images | patients | positives |
|---|---|---|---|
| train | 11393 | 5966 | 647 |
| val_a | 1214 | 639 | 66 |
| val_b | 1223 | 640 | 75 |
| test | 2436 | 1279 | 137 |

Test patients: 1279 (83 referable: any image with the target). `suppressed` = the count, or one it would reveal by subtraction, is under 10.

## Models

| model | role | unit | what | fixed before the lock | threshold (Youden on val_b) |
|---|---|---|---|---|---|
| Q0 | primary | image | frozen `dinov2_b` embedding + logistic regression, tuned with the stage-4 procedure (C and class_weight by grouped inner CV on train) | {"C": 0.01, "class_weight": null} | 0.0544 |
| F1 | primary | patient | mean of the patient's Q0 image probabilities | no parameter | 0.0773 |
| F0 | secondary | patient | max of the patient's Q0 image probabilities (baseline of K2) | no parameter | 0.0929 |
| retfound_green | secondary | image | frozen RETFound-Green embedding + the stage-3 probe (C by grouped inner CV on train) | {"C": 0.01} | 0.0674 |

The fine-tuned CNN (secondary) is evaluated in the diabetes cohort only (computing time); it was not trained for this run.

How the list was fixed, before the test split was opened:

- Backbone: `dinov2_b` (stage4.backbone), a supervisor decision (Pak Rifki, 2026-11-21) made before the test split was used. The stage-3 selection rule chose `retfound_green`.
- K1 = **Q0** (per image), `stage4_selection.json` (2026-11-21T06:25:30+00:00, commit `2c5e037bb7e8`): the baseline Q0 has the highest mean CV AUROC.
- K2 = **F1** (per patient), `stage4_selection.json` (2026-11-21T06:25:30+00:00, commit `2c5e037bb7e8`): F1 has the highest mean CV AUROC; the 95% CI of its ΔAUROC against F0 [+0.0013, +0.0039] lies above 0.
- Input: **crop**, `preproc_selection.json` (supporting analysis of the preprocessing check): the baseline crop has the highest mean CV AUROC.
- Secondary rows, listed before the test split was opened and not used to choose anything: F0 (to confirm K2 on the test split); `retfound_green`, the backbone the stage-3 rule selected before the supervisor's decision (this folder's `fm_selection.json`: `retfound_green`); the fine-tuned EfficientNet-B0 (data owner's decision of 2026-11-23, diabetes cohort only).
- Checked before the lock was written (hashes): `stage4_selection.json` against the current config, `split.csv` and the development data; `preproc_selection.json` against `split.csv` and the development rows (its own config hash is not compared).

## Results on the test split

95% CI: patient bootstrap, 2000 resamples. Sensitivity, specificity, PPV and NPV at the val_b threshold. ECE with 15 bins.

### Per image

| model | role | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sensitivity at 90% specificity | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| Q0 | primary | 0.952 [0.927, 0.974] | 0.771 | 0.861 | 0.921 | 0.395 | 0.991 | 0.883 | 0.023 | 0.007 |
| retfound_green | secondary | 0.946 [0.920, 0.969] | 0.758 | 0.832 | 0.927 | 0.406 | 0.989 | 0.869 | 0.023 | 0.008 |

### Per patient

| model | role | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sensitivity at 90% specificity | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | primary | 0.960 [0.928, 0.983] | 0.827 | 0.855 | 0.943 | 0.511 | 0.989 | 0.892 | 0.024 | 0.013 |
| F0 | secondary | 0.959 [0.928, 0.982] | 0.797 | 0.867 | 0.928 | 0.456 | 0.990 | 0.892 | 0.025 | 0.016 |

## Paired comparisons (descriptive, no selection rule)

ΔAUROC on the same images or patients, 95% CI from the patient bootstrap.

| a − b | unit | ΔAUROC [95% CI] |
|---|---|---|
| F1 − F0 | patient | +0.0008 [-0.0019, +0.0038] |
| retfound_green − Q0 | image | -0.0060 [-0.0201, +0.0087] |

## Subgroups of the primary model

Cells with n, positives or negatives under 10 are suppressed, and so is a second cell when the first could be recovered by subtraction; a cell with hidden counts has hidden metrics.

### Q0, per image

| variable | group | n | positives | AUROC | sensitivity | specificity |
|---|---|---|---|---|---|---|
| sex | female | 1542 | 68 | 0.934 | 0.824 | 0.925 |
| sex | male | 894 | 69 | 0.970 | 0.899 | 0.915 |
| age_band | <50 | 418 | 14 | 0.975 | 0.929 | 0.958 |
| age_band | 50-64 | 501 | 35 | 0.991 | 1.000 | 0.933 |
| age_band | >=65 | 681 | 51 | 0.929 | 0.784 | 0.887 |
| age_band | missing | 836 | 37 | 0.927 | 0.811 | 0.922 |
| camera | Canon CR | 1605 | 100 | 0.957 | 0.860 | 0.919 |
| camera | NIKON NF5050 | 831 | 37 | 0.941 | 0.865 | 0.926 |

### F1, per patient

| variable | group | n | positives | AUROC | sensitivity | specificity |
|---|---|---|---|---|---|---|
| sex | female | 801 | 40 | 0.940 | 0.825 | 0.947 |
| sex | male | 478 | 43 | 0.978 | 0.884 | 0.936 |
| age_band | <50 | 216 | suppressed | suppressed | suppressed | suppressed |
| age_band | 50-64 | 260 | suppressed | suppressed | suppressed | suppressed |
| age_band | >=65 | 357 | 30 | 0.933 | 0.800 | 0.920 |
| age_band | missing | 446 | 25 | 0.944 | 0.840 | 0.950 |
| camera | Canon CR | 836 | 58 | 0.961 | 0.845 | 0.938 |
| camera | NIKON NF5050 | 443 | 25 | 0.956 | 0.880 | 0.952 |

## Embeddings

| backbone | dim | development: reused / extracted | test: reused / extracted | test extraction (s) | device |
|---|---|---|---|---|---|
| dinov2_b | 768 | 13830 / 0 | 374 / 2062 | 99.8 | cuda |
| retfound_green | 384 | 13830 / 0 | 374 / 2062 | 92.2 | cuda |

Before the lock, `dinov2_b`: lowest cosine similarity 1.000000; `retfound_green`: lowest cosine similarity 1.000000 between 32 train images extracted again and their cached embeddings (dry run of the test extraction). The frozen models, applied to val_b as they are applied to the test split, gave their stored val_b probabilities: largest absolute difference `Q0` 0.0e+00, `retfound_green` 0.0e+00.

## Lock and attempts

Written before any test-split value was used and before any test image, embedding or prediction was read or made. The label file is shared by all splits: it is read whole and the rows of test-split patients are dropped right after reading, unused, as in every stage since the split. From the first attempt on, the test split of this run counts as used: the command refuses to run again, and after a failed run only --resume-after-failure continues, with the models and thresholds frozen before the first attempt, as a further attempt listed here. This file is committed, so every attempt is in the git history.

| attempt | id | started (UTC) | finished (UTC) | status | git commit |
|---|---|---|---|---|---|
| 1 | `04823570fced` | 2026-11-22T14:25:28+00:00 | 2026-11-22T14:29:53+00:00 | completed | `4dc48b9c4a22` |

Frozen before attempt 1 and used by every attempt: snapshot `33b8291b61a0` (sha256; the files stay local).

Inputs of this attempt (hashes, as in `holdout_lock.json`): stage-4 config `fac9b7475dcb`, `split.csv` `b697c9427254`, development rows `1ec0abc3950c`; selection files `stage4_selection.json` `f58b08c4633b`, `preproc_selection.json` `dfdc203b41c7`, `fm_selection.json` `079568f10888`.
Run time: 252 s before the lock (fits, CNN, dry runs), 265 s after it.

## Notes

- Every model is fitted on the train split only. val_a is used by the CNN alone (early stopping and the choice of the learning rate); val_b gives the decision threshold of every model (Youden; per image for the image models, per patient for F0 / F1 / F1-CNN). The models, hyperparameters and thresholds were frozen before the lock and are listed in it; a resumed attempt reuses them unchanged.
- Before the lock no test-split value is used, and no test image, embedding or prediction is read or made. The label file is shared by all splits: it is read whole and the rows of test-split patients are dropped right after reading, unused, as in every stage since the split.
- Secondary rows and the paired comparisons are descriptive. They were listed before the test split was opened and are not used to choose anything.
- AUROC CI: 95% percentile interval of the patient bootstrap (whole patients resampled; per patient every patient is one unit). Sensitivity, specificity, PPV and NPV are taken at the val_b threshold; sensitivity at 90% specificity is read off the test ROC curve and uses no threshold from val_b.
- Calibration (Brier, ECE): Q0 may be fitted with balanced class weights (see the hyperparameters), and the CNN uses class-weighted BCE; both shift probabilities upward. F0 / F1 are aggregates of image probabilities scored against the patient label (referable when any image is), for which they were not calibrated. AUROC does not depend on any of this.
- The CNN is one network (one training seed), trained for the diabetes cohort only (computing time).
- Patient subgroups use the patient's first recorded camera, age and sex.
- The diabetes and the all-patients run have separate patient splits, each made on its own cohort, so a patient in the test split of one run can be in the development split of the other. Within a run no test-split patient was used before this evaluation. The two reports are therefore not independent of each other, and decisions that drew on both development sets (the supervisor's choice of the backbone followed both stage-3 CV reports) were not blind to those patients.

## Checks

- {"patients_disjoint_across_splits": true, "both_classes_in_every_split": true, "splits_checked": ["train", "val_a", "val_b", "test"], "prevalence_warnings": []}
