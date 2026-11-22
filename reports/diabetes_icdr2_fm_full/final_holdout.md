# Final holdout (test split, evaluated once): cohort `diabetes`, target `DR_ICDR >= 2`

Primary analysis (diabetes cohort).

The test split was evaluated once, after `holdout_lock.json` was written.

The model list, every hyperparameter and every threshold were fixed on the development data before the lock. Before the lock no test-split value was used, and no test image, embedding or prediction was read or made. The label file is shared by all splits: it is read whole and the rows of test-split patients are dropped right after reading, unused, as in every stage since the split. The numbers are reported as they came out; nothing here selects or changes a model. Report of attempt 1, id `68496b4489a7415da73500f0780450ac`.

| split | images | patients | positives |
|---|---|---|---|
| train | 1795 | 942 | 400 |
| val_a | 198 | 101 | 50 |
| val_b | 196 | 101 | 41 |
| test | 390 | 202 | 94 |

Test patients: 202 (52 referable: any image with the target). `suppressed` = the count, or one it would reveal by subtraction, is under 10.

## Models

| model | role | unit | what | fixed before the lock | threshold (Youden on val_b) |
|---|---|---|---|---|---|
| Q0 | primary | image | frozen `dinov2_b` embedding + logistic regression, tuned with the stage-4 procedure (C and class_weight by grouped inner CV on train) | {"C": 0.01, "class_weight": null} | 0.3369 |
| F1 | primary | patient | mean of the patient's Q0 image probabilities | no parameter | 0.4266 |
| F0 | secondary | patient | max of the patient's Q0 image probabilities (baseline of K2) | no parameter | 0.4759 |
| retfound_green | secondary | image | frozen RETFound-Green embedding + the stage-3 probe (C by grouped inner CV on train) | {"C": 0.01} | 0.3726 |
| CNN | secondary | image | EfficientNet-B0, ImageNet weights, every layer fine-tuned on train (recipe of cnn_cv; early stopping and the learning rate on val_a) | {"lr": 0.0003, "val_a_auroc": [0.975472972972973, 0.9847297297297297], "epochs": [8, 8]} | 0.5803 |
| F1-CNN | secondary | patient | mean of the patient's CNN image probabilities | no parameter | 0.4655 |

How the list was fixed, before the test split was opened:

- Backbone: `dinov2_b` (stage4.backbone), a supervisor decision (Pak Rifki, 2026-11-21) made before the test split was used. The stage-3 selection rule chose `retfound_green`.
- K1 = **Q0** (per image), `stage4_selection.json` (2026-11-21T06:13:02+00:00, commit `2c5e037bb7e8`): Q1 has the highest mean CV AUROC; the 95% CI of its ΔAUROC against Q0 [-0.0004, +0.0005] does not lie above 0, so Q0 stays.
- K2 = **F1** (per patient), `stage4_selection.json` (2026-11-21T06:13:02+00:00, commit `2c5e037bb7e8`): F1 has the highest mean CV AUROC; the 95% CI of its ΔAUROC against F0 [+0.0012, +0.0078] lies above 0.
- Input: **crop**, `preproc_selection.json` (primary analysis of the preprocessing check): squash has the highest mean CV AUROC; the 95% CI of its ΔAUROC against crop [-0.0055, +0.0055] does not lie above 0, so crop stays.
- Secondary rows, listed before the test split was opened and not used to choose anything: F0 (to confirm K2 on the test split); `retfound_green`, the backbone the stage-3 rule selected before the supervisor's decision (this folder's `fm_selection.json`: `retfound_green`); the fine-tuned EfficientNet-B0 (data owner's decision of 2026-11-23, diabetes cohort only).
- Checked before the lock was written (hashes): `stage4_selection.json` against the current config, `split.csv` and the development data; `preproc_selection.json` against `split.csv` and the development rows (its own config hash is not compared).

## Results on the test split

95% CI: patient bootstrap, 2000 resamples. Sensitivity, specificity, PPV and NPV at the val_b threshold. ECE with 15 bins.

### Per image

| model | role | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sensitivity at 90% specificity | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| Q0 | primary | 0.953 [0.922, 0.979] | 0.905 | 0.830 | 0.922 | 0.772 | 0.945 | 0.862 | 0.064 | 0.025 |
| retfound_green | secondary | 0.953 [0.916, 0.981] | 0.910 | 0.787 | 0.959 | 0.860 | 0.934 | 0.851 | 0.060 | 0.027 |
| CNN | secondary | 0.970 [0.947, 0.987] | 0.929 | 0.936 | 0.916 | 0.779 | 0.978 | 0.936 | 0.074 | 0.084 |

### Per patient

| model | role | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sensitivity at 90% specificity | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | primary | 0.953 [0.920, 0.979] | 0.910 | 0.788 | 0.947 | 0.837 | 0.928 | 0.808 | 0.066 | 0.062 |
| F0 | secondary | 0.946 [0.911, 0.975] | 0.891 | 0.788 | 0.920 | 0.774 | 0.926 | 0.788 | 0.082 | 0.061 |
| F1-CNN | secondary | 0.978 [0.960, 0.992] | 0.946 | 0.923 | 0.900 | 0.762 | 0.971 | 0.923 | 0.059 | 0.073 |

## Paired comparisons (descriptive, no selection rule)

ΔAUROC on the same images or patients, 95% CI from the patient bootstrap.

| a − b | unit | ΔAUROC [95% CI] |
|---|---|---|
| F1 − F0 | patient | +0.0067 [-0.0011, +0.0163] |
| retfound_green − Q0 | image | -0.0008 [-0.0146, +0.0119] |
| CNN − Q0 | image | +0.0162 [-0.0013, +0.0368] |
| F1-CNN − F1 | patient | +0.0256 [+0.0025, +0.0553] |

## Subgroups of the primary model

Cells with n, positives or negatives under 10 are suppressed, and so is a second cell when the first could be recovered by subtraction; a cell with hidden counts has hidden metrics.

### Q0, per image

| variable | group | n | positives | AUROC | sensitivity | specificity |
|---|---|---|---|---|---|---|
| sex | female | 250 | 49 | 0.930 | 0.776 | 0.910 |
| sex | male | 140 | 45 | 0.981 | 0.889 | 0.947 |
| age_band | <50 | 88 | 13 | 0.969 | 0.692 | 0.933 |
| age_band | 50-64 | 100 | 28 | 0.994 | 0.964 | 0.972 |
| age_band | >=65 | 202 | 53 | 0.917 | 0.792 | 0.893 |
| camera | Canon CR | suppressed | suppressed | suppressed | suppressed | suppressed |
| camera | NIKON NF5050 | suppressed | suppressed | suppressed | suppressed | suppressed |

### F1, per patient

| variable | group | n | positives | AUROC | sensitivity | specificity |
|---|---|---|---|---|---|---|
| sex | female | 129 | 28 | 0.931 | 0.714 | 0.941 |
| sex | male | 73 | 24 | 0.977 | 0.875 | 0.959 |
| age_band | <50 | 45 | suppressed | suppressed | suppressed | suppressed |
| age_band | 50-64 | 53 | suppressed | suppressed | suppressed | suppressed |
| age_band | >=65 | 104 | 29 | 0.914 | 0.724 | 0.933 |
| camera | Canon CR | suppressed | suppressed | suppressed | suppressed | suppressed |
| camera | NIKON NF5050 | suppressed | suppressed | suppressed | suppressed | suppressed |

## CNN training

EfficientNet-B0, 512 px, batch 16, at most 20 epochs, patience 4, training seed 0, cuda. One network per learning rate of [0.0001, 0.0003], fitted on train; val_a AUROC 0.9755, 0.9847; epochs run 8, 8. Chosen: **0.0003** (best val_a AUROC). Training time 458 s, peak GPU memory 3703 MB.

## Embeddings

| backbone | dim | development: reused / extracted | test: reused / extracted | test extraction (s) | device |
|---|---|---|---|---|---|
| dinov2_b | 768 | 2189 / 0 | 336 / 54 | 12.0 | cuda |
| retfound_green | 384 | 2189 / 0 | 336 / 54 | 12.8 | cuda |

Before the lock, `dinov2_b`: lowest cosine similarity 1.000000; `retfound_green`: lowest cosine similarity 1.000000 between 32 train images extracted again and their cached embeddings (dry run of the test extraction). The frozen models, applied to val_b as they are applied to the test split, gave their stored val_b probabilities: largest absolute difference `Q0` 0.0e+00, `retfound_green` 0.0e+00, `CNN` 0.0e+00.

## Lock and attempts

Written before any test-split value was used and before any test image, embedding or prediction was read or made. The label file is shared by all splits: it is read whole and the rows of test-split patients are dropped right after reading, unused, as in every stage since the split. From the first attempt on, the test split of this run counts as used: the command refuses to run again, and after a failed run only --resume-after-failure continues, with the models and thresholds frozen before the first attempt, as a further attempt listed here. This file is committed, so every attempt is in the git history.

| attempt | id | started (UTC) | finished (UTC) | status | git commit |
|---|---|---|---|---|---|
| 1 | `68496b4489a7` | 2026-11-22T14:18:48+00:00 | 2026-11-22T14:21:07+00:00 | completed | `4dc48b9c4a22` |

Frozen before attempt 1 and used by every attempt: snapshot `736634d7c3fa`, CNN checkpoint `36694b59b11f` (sha256; the files stay local).

Inputs of this attempt (hashes, as in `holdout_lock.json`): stage-4 config `e09243c377b9`, `split.csv` `f4104f8e46ed`, development rows `f69c49192230`; selection files `stage4_selection.json` `41b0514957e7`, `preproc_selection.json` `4c3d2e4d913a`, `fm_selection.json` `3d478a6a8d51`.
Run time: 535 s before the lock (fits, CNN, dry runs), 137 s after it.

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
