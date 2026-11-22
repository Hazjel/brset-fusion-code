# Fine-tuned CNN baseline (CV): EfficientNet-B0 against frozen `dinov2_b`, cohort `diabetes`, target `DR_ICDR >= 2`

Descriptive comparison of a fine-tuned CNN with the frozen foundation-model probe, on the same images, folds and target. It is not a selection rule: the final model list stays as stage 4 fixed it (`stage4_selection.json`). A difference in favour of the CNN is to be discussed with the data owner before the holdout; nothing changes automatically.

| split | images | patients | positives |
|---|---|---|---|
| train | 1795 | 942 | 400 |
| val_a | 198 | 101 | 50 |
| val_b | 196 | 101 | 41 |

The test split is not read. Development data only (train + val_a + val_b), 5-fold CV grouped by patient, the folds of stage 3. Every image gets one out-of-fold probability per model; `pooled` is taken on all of them together, differences are on the same images (or patients), 95% CI from 2000 patient resamples.

- **CNN**: EfficientNet-B0, ImageNet weights, every layer fine-tuned. 512 px, batch 16, AdamW (weight decay 0.0001), class-weighted BCE, at most 20 epochs, patience 4, training seed 0, cuda. Inside every fold about 15% of the training patients are set aside (inner-val, stratified, by patient) for early stopping and for the choice of the learning rate among [0.0001, 0.0003]; the fold's test rows are predicted once, by the chosen network.
- **Q0**: `dinov2_b`, frozen embedding + logistic regression with the stage-3 procedure (probe.fit_predict); 2189 embeddings reused from the cache, 0 extracted.

## Per image

| model | AUROC pooled | AUROC over folds | AUPRC pooled | AUPRC over folds |
|---|---|---|---|---|
| CNN | 0.9639 | 0.970 ± 0.012 | 0.911 | 0.918 ± 0.029 |
| Q0 | 0.9576 | 0.959 ± 0.013 | 0.892 | 0.895 ± 0.037 |

**ΔAUROC CNN − Q0 = +0.0063 [-0.0037, +0.0168]** (pooled, same images).

Stage-3 CV AUROC of `dinov2_b` in `fm_cv.json`: 0.958512; Q0, mean over folds: 0.958512 (reproduced).

## Per patient (F1: mean of the patient's image probabilities)

Patients: 1144 (297 referable: any image with the target).

| model | AUROC pooled | AUROC over folds | AUPRC pooled | AUPRC over folds |
|---|---|---|---|---|
| F1-CNN | 0.9658 | 0.969 ± 0.017 | 0.928 | 0.936 ± 0.029 |
| F1-Q0 | 0.9577 | 0.959 ± 0.016 | 0.915 | 0.917 ± 0.034 |

**ΔAUROC F1-CNN − F1-Q0 = +0.0081 [-0.0024, +0.0199]** (pooled, same patients).

## CNN training per fold

| fold | learning rate chosen | inner-val AUROC per learning rate | epochs run | time (s) | peak GPU (MB) |
|---|---|---|---|---|---|
| 1 | 0.0001 | 0.9885, 0.9793 | 8, 9 | 338 | 3699 |
| 2 | 0.0001 | 0.9811, 0.9699 | 20, 9 | 521 | 3699 |
| 3 | 0.0001 | 0.9770, 0.9746 | 11, 6 | 331 | 3700 |
| 4 | 0.0001 | 0.9918, 0.9798 | 20, 8 | 658 | 3699 |
| 5 | 0.0003 | 0.9670, 0.9741 | 13, 5 | 1487 | 3700 |

Learning rates in the order [0.0001, 0.0003]. Training time of all folds: 3335 s (one network per learning rate and the prediction of the fold's test rows; folds read back from an earlier, interrupted run count with the time they took then). This run: 3373 s.

## Limitations

- One training seed per fold and learning rate. The SD over folds is given; the variation between seeds is not measured.
- The CNN is trained on the fit rows of a fold (its training patients minus the inner validation patients, which early stopping and the choice of the learning rate need); Q0 is fitted on all training rows of the fold and picks C by inner CV on them. Neither sees the fold's test rows before the final prediction.
- Only the learning rate is tuned, over the grid of `cnn_cv.lrs`; the rest of the recipe (`train:`) is fixed. Other architectures, more seeds and metadata fusion are not covered.
- The pooled AUROC puts the probabilities of the fold models on one scale; the mean over folds is given next to it. The CNN uses class-weighted BCE, so its probabilities are shifted upward; AUROC does not depend on that.
- Planned for the diabetes cohort only (primary analysis); all patients would take about six times as long.
- Q0 here is the stage-3 probe (row S3 of `stage4_cv.md`). Stage 4 gives the name Q0 to the same model tuned with its wider grid; `Q0 - S3` in that report is the difference between the two.

## Checks

- {"patients_disjoint_across_splits": true, "both_classes_in_every_split": true, "splits_checked": ["train", "val_a", "val_b"], "prevalence_warnings": []}
