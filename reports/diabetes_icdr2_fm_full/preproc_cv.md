# Preprocessing check (crop vs squash vs pad), DINOv2-B: cohort `diabetes`, target `DR_ICDR >= 2`

Primary analysis: this run decides the preprocessing.

| split | images | patients | positives |
|---|---|---|---|
| train | 1795 | 942 | 400 |
| val_a | 198 | 101 | 50 |
| val_b | 196 | 101 | 41 |

The test split is not read. Development data only (train + val_a + val_b), 5-fold CV grouped by patient with the folds and the logistic-regression probe of stage 3. Input 392 px. Bootstrap 2000 patient resamples.

| variant | how the photo becomes the square input | backbone entry | reused | extracted | extraction (s) | peak GPU (MB) | device |
|---|---|---|---|---|---|---|---|
| crop | short side to the input size, then centre square crop: the left and right edges are cut (pipeline so far) | dinov2_b | 2189 | 0 | 0.0 | n/a | cuda |
| squash | whole photo resized to a square: nothing cut, aspect ratio not kept | dinov2_b_squash | 0 | 2189 | 69.1 | 1158.9 | cuda |
| pad | whole photo centred on a black square, then resized: nothing cut, aspect ratio kept | dinov2_b_pad | 0 | 2189 | 85.1 | 1158.6 | cuda |

| variant | AUROC mean ± SD over folds | AUPRC mean ± SD | ΔAUROC vs crop [95% CI] | skipped resamples |
|---|---|---|---|---|
| crop | 0.959 ± 0.013 | 0.895 ± 0.037 | baseline | n/a |
| squash | 0.959 ± 0.013 | 0.901 ± 0.036 | +0.0000 [-0.0055, +0.0055] | 0 |
| pad | 0.958 ± 0.015 | 0.904 ± 0.031 | -0.0008 [-0.0065, +0.0049] | 0 |

squash - pad: +0.0008 [-0.0029, +0.0047].

Stage-3 DINOv2-B CV AUROC in `fm_cv.json`: 0.958512; crop row here: 0.958512 (reproduced).

## Decision

**crop**: squash has the highest mean CV AUROC; the 95% CI of its ΔAUROC against crop [-0.0055, +0.0055] does not lie above 0, so crop stays.

Fixed before any result: the primary analysis is the whole diabetes cohort. Of squash and pad, the variant with the highest mean CV AUROC replaces crop only if the 95% CI of its ΔAUROC against crop (paired patient bootstrap) lies above 0; otherwise crop stays. The all-patients run is supporting and decides nothing.

If squash or pad replaces crop in the primary analysis, stage 4 runs again with `stage4.backbone` set to that variant's backbone entry and the final model list is updated before the holdout. If crop stays, nothing changes and this report is a sensitivity analysis.

## Checks

- {"patients_disjoint_across_splits": true, "both_classes_in_every_split": true, "splits_checked": ["train", "val_a", "val_b"], "prevalence_warnings": []}
