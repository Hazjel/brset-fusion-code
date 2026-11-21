# Preprocessing check (crop vs squash vs pad), DINOv2-B: cohort `all`, target `DR_ICDR >= 2`

Supporting analysis: reported only. The preprocessing is decided on the whole diabetes cohort.

| split | images | patients | positives |
|---|---|---|---|
| train | 11393 | 5966 | 647 |
| val_a | 1214 | 639 | 66 |
| val_b | 1223 | 640 | 75 |

The test split is not read. Development data only (train + val_a + val_b), 5-fold CV grouped by patient with the folds and the logistic-regression probe of stage 3. Input 392 px. Bootstrap 2000 patient resamples.

| variant | how the photo becomes the square input | backbone entry | reused | extracted | extraction (s) | peak GPU (MB) | device |
|---|---|---|---|---|---|---|---|
| crop | short side to the input size, then centre square crop: the left and right edges are cut (pipeline so far) | dinov2_b | 13830 | 0 | 0.0 | n/a | cuda |
| squash | whole photo resized to a square: nothing cut, aspect ratio not kept | dinov2_b_squash | 1869 | 11961 | 451.8 | 1158.9 | cuda |
| pad | whole photo centred on a black square, then resized: nothing cut, aspect ratio kept | dinov2_b_pad | 1869 | 11961 | 512.7 | 1158.6 | cuda |

| variant | AUROC mean ± SD over folds | AUPRC mean ± SD | ΔAUROC vs crop [95% CI] | skipped resamples |
|---|---|---|---|---|
| crop | 0.971 ± 0.010 | 0.826 ± 0.040 | baseline | n/a |
| squash | 0.969 ± 0.011 | 0.828 ± 0.051 | -0.0018 [-0.0052, +0.0012] | 0 |
| pad | 0.968 ± 0.007 | 0.833 ± 0.036 | -0.0024 [-0.0067, +0.0019] | 0 |

squash - pad: +0.0006 [-0.0026, +0.0036].

Stage-3 DINOv2-B CV AUROC in `fm_cv.json`: 0.970580; crop row here: 0.970580 (reproduced).

## Result of the rule in this cohort (supporting, decides nothing)

**crop**: the baseline crop has the highest mean CV AUROC.

Fixed before any result: the primary analysis is the whole diabetes cohort. Of squash and pad, the variant with the highest mean CV AUROC replaces crop only if the 95% CI of its ΔAUROC against crop (paired patient bootstrap) lies above 0; otherwise crop stays. The all-patients run is supporting and decides nothing.

If squash or pad replaces crop in the primary analysis, stage 4 runs again with `stage4.backbone` set to that variant's backbone entry and the final model list is updated before the holdout. If crop stays, nothing changes and this report is a sensitivity analysis.

## Checks

- {"patients_disjoint_across_splits": true, "both_classes_in_every_split": true, "splits_checked": ["train", "val_a", "val_b"], "prevalence_warnings": []}
