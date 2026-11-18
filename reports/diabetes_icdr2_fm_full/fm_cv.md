# Frozen-embedding probes (cv): cohort `diabetes`, target `DR_ICDR >= 2`

| split | images | patients | positives |
|---|---|---|---|
| train | 1795 | 942 | 400 |
| val_a | 198 | 101 | 50 |
| val_b | 196 | 101 | 41 |

The test split is not read at this stage; its counts are in the holdout report.

Input 392 px. Bootstrap 2000 patient resamples.

Embeddings of this run: reused from the cache / newly extracted (time and GPU memory are for the newly extracted ones).

| backbone | dim | params (M) | reused | extracted | extraction (s) | peak GPU (MB) | device |
|---|---|---|---|---|---|---|---|
| dinov2_s | 384 | 22 | 0 | 2189 | 416.5 | 486.9 | cuda |
| retfound_green | 384 | 22 | 0 | 2189 | 408.3 | 485.5 | cuda |
| dinov2_b | 768 | 86 | 0 | 2189 | 763.9 | 1157.6 | cuda |

## 5-fold CV on train + validation, grouped by patient (test not used)

| backbone | AUROC mean ± SD over folds | AUPRC mean ± SD |
|---|---|---|
| dinov2_s | 0.949 ± 0.013 | 0.874 ± 0.035 |
| retfound_green | 0.958 ± 0.008 | 0.890 ± 0.033 |
| dinov2_b | 0.959 ± 0.013 | 0.895 ± 0.037 |

## Paired patient bootstrap

| pair (a - b) | mean fold ΔAUROC | 95% CI | skipped resamples |
|---|---|---|---|
| dinov2_s - retfound_green | -0.009 | [-0.018, -0.001] | 0 |
| dinov2_s - dinov2_b | -0.010 | [-0.017, -0.002] | 0 |
| retfound_green - dinov2_b | -0.000 | [-0.008, +0.008] | 0 |

**Selected: retfound_green** (tied with the best: dinov2_b, retfound_green).

Fixed before any result: the highest mean CV AUROC wins, unless the paired 95% CI of its ΔAUROC against another backbone includes 0; among the tied backbones the lightest is chosen (DINOv2-S / RETFound-Green before DINOv2-B; equal size: higher mean CV AUROC).

## Checks

- {"patients_disjoint_across_splits": true, "both_classes_in_every_split": true, "splits_checked": ["train", "val_a", "val_b"], "prevalence_warnings": []}
