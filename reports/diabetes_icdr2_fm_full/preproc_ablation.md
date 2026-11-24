# Preprocessing ablation, DINOv2-B (CV only, after the holdout): cohort `diabetes`, target `DR_ICDR >= 2`

- The final holdout was already run (2026-11-22) with crop392; its results stay the main results of the study.
- This report is a sensitivity analysis based on cross-validation on the development data only. The test split is not read, and no final model is replaced.
- A gain seen here is a CV result and must not be reported as a test-split result. Using the best variant on the test split would be a post-hoc analysis: it needs a separate decision of the owner, and this command has no option for it.

| split | images | patients | positives |
|---|---|---|---|
| train | 1795 | 942 | 400 |
| val_a | 198 | 101 | 50 |
| val_b | 196 | 101 | 41 |

The test split is not read. Development data only (train + val_a + val_b), 5-fold CV grouped by patient with the folds and the logistic-regression probe of stage 3. Bootstrap 2000 patient resamples. Parameters (config `preproc_ablation`, fixed before the run, not tuned): `{"retina_threshold": 10, "clahe_clip_limit": 2.0, "clahe_tile": 8, "graham_sigma_div": 30, "graham_mask_radius": 0.9}`.

| variant | how the photo becomes the square input | backbone entry | input (px) | reused | extracted | extraction (s) | peak GPU (MB) | device |
|---|---|---|---|---|---|---|---|---|
| crop392 | short side to the input size, then centre square crop (the pipeline so far, used in the holdout) | dinov2_b | 392 | 2189 | 0 | 0.0 | n/a | cuda |
| retina392 | crop to the bounding box of the retina field (red channel or channel mean above the threshold), pad to a square, resize: the black margins are removed and none of the retina is cut | dinov2_b_retina | 392 | 0 | 2189 | 117.4 | 1160.9 | cuda |
| clahe392 | retina392, then CLAHE on the L channel of LAB | dinov2_b_clahe | 392 | 0 | 2189 | 121.0 | 1160.9 | cuda |
| graham392 | retina392, then Ben Graham: 4·img − 4·blur + 128, cut to 0–255, where blur is the Gaussian average (σ = size / sigma_div) of the retina pixels only; grey (128) outside the circular mask and outside the retina field | dinov2_b_graham | 392 | 0 | 2189 | 147.4 | 1160.9 | cuda |
| crop518 | as crop392 at 518 px, DINOv2's native resolution (37 × 37 patches) | dinov2_b_518 | 518 | 0 | 2189 | 96.2 | 1636.2 | cuda |

| variant | AUROC mean ± SD over folds | AUPRC mean ± SD | ΔAUROC vs crop392 [95% CI] | skipped resamples | called better (rule below) |
|---|---|---|---|---|---|
| crop392 | 0.959 ± 0.013 | 0.895 ± 0.037 | reference | n/a | reference |
| retina392 | 0.959 ± 0.012 | 0.902 ± 0.033 | +0.0002 [-0.0050, +0.0059] | 0 | no |
| clahe392 | 0.954 ± 0.011 | 0.890 ± 0.033 | -0.0044 [-0.0119, +0.0031] | 0 | no |
| graham392 | 0.953 ± 0.009 | 0.885 ± 0.030 | -0.0058 [-0.0133, +0.0011] | 0 | no |
| crop518 | 0.963 ± 0.008 | 0.908 ± 0.024 | +0.0044 [+0.0002, +0.0086] | 0 | yes |

Fixed before any result: this report is descriptive. A variant is called "better" only if the 95% CI of its ΔAUROC against crop392 (paired patient bootstrap) in the whole diabetes cohort lies entirely above 0. The all-patients run is reported next to it and calls nothing better.

Other pairs (a − b), descriptive: crop518 - graham392: +0.0103 [+0.0026, +0.0182]; crop518 - clahe392: +0.0089 [+0.0011, +0.0171]; crop518 - retina392: +0.0042 [-0.0021, +0.0103]; graham392 - clahe392: -0.0014 [-0.0090, +0.0061]; graham392 - retina392: -0.0060 [-0.0132, +0.0010]; clahe392 - retina392: -0.0047 [-0.0111, +0.0015].

Stage-3 DINOv2-B CV AUROC in `fm_cv.json`: 0.958512; crop392 row here: 0.958512 (reproduced).

`holdout_lock.json` in this folder when this report was written: present (the holdout of this run was started or completed before this analysis).

## Checks

- {"patients_disjoint_across_splits": true, "both_classes_in_every_split": true, "splits_checked": ["train", "val_a", "val_b"], "prevalence_warnings": []}
