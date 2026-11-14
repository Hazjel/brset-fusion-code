# Results: cohort `all`, target `DR_ICDR >= 2`

Test set evaluated once. Seeds [0, 1, 2]; mean ± SD over seeds. Threshold per model and seed = Youden on val_b. ECE 15 bins.

| split | images | patients | positives |
|---|---|---|---|
| train | 11393 | 5966 | 647 |
| val_a | 1214 | 639 | 66 |
| val_b | 1223 | 640 | 75 |
| test | 2436 | 1279 | 137 |

| model | AUROC | AUPRC | sensitivity | specificity | Brier | ECE |
|---|---|---|---|---|---|---|
| Metadata LR | 0.774 | 0.311 | 0.599 | 0.804 | 0.045 | 0.008 |
| Image only | 0.975 ± 0.003 | 0.839 ± 0.035 | 0.883 ± 0.051 | 0.951 ± 0.026 | 0.034 ± 0.007 | 0.050 ± 0.016 |
| Late fusion | 0.979 ± 0.003 | 0.868 ± 0.018 | 0.893 ± 0.017 | 0.961 ± 0.009 | 0.017 ± 0.001 | 0.008 ± 0.001 |
| Intermediate fusion | 0.977 ± 0.003 | 0.873 ± 0.021 | 0.917 ± 0.015 | 0.946 ± 0.022 | 0.044 ± 0.020 | 0.064 ± 0.035 |

## ΔAUROC vs image only (paired patient-level bootstrap, 2000 resamples)

| model | mean ± SD over seeds | per-seed Δ [95% CI] |
|---|---|---|
| Metadata LR | -0.201 ± 0.003 | -0.200 [-0.259, -0.146]; -0.204 [-0.267, -0.148]; -0.199 [-0.261, -0.145] |
| Late fusion | 0.004 ± 0.001 | +0.004 [+0.000, +0.009]; +0.005 [-0.000, +0.013]; +0.004 [-0.002, +0.009] |
| Intermediate fusion | 0.002 ± 0.005 | +0.002 [-0.015, +0.018]; -0.002 [-0.020, +0.014]; +0.008 [-0.000, +0.015] |

## Subgroup AUROC (mean over seeds; cells with n < 10 suppressed)

| variable | group | n | positives | Metadata LR | Image only | Late fusion | Intermediate fusion |
|---|---|---|---|---|---|---|---|
| sex | female | 1542 | 68 | 0.742 | 0.965 | 0.969 | 0.963 |
| sex | male | 894 | 69 | 0.799 | 0.984 | 0.990 | 0.992 |
| age_band | <50 | 418 | 14 | 0.898 | 0.994 | 0.992 | 0.995 |
| age_band | 50-64 | 501 | 35 | 0.847 | 0.990 | 0.994 | 0.995 |
| age_band | >=65 | 681 | 51 | 0.804 | 0.970 | 0.980 | 0.984 |
| age_band | missing | 836 | 37 | 0.561 | 0.955 | 0.953 | 0.940 |
| camera | Canon CR | 1605 | 100 | 0.832 | 0.982 | 0.987 | 0.990 |
| camera | NIKON NF5050 | 831 | 37 | 0.574 | 0.956 | 0.955 | 0.940 |

## Notes

- Validation is split by patient (stratified, seeded) into val_a and val_b. val_a: early stopping, checkpoint selection and the late-fusion LR fit. val_b: the decision threshold (Youden) of every model, so no threshold is chosen on data used to fit or select that model.
- Image and intermediate-fusion networks use class-weighted BCE, so their probabilities are shifted upward relative to prevalence; Brier/ECE reflect this.
- Camera is not a model input; it is used for subgroup analysis only.
- Excluded from all features: comorbidities, nationality, patient_id, image_id.
- Full cohort: diabetes status is not a feature, but missing diabetes_time / insulin_use indicators may act as a proxy for it.
