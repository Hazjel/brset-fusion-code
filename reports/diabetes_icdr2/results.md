# Results: cohort `diabetes`, target `DR_ICDR >= 2`

Test set evaluated once. Seeds [0, 1, 2]; mean ± SD over seeds. Threshold per model and seed = Youden on val_b. ECE 15 bins.

| split | images | patients | positives |
|---|---|---|---|
| train | 1795 | 942 | 400 |
| val_a | 198 | 101 | 50 |
| val_b | 196 | 101 | 41 |
| test | 390 | 202 | 94 |

| model | AUROC | AUPRC | sensitivity | specificity | Brier | ECE |
|---|---|---|---|---|---|---|
| Metadata LR | 0.706 | 0.462 | 0.830 | 0.409 | 0.165 | 0.071 |
| Image only | 0.968 ± 0.003 | 0.929 ± 0.005 | 0.897 ± 0.022 | 0.931 ± 0.011 | 0.072 ± 0.019 | 0.089 ± 0.054 |
| Late fusion | 0.946 ± 0.009 | 0.876 ± 0.008 | 0.869 ± 0.031 | 0.898 ± 0.046 | 0.072 ± 0.004 | 0.054 ± 0.016 |
| Intermediate fusion | 0.972 ± 0.009 | 0.940 ± 0.010 | 0.897 ± 0.055 | 0.923 ± 0.026 | 0.068 ± 0.008 | 0.075 ± 0.010 |

## ΔAUROC vs image only (paired patient-level bootstrap, 2000 resamples)

| model | mean ± SD over seeds | per-seed Δ [95% CI] |
|---|---|---|
| Metadata LR | -0.261 ± 0.003 | -0.263 [-0.345, -0.184]; -0.258 [-0.338, -0.182]; -0.263 [-0.343, -0.188] |
| Late fusion | -0.022 ± 0.006 | -0.019 [-0.035, -0.005]; -0.029 [-0.048, -0.013]; -0.017 [-0.033, -0.004] |
| Intermediate fusion | 0.004 ± 0.009 | -0.005 [-0.020, +0.007]; +0.006 [-0.007, +0.023]; +0.012 [+0.003, +0.024] |

## Subgroup AUROC (mean over seeds; cells with n < 10 suppressed)

| variable | group | n | positives | Metadata LR | Image only | Late fusion | Intermediate fusion |
|---|---|---|---|---|---|---|---|
| sex | female | 250 | 49 | 0.705 | 0.952 | 0.930 | 0.959 |
| sex | male | 140 | 45 | 0.711 | 0.987 | 0.980 | 0.988 |
| age_band | <50 | 88 | 13 | 0.719 | 0.972 | 0.942 | 0.981 |
| age_band | 50-64 | 100 | 28 | 0.747 | 0.989 | 0.973 | 0.993 |
| age_band | >=65 | 202 | 53 | 0.694 | 0.952 | 0.924 | 0.952 |
| camera | Canon CR | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed |
| camera | NIKON NF5050 | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed |

## Notes

- Validation is split by patient (stratified, seeded) into val_a and val_b. val_a: early stopping, checkpoint selection and the late-fusion LR fit. val_b: the decision threshold (Youden) of every model, so no threshold is chosen on data used to fit or select that model.
- Image and intermediate-fusion networks use class-weighted BCE, so their probabilities are shifted upward relative to prevalence; Brier/ECE reflect this.
- Camera is not a model input; it is used for subgroup analysis only.
- Excluded from all features: comorbidities, nationality, patient_id, image_id.
