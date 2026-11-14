# Results: cohort `diabetes`, target `DR_ICDR >= 1`

Test set evaluated once. Seeds [0, 1, 2]; mean ± SD over seeds. Threshold per model and seed = Youden on val_b. ECE 15 bins.

| split | images | patients | positives |
|---|---|---|---|
| train | 1802 | 942 | 478 |
| val_a | 195 | 101 | 52 |
| val_b | 195 | 101 | 53 |
| test | 387 | 202 | 105 |

| model | AUROC | AUPRC | sensitivity | specificity | Brier | ECE |
|---|---|---|---|---|---|---|
| Metadata LR | 0.740 | 0.499 | 0.362 | 0.894 | 0.173 | 0.072 |
| Image only | 0.950 ± 0.013 | 0.919 ± 0.019 | 0.810 ± 0.081 | 0.933 ± 0.035 | 0.078 ± 0.013 | 0.075 ± 0.016 |
| Late fusion | 0.945 ± 0.010 | 0.901 ± 0.015 | 0.749 ± 0.065 | 0.954 ± 0.019 | 0.076 ± 0.007 | 0.056 ± 0.004 |
| Intermediate fusion | 0.962 ± 0.006 | 0.938 ± 0.013 | 0.867 ± 0.025 | 0.942 ± 0.017 | 0.069 ± 0.011 | 0.068 ± 0.021 |

## ΔAUROC vs image only (paired patient-level bootstrap, 2000 resamples)

| model | mean ± SD over seeds | per-seed Δ [95% CI] |
|---|---|---|
| Metadata LR | -0.210 ± 0.013 | -0.200 [-0.281, -0.117]; -0.224 [-0.300, -0.150]; -0.205 [-0.289, -0.119] |
| Late fusion | -0.005 ± 0.004 | -0.005 [-0.021, +0.010]; -0.009 [-0.022, +0.002]; -0.001 [-0.015, +0.013] |
| Intermediate fusion | 0.012 ± 0.019 | +0.027 [+0.006, +0.051]; -0.009 [-0.032, +0.012]; +0.019 [-0.004, +0.044] |

## Subgroup AUROC (mean over seeds; cells with n < 10 suppressed)

| variable | group | n | positives | Metadata LR | Image only | Late fusion | Intermediate fusion |
|---|---|---|---|---|---|---|---|
| sex | female | 239 | 57 | 0.729 | 0.954 | 0.943 | 0.964 |
| sex | male | 148 | 48 | 0.752 | 0.943 | 0.945 | 0.960 |
| age_band | <50 | 107 | 30 | 0.776 | 0.855 | 0.850 | 0.881 |
| age_band | 50-64 | 108 | 35 | 0.828 | 0.989 | 0.987 | 0.998 |
| age_band | >=65 | 172 | 40 | 0.670 | 0.964 | 0.959 | 0.971 |
| camera | Canon CR | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed |
| camera | NIKON NF5050 | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed |

## Notes

- Validation is split by patient (stratified, seeded) into val_a and val_b. val_a: early stopping, checkpoint selection and the late-fusion LR fit. val_b: the decision threshold (Youden) of every model, so no threshold is chosen on data used to fit or select that model.
- Image and intermediate-fusion networks use class-weighted BCE, so their probabilities are shifted upward relative to prevalence; Brier/ECE reflect this.
- Camera is not a model input; it is used for subgroup analysis only.
- Excluded from all features: comorbidities, nationality, patient_id, image_id.
