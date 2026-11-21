# Stage 4 (CV): quality labels (K1) and two-eye fusion (K2), cohort `diabetes`, target `DR_ICDR >= 2`

Backbone: `dinov2_b` (stage4.backbone), a supervisor decision (Pak Rifki, 2026-11-21) made before the test split was used. The stage-3 selection rule chose `retfound_green`.

| split | images | patients | positives |
|---|---|---|---|
| train | 1795 | 942 | 400 |
| val_a | 198 | 101 | 50 |
| val_b | 196 | 101 | 41 |

The test split is not read at this stage. Development data only (train + val_a + val_b), 5-fold CV grouped by patient, the folds of stage 3. Bootstrap 2000 patient resamples.

Hyperparameters picked inside every fold by 3 grouped inner folds of its fitting rows (scaler and class weights fitted on the inner fitting rows; unweighted AUROC): C in [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0], class_weight in [null, "balanced"], Q2 weight in [1.0, 0.5, 0.25]. F3: {"n_seeds": 3, "attn_dim": 64, "epochs": 30, "lr": 0.001, "weight_decay": 0.1, "batch_size": 32}, not tuned.

Embeddings `dinov2_b`: 2189 reused from the cache, 0 extracted. Run time 88 s.

## Data

Patients: 1144 (297 referable: any image with the target). Images per patient: 1 image 100; 2 or more 1044 (exactly 2: suppressed; more than 2: suppressed); images of both eyes suppressed. `suppressed` = the count, or one it would reveal by subtraction, is under 10 (both eyes: also when it is within 10 of the count of patients with 2 or more images).

| quality flag | images flagged |
|---|---|
| focus_inadequate | 76 |
| illumination_inadequate | suppressed |
| image_field_inadequate | 93 |
| artifacts_inadequate | suppressed |
| focus_zero | suppressed |
| any of the four labels inadequate | 172 |

## K1: quality labels, per image (baseline Q0)

| variant | what | AUROC mean ± SD over folds | AUPRC | sensitivity at 90% specificity | ΔAUROC vs baseline [95% CI] | chosen per fold |
|---|---|---|---|---|---|---|
| S3 | embedding only with the stage-3 procedure (fm.Cs, no class weights, scaler fitted before the inner folds); reference, must reproduce fm_cv.json | 0.959 ± 0.013 | 0.895 ± 0.037 | 0.892 ± 0.022 | n/a | n/a |
| Q0 | embedding only, tuned with the stage-4 procedure (baseline of K1) | 0.959 ± 0.013 | 0.895 ± 0.037 | 0.892 ± 0.022 | n/a | C: 0.01 x5; class_weight: None x5 |
| Q1 | embedding + 5 quality flags as features | 0.959 ± 0.013 | 0.895 ± 0.037 | 0.890 ± 0.023 | +0.0001 [-0.0004, +0.0005] | C: 0.01 x5; class_weight: None x5 |
| Q2 | embedding only; images with an inadequate quality label get a smaller sample weight in training | 0.959 ± 0.013 | 0.895 ± 0.036 | 0.888 ± 0.025 | -0.0000 [-0.0003, +0.0002] | C: 0.01 x5; class_weight: None x5; quality_weight: 0.5 x1, 1.0 x4 |
| Q3 | embedding only; trained on the images whose four quality labels are adequate | 0.958 ± 0.013 | 0.892 ± 0.038 | 0.884 ± 0.026 | -0.0004 [-0.0017, +0.0009] | C: 0.01 x5; class_weight: None x5 |

Q0 - S3: +0.0001 [-0.0000, +0.0001]. This is the effect of the tuning procedure: the wider grid (C, class_weight) and the scaler and class weights fitted inside each inner fold. S3 must equal the stage-3 CV AUROC of this backbone in `fm_cv.json`.

AUROC by image quality (mean over the test folds where the cell has both classes; every variant is scored on all images):

| images | n | positives | folds used | S3 | Q0 | Q1 | Q2 | Q3 |
|---|---|---|---|---|---|---|---|---|
| adequate | 2017 | 467 | 5 | 0.960 | 0.960 | 0.960 | 0.960 | 0.960 |
| inadequate | 172 | 24 | 5 | 0.950 | 0.950 | 0.951 | 0.950 | 0.948 |

## K2: fusion of a patient's images, per patient (baseline F0)

| variant | what | AUROC mean ± SD over folds | AUPRC | sensitivity at 90% specificity | ΔAUROC vs baseline [95% CI] | chosen per fold |
|---|---|---|---|---|---|---|
| F0 | max of the patient's Q0 image probabilities (baseline of K2) | 0.955 ± 0.017 | 0.904 ± 0.042 | 0.872 ± 0.045 | n/a | n/a |
| F1 | mean of the patient's Q0 image probabilities | 0.959 ± 0.016 | 0.917 ± 0.034 | 0.882 ± 0.055 | +0.0043 [+0.0012, +0.0078] | n/a |
| F2 | logistic regression on [right-eye mean embedding, left-eye mean embedding, missing-eye indicators] | 0.936 ± 0.024 | 0.883 ± 0.043 | 0.835 ± 0.065 | -0.0185 [-0.0279, -0.0090] | C: 0.01 x5; class_weight: None x5 |
| F3 | attention pooling over the patient's image embeddings (secondary; fixed hyperparameters, several seeds) | 0.951 ± 0.002 (SD over 3 seeds) | 0.903 | 0.858 | -0.0040 [-0.0122, +0.0039] | n/a |

## QF (exploratory): Q1 + F1, per patient

mean of the patient's Q1 image probabilities. AUROC 0.959 ± 0.016, AUPRC 0.918 ± 0.035, sensitivity at 90% specificity 0.879 ± 0.054; ΔAUROC vs F0 +0.0046 [+0.0015, +0.0083]. Exploratory: the two variants were picked on these same folds, so the row is optimistic, its CI is not a test, and it is not part of the rule.

## Final model list (for the holdout, evaluated once)

Fixed before any result, for K1 (baseline Q0, candidates Q1-Q3) and K2 (baseline F0, candidates F1-F2) separately: the variant with the highest mean CV AUROC enters the final model list only if the 95% CI of its ΔAUROC against the baseline (paired patient bootstrap) lies above 0; otherwise the baseline enters. F3 and QF are reported and take no part in the rule.

- **K1: Q0** (per image): Q1 has the highest mean CV AUROC; the 95% CI of its ΔAUROC against Q0 [-0.0004, +0.0005] does not lie above 0, so Q0 stays.
- **K2: F1** (per patient): F1 has the highest mean CV AUROC; the 95% CI of its ΔAUROC against F0 [+0.0012, +0.0078] lies above 0.

## Checks

- {"patients_disjoint_across_splits": true, "both_classes_in_every_split": true, "splits_checked": ["train", "val_a", "val_b"], "prevalence_warnings": []}
