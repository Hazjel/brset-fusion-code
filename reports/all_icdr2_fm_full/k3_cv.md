# K3 (CV): effect of evaluation choices on AUROC, cohort `all`, target `DR_ICDR >= 2`

This re-evaluates two evaluation choices on our own pipeline (frozen embeddings + logistic regression), changing one thing at a time. It is not a replication of the models of Ribeiro et al. 2024 or Rispoli et al. 2026, and the differences below are not estimates of the bias in their published numbers. Descriptive only: there is no selection rule, and nothing here selects or tunes our model.

| split | images | patients | positives |
|---|---|---|---|
| train | 11393 | 5966 | 647 |
| val_a | 1214 | 639 | 66 |
| val_b | 1223 | 640 | 75 |

The test split is not read. Development data only (train + val_a + val_b), 5-fold CV, 3 inner folds, the stage-3 probe (C in [0.001, 0.01, 0.1, 1.0]). AUROC and AUPRC `pooled` are taken on the out-of-fold probabilities of all development images together (one per image); differences are on the same images, 95% CI from 2000 patient resamples.

Embeddings `dinov2_b`: 13830 reused from the cache, 0 extracted. Run time 444 s.

## K3a: image-level split (I) against patient-level split (P)

The choice of Ribeiro et al. 2024: the images of diabetic patients were randomised 80/10/10 per image, so the two eyes of a patient can be in the training and the test data (our reading; the paper's wording on this is ambiguous, see `docs/literature/`).

- **P**: folds of whole patients (StratifiedGroupKFold, the folds of stage 3 for the stage-3 seed); inner folds by patient.
- **I**: folds of single images, patients ignored (StratifiedKFold), so the two eyes of a patient can sit on both sides of a fit; inner folds per image as well.

| fold seed | AUROC pooled P | AUROC pooled I | ΔAUROC I − P | AUROC over folds P | AUROC over folds I | AUPRC pooled P | AUPRC pooled I | patients split by I (% of all / % of those with 2+ images) |
|---|---|---|---|---|---|---|---|---|
| 42 (primary) | 0.9704 | 0.9711 | +0.0007 | 0.971 ± 0.010 | 0.971 ± 0.006 | 0.822 | 0.827 | 72.9 / 80.4 |
| 43 | 0.9697 | 0.9724 | +0.0027 | 0.970 ± 0.008 | 0.973 ± 0.006 | 0.824 | 0.834 | 72.1 / 79.6 |
| 44 | 0.9692 | 0.9712 | +0.0019 | 0.969 ± 0.006 | 0.971 ± 0.008 | 0.823 | 0.828 | 72.7 / 80.2 |
| 45 | 0.9704 | 0.9722 | +0.0018 | 0.970 ± 0.006 | 0.972 ± 0.008 | 0.826 | 0.835 | 72.8 / 80.3 |
| 46 | 0.9705 | 0.9722 | +0.0016 | 0.971 ± 0.011 | 0.972 ± 0.010 | 0.826 | 0.832 | 72.4 / 79.9 |

**Primary (fold seed 42): ΔAUROC I − P = +0.0007 [-0.0008, +0.0024].** Over the 5 fold seeds the difference ranges from +0.0007 to +0.0027 (AUROC P 0.9692 to 0.9705; I 0.9711 to 0.9724); 72.1 to 72.9 % of the patients have images on both sides of a fit under I and none under P. `suppressed` = the count or its complement is under 10.

Stage-3 CV AUROC of `dinov2_b` in `fm_cv.json`: 0.970580; scheme P, fold seed 42, mean over folds: 0.970580 (reproduced).

## K3b: diabetes status as an input

The choice of Rispoli et al. 2026 (read from the abstract only): age, sex, diabetes status and hypertension are model inputs for DR.

Folds of stage 3 (whole patients, seed 42). Missing metadata is filled with the median of the fold's fitting rows and, except in M1' and M2', flagged by an indicator.

| variant | what | AUROC pooled | AUROC over folds | AUPRC pooled | AUPRC over folds |
|---|---|---|---|---|---|
| M0 | embedding only (the stage-3 probe) | 0.9704 | 0.971 ± 0.010 | 0.822 | 0.826 ± 0.040 |
| M1 | embedding + age + sex, each with a missing indicator (no diabetes field; the age-missing indicator may still be related to the diabetes status) | 0.9713 | 0.971 ± 0.009 | 0.825 | 0.829 ± 0.039 |
| M2 | M1 + diabetes status | 0.9807 | 0.981 ± 0.007 | 0.856 | 0.859 ± 0.041 |
| M1' | embedding + age + sex, no missing indicator for either (sensitivity) | 0.9714 | 0.972 ± 0.009 | 0.824 | 0.828 ± 0.039 |
| M2' | M1' + diabetes status, no missing indicator for any of the three (sensitivity) | 0.9807 | 0.981 ± 0.007 | 0.856 | 0.859 ± 0.041 |
| D | diabetes status alone, no image | 0.7324 | 0.747 ± 0.031 | 0.161 | 0.162 ± 0.021 |
| A | age-missing indicator alone, no image and no age value | 0.4754 | 0.477 ± 0.019 | 0.054 | 0.055 ± 0.002 |

| difference | role | ΔAUROC [95% CI] |
|---|---|---|
| **M2 − M1** | primary: adding diabetes status, missing indicators in both models | **+0.0094 [+0.0068, +0.0124]** |
| M2' − M1' | sensitivity: the same without any missing indicator | +0.0094 [+0.0067, +0.0123] |
| M1 − M0 | adding age and sex, with missing indicators | +0.0009 [+0.0002, +0.0016] |
| M1' − M0 | adding age and sex, without missing indicators | +0.0010 [+0.0003, +0.0017] |

M2 - M1 is the primary difference: the pair with missing indicators was fixed before any result, and it is the usual way to give incomplete metadata to a model. It is the effect of the explicit diabetes status on top of everything M1 has, the age-missing indicator included. When that indicator carries information about the diabetes status (or about where a patient was examined), M1 already holds part of it and M2 - M1 can be smaller than against a baseline without it; the direction and the size are for the two results to show and are not assumed. M2' - M1' is the sensitivity analysis: the same images, folds and probe, with all missing indicators dropped from both models (age and sex, and diabetes status in M2'), not the age one only. It is therefore not an ablation of the age indicator alone, and a gap between the two differences cannot be put down to that indicator if another one varies. Row A shows how much the age-missing indicator knows on its own. An imputed age can still mark a missing age for a model, so M1' is not guaranteed to be free of every proxy.

M0 is scheme P of K3a at this fold seed.

| diabetes status | images | positives |
|---|---|---|
| yes | 2205 | 493 |
| no | 11625 | 295 |

| age | images | positives |
|---|---|---|
| recorded | 9220 | 532 |
| missing | 4610 | 256 |

Counts under 10, and counts that would reveal one by subtraction, are `suppressed`; the D row (diabetes table) or the A row (age table) is then hidden too, because its AUROC and these counts give the positives per value.

## K3c: InSight (Raghu et al. 2025)

Not done: their rule for editing the diabetes field has not been confirmed from the paper or its repository.

## Limitations

- The differences are descriptive estimates for this pipeline (a linear probe on frozen embeddings), with their CI and, for K3a, the range over fold seeds. Effects in other models (a fine-tuned CNN, an AutoML model) are not measured here.
- K3b uses diabetes status only. Hypertension, which Rispoli et al. also use, is not a structured column of BRSET v1.0.2 (free text in `comorbidities` only); that column is excluded from every feature path and is not parsed.
- In the diabetes cohort the diabetes status is constant, so its effect there is zero by construction; K3b runs on all patients only.
- M1 and M2 carry a missing indicator for age; whatever that indicator encodes is part of the M1 baseline, so M2 - M1 is conditional on it. M1' / M2' drop every missing indicator (age and sex, not age alone), but the relation between a missing age and the diabetes status or the source of a patient in the real data is not known, and an imputed age may keep part of it.
- The pooled AUROC puts the probabilities of the fold models on one scale; the mean over folds is given next to it.
- K3c (InSight, Raghu et al. 2025) is not done: their rule for editing the diabetes field has not been confirmed from the paper or its repository.

## Checks

- {"patients_disjoint_across_splits": true, "both_classes_in_every_split": true, "splits_checked": ["train", "val_a", "val_b"], "prevalence_warnings": []}
