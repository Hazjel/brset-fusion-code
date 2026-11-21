# K3 (CV): effect of evaluation choices on AUROC, cohort `diabetes`, target `DR_ICDR >= 2`

This re-evaluates two evaluation choices on our own pipeline (frozen embeddings + logistic regression), changing one thing at a time. It is not a replication of the models of Ribeiro et al. 2024 or Rispoli et al. 2026, and the differences below are not estimates of the bias in their published numbers. Descriptive only: there is no selection rule, and nothing here selects or tunes our model.

| split | images | patients | positives |
|---|---|---|---|
| train | 1795 | 942 | 400 |
| val_a | 198 | 101 | 50 |
| val_b | 196 | 101 | 41 |

The test split is not read. Development data only (train + val_a + val_b), 5-fold CV, 3 inner folds, the stage-3 probe (C in [0.001, 0.01, 0.1, 1.0]). AUROC and AUPRC `pooled` are taken on the out-of-fold probabilities of all development images together (one per image); differences are on the same images, 95% CI from 2000 patient resamples.

Embeddings `dinov2_b`: 2189 reused from the cache, 0 extracted. Run time 40 s.

## K3a: image-level split (I) against patient-level split (P)

The choice of Ribeiro et al. 2024: the images of diabetic patients were randomised 80/10/10 per image, so the two eyes of a patient can be in the training and the test data (our reading; the paper's wording on this is ambiguous, see `docs/literature/`).

- **P**: folds of whole patients (StratifiedGroupKFold, the folds of stage 3 for the stage-3 seed); inner folds by patient.
- **I**: folds of single images, patients ignored (StratifiedKFold), so the two eyes of a patient can sit on both sides of a fit; inner folds per image as well.

| fold seed | AUROC pooled P | AUROC pooled I | ΔAUROC I − P | AUROC over folds P | AUROC over folds I | AUPRC pooled P | AUPRC pooled I | patients split by I (% of all / % of those with 2+ images) |
|---|---|---|---|---|---|---|---|---|
| 42 (primary) | 0.9576 | 0.9594 | +0.0018 | 0.959 ± 0.013 | 0.960 ± 0.011 | 0.892 | 0.899 | 74.2 / 81.3 |
| 43 | 0.9557 | 0.9568 | +0.0011 | 0.955 ± 0.014 | 0.957 ± 0.012 | 0.894 | 0.898 | 71.7 / 78.5 |
| 44 | 0.9523 | 0.9559 | +0.0035 | 0.953 ± 0.008 | 0.956 ± 0.004 | 0.889 | 0.893 | 72.8 / 79.8 |
| 45 | 0.9540 | 0.9586 | +0.0046 | 0.955 ± 0.013 | 0.959 ± 0.010 | 0.890 | 0.898 | 75.3 / 82.5 |
| 46 | 0.9557 | 0.9575 | +0.0017 | 0.956 ± 0.010 | 0.958 ± 0.005 | 0.890 | 0.900 | 71.5 / 78.4 |

**Primary (fold seed 42): ΔAUROC I − P = +0.0018 [-0.0008, +0.0046].** Over the 5 fold seeds the difference ranges from +0.0011 to +0.0046 (AUROC P 0.9523 to 0.9576; I 0.9559 to 0.9594); 71.5 to 75.3 % of the patients have images on both sides of a fit under I and none under P. `suppressed` = the count or its complement is under 10.

Stage-3 CV AUROC of `dinov2_b` in `fm_cv.json`: 0.958512; scheme P, fold seed 42, mean over folds: 0.958512 (reproduced).

## K3b: diabetes status as an input

The choice of Rispoli et al. 2026 (read from the abstract only): age, sex, diabetes status and hypertension are model inputs for DR.

Not run: the diabetes status is constant in the diabetes cohort, so adding it changes nothing; K3b runs with configs/fm_all_full.yaml.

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
