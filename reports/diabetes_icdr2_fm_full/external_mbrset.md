# External validation on mBRSET: the locked models of the final holdout, unchanged

Target `final_icdr >= 2` (mBRSET `final_icdr`), models of cohort `diabetes`. Protocol: `docs/external/mbrset-protocol.md` (sha256 `556c243b6534`), written before the data were opened. mBRSET was evaluated once.

## Data

5165 images of 1290 patients could be scored (counts rounded to multiples of 5; categories merged until a row stands for at least 10 patients). `patients` in an image table: patients with at least one such image, so its rows overlap. Image files missing: 0; not decodable: 0; both are left out.

| final_icdr | images | patients |
|---|---|---|
| 0 | 3750 (72.6%) | 1075 (83.3%) |
| 1 | 270 (5.2%) | 160 (12.4%) |
| 2 | 570 (11.0%) | 230 (17.8%) |
| 3 | 80 (1.5%) | 40 (3.1%) |
| 4 | 210 (4.1%) | 70 (5.4%) |
| no grade | 280 (5.4%) | 195 (15.1%) |

| target, per image | images | patients |
|---|---|---|
| referable | 860 (16.7%) | 300 (23.3%) |
| not referable | 4020 (77.8%) | 1125 (87.2%) |
| no reference standard | 280 (5.4%) | 195 (15.1%) |

| final_quality | images | patients |
|---|---|---|
| adequate | 4870 (94.3%) | 1285 (99.6%) |
| inadequate | 290 (5.6%) | 200 (15.5%) |

| grade and quality | images | patients |
|---|---|---|
| graded, adequate | 4860 (94.1%) | 1285 (99.6%) |
| graded, inadequate | 25 (0.5%) | 20 (1.6%) |
| no grade, adequate | 15 (0.3%) | 10 (0.8%) |
| no grade, inadequate | 265 (5.1%) | 185 (14.3%) |

| target, per patient | patients |
|---|---|
| referable or no reference standard | 305 (23.6%) |
| not referable | 990 (76.7%) |

images per patient: not printed (one category is left after merging).

| final_edema | images | patients |
|---|---|---|
| yes | 425 (8.2%) | 155 (12.0%) |
| no | 4470 (86.5%) | 1220 (94.6%) |
| empty or unknown | 265 (5.1%) | 185 (14.3%) |

| target with macular oedema, per image | images | patients |
|---|---|---|
| referable | 900 (17.4%) | 310 (24.0%) |
| not referable | 3990 (77.3%) | 1115 (86.4%) |
| no reference standard | 275 (5.3%) | 195 (15.1%) |

| target with macular oedema, per patient | patients |
|---|---|
| referable or no reference standard | 310 (24.0%) |
| not referable | 980 (76.0%) |

| sex | patients |
|---|---|
| female | 840 (65.1%) |
| male | 450 (34.9%) |

| age band | patients |
|---|---|
| <50 or missing | 200 (15.5%) |
| 50-64 | 545 (42.2%) |
| >=65 | 550 (42.6%) |

Accuracy is measured on 4885 graded images of 1285 patients. Images without a grade have no reference standard; they are predicted and enter the all-images scores and the referral rates.

## Models and thresholds

| model | role | unit | threshold (Youden on BRSET val_b, locked) | threshold (sensitivity ≥ 0.90 on BRSET val_b) |
|---|---|---|---|---|
| Q0 | primary | image | 0.3369 | 0.4459 |
| F1 | primary | patient | 0.4266 | 0.4266 |
| F0 | secondary | patient | 0.4759 | 0.5417 |
| retfound_green | secondary | image | 0.3726 | 0.4562 |
| CNN | secondary | image | 0.5803 | 0.8979 |
| F1-CNN | secondary | patient | 0.4655 | 0.5150 |

Before any mBRSET label was read, the frozen models reproduced their stored BRSET val_b probabilities: largest absolute difference `Q0` 0.0e+00, `retfound_green` 0.0e+00, `CNN` 0.0e+00.

## Results

95% CI: patient bootstrap, 2000 resamples.

### Per image

| model | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sens. at 90% spec. (mBRSET ROC) | Brier | ECE | calibration slope | calibration intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q0 | 0.861 [0.838, 0.882] | 0.709 [0.662, 0.754] | 0.253 [0.211, 0.298] | 0.999 [0.997, 1.000] | 0.973 | 0.862 | 0.668 | 0.126 [0.112, 0.141] | 0.134 | 0.614 [0.564, 0.673] | 3.939 [3.729, 4.143] |
| retfound_green | 0.881 [0.861, 0.899] | 0.742 [0.698, 0.783] | 0.435 [0.387, 0.486] | 0.990 [0.986, 0.994] | 0.904 | 0.891 | 0.691 | 0.094 [0.082, 0.105] | 0.085 | 0.762 [0.697, 0.833] | 1.704 [1.513, 1.887] |
| CNN | 0.908 [0.890, 0.924] | 0.803 [0.766, 0.835] | 0.785 [0.747, 0.820] | 0.892 [0.881, 0.905] | 0.609 | 0.951 | 0.775 | 0.114 [0.106, 0.122] | 0.148 | 0.758 [0.700, 0.828] | -1.871 [-2.075, -1.675] |

At the sensitivity-anchored threshold (secondary, fixed on BRSET val_b), per image:

| model | sensitivity | specificity |
|---|---|---|
| Q0 | 0.224 [0.183, 0.268] | 0.999 [0.997, 1.000] |
| retfound_green | 0.406 [0.360, 0.456] | 0.992 [0.988, 0.995] |
| CNN | 0.631 [0.584, 0.674] | 0.973 [0.967, 0.979] |

### Per patient

| model | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sens. at 90% spec. (mBRSET ROC) | Brier | ECE | calibration slope | calibration intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 0.855 [0.827, 0.881] | 0.745 [0.698, 0.790] | 0.161 [0.120, 0.203] | 1.000 [1.000, 1.000] | 1.000 | 0.797 | 0.622 | 0.176 [0.157, 0.196] | 0.190 | 0.700 [0.625, 0.789] | 4.161 [3.935, 4.354] |
| F0 | 0.853 [0.824, 0.879] | 0.739 [0.692, 0.786] | 0.288 [0.236, 0.341] | 0.997 [0.994, 1.000] | 0.966 | 0.822 | 0.609 | 0.150 [0.131, 0.168] | 0.157 | 0.632 [0.561, 0.718] | 3.235 [3.000, 3.462] |
| F1-CNN | 0.881 [0.858, 0.905] | 0.796 [0.756, 0.832] | 0.719 [0.665, 0.770] | 0.891 [0.871, 0.911] | 0.666 | 0.913 | 0.709 | 0.109 [0.100, 0.118] | 0.098 | 1.099 [0.961, 1.278] | -0.794 [-0.960, -0.629] |

At the sensitivity-anchored threshold (secondary, fixed on BRSET val_b), per patient:

| model | sensitivity | specificity |
|---|---|---|
| F1 | 0.161 [0.120, 0.203] | 1.000 [1.000, 1.000] |
| F0 | 0.254 [0.206, 0.304] | 0.997 [0.994, 1.000] |
| F1-CNN | 0.699 [0.647, 0.751] | 0.916 [0.899, 0.933] |

Resamples left out of an interval because the value could not be computed (a calibration fit that did not converge), per model and value: `F1` cal_intercept 235.

### Per patient, score over all images (sensitivity analysis)

Same patients and labels; the score also uses the patient's images without a grade.

| model | AUROC [95% CI] | sensitivity | specificity |
|---|---|---|---|
| F1 | 0.854 [0.827, 0.880] | 0.161 [0.120, 0.203] | 1.000 [1.000, 1.000] |
| F0 | 0.853 [0.825, 0.878] | 0.291 [0.238, 0.343] | 0.997 [0.994, 1.000] |
| F1-CNN | 0.879 [0.855, 0.903] | 0.719 [0.665, 0.770] | 0.885 [0.865, 0.905] |

## Hypotheses

### H-ext1: the external AUROC is lower than on the BRSET test split

| model | BRSET test | mBRSET | difference [95% CI] | reading |
|---|---|---|---|---|
| F1 | 0.953 | 0.855 | -0.098 [-0.138, -0.058] | supported |
| Q0 | 0.953 | 0.861 | -0.093 [-0.128, -0.057] | supported |
| F1-CNN | 0.978 | 0.881 | -0.097 [-0.126, -0.068] | supported |
| CNN | 0.970 | 0.908 | -0.062 [-0.088, -0.036] | supported |

`F1` is the primary row; the others are secondary. Independent samples, normal approximation.

### H-ext2: per patient, the frozen model is non-inferior to the fine-tuned CNN

D = AUROC(F1-CNN) − AUROC(F1) = **+0.0267 [-0.0000, +0.0541]**, margin 0.02. Reading, fixed in the protocol: the frozen model is **non-inferiority not shown**. The interval includes 0 (descriptive).

| a − b | unit | ΔAUROC [95% CI] |
|---|---|---|
| F1-CNN − F1 | patient | +0.0267 [-0.0000, +0.0541] |
| CNN − Q0 | image | +0.0469 [+0.0283, +0.0647] |
| retfound_green − Q0 | image | +0.0199 [+0.0069, +0.0340] |

## Ungradable images referred

An image is ungradable when `final_quality = no`. Per image: referred when the score is at or above the threshold or the image is ungradable. Per patient: the score over all images, and referred when it is at or above the threshold or any image of the patient is ungradable. `referred`: the share of all images or patients, those without a reference standard included.

| model | threshold | policy | sensitivity | specificity | referred |
|---|---|---|---|---|---|
| Q0 | youden | ungradable refer | 0.254 [0.212, 0.300] | 0.993 [0.989, 0.996] | 10.0% |
| Q0 | sens90 | ungradable refer | 0.225 [0.184, 0.270] | 0.993 [0.990, 0.996] | 9.5% |
| F1 | youden | threshold only | 0.161 [0.120, 0.203] | 1.000 [1.000, 1.000] | 3.7% |
| F1 | youden | ungradable refer | 0.247 [0.199, 0.296] | 0.835 [0.812, 0.858] | 18.7% |
| F1 | sens90 | threshold only | 0.161 [0.120, 0.203] | 1.000 [1.000, 1.000] | 3.7% |
| F1 | sens90 | ungradable refer | 0.247 [0.199, 0.296] | 0.835 [0.812, 0.858] | 18.7% |
| F0 | youden | threshold only | 0.291 [0.238, 0.343] | 0.997 [0.994, 1.000] | 7.0% |
| F0 | youden | ungradable refer | 0.365 [0.307, 0.418] | 0.832 [0.809, 0.855] | 21.6% |
| F0 | sens90 | threshold only | 0.258 [0.209, 0.307] | 0.997 [0.994, 1.000] | 6.3% |
| F0 | sens90 | ungradable refer | 0.331 [0.276, 0.383] | 0.832 [0.809, 0.855] | 20.8% |
| retfound_green | youden | ungradable refer | 0.435 [0.387, 0.486] | 0.984 [0.979, 0.989] | 13.7% |
| retfound_green | sens90 | ungradable refer | 0.406 [0.360, 0.456] | 0.986 [0.981, 0.991] | 13.1% |
| CNN | youden | ungradable refer | 0.785 [0.747, 0.820] | 0.887 [0.876, 0.900] | 27.2% |
| CNN | sens90 | ungradable refer | 0.631 [0.584, 0.674] | 0.967 [0.961, 0.974] | 18.4% |
| F1-CNN | youden | threshold only | 0.719 [0.665, 0.770] | 0.885 [0.865, 0.905] | 25.6% |
| F1-CNN | youden | ungradable refer | 0.732 [0.680, 0.782] | 0.757 [0.731, 0.785] | 35.9% |
| F1-CNN | sens90 | threshold only | 0.689 [0.636, 0.742] | 0.913 [0.895, 0.930] | 22.7% |
| F1-CNN | sens90 | ungradable refer | 0.709 [0.657, 0.761] | 0.777 [0.752, 0.803] | 33.8% |

## Secondary analyses

Fixed in the protocol before the data were opened. Same models and thresholds; nothing above depends on them, and no hypothesis is tested here.

### Referable including macular oedema

Reference label: `final_icdr` >= 2 or `final_edema` = yes. An empty or unknown `final_edema` is treated like an empty `final_icdr`: the label is referable when either column says so, not referable when both say no, and without a reference standard otherwise.

Measured on 4890 images of 1285 patients.

#### Per image

| model | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sens. at 90% spec. (mBRSET ROC) | Brier | ECE | calibration slope | calibration intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q0 | 0.854 [0.832, 0.875] | 0.704 [0.658, 0.748] | 0.242 [0.202, 0.286] | 0.998 [0.997, 1.000] | 0.973 | 0.854 | 0.654 | 0.134 [0.119, 0.149] | 0.141 | 0.599 [0.551, 0.657] | 4.050 [3.837, 4.255] |
| retfound_green | 0.875 [0.855, 0.894] | 0.737 [0.694, 0.778] | 0.419 [0.371, 0.469] | 0.990 [0.985, 0.994] | 0.904 | 0.883 | 0.677 | 0.100 [0.088, 0.112] | 0.092 | 0.745 [0.682, 0.814] | 1.807 [1.615, 1.991] |
| CNN | 0.901 [0.884, 0.918] | 0.796 [0.759, 0.828] | 0.766 [0.727, 0.803] | 0.893 [0.882, 0.906] | 0.618 | 0.944 | 0.758 | 0.115 [0.107, 0.123] | 0.141 | 0.739 [0.682, 0.804] | -1.747 [-1.947, -1.554] |

At the sensitivity-anchored threshold (secondary, fixed on BRSET val_b), per image:

| model | sensitivity | specificity |
|---|---|---|
| Q0 | 0.215 [0.175, 0.256] | 0.999 [0.997, 1.000] |
| retfound_green | 0.392 [0.345, 0.440] | 0.992 [0.988, 0.995] |
| CNN | 0.611 [0.565, 0.655] | 0.974 [0.968, 0.980] |

#### Per patient

| model | AUROC [95% CI] | AUPRC | sensitivity | specificity | PPV | NPV | sens. at 90% spec. (mBRSET ROC) | Brier | ECE | calibration slope | calibration intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 0.847 [0.819, 0.873] | 0.739 [0.694, 0.783] | 0.156 [0.117, 0.197] | 1.000 [1.000, 1.000] | 1.000 | 0.790 | 0.607 | 0.183 [0.164, 0.204] | 0.197 | 0.679 [0.607, 0.765] | 4.242 [4.011, 4.410] |
| F0 | 0.844 [0.816, 0.871] | 0.734 [0.689, 0.779] | 0.279 [0.229, 0.329] | 0.997 [0.994, 1.000] | 0.966 | 0.815 | 0.594 | 0.156 [0.138, 0.175] | 0.164 | 0.614 [0.546, 0.695] | 3.320 [3.085, 3.541] |
| F1-CNN | 0.875 [0.850, 0.899] | 0.790 [0.751, 0.826] | 0.701 [0.649, 0.752] | 0.891 [0.871, 0.911] | 0.669 | 0.905 | 0.692 | 0.112 [0.102, 0.121] | 0.093 | 1.068 [0.936, 1.236] | -0.726 [-0.893, -0.569] |

At the sensitivity-anchored threshold (secondary, fixed on BRSET val_b), per patient:

| model | sensitivity | specificity |
|---|---|---|
| F1 | 0.156 [0.117, 0.197] | 1.000 [1.000, 1.000] |
| F0 | 0.247 [0.199, 0.295] | 0.997 [0.994, 1.000] |
| F1-CNN | 0.682 [0.629, 0.733] | 0.916 [0.899, 0.933] |

Resamples left out of an interval because the value could not be computed (a calibration fit that did not converge), per model and value: `Q0` cal_intercept 6, `F1` cal_intercept 433.

### Subgroups of `F1`, per patient (descriptive)

The primary patient set and label. Categories are merged until every group has at least 10 referable and 10 other patients; counts are rounded to multiples of 5. A patient whose rows disagree is `inconsistent`. No test between groups.

| variable | group | patients | referable | AUROC [95% CI] |
|---|---|---|---|---|
| sex | female | 840 | 180 | 0.848 [0.813, 0.882] |
| sex | male | 450 | 115 | 0.865 [0.820, 0.909] |
| age_band | <50 or missing | 200 | 35 | 0.840 [0.749, 0.923] |
| age_band | 50-64 | 540 | 145 | 0.880 [0.843, 0.915] |
| age_band | >=65 | 550 | 115 | 0.837 [0.794, 0.880] |

## Embeddings

| backbone | dim | input (px) | extracted | extraction (s) | device |
|---|---|---|---|---|---|
| dinov2_b | 768 | 392 | 5165 | 112.0 | cuda |
| retfound_green | 384 | 392 | 5165 | 119.6 | cuda |

CNN input: every 512 px crop re-encoded as the holdout's image cache stores it (JPEG quality 95), in memory; no cache file was written.

## Lock and attempts

Written after the locked models were verified and the mBRSET labels were mapped and counted, and before any model saw an mBRSET image. The models, thresholds, label mapping and margin were fixed before the label file was read (hashes below; the protocol is in git). From the first attempt on, mBRSET counts as used: the command refuses to run again, and after a failed run only --resume-after-failure continues, with the same label file, protocol, snapshot, checkpoint and thresholds, as a further attempt listed here. This file is committed, so every attempt is in the git history.

| attempt | id | started (UTC) | finished (UTC) | status | git commit |
|---|---|---|---|---|---|
| 1 | `86c026867adb` | 2026-12-04T14:09:13+00:00 | 2026-12-04T14:19:52+00:00 | completed | `d246522f0122` |

Fixed before the first attempt (sha256): labels `530fa47270c3`, protocol `556c243b6534`, snapshot `736634d7c3fa`, cnn checkpoint `36694b59b11f`, holdout lock `48fcffd8e682`.
Run time: 127 s before the lock, 639 s after it.

## Notes

- No model was fitted, tuned or recalibrated on mBRSET. The models, hyperparameters and Youden thresholds are those of the completed holdout (frozen.joblib and the CNN checkpoint, checked by sha256). Before any mBRSET label was read, the frozen models reproduced their stored BRSET val_b probabilities.
- Preprocessing is the code path and the settings of the holdout; only the image folder differs. mBRSET photos are close to square, so the centre crop cuts little of them and the retina fills less of the input than in BRSET. This is part of the shift under test and is not corrected.
- Reference standard: final_icdr >= 2. Images without a grade have no reference standard: they are predicted and counted, enter the all-images patient scores and the referral rates, and enter no accuracy metric. They are probably not missing at random, so accuracy on graded images is an upper bound on performance in use.
- 95% CI: percentile interval of the patient bootstrap (whole patients resampled; per patient every patient is one unit). The sensitivity-anchored threshold rests on the few referable patients of val_b and is unstable. Sensitivity at 90% specificity is read off the mBRSET ROC curve and is a data-chosen point.
- Calibration slope and intercept describe probabilities that were not calibrated for this use: Q0 may be fitted with balanced class weights, the CNN uses class-weighted BCE, and the patient scores are aggregates of image probabilities. Nothing is corrected.
- H-ext1 compares two independent samples with a normal approximation built from the two bootstrap intervals; it is rough near AUROC = 1. A difference between the two data sets mixes the change of camera with the change of case mix (prevalence and severity of retinopathy, image quality, graders) and cannot be assigned to the camera alone. Only H-ext2 is a confirmatory test; every other number is descriptive.
- mBRSET comes from the group that released BRSET and follows the same labelling protocol (two graders with adjudication). It is external in camera, site, time and graders, not in institution. Grade 4 includes post-laser status. The CNN is one network (one training seed).
- The label counts were seen before the lock (a --dry-run prints them). They cannot change a model, a threshold, the mapping or the margin, which are fixed by hashes and by the protocol.
