# CV contrasts with two intervals: cohort `all`, target `DR_ICDR >= 2`

- (a): paired patient bootstrap over fixed out-of-fold predictions, copied from the stage reports (2.5th and 97.5th percentiles).
- (b): corrected resampled t-interval (inference.corrected_cv_t): mean of the fold differences ± t * sqrt((1/J + n_test/n_train) * S^2), n_test/n_train = 1/(J - 1). Here J = 5, n_test/n_train = 0.25, t(4 df) = 2.7764, so the half-width is 1.862 × the SD of the fold differences.
- (a) does not carry the variation of refitting on another training set; (b) does, from 5 fold differences only, so it is wide. A contrast is read as different from 0 for a CV-based decision only when (b) excludes 0.
- K3b and CNN: (a) is on the pooled out-of-fold AUROC, (b) on the mean over folds, so the two points differ.
- Computed from the committed aggregate reports; no data, embedding or prediction was read.

| group | contrast (a − b) | source | unit | (a) Δ [95% CI] | (b) Δ [95% CI] | (a) excludes 0 | (b) excludes 0 |
|---|---|---|---|---|---|---|---|
| backbone | dinov2_s - retfound_green | `fm_cv.json` | image | -0.0036 [-0.0090, +0.0020] | -0.0036 [-0.0138, +0.0066] | no | no |
| backbone | dinov2_s - dinov2_b | `fm_cv.json` | image | -0.0064 [-0.0120, -0.0008] | -0.0064 [-0.0221, +0.0093] | yes | no |
| backbone | retfound_green - dinov2_b | `fm_cv.json` | image | -0.0028 [-0.0082, +0.0026] | -0.0028 [-0.0202, +0.0146] | no | no |
| K1 | Q1 - Q0 | `stage4_cv.json` | image | -0.0006 [-0.0016, +0.0001] | -0.0006 [-0.0020, +0.0007] | no | no |
| K1 | Q2 - Q0 | `stage4_cv.json` | image | -0.0002 [-0.0006, +0.0001] | -0.0002 [-0.0008, +0.0003] | no | no |
| K1 | Q3 - Q0 | `stage4_cv.json` | image | -0.0012 [-0.0023, -0.0001] | -0.0012 [-0.0032, +0.0008] | yes | no |
| K1 | Q0 - S3 | `stage4_cv.json` | image | -0.0001 [-0.0001, +0.0000] | -0.0001 [-0.0002, +0.0000] | no | no |
| K2 | F1 - F0 | `stage4_cv.json` | patient | +0.0026 [+0.0013, +0.0039] | +0.0026 [-0.0007, +0.0058] | yes | no |
| K2 | F2 - F0 | `stage4_cv.json` | patient | +0.0000 [-0.0039, +0.0039] | +0.0000 [-0.0045, +0.0046] | no | no |
| K2 | F3 - F0 | `stage4_cv.json` | patient | -0.0252 [-0.0334, -0.0178] | -0.0252 [-0.0374, -0.0130] | yes | yes |
| preprocessing check | squash - pad | `preproc_cv.json` | image | +0.0006 [-0.0026, +0.0036] | +0.0006 [-0.0092, +0.0103] | no | no |
| preprocessing check | squash - crop | `preproc_cv.json` | image | -0.0018 [-0.0052, +0.0012] | -0.0018 [-0.0063, +0.0027] | no | no |
| preprocessing check | pad - crop | `preproc_cv.json` | image | -0.0024 [-0.0067, +0.0019] | -0.0024 [-0.0119, +0.0072] | no | no |
| ablation | crop518 - graham392 | `preproc_ablation.json` | image | +0.0027 [-0.0025, +0.0081] | +0.0027 [-0.0085, +0.0140] | no | no |
| ablation | crop518 - clahe392 | `preproc_ablation.json` | image | +0.0031 [-0.0014, +0.0077] | +0.0031 [-0.0027, +0.0090] | no | no |
| ablation | crop518 - retina392 | `preproc_ablation.json` | image | +0.0024 [-0.0015, +0.0063] | +0.0024 [-0.0018, +0.0065] | no | no |
| ablation | crop518 - crop392 | `preproc_ablation.json` | image | +0.0003 [-0.0030, +0.0035] | +0.0003 [-0.0074, +0.0081] | no | no |
| ablation | graham392 - clahe392 | `preproc_ablation.json` | image | +0.0004 [-0.0044, +0.0048] | +0.0004 [-0.0077, +0.0085] | no | no |
| ablation | graham392 - retina392 | `preproc_ablation.json` | image | -0.0004 [-0.0053, +0.0043] | -0.0004 [-0.0095, +0.0087] | no | no |
| ablation | graham392 - crop392 | `preproc_ablation.json` | image | -0.0024 [-0.0080, +0.0030] | -0.0024 [-0.0121, +0.0073] | no | no |
| ablation | clahe392 - retina392 | `preproc_ablation.json` | image | -0.0008 [-0.0046, +0.0029] | -0.0008 [-0.0060, +0.0045] | no | no |
| ablation | clahe392 - crop392 | `preproc_ablation.json` | image | -0.0028 [-0.0076, +0.0019] | -0.0028 [-0.0071, +0.0015] | no | no |
| ablation | retina392 - crop392 | `preproc_ablation.json` | image | -0.0020 [-0.0061, +0.0018] | -0.0020 [-0.0074, +0.0034] | no | no |
| K3a | I - P | `k3_cv.json` | image | +0.0007 [-0.0008, +0.0024] | not computable | no | n/a |
| K3b | M2 - M1 | `k3_cv.json` | image | +0.0094 [+0.0068, +0.0124] | +0.0094 [+0.0006, +0.0183] | yes | yes |
| K3b | M2' - M1' | `k3_cv.json` | image | +0.0094 [+0.0067, +0.0123] | +0.0094 [+0.0003, +0.0184] | yes | yes |
| K3b | M1 - M0 | `k3_cv.json` | image | +0.0009 [+0.0002, +0.0016] | +0.0009 [-0.0005, +0.0023] | yes | no |
| K3b | M1' - M0 | `k3_cv.json` | image | +0.0010 [+0.0003, +0.0017] | +0.0010 [-0.0004, +0.0023] | yes | no |

(b) excludes 0: K2 F3 - F0; K3b M2 - M1; K3b M2' - M1'.

(a) excludes 0 but (b) does not: backbone dinov2_s - dinov2_b; K1 Q3 - Q0; K2 F1 - F0; K3b M1 - M0; K3b M1' - M0.

Not computable, K3a I - P: the image-level and the patient-level scheme use different folds by construction, so the fold AUROCs are not paired on common test sets and the overlap correction (one train/test ratio per fold) does not apply. A (b) interval would need both schemes scored on the same test sets, which the design of K3a rules out; the report gives (a) and the range over five fold seeds instead.

## The pre-specified rules with interval (b) in place of (a)

The rules are those of the stage reports (`probe.select`, `stage4.decide`). This shows which outcomes depend on the interval; it changes no decision of the study.

| rule | outcome with (a), as run | outcome with (b) |
|---|---|---|
| backbone | retfound_green (tied with the best: dinov2_b, retfound_green) | retfound_green (tied with the best: dinov2_b, dinov2_s, retfound_green) |
| K1 | Q0 | Q0: the baseline Q0 has the highest mean CV AUROC |
| K2 | F1 | F0: F1 has the highest mean CV AUROC; the 95% CI of its ΔAUROC against F0 [-0.0007, +0.0058] does not lie above 0, so F0 stays |
| preprocessing | crop | crop: the baseline crop has the highest mean CV AUROC |

## Check against the reviewer's reanalysis (peer-review/05, section M5)

| contrast | reviewer (b) | this report (b) | same to 4 decimals |
|---|---|---|---|
| K2 F1 - F0 | [-0.0007, +0.0058] | [-0.0007, +0.0058] | yes |
| K1 Q3 - Q0 | [-0.0032, +0.0008] | [-0.0032, +0.0008] | yes |
