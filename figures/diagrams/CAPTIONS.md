# Figure captions

Figures made by `python -m brset_fusion.diagrams`. They are drawn at print size, with no text under 6 pt:
- fig_methodology, fig_architecture and preproc_examples: 17.5 cm (double column);
- fig_encoder_block: 8.5 cm (single column).

Insert them at these widths without rescaling, and check the target journal's minimum font size. Every fundus image is a drawn schematic, not a patient photograph. Numbers come from `reports/<run>/fm_cv.md` and `stage4_cv.md`.

**fig_methodology.** Study workflow in seven steps.
1. **Data source.** BRSET v1.0.2 (PhysioNet): 16,266 images of 8,524 patients from two cameras, each image with an ICDR grade (0–4) and four image-quality labels.
2. **Cohorts and target.** The diabetes cohort is the primary analysis; all patients are analysed for comparison with other studies. The target is referable diabetic retinopathy (ICDR ≥ 2).
3. **Patient-level split.** 70/15/15, seed 42, so all images of a patient fall in one split. Validation is val_a + val_b; val_b sets the decision threshold. The test split is excluded from selection and tuning until the final models are fixed.
4. **Frozen features.** Images are resized to 392 px: DINOv2 resizes the short side and centre-crops; RETFound-Green squashes the whole image to 392 × 392. Three pre-trained vision transformers (DINOv2-S/14, RETFound-Green, DINOv2-B/14) are used frozen. One embedding per image is extracted once (fp16) and cached.
5. **Backbone comparison (stage 3).** A logistic-regression probe is trained on each embedding, with C tuned by inner cross-validation. Backbones are compared by 5-fold cross-validation grouped by patient on the development data (train + val), with a paired patient bootstrap. The pre-specified rule selected RETFound-Green: its 95% CI against DINOv2-B included 0, and it is the lighter model. DINOv2-B was used afterwards by a decision of the study team, before the test split was used.
6. **Quality labels and fusion (stage 4).** Run on the DINOv2-B embeddings, on the folds of stage 3, with hyperparameters tuned inside each fold.
   - Image-quality variants (K1, per image), all scored on every image:
     - Q0: embedding only;
     - Q1: embedding plus five quality flags (inadequate focus, illumination, image field or artifacts, and undocumented focus = 0);
     - Q2: smaller sample weight for images with an inadequate label;
     - Q3: trained on adequate images only.
   - Patient-level fusion variants (K2):
     - F0: maximum of the patient's Q0 image probabilities;
     - F1: mean of those probabilities;
     - F2: logistic regression on right-eye and left-eye mean embeddings with missing-eye indicators (a missing eye is filled with the other eye);
     - F3: attention pooling (secondary; fixed hyperparameters from `stage4.f3`, not tuned; 3 seeds).

   For K1 and K2 separately, the variant with the highest mean CV AUROC enters the final list only if the 95% CI of its paired ΔAUROC against the baseline (Q0, F0) lies above 0; otherwise the baseline enters. F3 and the exploratory Q+F combination take no part in the rule. "Keep baseline Q0" means that no K1 candidate met this rule; it does not show the absence of an effect. The ΔAUROC values shown are from the diabetes cohort.
7. **Final test (locked models).** The final models (Q0 per image, F1 per patient) were locked and then applied to the test split once in this study. The same patient split had been evaluated before, in phase 1 of the project (an image + metadata study with a fine-tuned EfficientNet-B0), so the test split was not unseen. Reported: AUROC with 95% CI, AUPRC, sensitivity and specificity at the val_b threshold, and calibration. The AUROC is compared with the values reported by earlier BRSET studies.

Steps 5 and 6 (shaded) use the development data only.

**fig_architecture.** Model used for the final evaluation (Q0 + F1).
- Each fundus photograph is resized so that its short side is 392 px and centre-cropped to 392 × 392 px, as in the pipeline (`embed.Images`). Retina outside the centred square is not seen by the model.
- The model input is cut into 28 × 28 patches of 14 px. A 4 × 4 grid and nine patches are drawn for legibility.
- The patches are projected, combined with position embeddings and a [CLS] token, and passed through the 12 transformer layers of DINOv2-B (ViT-B/14, 86 M parameters). The [CLS] token (token 0) was learned in pre-training and is frozen here. None of these weights is updated.
- The normalised [CLS] output (768-d) is cached and is the only input of the trained logistic regression. That regression gives the probability of referable DR for each image.
- F1 averages these probabilities over all of a patient's available images (two eyes shown). A patient is referred when the mean is at or above the threshold (Youden-optimal, set on val_b).
- The fundus images (drawn schematics) and the probabilities 0.82, 0.64 and 0.73 are illustrative.

**fig_encoder_block.** One pre-norm transformer encoder block as used in DINOv2-B (12 blocks). Layer normalisation is followed by multi-head self-attention and a residual connection, then by layer normalisation, an MLP and a second residual connection. The block is simplified: LayerScale and the final output normalisation are not drawn.

**preproc_examples.** The five inputs of the preprocessing ablation (`python -m brset_fusion.preproc_ablation`; cross-validation only, run after the holdout), made from one drawn photograph of 800 × 600 px in which the retina is cut at the top and bottom, as in a wide fundus photograph. Each panel is the model input before normalisation, produced by the code the extraction uses (`embed.square_input`) with the parameters of `configs/default.yaml`.
- crop392: short side to 392 px, centre crop. This is the input of the pipeline and of the holdout; the left and right parts of the retina are cut.
- retina392: crop to the bounding box of the retina field (pixels above 10/255 in the red channel or in the channel mean), pad to a square, resize to 392 px. The black margins are removed and the whole retina is kept.
- clahe392: retina392, then CLAHE on the L channel of LAB (clip limit 2.0, 8 × 8 tiles).
- graham392: retina392, then Ben Graham's local-average subtraction, 4·img − 4·blur + 128, cut to 0–255. The blur is the Gaussian average (σ = 392/30) of the retina pixels only, GaussianBlur(img·m) / GaussianBlur(m) with m = 1 on the retina field: a plain blur would mix retina with the black background and leave a bright band where the photograph cuts the retina. The input is grey outside a circle of 90% of the radius and outside the retina field; the retina itself is shown up to its edge.
- crop518: as crop392 at 518 px, the native resolution of DINOv2 (37 × 37 patches).

The photograph is a drawn schematic, so the colours after CLAHE and Ben Graham only illustrate the operations; they do not show how a patient photograph looks.
