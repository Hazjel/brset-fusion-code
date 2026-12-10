# brset-fusion

Frozen retinal foundation models for referable diabetic retinopathy screening on BRSET v1.0.2: do image-quality labels and two-eye fusion help under patient-level evaluation?

User manual in English (installation, configuration, pipeline order, data rules, paper tables): [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md).

Results: [`notebooks/fm_results.ipynb`](notebooks/fm_results.ipynb) (CV) and `reports/<run>/final_holdout.md` (test split, evaluated once); project status: [`docs/STATUS.md`](docs/STATUS.md). Codes such as K1, Q0, F1: see "Legend of codes and terms" below.

Status: restarted on 2026-11-17. Earlier work (phase-2 SAP, literature review, S1 simulation outputs, first full-run reports) is archived in branch and tag `arsip-2026-11-17`.

## Method

![The study in seven steps](figures/diagrams/fig_methodology.png)

Flow of the study:
1. BRSET v1.0.2 data.
2. Patient group and the referable-DR target (ICDR ≥ 2).
3. Split per patient 70/15/15; the test split is locked.
4. Embeddings from a frozen foundation model.
5. Comparison of backbones (stage 3).
6. Quality labels and two-eye fusion on DINOv2-B (stage 4).
7. One evaluation on the test split (finished 2026-11-22; `reports/<run>/final_holdout.md`).

Steps 5–6 use the development data only.

![Architecture of the final model](figures/diagrams/fig_architecture.png)

Architecture of the final model (Q0 + F1):
- a fundus photo is cut into 14 px patches and goes into the frozen DINOv2-B (ViT-B/14);
- the 768-dimensional [CLS] embedding is the input of a logistic regression, which gives the probability of referable DR per image;
- the patient score is the mean probability of all images of the patient (F1), and the patient is referred when the score is ≥ the threshold from val_b.

The Transformer block is detailed in [`fig_encoder_block`](figures/diagrams/fig_encoder_block.png). The full captions of the three figures are in [`figures/diagrams/CAPTIONS.md`](figures/diagrams/CAPTIONS.md). The fundus pictures in the diagrams are schematic, not patient photos.

## Legend of codes and terms

Short codes used in the README, `docs/STATUS.md`, the notebooks and the reports in `reports/`.

**K = contribution of the study** (the K comes from the Indonesian word for contribution)

| Code | Meaning | Status in short |
|---|---|---|
| **K1** | Photo quality labels (focus, illumination, image field, artifacts) used inside the model | Tested: no gain in AUROC; the model is already robust to photos of poor quality |
| **K2** | Two-eye fusion: the scores of several photos of one patient are combined into a patient score | CV: the mean (F1) is better with a real difference; test split: same direction, but no real difference |
| **K3** | Re-evaluation of evaluation choices of other papers: K3a split per image (Ribeiro type), K3b diabetes status as an input (Rispoli type), K3c InSight (postponed) | K3a: small gain; K3b: AUROC up by +0.009 because of diabetes status |
| **K4** | A frozen foundation model is enough for screening | Test split: AUROC 0.953 (patients with diabetes), 0.960 (all patients) |

**Q = quality-label variants (part of K1), scored per photo**

| Code | Meaning |
|---|---|
| **Q0** | No quality information: DINOv2-B embedding + logistic regression (reference; **final model per photo**) |
| Q1 | With 5 quality markers added as inputs |
| Q2 | Photos of poor quality get a smaller weight while the model learns |
| Q3 | The model learns from photos of good quality only (what several other papers do) |
| S3 | The stage-3 probe as it is; a check that its result equals stage 3 |

**F = variants of fusing the photos of a patient (part of K2), scored per patient**

| Code | Meaning |
|---|---|
| F0 | Patient score = the highest photo score (reference) |
| **F1** | Patient score = the mean score of all photos of the patient (**final model per patient**) |
| F2 | The embeddings of the right and the left eye are joined and scored once |
| F3 | Attention pooling: a small model that learns which photo matters (secondary) |
| QF | The best Q and the best F together; exploration only, outside the rule |

**M, D, A = variants of K3b (diabetes status as an input)**

| Code | Meaning |
|---|---|
| M0 | Embedding only |
| M1 / M2 | M1 = embedding + age + sex; M2 = M1 + diabetes status (with missing-value markers) |
| M1' / M2' | The same as M1 / M2, without missing-value markers (sensitivity analysis) |
| D | Diabetes status only, without the photo |
| A | The marker "age missing" only |

**Split schemes of K3a:** **P** = per patient (correct; all photos of one patient on one side); **I** = per image (leaks; the right and the left eye of one patient can be split between training and test).

**Preprocessing:** **crop** = the square in the centre is cut out (used); **squash** = the whole photo is forced into a square; **pad** = the whole photo gets a black border to make it square.

**Other terms**

| Term | Meaning |
|---|---|
| Referable DR | ICDR ≥ 2: the patient needs to be referred to an ophthalmologist |
| Patient group | *Patients with diabetes* (the diabetes cohort, main analysis) and *all patients* (for comparison with other papers) |
| train / val_a / val_b / test | Split of the patients 70/15/15. val_a for early stopping of the CNN, val_b to set the threshold, test opened only once at the end (holdout) |
| CV | 5-fold cross-validation per patient, on the development data only (train + val) |
| Holdout | One evaluation on the test split, after the final model is locked (`holdout_lock.json`) |
| AUROC / AUPRC | Measures of how well patients who need referral are separated from those who do not (1.0 = perfect, 0.5 = random) |
| Δ (ΔAUROC) | The AUROC difference of two models on the same patients |
| 95% CI | Confidence interval from a bootstrap per patient (2,000 resamples). A **real difference** when the CI does not touch 0. When the CI includes 0: **no evidence of a difference**; that is not evidence that the two are equally good (there is no equivalence test in this study) |
| Frozen | The weights of the foundation model are not changed; only the logistic regression on top of it is trained |
| Backbone | The foundation model that turns a photo into an embedding: DINOv2-S, DINOv2-B, RETFound-Green |
| CNN | EfficientNet-B0, fully fine-tuned; a secondary comparison |

## What is in the repository

Start with [`docs/STATUS.md`](docs/STATUS.md) (progress and next steps), then [`notebooks/fm_results.ipynb`](notebooks/fm_results.ipynb) (results).

| Folder / file | Content |
|---|---|
| [`docs/STATUS.md`](docs/STATUS.md) | Summary of progress, where everything is, the order of the next runs |
| [`docs/literature/`](docs/literature/) | BRSET literature review 2023–2026: the report, the 90 studies (CSV), the excluded studies, the search log |
| [`docs/external/`](docs/external/) | External validation: notes on access, licence and labels of mBRSET (with Messidor-2 and IDRiD as fallbacks), and the analysis protocol written before the data were opened |
| [`notebooks/`](notebooks/) | Presentation of the results (tables and charts): `fm_results.ipynb` (main CV results), `preprocessing.ipynb` (preprocessing) and `eda.ipynb` (statistics of the data and of the comparison papers); they read only the aggregate reports in `reports/` and the literature summary |
| [`reports/`](reports/) | Aggregate results per run (AUROC/AUPRC per fold, paired comparisons, chosen backbone, summary of the data columns) |
| [`figures/external/`](figures/external/) | Figures from other publications that the manuscript reproduces with attribution: Fig 1 of the BRSET data set paper (Nakayama et al. 2024, CC BY 4.0), downloaded from the publisher, not from the credentialed data |
| [`figures/diagrams/`](figures/diagrams/) | Diagrams of the method, the architecture and the encoder block, and the example of the five inputs of the preprocessing ablation (PNG at 600 dpi, PDF, SVG) with their captions; drawn again with `python -m brset_fusion.diagrams`, schematic fundus |
| [`src/brset_fusion/`](src/brset_fusion/) | Pipeline code: data and split per patient, extraction of foundation-model embeddings, logistic-regression probe, evaluation |
| [`configs/`](configs/) | Run settings: `default.yaml` and the presets smoke, pilot, full data of the patients with diabetes, full data of all patients |
| [`tests/`](tests/) | Tests on synthetic data (`python -m pytest`); the real BRSET data are never used in a test |
| `requirements.txt`, `pyproject.toml`, `config.local.example.yaml` | Environment setup and an example of the local config |
| [`LICENSE`](LICENSE) | Licence of the code (MIT). The BRSET data are not included and stay under the PhysioNet licence |

Not in the repository (kept out by `.gitignore` and by tests): the BRSET data, `config.local.yaml`, `runs/` (per-image data), the embedding cache, example fundus photos (`figures/samples/`, a local folder of the data owner; see "Data rules"), and the PDFs of the papers. The manuscript is not here either: it is kept separately in a private repository, and git ignores the folder `paper/` ([`docs/HISTORY_REWRITE.md`](docs/HISTORY_REWRITE.md)).

Data notes for v1.0.2: three headers differ from the documented names and are mapped in `configs/default.yaml`; the extra `quality` column is listed by name only; decimal-comma values in `diabetes_time` are parsed, and 3 non-numeric values are treated as missing.

## Data rules

BRSET is released under the PhysioNet Credentialed Health Data License 1.5.0.

- The data lives outside this repo (`C:\data\brset\`). Only the credentialed owner downloads it and runs the pipeline on it.
- Nothing row-level leaves the machine. The repo gets aggregate outputs only: `reports/<run>/metrics.json`, `results.md`, `roc.png`, `calibration.png`, `subgroups.png`, `schema_report.json`.
- Example fundus photos are never committed. They are credentialed data, however they are resized or re-encoded. For local use only, the owner can export a few (by default one per ICDR grade) with `python -m brset_fusion.samples --config config.local.yaml --preset configs/<preset>.yaml` (after `--stage split` of that preset). They go to `figures/samples/`, which `.gitignore` ignores as a whole folder; the CLI refuses an `--out` folder inside a git repository that git does not ignore. Conditions: train split only; at most one image per patient; by default only images whose four quality labels (focus, illumination, image_field, artifacts) are adequate (if a grade has no such image, the CLI says so and falls back to any train image of that grade); resized to 768 px on the long side and re-encoded from pixels, so no EXIF or other file metadata remains; file names and the generated `figures/samples/README.md` carry the ICDR grade only. The sample → image_id mapping stays in `runs/<run>/samples_map.txt`. Do not commit, push or share these photos. Five of them were in the repository from 2026-11-19 and were removed from every commit on 2026-12-10; [`docs/HISTORY_REWRITE.md`](docs/HISTORY_REWRITE.md) gives the reason and maps the old commit hashes to the new ones. To see what the data looks like, use the BRSET data set paper (Nakayama et al. 2024, <https://doi.org/10.1371/journal.pdig.0000454>, Fig 1). `.gitignore` allows `figures/diagrams/*.png` for the drawn method diagrams and `figures/eda/*.png` for the charts drawn from aggregate JSON; no other image.
- Subgroup and split cells with n < 10 are written as `suppressed`, and so are positive/negative counts under 10. A second (complementary) cell is also hidden when needed so the first can't be recovered by subtraction from a total. Any cell whose counts are hidden also has its metrics hidden.
- The run directory (`runs/<run>/`, gitignored) holds the patient split, checkpoints, per-image predictions, per-image embeddings and Grad-CAM overlays. The optional embedding cache (`paths.embed_cache`) holds per-image embeddings. Keep both local. Do not send or commit them.
- Never commit the label file, images, checkpoints or `config.local.yaml`. `.gitignore` blocks them.
- Development and CI use synthetic data only (`tests/synth.py`).

## Simulation gate S1 (phase 2, synthetic only)

Section 7 of the SAP (v1.3) freezes a simulation gate that must pass before any confirmatory phase-2 analysis. `src/brset_fusion/inference.py` holds the two H1 intervals (paired patient bootstrap with fits held fixed; corrected repeated-CV t-interval), the joint decision rule and the Clopper-Pearson bound; phase 2 calls the same code. `src/brset_fusion/sim_s1.py` holds the generator (image-visible latent u, image-invisible latent v with unseen share lambda^2, kappa = 0.99, design F missingness driven by simulated diabetes status), scenarios 1-18, the two-stage search (Stage A screens every tau with 400 common-random-number draws; Stage B places the candidate under confirmation with n_B = max(400, ceil((SD_A / 0.00015)^2)) draws, cap 40,000), the confirmation loop with its cumulative counters (3 not-placeable candidates or 2 truth failures end a scenario as inconclusive), the truth on ten independent reference populations (combined SE, up to 2,000 draws per population) and the gate. Replications run in parallel with the standard library and are seeded from the frozen streams, so results do not depend on worker order. No real data is involved. In a fresh checkout run `pip install -e .` first (or prefix the commands with `PYTHONPATH=src`).

```sh
python -m brset_fusion.sim_s1 tune        # Stage A: lambda2_max, admissible tau, SD_A, candidate order -> sim/s1/params.json
python -m brset_fusion.sim_s1 truth       # Stage B placement + truth confirmation loop (M1-M4) -> sim/s1/truth.json
python -m brset_fusion.sim_s1 benchmark   # 10 replications of scenarios 1 and 10 -> sim/s1/benchmark.json (never gate evidence)
python -m brset_fusion.sim_s1 run         # the full gate (S1b, after the PI approves the CPU budget) -> sim/s1/run/, gate.json
```

Every completed unit (Stage-A step, Stage-B chunk, truth block, replication) is appended to `sim/s1/progress/*.jsonl` (not committed); re-running the same command skips completed units and gives the result of an uninterrupted run. Measured CPU and wall times go to `sim/s1/timing.json` only, so `params.json`, `truth.json`, `benchmark.json` and `run/*.json` reproduce byte for byte. Validation, the benchmark and the overall gate use only the candidate whose truth was confirmed (`final.active` in `truth.json`); a scenario without confirmed truth is not run and makes the overall result inconclusive.

## Setup

Python 3.12. Install the CUDA build of PyTorch first, then the rest:

```sh
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
python -m pytest            # synthetic data, CPU, about 10 minutes
```

The ImageNet EfficientNet-B0 weights (20 MB) download once on the first real run. The tests don't download anything.

## Owner run instructions

1. Download BRSET v1.0.2 from PhysioNet to `C:\data\brset\`. Do not put it on D: or inside this repo.
2. Copy `config.local.example.yaml` to `config.local.yaml`. It already points at `C:/data/brset/brazilian-ophthalmological-1.0.2/label_brset.csv` and `.../fundus_photos/` (the `physionet download --output C:databrset` command saves into a `<slug>-<version>` subfolder). The run directory, cache and image folder may not sit inside, contain or equal the reports folder; the pipeline refuses to start if they do. `cache_dir` is optional. It holds a resized copy of each image (about 1 GB at 512 px for all 16k images), which makes epochs after the first faster.
3. Check the schema. This prints aggregate facts only: dtype, missing count, distinct values of low-cardinality columns, and min/max.
   ```sh
   python -m brset_fusion.run --config config.local.yaml --stage schema
   ```
   If it fails, the message names the column and the unmapped values. Columns beyond the documented 33 are an error and are listed by name only; their contents are never read. If a documented column is reported missing and an unknown one is listed instead, it is the same column under another header: map it with `schema.rename: {<header>: <documented name>}` (`configs/default.yaml` already maps the v1.0.2 headers `diabetes_time_y`, `insulin` and `drusen`; `config.local.yaml` merges over those defaults, so set `schema.rename: null` to disable them, as `{}` keeps them). Fix the encodings in the `schema:` block of `config.local.yaml` (see `configs/default.yaml`) and run it again. If you're unsure, send back `reports/diabetes_icdr2/schema_report.json`. Decimal commas in numeric columns (`0,5`, `10,00`) are accepted. Once the column checks pass, every image is decoded once (roughly 5-10 minutes for all 16k images): images that cannot be decoded are counted as `images.n_unreadable`, listed by id in `runs/<run>/unreadable_images.txt` (local only) and kept out of the cohort by split, train and eval. The remedy is to re-download those files from PhysioNet and run `--stage schema` again. The list belongs to one run directory, so run `--stage schema` with the same `--cohort`, `--target-threshold` and `--smoke` flags as the later stages; otherwise they print a note and exclude nothing.
4. Run a smoke test: 1,000 patients, 1 epoch, 128 px, about 10-20 minutes plus the image decode pass of the schema stage. It writes to `*_smoke` folders (gitignored) and is not a result.
   ```sh
   python -m brset_fusion.run --config config.local.yaml --smoke
   ```
5. Do the full runs. Each run is schema → split → train → eval. Add `--stage <name>` to rerun one stage.
   ```sh
   python -m brset_fusion.run --config config.local.yaml                          # primary: diabetes cohort, DR_ICDR >= 2
   python -m brset_fusion.run --config config.local.yaml --target-threshold 1     # secondary: any DR
   python -m brset_fusion.run --config config.local.yaml --cohort all             # sensitivity: full cohort
   ```
   Expected runtime on an RTX 3060 6 GB is a rough estimate, not a measurement. Each run trains 6 networks (image-only and intermediate fusion × 3 seeds) at 512 px, for up to 20 epochs with early stopping. The diabetes cohort should take roughly 2–5 h per run. The full cohort should take roughly 3× that. The first epoch is slower while the cache builds. On CUDA out-of-memory errors, set `train.batch_size: 8`.
6. Send back the `reports/` folder only (`reports/diabetes_icdr2/`, `reports/diabetes_icdr1/`, `reports/all_icdr2/`). Look through `results.md` first. Do not send `runs/`.

## Frozen foundation-model probes (DINOv2-S/14, DINOv2-B/14, RETFound-Green + logistic regression)

Frozen backbones (eval mode, no gradients, fp16 on CUDA, 392 px), loaded through timm (`timm==1.0.15`; run `pip install -r requirements.txt` again). Weights download once to the torch/HF cache on first use: DINOv2 is timm's port of Meta's weights (same CLS output as `torch.hub` facebookresearch/dinov2 at 518 px), and RETFound-Green comes from its GitHub release v0.1 (non-commercial research licence). The embedding is the CLS token for DINOv2 and the patch-token average for RETFound-Green.

Run the four presets in this order, and move on only when the step before ran without errors. Each preset has its own run and report folders, so schema and split run again with each one. All use the same patient split settings (70/15/15, seed 42).

| step | preset | patients | report folder |
|---|---|---|---|
| 1. smoke | `configs/fm_smoke.yaml` | about 200, diabetes cohort | none (reports stay in `runs/diabetes_icdr2_fm_smoke/`) |
| 2. pilot | `configs/fm_pilot.yaml` | 600, diabetes cohort | `reports/diabetes_icdr2_fm_pilot/` |
| 3. full diabetes | `configs/fm_diabetes_full.yaml` | whole diabetes cohort | `reports/diabetes_icdr2_fm_full/` |
| 4. full all | `configs/fm_all_full.yaml` | all BRSET patients (sensitivity run) | `reports/all_icdr2_fm_full/` |

Before step 1, set `paths.embed_cache` in `config.local.yaml` (for example `C:/data/brset_embed_cache`; local only, outside the repo, never inside a reports folder). Embeddings are stored there as one small file per image (`<image_id>.npy`), in a folder per backbone, input size, fp16/fp32, preprocessing version and image source (image folder and extension). A run reads only the files of the images it asks for. An `image_id` that is not a plain file name (letters, digits, `_`, `-`, `.`; no path separators or `..`) is refused, so no embedding file can be written outside the cache folder. The full runs then reuse what the smoke and pilot runs extracted and extract only the missing images. Each report lists, per backbone, how many embeddings were reused and how many were extracted. Without `paths.embed_cache`, each run keeps its own cache in `runs/<run>/embeddings/` and extracts its images itself. Embeddings saved by the first version of the pilot (`runs/<run>/embeddings/<backbone>.npy`) are not read; those images are extracted again once.

For each step, run these four commands with its preset:

```sh
python -m brset_fusion.run   --config config.local.yaml --preset configs/<preset>.yaml --stage schema
python -m brset_fusion.run   --config config.local.yaml --preset configs/<preset>.yaml --stage split
python -m brset_fusion.probe --config config.local.yaml --preset configs/<preset>.yaml                  # embed + model selection
python -m brset_fusion.probe --config config.local.yaml --preset configs/<preset>.yaml --stage holdout  # test split, once
```

- Model selection (third command, no `--stage`): embeds the train and validation images only, then runs a 5-fold CV grouped by patient on train + validation. The rows of the test-split patients (listed in `split.csv`) are dropped from the label file before the schema check and before any target is built. Their images and cached embeddings are not read, and `fm_cv.md` lists the train and validation counts only. The `--stage schema` and `--stage split` commands before it are the preflight; they do read every row. The paired patient bootstrap of the mean fold ΔAUROC applies a rule fixed in advance: the highest CV AUROC wins, unless its CI against another backbone includes 0, in which case the lighter one is chosen (DINOv2-S / RETFound-Green before DINOv2-B). It writes `fm_cv.md` and `fm_selection.json`: the selected backbone, the rule, a hash of the config keys that can change the selection, a hash of the split file, a fingerprint of the development data (hash of the train and validation rows with their labels, hash of the image folder and extension, fp16/fp32) and the git commit. Each run also checks the counts and class balance of the splits it reads, patient overlap between splits and CV folds, embedding shape and NaN values.
- Test split (fourth command): refuses to run when `fm_selection.json` is missing, or was made with a different config, split or development data; this is checked on the train and validation rows before the test rows are loaded. It then validates the test rows, checks the test split's counts and classes, embeds the test images, fits on train, takes the threshold on `val_b` and evaluates once on test. `fm_holdout.md` gives the selected backbone as the primary result. The other backbones and the EfficientNet-B0 baseline are secondary rows, labelled as not used for selection. Do not use them to choose a model. For the two full presets, do not run this command: "Final holdout (once)" below replaces it and refuses to run in a folder that holds `fm_holdout.json`.
- The config keys covered by the hash are the cohort, target threshold, `subset_patients`, `split`, `fm.backbones`, `fm.image_size`, `fm.Cs`, `fm.n_folds`, `fm.inner_folds`, `eval.n_bootstrap` and `eval.bootstrap_seed`. If one of them changes after the selection, run the third command again first. The same holds when the train or validation rows or their labels change (for example through a `schema` setting or a new label file), when `paths.image_dir` or `paths.image_ext` changes, or when the device changes between GPU (fp16) and CPU (fp32). Output folders, the cache location, batch size and workers can change freely.
- Optional EfficientNet-B0 baseline on the same split (one seed, 512 px): run `python -m brset_fusion.run --config config.local.yaml --preset configs/<preset>.yaml --stage train` before the fourth command.
- `--stage embed` only extracts the train and validation embeddings. The `extraction (s)` column of a report is the time for the images extracted in that run; use the pilot's value to estimate the full runs.

The smoke and pilot results only check the pipeline (the pilot can also show a backbone that lags far behind); they are not results to claim. The full diabetes run is the result for the primary cohort.

Send back only `reports/diabetes_icdr2_fm_pilot/`, `reports/diabetes_icdr2_fm_full/` and `reports/all_icdr2_fm_full/` (each holds `fm_cv.*`, `fm_selection.json`, `fm_holdout.*`, `schema_report.json`). Do not send `runs/` or the embedding cache.

## Stage 4: image-quality labels (K1) and two-eye fusion (K2)

Two contributions are tested on the cached frozen embeddings of one backbone, `stage4.backbone: dinov2_b`. The backbone is a supervisor decision (2026-11-21) made before the test split was used; the stage-3 rule had selected RETFound-Green (CV AUROC not different, lighter). Every stage-4 report says so.

Run it after stage 3 of the same preset, so `runs/<run>/split.csv` and the embedding cache exist. Stage 4 extracts nothing: if a development image has no cached embedding for the current settings (backbone, image size, fp16/fp32, preprocessing version, image folder and extension), it stops before a backbone or image is loaded and asks for `python -m brset_fusion.probe ... --stage embed` first. No test-split row is read:

```sh
python -m brset_fusion.stage4 --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # primary: diabetes cohort
python -m brset_fusion.stage4 --config config.local.yaml --preset configs/fm_all_full.yaml        # all patients
```

- Data: train + val_a + val_b only. The rows of test-split patients are dropped from the label file before the schema check, and their quality labels, eyes and cached embeddings are not read. 5-fold CV grouped by patient with the folds of stage 3, so the reference row `S3` (stage-3 settings) must equal the DINOv2-B row of `fm_cv.json` (0.959 diabetes, 0.971 all patients).
- Tuning: C in `stage4.Cs`, `class_weight` in `[null, balanced]` and the Q2 weight are picked inside every fold by a grid search over grouped inner folds of that fold's fitting rows (`GridSearchCV` on scaler + logistic regression, unweighted AUROC). The scaler and the balanced class weights are fitted on the inner fitting rows only; the best setting is refitted on all fitting rows of the fold. The grid is fixed in `configs/default.yaml` before the run. `Q0 - S3` is the effect of this tuning procedure alone: the wider grid plus the inner-fold isolation (`S3` keeps the stage-3 procedure, which standardises before its inner folds).
- K1, per image. Quality flags: one "not adequate" flag for each of focus, illumination, image_field and artifacts (adequate = `schema.quality_adequate`; any other value, including the undocumented `focus = 0`, is not adequate) and one flag for `focus == 0`. `Q0` embedding only (baseline), `Q1` embedding + the 5 flags as features, `Q2` smaller sample weight for images with an inadequate label, `Q3` trained on adequate images only (what the literature does). All four are scored on every image; the report also gives the AUROC among adequate and among inadequate images.
- K2, per patient (referable when any image is). `F0` max of the patient's `Q0` image probabilities (baseline), `F1` their mean, `F2` logistic regression on [right-eye mean embedding, left-eye mean embedding, missing-eye indicators] (a missing eye is filled with the other eye; eyes from `exam_eye`, mapped in `schema.exam_eye`), `F3` attention pooling over the patient's images (PyTorch, 3 seeds, fixed hyperparameters `stage4.f3`; secondary).
- `QF` (exploratory): the best of `Q1`-`Q3` combined with the best of `F1`/`F2`, per patient, against `F0`. Both are picked on the same folds that score them, so the row is optimistic and its CI is not a test; it is reported only and carries `"exploratory": true` in `stage4_cv.json`.
- Metrics: AUROC (mean ± SD over folds), AUPRC, sensitivity at 90% specificity, and ΔAUROC against the baseline with the paired patient bootstrap of stage 3 (2,000 resamples).
- Decision rule, fixed before any result, for K1 and K2 separately: the variant with the highest mean CV AUROC enters the final model list only if the 95% CI of its ΔAUROC against the baseline (`Q0` / `F0`) lies above 0; otherwise the baseline enters. `F3` and `QF` take no part. The list is written to `stage4_selection.json` with hashes of the config (stage-3 keys + the `stage4` block), `split.csv` and the development data (rows and labels, quality flags and eyes, image source, fp16/fp32). That list is what the holdout will evaluate, once.
- Output, aggregates only: `reports/<run>/stage4_cv.json`, `stage4_cv.md`, `stage4_selection.json`. Counts under 10 (and counts that would reveal one by subtraction) are written as `suppressed`. Nothing per image or per patient is written, not even to `runs/`.
- Expected run time: about 1.5 minutes for the diabetes cohort, measured on synthetic data of the same size (768-d). The all-patients run was not measured with this tuner; expect it to take several times longer. Real embeddings can take longer to converge; one line is printed per finished fold.

Send back `reports/diabetes_icdr2_fm_full/` and `reports/all_icdr2_fm_full/` only.

## Preprocessing check (crop vs squash vs pad)

For DINOv2 the pipeline resizes the short side of a photo to 392 px and takes the centre 392 × 392 crop, so the left and right edges of a BRSET photo (wider than tall) never reach the model. This check asks, before the holdout, whether showing the whole retina changes the CV AUROC of frozen DINOv2-B. Three variants, same weights, CLS token, ImageNet normalisation, 392 px and fp16:

| variant | backbone entry (`embed.BACKBONES`) | how the photo becomes 392 × 392 |
|---|---|---|
| crop (baseline, the pipeline so far) | `dinov2_b` | short side to 392, centre crop |
| squash | `dinov2_b_squash` | whole photo resized directly; nothing cut, aspect ratio not kept (as RETFound-Green does) |
| pad | `dinov2_b_pad` | whole photo centred on a black square of its long side, then resized; nothing cut, aspect ratio kept |

Run it after stage 3 of the same preset (`runs/<run>/split.csv` must exist), once per patient group:

```sh
python -m brset_fusion.preproc --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # diabetes cohort (primary: decides)
python -m brset_fusion.preproc --config config.local.yaml --preset configs/fm_all_full.yaml        # all patients (supporting)
```

- Data and method: train + val_a + val_b only, loaded like the model-selection stage, so the label rows, images and cached embeddings of test-split patients are not read. The CV is `probe.cv` itself: the 5 folds, the logistic-regression probe (`fm.Cs`) and the paired patient bootstrap (2,000 resamples) of stage 3. The crop row must therefore equal the DINOv2-B row of `fm_cv.json` (0.959 diabetes, 0.971 all patients); the report compares the two and says `reproduced` or `NOT reproduced`.
- Embeddings: the backbone name is part of the cache folder name, so squash and pad get their own folders and the existing caches stay valid (`PREPROC_VERSION` is unchanged). Crop is read from the stage-3 cache; squash and pad are extracted for the development images that are missing. With a shared `paths.embed_cache`, the second command only extracts the images the first one did not cover.
- Decision rule, fixed before any result: the primary analysis is the whole diabetes cohort. Of squash and pad, the variant with the highest mean CV AUROC replaces crop only if the 95% CI of its ΔAUROC against crop lies above 0; otherwise crop stays. The all-patients run is supporting and decides nothing.
- Output, aggregates and hashes only, next to the stage-3 reports (which are read at most, never written): `reports/<run>/preproc_cv.json`, `preproc_cv.md` (AUROC and AUPRC per variant, ΔAUROC against crop with CI, the result of the rule) and `preproc_selection.json` (variant, its backbone entry, `role` primary/supporting, hashes of the config with the three variants, of `split.csv` and of the development data, git commit). Counts under 10 are written as `suppressed`; that includes the reused / extracted embedding counts of a partly filled cache (both are hidden when either is 1-9; 0 is shown).
- If squash or pad wins in the diabetes cohort: set `stage4.backbone` in `config.local.yaml` to that backbone entry (`dinov2_b_squash` or `dinov2_b_pad`), run stage 4 again for both presets and update the final model list before the holdout. Stage 4 needs no other change. If crop stays, nothing changes and the two reports are a sensitivity analysis.
- Expected extraction time on the RTX 3060, estimated from the two stage-3 DINOv2-B extractions and not measured for these variants. Stage 3 took 764 s for 2,189 images (diabetes run) and 363 s for 11,961 images (all-patients run), so the rate varied between about 3 and 33 images per second. Squash and pad each need the 2,189 development images of the diabetes run and then the images of the all-patients run that are not yet cached (about 12,000 of its 13,830), about 28,000 images in total: roughly 15 minutes at the fast rate, up to nearly 3 hours at the slow one. Each report gives the measured time per variant. The CV itself is short next to that.

Send back `reports/diabetes_icdr2_fm_full/` and `reports/all_icdr2_fm_full/` only.

## K3: effect of evaluation choices

Some BRSET papers report AUROC ≥ 0.99 with an evaluation choice that can leak information. K3 measures how much such a choice raises the AUROC of our own pipeline (cached frozen DINOv2-B embeddings + the stage-3 logistic-regression probe), changing one thing at a time. It is a re-evaluation of similar choices, not a replication of those papers' models, and it is descriptive: no selection rule, and nothing here selects or tunes our model.

Run it after stage 3 of the same preset (`runs/<run>/split.csv` and the embedding cache must exist). Nothing is extracted: with an incomplete cache it stops before a backbone or image is loaded, as stage 4 does. No test-split row is read:

```sh
python -m brset_fusion.k3 --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # K3a, diabetes cohort (primary group)
python -m brset_fusion.k3 --config config.local.yaml --preset configs/fm_all_full.yaml        # K3a + K3b, all patients
```

- Data and method: train + val_a + val_b only, loaded like the model-selection stage. `probe.fit_predict` as it is (`fm.Cs`, inner folds). Every image gets one out-of-fold probability per scheme or variant; AUROC is taken on these pooled probabilities, and a difference is taken on the same images with a 95% CI from the patient bootstrap (`evaluate.paired_bootstrap_delta`, 2,000 resamples). The mean ± SD over folds is reported too.
- K3a, image-level split (Ribeiro et al. 2024: images of diabetic patients randomised 80/10/10). Scheme `P`: 5 folds of whole patients, the folds of stage 3, inner folds by patient. Scheme `I`: 5 stratified folds of single images, patients ignored, inner folds per image as well, so a patient's two eyes can be on both sides of a fit. Estimand: AUROC(I) − AUROC(P). Repeated for the fold seeds `k3.fold_seeds` (42–46); seed 42 is the primary analysis with the CI, the others give the range. The report also gives the share of patients with images on both sides of a fit under `I`. Scheme `P` at seed 42 must equal the DINOv2-B row of `fm_cv.json` (0.959 diabetes, 0.971 all patients); the report says `reproduced` or `NOT reproduced`.
- K3b, diabetes status as an input (Rispoli et al. 2026), all patients only, on the folds of stage 3: `M0` embedding only, `M1` + age and sex, `M2` + age, sex and diabetes status, `D` diabetes status alone. Missing values are filled with the median of the fold's fitting rows and get a missing indicator. Primary estimand: AUROC(M2) − AUROC(M1), the pair fixed before any result. It is conditional on the age-missing indicator: when that indicator carries information about the diabetes status (or about where a patient was examined), `M1` already holds part of it and M2 − M1 can come out smaller; the direction and size are for the results to show. The sensitivity pair `M1'` / `M2'` therefore repeats `M1` / `M2` on the same images, folds and probe with all missing indicators dropped (age and sex, and diabetes status in `M2'`; the values are still median-imputed), so it is not an ablation of the age indicator alone, and row `A` (age-missing indicator alone) shows how much that indicator knows. The report gives M2 − M1, M2' − M1', M1 − M0 and M1' − M0 with their CIs, the AUROC of `D` and `A`, and the image and positive counts by diabetes status and by age recorded / missing. In the diabetes cohort the status is constant, so the report only says K3b was not run.
- Not covered: hypertension (used by Rispoli et al.) is not a structured column of BRSET v1.0.2, only free text in `comorbidities`, which is never parsed. K3c (InSight, Raghu et al. 2025) is postponed until their rule for editing the diabetes field is confirmed. The differences are descriptive estimates for this frozen-embedding pipeline, with their CI and (K3a) the range over fold seeds; effects in other models are not measured.
- Output, aggregates only, next to the other reports (which are read at most, never written): `reports/<run>/k3_cv.json`, `k3_cv.md`. Counts under 10 are written as `suppressed`; when a class count of the diabetes-status table is hidden, the `D` row is hidden too, and likewise the `A` row with the age table.
- Run time measured on synthetic data of the same size (768-d, CPU): about 16 s for the diabetes cohort, about 2 minutes (130 s) for all patients. Real embeddings can take longer to converge. One line is printed per finished fold seed and K3b variant.

Send back `reports/diabetes_icdr2_fm_full/` and `reports/all_icdr2_fm_full/` only.

## Baseline CNN (EfficientNet-B0, 5-fold CV)

Is an ordinary fine-tuned CNN better than a frozen foundation model? This compares EfficientNet-B0 (ImageNet weights, every layer trained, 512 px) with `Q0`, the frozen DINOv2-B embedding + the stage-3 logistic-regression probe, on the same development images, folds and target. Diabetes cohort only (the primary analysis); all patients would take about six times as long and is not planned. It is descriptive: no selection rule, and the final model list of stage 4 does not change. If the CNN comes out far ahead, that is discussed before the holdout.

`python -m brset_fusion.run --stage train` is not used for this: it predicts the test split, and it is one split, not the CV of stages 3 and 4.

Run it after stage 3 of the same preset (`runs/<run>/split.csv` and the DINOv2-B embedding cache must exist; with an incomplete cache it stops before anything is trained). No test-split row or image is read:

```sh
python -m brset_fusion.cnn_cv --config config.local.yaml --preset configs/fm_diabetes_full.yaml
```

- Data and folds: train + val_a + val_b only, loaded like the model-selection stage. The 5 folds are those of stage 3 (`StratifiedGroupKFold` by patient, seed 42, same rows and order).
- CNN: `models.ImageModel` with the `train:` recipe of `configs/default.yaml` (512 px, batch 16, AdamW, class-weighted BCE, AMP, at most 20 epochs, patience 4), training seed `cnn_cv.seed: 0`. `train.lr` and `train.seeds` are not used.
- Early stopping and tuning inside every fold: the fold's training patients are split again by patient (`cnn_cv.inner_val_frac: 0.15`, stratified, seed 42) into fit and inner-val rows. One network per learning rate of `cnn_cv.lrs: [1e-4, 3e-4]` is trained on the fit rows with early stopping on the inner-val AUROC. The learning rate with the best inner-val AUROC is kept, and only that network predicts the fold's test rows, once. The fold's test rows are used for nothing else.
- `Q0`: `probe.fit_predict` on the cached `stage4.backbone` embeddings (DINOv2-B) and the same folds. It must equal the DINOv2-B row of `fm_cv.json` (0.959); the report says `reproduced` or `NOT reproduced`. This is row `S3` of `stage4_cv.md`; stage 4 uses the name `Q0` for the same model with its wider tuning grid (`Q0 - S3` in that report: +0.0001 in the diabetes cohort).
- Reported: one out-of-fold probability per development image and model. AUROC and AUPRC pooled and as mean ± SD over folds; ΔAUROC CNN − Q0 on the same images with a 95% CI from the patient bootstrap (`evaluate.paired_bootstrap_delta`, 2,000 resamples). Per patient: `F1` (mean of the patient's image probabilities) for the CNN and for Q0, and their difference. Per fold: the chosen learning rate, the inner-val AUROC of each learning rate, epochs run, training time and peak GPU memory.
- Resume: every finished fold is saved to `runs/<run>/cnn_cv/` (`fold<k>.json` with its out-of-fold probabilities, `fold<k>_lr<j>.pt` checkpoints; local only, never sent). If the run is interrupted (Ctrl+C, crash, sleep), run the same command again: finished folds are read back and only the missing ones are trained. A fold that was cut off starts again from its first learning rate. Do not change settings in the middle of a run: a change means starting over. Each saved fold records what it was trained with: `train.image_size`, `batch_size`, `epochs`, `patience`, `weight_decay`, `pretrained`, `amp` and `num_workers` (the loader workers seed the augmentation), the device actually used (GPU or CPU, and with it whether AMP was on), the `cnn_cv:` block, `paths.image_dir` / `image_ext`, `paths.cache_dir`, and the ids and labels of the fold's rows. If any of these differs on the next run, it stops before anything is trained, names what changed, and leaves the saved folds as they are; it never retrains over them and never mixes folds trained differently. Then either restore the setting, or delete `runs/<run>/cnn_cv/` and run again from the first fold. `train.lr` and `train.seeds` are not used here and may change.
- Output, aggregates only, next to the other reports (which are read at most, never written): `reports/<run>/cnn_cv.json`, `cnn_cv.md`. Counts under 10 are written as `suppressed`.
- Expected run time on the RTX 3060 (6 GB): roughly 30 to 75 minutes with `paths.cache_dir` set, up to about 2 hours without it. This is an estimate, not a measurement on BRSET. Measured on this GPU with synthetic 512 px images and the image counts of one fold (1,488 fit, 263 inner-val, batch 16, 4 workers): 56 s for the first epoch (loader start-up included), then about 16 s per epoch (15 s training, 1 s inner-val), peak GPU memory 3.7 GB. A network runs 5 to 20 epochs (patience 4), so the 10 networks (5 folds × 2 learning rates) take about 20 to 60 minutes at that rate. Real photos are larger files: without `paths.cache_dir` every epoch decodes and resizes the full-size photo, which can double the time; with it, the 512 px copies of the development images are written during the first epochs and read afterwards. One line is printed per epoch and per finished fold.
- Memory: batch 16 at 512 px with AMP is expected to fit in 6 GB; the report gives the peak per fold. On a CUDA out-of-memory error set `train.batch_size: 8` in `config.local.yaml`, delete `runs/<run>/cnn_cv/` if a fold was already finished with batch 16, and run again. Close other programs that use the GPU first.

Send back `reports/diabetes_icdr2_fm_full/` only (`cnn_cv.json`, `cnn_cv.md`). Do not send `runs/`.

## Final holdout (once)

The test split (15% of the patients, set aside by `--stage split`) is evaluated **once per patient group**, for the final model list that was fixed before it was opened. These are the numbers the paper reports. **A second run is refused.** A repeat cannot happen without showing in the report and in the git history, so check everything before the first run.

What "not opened before" means here:

- Within one run, none of the stages above uses a value of a test-split row or reads a test image or a test embedding, and neither does this command before it writes `holdout_lock.json`.
- The label file is shared by all splits. Every stage since the split, this one included, reads the file whole and drops the rows of test-split patients right after reading, before the schema check and before any target is built. The lock is therefore not a claim that no byte of a test row was ever read.
- The diabetes and the all-patients run have separate splits, so a patient in the test split of one run can be in the development split of the other. The two holdout reports are not independent of each other, and decisions that drew on both development sets (the backbone) were not blind to those patients. Each report says so.

Run it after stage 4 and the preprocessing check of the same preset, on the same machine and GPU and with the same config, with nothing changed since. Close other programs that use the GPU. Do not interrupt the run once it prints that `holdout_lock.json` was written.

```sh
python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # primary analysis: diabetes cohort
python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_all_full.yaml        # second analysis: all patients
```

Do **not** run `python -m brset_fusion.probe ... --stage holdout` (the older stage-3 command) for these two presets. It reads the test split too, and the final holdout then refuses to run in that folder.

- What is evaluated:
  - Primary (the claim): frozen DINOv2-B (crop, CLS) + the logistic regression `Q0`, tuned with the stage-4 procedure, per image; `F1`, the mean of the patient's `Q0` probabilities, per patient. The diabetes cohort is the primary analysis, all patients the second.
  - Secondary, listed before the test split was opened and used to choose nothing: `F0` (max per patient; confirms K2 on the test split); `retfound_green` + the stage-3 probe (the backbone the stage-3 rule had selected, for transparency); and, in the diabetes cohort only (computing time), the fine-tuned EfficientNet-B0 with the `cnn_cv` recipe, per image (`CNN`) and per patient (`F1-CNN`).
- Fitting: every model is fitted on the train split only. `Q0` and RETFound-Green pick their hyperparameters by grouped inner CV on train, as in stages 4 and 3. The CNN trains one network per learning rate of `cnn_cv.lrs` on train; early stopping and the choice of the learning rate use the val_a AUROC. Thresholds are Youden on val_b (per image for the image models, per patient for `F0` / `F1` / `F1-CNN`) and are used as they are on the test split.
- Order of a run:
  1. It takes the mutex of the run folder (`runs/<run>/holdout/`), which it holds until it ends: a second holdout process of the same run stops at once, with or without `--resume-after-failure`. Then it stops if the folder already holds a test-split report: a completed `holdout_lock.json`, `fm_holdout.json` (`probe --stage holdout`) or `metrics.json` (`run --stage eval`).
  2. On the development rows only, it checks that `stage4_selection.json` lists K1 = `Q0` and K2 = `F1` and was made with the current config, `split.csv` and development data (hashes, as `probe --stage holdout` checks `fm_selection.json`), and that `preproc_selection.json` selected crop and belongs to the same `split.csv` and development rows. If not, it stops. 32 train images go through each backbone again and must reproduce their cached embeddings (the test embeddings have to be made the same way).
  3. Still on development data only, it fits every model and fixes the thresholds, and writes all of it to a snapshot, `runs/<run>/holdout/frozen.joblib`: the selection, split and development hashes, the model list, the fitted `Q0` and RETFound-Green models with their hyperparameters, the val_b thresholds, the CNN recipe and the chosen CNN checkpoint with its sha256.
  4. Dry runs of what follows the lock. The frozen models are applied to val_b the way they are applied to the test split and must give their stored val_b probabilities; for the CNN this loads the chosen checkpoint, checks its sha256, and keeps the loaded network for the test rows, so a missing or damaged checkpoint stops the run here. The evaluation, the plots and both report files are produced once on val_b and thrown away.
  5. It writes `reports/<run>/holdout_lock.json`: attempt id, UTC time, git commit, input hashes, the model list, the hyperparameters and thresholds, and the sha256 of the snapshot and of the CNN checkpoint.
  6. Only then it uses the test rows, extracts their embeddings (GPU), applies the frozen models and writes the reports; `final_holdout.json` is written last. The lock is then set to `completed`.

  A stop in steps 1–4 leaves no lock; fix the cause and run the command again.
- If a run fails after the lock was written (crash, out of memory, Ctrl+C): the lock stays and lists the attempt as `failed` (`started` if the process was killed). The plain command is refused from then on. `--resume-after-failure` finishes the run as a further attempt, which is added to the lock with a note of the recovery and reported in `final_holdout.md` ("evaluation completed at attempt 2", with the earlier openings of the test split). Three rules hold for a resume:
  - It runs only when no holdout process of that run is alive. The flag is not taken as proof that the first run ended: the mutex is.
  - It fits nothing. It takes the snapshot of the first attempt as it is, and stops when the snapshot is not the file the lock recorded, or when the selections, `split.csv`, the development data, the model list, the CNN recipe or the checkpoint differ from it. That would be a protocol deviation, not a resume; restore the state of the first attempt.
  - It is refused when no run has failed, and after a completed run. A completed lock is never overwritten.

  If the process dies after the reports were written but before the lock says `completed`, run the command again: it sees that the reports of that attempt are complete, sets the lock to `completed` and evaluates nothing again. Commit `holdout_lock.json` with the reports, so every attempt is in the git history.
- Metrics on the test split, per image and per patient: AUROC with a 95% CI (patient bootstrap, 2,000 resamples) and AUPRC; sensitivity, specificity, PPV and NPV at the val_b threshold; sensitivity at 90% specificity; Brier score, ECE and the calibration plot.
- Paired comparisons, ΔAUROC with a patient-bootstrap CI on the same images or patients: `F1 − F0`, `retfound_green − Q0`, and in the diabetes cohort `CNN − Q0` and `F1-CNN − F1`. Descriptive, no selection rule.
- Subgroups of the primary model (`Q0` per image, `F1` per patient): camera, sex and age band, with the small-cell rule of "Data rules".
- Output, aggregates and hashes only, next to the other reports (which are read at most, never written): `reports/<run>/final_holdout.json`, `final_holdout.md`, `roc.png` and `calibration.png` (primary model), and `holdout_lock.json`. Local only, never sent: `runs/<run>/holdout/` (the snapshot `frozen.joblib`, the CNN checkpoints, and `fold0.json` and `predictions.csv` with per-image probabilities). Do not delete that folder between a failed attempt and its resume.
- The test results can come out lower than the CV estimates. They are reported as they are.
- Expected run time on the RTX 3060 (6 GB). These are estimates from the times of earlier stages; this command has not been run on BRSET.
  - Diabetes cohort: about 10 to 20 minutes. Most of it is the two CNN trainings, which run before the lock. In `cnn_cv`, a fold (two networks on 1,488 images) took 331 to 658 s, and one fold 1,487 s; the train split here has 1,795 images. The test embeddings (about 390 images per backbone, fewer when a shared `paths.embed_cache` already holds some from the all-patients run) take 15 s to about 2 minutes per backbone at the rates of stage 3 and the preprocessing check (3 to 33 images per second).
  - All patients: about 5 to 15 minutes; no CNN. Reading the cached development embeddings of the two backbones takes about 3 minutes. The test split has about 2,400 images per backbone: 1 to 2 minutes each at 23 to 37 images per second, and up to about 14 minutes each at the slowest rate seen in stage 3 (3 images per second, photos read from disk for the first time).
  - With another program on the GPU, extraction ran about 10 times slower in a synthetic test of this command (2 images per second for DINOv2-B). Peak GPU memory is 3.7 GB for the CNN (batch 16, 512 px) and 1.2 GB for extraction.

Send back `reports/diabetes_icdr2_fm_full/` and `reports/all_icdr2_fm_full/` only. Do not send `runs/`.

## External validation (mBRSET)

The locked models of the final holdout (diabetes cohort) are applied, unchanged, to mBRSET v1.0: 5,164 photos of 1,291 patients with diabetes, taken with a handheld smartphone-based camera (Phelcom Eyer). **This is evaluated once. A second run is refused.** Nothing is fitted, tuned or recalibrated on mBRSET.

- What the data set is, its licence and its label columns: [`docs/external/mbrset.md`](docs/external/mbrset.md).
- The analysis plan, written before the data were opened: [`docs/external/mbrset-protocol.md`](docs/external/mbrset-protocol.md). The command writes the sha256 of that file into its lock. Do not edit it between the dry run and the run.

Access (owner only; the data rules of BRSET apply to mBRSET as they are):

1. Log in to PhysioNet with the credentialed account used for BRSET. The CITI "Data or Specimens Only Research" training must still be valid.
2. Open <https://physionet.org/content/mbrset/1.0/>, go to "Files" and **sign the Data Use Agreement of this project**. The agreement signed for BRSET does not cover mBRSET; it is the same licence (PhysioNet Credentialed Health Data License 1.5.0), signed per project.
3. Download version 1.0 to `C:\data\mbrset\`, outside this repo, with the command the "Files" section shows.
4. `--data-dir` is the folder that holds `labels_mbrset.csv`. If the label file or the image folder has another name than `labels_mbrset.csv` / `images`, pass `--labels <file>` or `--image-dir <folder>`.

Run it on the machine and GPU of the holdout, with the same `config.local.yaml`, with `runs/diabetes_icdr2_fm_full/holdout/` and the BRSET data and embedding cache still in place. Close other programs that use the GPU.

```sh
# 1. Dry run: prints the column names, the distinct values of the label columns and of sex, and rounded counts
#    after the mapping. It writes nothing and scores no image, and can be repeated.
python -m brset_fusion.external --config config.local.yaml --preset configs/fm_diabetes_full.yaml --dataset mbrset --data-dir C:/data/mbrset/<folder> --dry-run

# 2. The run, once, after the dry-run output was checked against section 3 of the protocol.
python -m brset_fusion.external --config config.local.yaml --preset configs/fm_diabetes_full.yaml --dataset mbrset --data-dir C:/data/mbrset/<folder>
```

- What to check in the dry-run output before the run:
  - `final_icdr` has the values `0` to `4` and an empty value only, and `final_quality` has `yes` and `no` only. Any other value stops the command; the protocol is then amended in git first.
  - About 94% of the images are `adequate`. If most are `inadequate`, the coding of `final_quality` is not the documented one: stop and report it.
  - `n_missing` is 0 or small. If it is large, the image folder or the extension is wrong (`--image-dir`).
  - `final_edema` has `yes`, `no` and an empty value only, and `sex` has `0` and `1` only, with about 65% `female`. Other values do not stop the command (they count as empty or missing), so report them before the run if they appear.
- CNN input: `config.local.yaml` sets `paths.cache_dir`, so in the holdout the CNN read 512 px crops that the image cache had stored as JPEG (quality 95). The command gives every mBRSET crop the same encoding in memory, with the function of the cache itself, and writes no cache file. Keep `paths.cache_dir` as it was for the holdout; without it the crops are not re-encoded, and `holdout.thaw` stops the run because the config differs from the snapshot. The report says which applied.
- Reference standard: referable = `final_icdr` ≥ 2, the ICDR scale of BRSET. Images without a grade (about 280) have no reference standard. They are not removed: they are predicted and counted and enter the referral rates, but no accuracy metric.
- Order of the run:
  1. It stops if `reports/<run>/external_mbrset_lock.json` lists a completed run.
  2. Before any mBRSET label is read: `holdout_lock.json` must be completed; `frozen.joblib` and the CNN checkpoint must have the sha256 recorded there; the snapshot must belong to this config, `split.csv` and development data; and the frozen models must reproduce their stored BRSET val_b probabilities (the BRSET test split is not read).
  3. The label file is read (`patient`, `file`, `final_icdr`, `final_quality`; for the secondary analyses also `final_edema`, `sex` and `age` when the file has them), mapped and counted.
  4. `external_mbrset_lock.json` is written: hashes of the label file, the protocol, the snapshot, the checkpoint and `holdout_lock.json`, both sets of thresholds and the margin.
  5. Only then the models score the mBRSET images (GPU), and `external_mbrset.md` / `.json` are written. The lock is set to `completed` last.

  A stop in steps 1–3 leaves no lock; fix the cause and run again. After a failure in step 5 the plain command is refused; `--resume-after-failure` scores again with the same label file, protocol and locked models, as a further attempt that the lock and the report list. Do not start two runs at the same time.
- What is reported, per image and per patient (`F1`, the mean of the patient's image probabilities): AUROC, AUPRC, sensitivity and specificity at the locked Youden threshold and at a sensitivity ≥ 0.90 threshold fixed on BRSET val_b, Brier score, ECE, calibration slope and intercept, each with a 95% interval from 2,000 patient resamples (ECE without one); the policy "ungradable → refer" (`final_quality = no`); and two hypotheses stated in the protocol: H-ext1 (the external AUROC is lower than on the BRSET test split) and H-ext2 (per patient, the frozen model is non-inferior to the fine-tuned CNN, margin 0.02 AUROC).
- Secondary, fixed in the protocol before the data were opened, with the same models and thresholds: the same metrics against a label that includes macular oedema (`final_icdr` ≥ 2 or `final_edema` = yes), and the AUROC of `F1` per patient by sex and by age band (< 50, 50–64, ≥ 65) with bootstrap intervals. Subgroup categories are merged until every group has at least 10 patients of each class, or the variable is not printed.
- Output, aggregates and hashes only: `reports/diabetes_icdr2_fm_full/external_mbrset.json`, `external_mbrset.md` and `external_mbrset_lock.json`. Descriptive counts are merged to at least 10 patients per row and rounded to multiples of 5. Local only, never sent: `runs/diabetes_icdr2_fm_full/external_mbrset/` (embeddings and `predictions.csv`).
- Expected run time on the RTX 3060 (6 GB): about 15 to 25 minutes for the run and 1 to 3 minutes for the dry run. These are estimates from a synthetic test of this command (256 made-up 1600 × 1600 JPEGs while another program used a third of the GPU), not a measurement on mBRSET.
  - Decoding check of every image file: 10 to 14 ms per image, 1 to 2 minutes for 5,164 images.
  - Embeddings: about 24 images per second for each backbone once the loader runs, so about 4 minutes per backbone; peak GPU memory 1.2 GB.
  - CNN at 512 px: about 22 images per second, about 4 minutes.
  - Metrics with 2,000 resamples at the size of mBRSET: about 3 minutes on the CPU, the secondary analyses included.
  - Checks before the label file is read (cached BRSET embeddings, CNN on val_b): 1 to 3 minutes.
  - With a program that keeps the GPU busy, extraction ran about 10 times slower in an earlier synthetic test; the run can then take over an hour.

Send back `reports/diabetes_icdr2_fm_full/` only (`external_mbrset.json`, `external_mbrset.md`, `external_mbrset_lock.json`), and the dry-run output if anything in it looks unexpected. Do not send `runs/` or anything from `C:\data\mbrset\`.

## Preprocessing ablation (CV only, after the holdout)

**The final holdout was already run (2026-11-22) with the crop input, and its results stay the main results of the study.** This section is a sensitivity analysis added afterwards (suggestion from a consultation, owner decision 2026-11-23): cross-validation on the development data only. The test split is not read, no final model is replaced, and this command writes no selection file, so nothing here can reach `brset_fusion.holdout`. A gain seen here is a CV result and must not be reported as a test-split result. Using the best variant on the test split would be a post-hoc analysis: it needs a separate decision of the owner, and there is no command for it.

It asks whether inputs made for fundus photographs raise the CV AUROC of frozen DINOv2-B. Five variants, same weights, CLS token, ImageNet normalisation and fp16:

| variant | backbone entry (`embed.BACKBONES`) | how the photo becomes the square input |
|---|---|---|
| crop392 (reference: the pipeline and the holdout) | `dinov2_b` | short side to 392, centre crop; read from the stage-3 cache |
| retina392 | `dinov2_b_retina` | crop to the bounding box of the retina field, pad to a square, resize to 392. Retina field: pixels above 10/255 in the red channel or in the mean of the three channels. The black margins are removed and none of the retina is cut |
| clahe392 | `dinov2_b_clahe` | retina392, then CLAHE on the L channel of LAB (clip limit 2.0, 8 × 8 tiles; OpenCV) |
| graham392 | `dinov2_b_graham` | retina392, then Ben Graham's local-average subtraction: `4·img − 4·blur + 128`, cut to 0–255, where `blur` is the Gaussian average (σ = 392/30) of the retina pixels around each pixel; grey (128) outside a circle of 90% of the radius and outside the retina field |
| crop518 | `dinov2_b_518` | as crop392 at 518 px, the native resolution of DINOv2 (37 × 37 patches) |

The parameters are the `preproc_ablation` block of `configs/default.yaml`. They were fixed before the run and are not tuned; the report prints them. `figures/diagrams/preproc_examples.png` shows the five inputs for one drawn photo (no patient photo).

Run it after stage 3 of the same preset, once per patient group, with `pip install -r requirements.txt` done first (OpenCV is pinned there; it is used by clahe392 and graham392):

```sh
python -m brset_fusion.preproc_ablation --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # diabetes cohort (the rule applies here)
python -m brset_fusion.preproc_ablation --config config.local.yaml --preset configs/fm_all_full.yaml        # all patients (reported next to it)
```

- Data and method: as in "Preprocessing check" above. Train + val_a + val_b only, loaded like the model-selection stage, so the label rows, images and cached embeddings of test-split patients are not read. The CV is `probe.cv` itself: the 5 folds, the logistic-regression probe and the paired patient bootstrap (2,000 resamples) of stage 3. The crop392 row must therefore equal the DINOv2-B row of `fm_cv.json` (0.959 diabetes, 0.971 all patients); the report says `reproduced` or `NOT reproduced`.
- Reporting rule, fixed before any result: the report is descriptive. A variant is called "better" only if the 95% CI of its ΔAUROC against crop392 in the whole diabetes cohort lies entirely above 0. The all-patients run calls nothing better. A variant can also come out worse; that is reported as it is.
- Embeddings: every new variant has its own cache folder, so the existing caches stay valid and unchanged (`PREPROC_VERSION` is unchanged; the entries and inputs of the five older backbones are the ones of `main`, which a test checks). The folder name of `dinov2_b_518` carries its own input size (518 px instead of `fm.image_size`). The folders of retina392, clahe392 and graham392 end in a hash of the `preproc_ablation` block and of `embed.FUNDUS_VERSION`: with other parameters or a changed method, embeddings are extracted again instead of reused. Crop392 is read from the stage-3 cache; nothing is extracted for it.
- Output, aggregates only, next to the other reports: `reports/<run>/preproc_ablation.json` and `preproc_ablation.md` (AUROC and AUPRC per variant as mean ± SD over folds, ΔAUROC against crop392 with 95% CI, whether the rule calls the variant better, the other pairs, extraction time and peak GPU memory per variant, and whether `holdout_lock.json` was in the folder). No other file is written or changed: `fm_*`, `preproc_cv.*`, `preproc_selection.json`, `stage4_*`, `k3_*`, `cnn_cv.*`, `final_holdout.*` and `holdout_lock.json` stay as they are, and `brset_fusion.holdout` still refuses a second run.
- graham392 and the black background: a plain Gaussian blur averages retina with the black background (the corners, and the padding where a photo cuts the retina) and leaves a bright band inside the retina. The blur is therefore normalised inside the retina field, `GaussianBlur(img·m) / GaussianBlur(m)` with m = 1 on the retina and 0 on the background, so the local average is taken over retina pixels only. No band appears, and the retina is shown right up to its edge, as in the other variants. The background is grey. Dark spots inside the retina are not background and stay. Only the outermost 3 px of the field are dropped (after the resize they are mixtures of retina and black): in the drawn example 59.8% of the input is retina after graham392, against 60.6% for the retina field inside the 0.9 circle.
- Limits of the retina crop: it is a fixed threshold and a bounding box. A bright mark outside the retina (a printed label, a reflection in a corner) widens the box, and a photo whose retina already fills the frame changes little. Nothing was looked at on BRSET photos to set the threshold.
- Stage 4, K3, the CNN baseline and the holdout do not use these variants. Setting `stage4.backbone` to one of them is outside this analysis.
- Expected run time on the RTX 3060 (6 GB). This is an estimate, not a measurement on BRSET. It rests on two things.
  - The measured extraction times of the earlier preprocessing check: pad took 85 s for the 2,189 development images of the diabetes run and 513 s for the 11,961 images of the all-patients run that were not cached yet (squash: 69 s and 452 s).
  - A synthetic smoke of this command on this GPU (336 drawn images of 1820 × 1400 px, batch 32, 2 workers, the real DINOv2-B weights). Extraction took 10.5 and 16.8 s for crop392 (two runs), 12.1 s for pad, 22.0 s for retina392, 21.7 s for clahe392, 18.5 s for graham392 and 15.2 s for crop518; the whole command took 2 min 6 s. On the CPU, making one input costs 23 ms (retina392), 24 ms (clahe392) and 32 ms (graham392), against 13 ms for pad and 7 ms for crop.

  So each of the three retina-based variants is expected to take 1.2 to 1.8 times as long as pad, and crop518 1.0 to 1.5 times as long as squash: about 6 to 10 minutes of extraction for the diabetes run and about 40 to 60 minutes for the all-patients run, plus the CV (five probes and ten pairs instead of three; minutes). With a cold disk or another program on the GPU it can take several times longer (stage 3 ran at 3 images per second on its first pass). Each report gives the measured time per variant.
- Memory: peak GPU memory in the smoke was 1.2 GB at 392 px and 1.6 GB at 518 px (batch 32, fp16). On a CUDA out-of-memory error set `fm.batch_size: 16` in `config.local.yaml` and run again; the batch size is not part of the cache folder name.
- Presentation: `notebooks/preprocessing.ipynb` (plain language) shows the example figure, the crop / squash / pad check and this ablation as tables and forest plots, from the aggregate reports only. Until `preproc_ablation.json` exists, its section 4 prints "no ablation result yet"; run the notebook again after the two commands above.

Send back `reports/diabetes_icdr2_fm_full/` and `reports/all_icdr2_fm_full/` only (`preproc_ablation.json`, `preproc_ablation.md`). Do not send `runs/`.

## EDA (descriptive statistics, aggregates only)

Table 1 of the data, and how the 90 other BRSET studies were run and reported. No model is fitted, no evaluation is run and no existing result changes. Presentation: [`notebooks/eda.ipynb`](notebooks/eda.ipynb) (plain language, with "How to read" and "What it means" for every chart).

Run after `--stage split` and after the holdout of the same preset (CPU, no GPU):

```sh
python -m brset_fusion.eda --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # reports/diabetes_icdr2_fm_full/eda.json, eda.md
python -m brset_fusion.eda --config config.local.yaml --preset configs/fm_all_full.yaml        # reports/all_icdr2_fm_full/eda.json, eda.md
python -m brset_fusion.eda_figures                # figures/eda/en_*.png (300 dpi) and .pdf, from the aggregate files
python -X utf8 -c "from nbclient.cli import main; main()" notebooks/eda.ipynb --inplace   # fills part A of the notebook
```

The last line is `jupyter execute notebooks/eda.ipynb --inplace` in Python's UTF-8 mode. Without that mode the command reads the notebook in the Windows locale encoding and saves `–`, `≥` and `×` as `â€“`, `â‰¥` and `Ã—`; a test refuses such a notebook.

- Data statistics (`brset_fusion.eda`), per patient group. Every table names its unit.
  - Per patient (a patient is referable when any image is, as in `split.py`): age band (< 50, 50–64, ≥ 65, missing) and sex; patients with 1, 2 and 3 or more images and with both eyes; highest ICDR grade; referable share. A patient's age band and sex are the value recorded on their images: an image without it is ignored, `missing` means no image has it, and `inconsistent` means the images disagree (such a patient is in no band).
  - Per image: ICDR grades 0–4 and the referable share; age band and sex; camera and eye; the four quality labels and the share of images with at least one inadequate label ("adequate" is `schema.quality_adequate`, through `stage4.quality_flags`); missing `diabetes_time` and `insulin_use`.
  - Each is given in total and per referable class. The label reader, the patient-group filter, the target and `runs/<run>/split.csv` are the ones of the pipeline; the split is not made again.
- Test split (owner decision 2026-11-23): every table has a development part (train + val_a + val_b) and a part "all" that also counts the test split; the per-split table gives images, patients and referable share per split, the test split included. The development part is made from the development rows alone: its categories and counts do not change with any value of a test row. The command reads `holdout_lock.json` first and stops, before any label row is read, unless its last attempt is `completed`; the report states that the test rows were read after the holdout. These numbers are descriptive and choose nothing.
- Small cells (Manager decision 2026-11-23 after review round 2, owner decision after round 3; this replaces the `<10` rule of the spec). **Nothing is hidden and there is no `<10` marker.** Two steps, in this order:
  1. **Categories are merged** until every cell stands for at least `eval.min_cell` (10) patients. One function does it (`eda.merge_groups`), for every table and for the splits.
     - What must be at least 10 patients: the development cell, each of its two classes (referable and not), the test cell ("all" minus development) and the "all" cell. In a table per image a cell is counted in patients: the patients its images belong to.
     - How categories are merged: an age band, an ICDR grade or a number of images with its neighbour on the scale (`< 50` and `50–64` become `< 65`; ICDR grades stay inside 0–1 and 2–4 as long as possible, because those totals are the class counts); every other small category with the other small ones, or with the smallest category.
     - A merged row is named by what it holds, not `other` (owner decision 2026-11-24): `male or inconsistent`, `missing or inconsistent`, and for quality values of one kind `inadequate (0 or 2)`. A row of more than three categories is shortened (`A or 3 other categories`). So two rows with different contents never share a label or a printed row. The report lists what each merged row holds ("Contents of the merged categories", and `merged` in the JSON).
     - The table per image of a variable uses the merged categories of its table per patient (age, sex, ICDR, referable).
     - "All" starts from the development categories and merges further where a test count is small, so it can have fewer rows. The development categories are decided by development rows only: which neighbour a small category joins is chosen by development counts.
     - Splits: val_a and val_b are one row `validation` when either has a small cell (patients or a class), and the development splits one row when that is still small. The test split shows its referable counts only when "all" keeps the two classes apart.
     - Total only (owner decision 2026-11-24). Sometimes a table cannot be split by class. Example: only 4 referable images were taken with the Nikon. To keep that 4 out of the report the Nikon has to be merged with the Canon, and the camera table is left with one row. Such a table is tried once more without the class columns: only the total cell, the test cell and the "all" cell are checked (each still at least 10 patients). It is then printed with both cameras, with `–` in the two class columns and the note "not split by class because one class is too small" (`note.classes` in the JSON; its cells hold `n` and `pct` only). Nothing else changes: merging, rounding and the open-ended top category apply to it as to every table.
     - Not printed, with one sentence in its place: a table (or its "all" part) that fails in total only as well, that is, it still has a cell under 10 patients with all its categories merged, or it is left with one category after merging. A test split of fewer than 10 patients is the first case for every "all" part.
     - The top category of a count is always open-ended: images per patient are printed as `1`, `2`, `≥ 3`, or `1`, `≥ 2` when nobody has three, merged or not. The report never says what the largest number of images is. (Owner decision after QA round 4: 170 patients and 345 images next to a row `1 or 2` fitted only 172 patients, 343 images and one patient with one image.)
  2. **Every count is rounded to the nearest multiple of 5** (`eda.rounded`, the one place where numbers leave the command): cells, column totals, the numbers of patients and images, the per-split rows. Each count is rounded on its own, so rows can differ slightly from their total. Percentages are computed from the rounded counts.
     - Why: merging alone left exact small numbers in differences between tables (103 images minus 102 patients of ICDR 2; 40 + 40 − 79 images for two quality labels and their union; 766 images minus 765 patients). After rounding, such a difference or sum fits several true values: 105 and 100 fit a difference of 1 to 9.
  - Detector (`eda.pinned_small`, owner decision 2026-11-24 after review + QA; the rounding rule is unchanged): before `eda.json` and `eda.md` are written, the command works out with interval arithmetic what the printed counts say together (a printed count stands for five true counts, but rows must add up to their total, classes to their cell, development plus test to "all"), for the report alone and together with the report of the other patient group when that is already in `reports/`. If a count of 1 to 9 is left with one value (the case found: four age rows of 80 next to a total of 330 are 82 each, the diabetes report's four rows of 75 next to 310 are 77 each, so 5 patients without diabetes per row), the command stops, writes nothing, deletes nothing, names the tables and categories without a number, and asks you to contact the Manager. Between the two groups only the "all" parts are compared: each group has its own split, so its development part is no subset of the other's.
  - Limit: merging and rounding lower the risk that a small number can be worked out from the report; they are no absolute guarantee against every combination of printed numbers. An exact count of 10 or more that follows from printed numbers is not treated as a disclosure (Manager decision: the rule protects cells of 1 to 9).
  - No id, file name, date or single age is written. Age: bands, and per patient the median in whole years; the smallest and largest age are not written, because each is the age of one person. `comorbidities` and `nationality` are never used or written.
- Output: `reports/<run>/eda.json` and `eda.md` (the two steps of the rule, Table 1 in markdown, what each merged category holds). No other file in `reports/<run>/` is written or changed; `holdout_lock.json` is only read.
- Literature (`brset_fusion.eda_literature`, already run; run it again only when `docs/literature/brset-papers.csv` or `auroc_referable.csv` changes): studies per year, venue type, topic and stated BRSET version; `split_strategy` and the six reporting columns grouped by explicit tables in the code, text for text (a text in no table stops the run; unclear text is in the group "unclear"). Result: `docs/literature/eda_literature.json`. Of the 90 studies, 17 state a patient-level split, 13 describe a split by image or without patient grouping, 45 do not report it, 10 do not split BRSET and 5 are unclear.
- AUROC of other papers for referable DR on BRSET: a study is comparable only if a quote from its own `label_definition` or `metrics_exact` states the ICDR ≥ 2 threshold, and `metrics_exact` holds an AUROC on BRSET. "Referable DR" without a threshold is not taken as ICDR ≥ 2. `docs/literature/auroc_referable.csv` has one row for each of the 8 studies with a referable-DR label: the endpoint quote, the AUROC with its quote where there is one, a split note and the reason it is not comparable; a test checks every quote and number against the CSV of studies. **No study meets both conditions**: S015 and S019 state ICDR ≥ 2 but have no AUROC on BRSET in the CSV, S014, S020, S043 and S072 have one (0.93 to 0.994) but no stated threshold, S040 and S070 have neither. So `lit_auroc` is a table, not a chart (fewer than 3 comparable studies), listing our results and the candidates with their status. "Not confirmed" means not shown by the CSV, not that the endpoint differs; reading the papers again could confirm some of them and is outside this task. **Numbers of other papers come from other splits and patient groups and cannot be compared directly with ours.** Our own AUROC is read from `reports/<run>/final_holdout.json`, never recomputed.
- Figures (`brset_fusion.eda_figures`): `eda_icdr`, `eda_referable_split`, `eda_quality` (per image), `eda_age_sex` (per patient) from `eda.json`, written once it exists; and `lit_overview`, `lit_split`, `lit_reporting`, `lit_auroc` (committed). The files are named `en_<name>.png` and `.pdf`, the names the manuscript uses. They draw the rows and percentages of the report as they are: merged categories under the labels of the report, rounded counts. A table that the report prints in total only is drawn as one grey bar per row (the share among all images or patients), with a legend entry that says why.
- Run time: the command reads the label file once and counts; it took about 1 s on 1,838 synthetic rows. Not measured on BRSET.

Send back `reports/<run>/eda.json`, `eda.md`, `figures/eda/` and the executed `notebooks/eda.ipynb`. Do not send `runs/`.

## Corrected CV intervals and the test-split audit (revision of 2026-12-04)

Two commands added after the internal review of 2026-12-04 (`origin/peer-review/2026-12-04-jiim-readiness`, `peer-review/05`, M1 and M5).

```sh
python -m brset_fusion.cv_intervals            # no data needed: reads reports/*_fm_full/*.json, writes cv_intervals.json and .md
python -m brset_fusion.split_audit --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # owner only
python -m brset_fusion.split_audit --config config.local.yaml --preset configs/fm_all_full.yaml        # owner only
```

From a git worktree, where `runs/` is not present, add `--runs-root C:/brset-fusion/runs` (and give the path of `config.local.yaml`); the reports are written under the current folder.

- **`cv_intervals`** puts two 95% intervals next to each other for every paired CV contrast of a run (backbones, K1, K2, crop/squash/pad, the ablation, K3b, CNN against the probe). Interval (a) is the paired patient bootstrap already in the stage reports: patients are resampled over fixed out-of-fold predictions, so it does not carry the variation of fitting on another training set. Interval (b) is the corrected resampled t-interval (`inference.corrected_cv_t`, Nadeau & Bengio 2003): mean of the 5 fold differences ± t(4 df) × sqrt((1/5 + 1/4) × S²). The ratio 1/4 is n_test / n_train of one fold of a 5-fold CV; the default of `corrected_cv_t` (0.2/0.6) belongs to the 60/10/10/20 partition of the archived phase-2 plan and is not used. K3a has no interval (b): its two fold schemes cut the data into different folds, so the fold AUROCs are not paired. F3 has one fold vector per seed; the seeds are averaged within a fold. The report also applies the pre-specified rules once more with (b) (`rules`) and compares five intervals with the reviewer's reanalysis (`review_m5`; all agree to 4 decimals). The paper treats (b) as the primary interval for statements that rest on CV and prints both (Table 12).
- **`split_audit`** answers whether the test patients of a run are the test patients of phase 1 (tag `refs/tags/arsip-2026-11-17`, evaluated 2026-11-15). It compares `runs/<run>/split.csv` with the phase-1 file `runs/<cohort>_icdr2/split.csv` (or `--phase1-split FILE`). If the phase-1 file is gone, it makes the phase-1 split again from the label file with `split_phase1.py`, a verbatim copy of the split function of the tag, and says so in the report. It writes aggregate counts only (`reports/<run>/split_audit.json` and `.md`): test patients and images of each phase, patients in both, patients in one phase only, identical yes or no. No id is written or printed, no model is fitted or scored.

## What the pipeline does

- Cohort: `diabetes` = yes (primary), or everyone (`--cohort all`). Target: `DR_ICDR >= 2` (secondary `>= 1`).
- Split: by `patient_id`, 70/15/15, stratified on the patient-level target (positive if any image is positive), seed 42. Validation is split again by patient into `val_a` (early stopping, checkpoint selection, late-fusion fit) and `val_b` (decision thresholds for all models). Saved only to `runs/<run>/split.csv`.
- Metadata features: age, sex, diabetes_time, insulin_use, plus missing-value indicators. Median imputation and standardisation are fitted on the train split. `comorbidities`, `nationality` and the ids never reach any feature path.
- Models:
  1. Metadata logistic regression.
  2. Image-only EfficientNet-B0 (ImageNet), 512 px, AMP, class-weighted BCE, early stopping on validation AUROC.
  3. Late fusion: a logistic regression on [image logit, metadata], fitted on `val_a`.
  4. Intermediate fusion: image embedding ⊕ metadata MLP, trained end to end.

  Models 2 and 4 use seeds 0, 1 and 2.
- Evaluation, done once on the test split:
  - AUROC, AUPRC, and sensitivity/specificity at the Youden threshold chosen on `val_b`.
  - Brier score and ECE (15 bins).
  - ΔAUROC vs image-only, with a paired patient-level bootstrap (2,000 resamples).
  - Mean ± SD over seeds.
  - Subgroups by sex, age band (<50, 50–64, ≥65) and camera.
  - Grad-CAM for the top 8 test images, saved to `runs/<run>/gradcam_LOCAL_ONLY/` only.

Layout: `src/brset_fusion/{config,data,split,models,train,evaluate,report,run}.py`, frozen-embedding probes in `embed.py` and `probe.py`, stage 4 in `stage4.py`, the preprocessing check in `preproc.py`, the preprocessing ablation (CV only, after the holdout) in `preproc_ablation.py`, K3 in `k3.py`, the fine-tuned CNN baseline in `cnn_cv.py`, the final holdout in `holdout.py`, the corrected CV intervals in `cv_intervals.py`, the test-split audit in `split_audit.py` (with `split_phase1.py`), `configs/{default,fm_smoke,fm_pilot,fm_diabetes_full,fm_all_full}.yaml`, `tests/`.
