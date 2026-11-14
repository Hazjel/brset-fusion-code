# brset-fusion

Does clinical metadata improve referable diabetic retinopathy detection from fundus photos? Experiments on BRSET v1.0.2.

Status: phase 1 (pipeline + synthetic tests). No results yet.

## Data rules

BRSET is released under the PhysioNet Credentialed Health Data License 1.5.0.

- The data lives outside this repo (`C:\data\brset\`). Only the credentialed owner downloads it and runs the pipeline on it.
- Nothing row-level leaves the machine. The repo gets aggregate outputs only: `reports/<run>/metrics.json`, `results.md`, `roc.png`, `calibration.png`, `subgroups.png`, `schema_report.json`.
- Subgroup and split cells with n < 10 are written as `suppressed`, and so are positive/negative counts under 10. A second (complementary) cell is also hidden when needed so the first can't be recovered by subtraction from a total. Any cell whose counts are hidden also has its metrics hidden.
- The run directory (`runs/<run>/`, gitignored) holds the patient split, checkpoints, per-image predictions and Grad-CAM overlays. Keep it local. Do not send or commit it.
- Never commit the label file, images, checkpoints or `config.local.yaml`. `.gitignore` blocks them.
- Development and CI use synthetic data only (`tests/synth.py`).

## Setup

Python 3.12. Install the CUDA build of PyTorch first, then the rest:

```sh
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
python -m pytest            # synthetic data, CPU, about 1-2 minutes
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

Layout: `src/brset_fusion/{config,data,split,models,train,evaluate,report,run}.py`, `configs/default.yaml`, `tests/`.
