# brset-fusion

Does clinical metadata improve image-level classification of referable diabetic retinopathy from fundus photos? Experiments on BRSET v1.0.2.

Status: restarted on 2026-11-17. Earlier work (phase-2 SAP, literature review, S1 simulation outputs, first full-run reports) is archived in branch and tag `arsip-2026-11-17`.

Data notes for v1.0.2: three headers differ from the documented names and are mapped in `configs/default.yaml`; the extra `quality` column is listed by name only; decimal-comma values in `diabetes_time` are parsed, and 3 non-numeric values are treated as missing.

## Data rules

BRSET is released under the PhysioNet Credentialed Health Data License 1.5.0.

- The data lives outside this repo (`C:\data\brset\`). Only the credentialed owner downloads it and runs the pipeline on it.
- Nothing row-level leaves the machine. The repo gets aggregate outputs only: `reports/<run>/metrics.json`, `results.md`, `roc.png`, `calibration.png`, `subgroups.png`, `schema_report.json`.
- Subgroup and split cells with n < 10 are written as `suppressed`, and so are positive/negative counts under 10. A second (complementary) cell is also hidden when needed so the first can't be recovered by subtraction from a total. Any cell whose counts are hidden also has its metrics hidden.
- The run directory (`runs/<run>/`, gitignored) holds the patient split, checkpoints, per-image predictions and Grad-CAM overlays. Keep it local. Do not send or commit it.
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

## Frozen foundation-model pilot (DINOv2-S/14, DINOv2-B/14, RETFound-Green + logistic regression)

Frozen backbones (eval mode, no gradients, fp16 on CUDA, 392 px), loaded through timm (`timm==1.0.15`; run `pip install -r requirements.txt` again). Weights download once to the torch/HF cache on first use: DINOv2 is timm's port of Meta's weights (same CLS output as `torch.hub` facebookresearch/dinov2 at 518 px), and RETFound-Green comes from its GitHub release v0.1 (non-commercial research licence). The embedding is the CLS token for DINOv2 and the patch-token average for RETFound-Green. Embeddings are saved once per backbone in `runs/<run>/embeddings/` (local only) and reused.

The presets have their own run and report folders (`*_fm_smoke`, `*_fm_pilot`), so schema and split run again with the preset. Each run checks the per-split counts, patient overlap between splits and CV folds, class balance, embedding shape and NaN values.

1. Smoke (about 200 patients; only checks that everything runs; reports stay in `runs/`):
   ```sh
   python -m brset_fusion.run   --config config.local.yaml --preset configs/fm_smoke.yaml --stage schema
   python -m brset_fusion.run   --config config.local.yaml --preset configs/fm_smoke.yaml --stage split
   python -m brset_fusion.probe --config config.local.yaml --preset configs/fm_smoke.yaml
   ```
2. Pilot (diabetes cohort, 600 patients, one seed). Use the same three commands with `configs/fm_pilot.yaml`. To add the EfficientNet-B0 baseline on the same split, run `python -m brset_fusion.run --config config.local.yaml --preset configs/fm_pilot.yaml --stage train` before the probe command (one seed, 512 px).
3. Model selection: read `reports/diabetes_icdr2_fm_pilot/fm_cv.md`. It is a 5-fold CV grouped by patient on train + validation, and the test split is not used. The paired patient bootstrap of the mean fold ΔAUROC applies a rule fixed in advance: the highest CV AUROC wins, unless its CI against another backbone includes 0, in which case the lighter one is chosen (DINOv2-S / RETFound-Green before DINOv2-B). `fm_holdout.md` reports the test split (fit on train, threshold on val_b), evaluated once. Do not use it to choose a model. A pilot result is only a check of the pipeline. Use it to drop backbones that lag far behind, not as a claim. `--stage embed|cv|holdout` runs one part.

Send back only `reports/diabetes_icdr2_fm_pilot/` (`fm_cv.*`, `fm_holdout.*`, `schema_report.json`).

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

Layout: `src/brset_fusion/{config,data,split,models,train,evaluate,report,run}.py`, frozen-embedding probes in `embed.py` and `probe.py`, `configs/{default,fm_pilot,fm_smoke}.yaml`, `tests/`.
