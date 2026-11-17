# brset-fusion

Does clinical metadata improve image-level classification of referable diabetic retinopathy from fundus photos? Experiments on BRSET v1.0.2.

Status: full runs done on BRSET v1.0.2 (three runs below). Aggregate outputs only, in `reports/`.

Phase 2 protocol and statistical analysis plan (draft, awaiting PI approval): [`docs/analysis-plan-phase2.md`](docs/analysis-plan-phase2.md).

Literature review (research material, with BibTeX): [`docs/literature-review.md`](docs/literature-review.md).

Literature review table (Indonesian, Telkom form format, Scopus-indexed venues only): [`docs/literature-review-table.md`](docs/literature-review-table.md).

## Results

Test AUROC, mean ± SD over training seeds 0–2 (patient split seed 42, test set evaluated once). Full tables, calibration and subgroups: `reports/<run>/results.md`.

| Run | Test set | Metadata LR | Image only | Late fusion | Intermediate fusion |
|---|---|---|---|---|---|
| [`diabetes_icdr2`](reports/diabetes_icdr2/results.md) (primary: diabetes, ICDR ≥ 2) | 202 patients, 94 positive images | 0.706 | 0.968 ± 0.003 | 0.946 ± 0.009 | 0.972 ± 0.009 |
| [`diabetes_icdr1`](reports/diabetes_icdr1/results.md) (diabetes, any DR) | 202 patients, 105 positive images | 0.740 | 0.950 ± 0.013 | 0.945 ± 0.010 | 0.962 ± 0.006 |
| [`all_icdr2`](reports/all_icdr2/results.md) (all patients, ICDR ≥ 2) | 1279 patients, 137 positive images | 0.774 | 0.975 ± 0.003 | 0.979 ± 0.003 | 0.977 ± 0.003 |

What the numbers support:
- The fundus photo carries almost all of the signal. Metadata alone is 0.20–0.26 AUROC below image only in every run.
- Fusion does not give a convincing AUROC gain over image only. Mean ΔAUROC (paired patient-level bootstrap) ranges from −0.022 to +0.012, and wherever a fusion model is ahead on average, at least one seed's 95% CI includes 0. The only gain consistent across seeds is late fusion on the full cohort (+0.004), which is clinically negligible.
- Late fusion is worse than image only on the diabetes cohort (−0.022, all three CIs below 0). Its logistic regression is fitted on `val_a`, which has 101 patients there (639 on the full cohort).

Open points (hypotheses, not tested):
- On the full cohort late fusion is much better calibrated than image only (ECE 0.008 vs 0.050). This is probably mostly recalibration of the class-weighted image network by the logistic regression, not a metadata effect; an LR on the image logit alone would test it.
- On the full cohort, metadata AUROC is likely inflated by missingness: non-diabetic patients have no `diabetes_time` / `insulin_use`, so the missing indicators encode diabetes status.
- Subgroups have no confidence intervals. Lower AUROC for Nikon images (0.956 vs 0.982 Canon) and patients without a recorded age (0.955) on the full cohort, and for patients under 50 in the any-DR run (0.855), are observations, not evidence of bias.

Limitations: one dataset, no external validation; small test set on the diabetes cohort; `val_a` is small enough that validation AUROC moves by several points between epochs, so early stopping is noisy.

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

Every completed unit (Stage-A step, Stage-B chunk, truth block, replication) is appended to `sim/s1/progress/*.jsonl` (not committed); re-running the same command skips completed units and gives the result of an uninterrupted run. Measured CPU and wall times go to `sim/s1/timing.json` only, so `params.json`, `truth.json`, `benchmark.json` and `run/*.json` reproduce byte for byte. Validation, the benchmark and the overall gate use only the candidate whose truth was confirmed (`final.active` in `truth.json`); a scenario without confirmed truth is not run and makes the overall result inconclusive. `sim/s1/superseded_v12/` keeps the v1.2 outputs (see its NOTE.md); `sim/s1/feasibility.json` is the 2026-11-15 record of the v1.0 generator's reachable gain (code in commit aac8055).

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
