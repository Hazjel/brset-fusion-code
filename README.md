# brset-fusion

Does clinical metadata improve image-level classification of referable diabetic retinopathy from fundus photos? Experiments on BRSET v1.0.2.

Results so far (aggregate CV reports only): [`notebooks/fm_results.ipynb`](notebooks/fm_results.ipynb); project status: [`docs/STATUS.md`](docs/STATUS.md).

Status: restarted on 2026-11-17. Earlier work (phase-2 SAP, literature review, S1 simulation outputs, first full-run reports) is archived in branch and tag `arsip-2026-11-17`.

## Isi repositori

Mulai baca dari [`docs/STATUS.md`](docs/STATUS.md) (progres dan langkah berikutnya), lalu [`notebooks/fm_results.ipynb`](notebooks/fm_results.ipynb) (hasil).

| Folder / file | Isi |
|---|---|
| [`docs/STATUS.md`](docs/STATUS.md) | Ringkasan progres, lokasi semua bagian, urutan run berikutnya |
| [`docs/literature/`](docs/literature/) | Literature review BRSET 2023–2026: laporan, tabel bahasa Indonesia, 90 studi (CSV), studi yang dikeluarkan, search log |
| [`notebooks/`](notebooks/) | Penyajian hasil (tabel dan grafik), hanya membaca laporan agregat di `reports/` |
| [`reports/`](reports/) | Hasil agregat per run (AUROC/AUPRC per fold, perbandingan berpasangan, backbone terpilih, ringkasan kolom data) |
| [`figures/samples/`](figures/samples/) | Contoh foto fundus BRSET, satu per derajat ICDR 0–4, tanpa identitas (diperkecil, tanpa metadata, diperiksa pemilik data); satu-satunya pengecualian dari aturan data, lihat "Data rules" |
| [`src/brset_fusion/`](src/brset_fusion/) | Kode pipeline: data dan split per pasien, ekstraksi embedding foundation model, probe regresi logistik, evaluasi |
| [`configs/`](configs/) | Pengaturan run: `default.yaml` dan preset smoke, pilot, data penuh pasien diabetes, data penuh semua pasien, replikasi Araújo & Navaux 2026 |
| [`third_party/sbac-pad2025/`](third_party/sbac-pad2025/) | Skrip training Araújo & Navaux 2026, disalin tanpa perubahan (MIT), untuk replikasi; lihat "Replication: Araújo & Navaux 2026" |
| [`tests/`](tests/) | Test dengan data sintetis (`python -m pytest`); data BRSET asli tidak pernah dipakai di test |
| `requirements.txt`, `pyproject.toml`, `config.local.example.yaml` | Setup environment dan contoh config lokal |
| [`LICENSE`](LICENSE) | Lisensi kode (MIT). Data BRSET tidak termasuk dan tetap di bawah lisensi PhysioNet |

Tidak ada di repo (dijaga `.gitignore` dan test): data BRSET, `config.local.yaml`, `runs/` (data per gambar), cache embedding, dan PDF paper.

Data notes for v1.0.2: three headers differ from the documented names and are mapped in `configs/default.yaml`; the extra `quality` column is listed by name only; decimal-comma values in `diabetes_time` are parsed, and 3 non-numeric values are treated as missing.

## Data rules

BRSET is released under the PhysioNet Credentialed Health Data License 1.5.0.

- The data lives outside this repo (`C:\data\brset\`). Only the credentialed owner downloads it and runs the pipeline on it.
- Nothing row-level leaves the machine. The repo gets aggregate outputs only: `reports/<run>/metrics.json`, `results.md`, `roc.png`, `calibration.png`, `subgroups.png`, `schema_report.json`.
- One exception: `figures/samples/` holds a few example fundus photos (by default one per ICDR grade), so readers can see what the data looks like, as published BRSET papers do. Only the owner creates them, with `python -m brset_fusion.samples --config config.local.yaml --preset configs/<preset>.yaml` (after `--stage split` of that preset). Conditions: train split only; at most one image per patient; by default only images whose four quality labels (focus, illumination, image_field, artifacts) are adequate (if a grade has no such image, the CLI says so and falls back to any train image of that grade); resized to 768 px on the long side and re-encoded from pixels, so no EXIF or other file metadata remains; file names and the generated `figures/samples/README.md` carry the ICDR grade only. The sample → image_id mapping stays in `runs/<run>/samples_map.txt`. The owner opens every image before `git add` and commits none that shows burned-in text or anything else that could identify a person. `.gitignore` allows `figures/samples/*.png` and no other image.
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
python -m pytest            # synthetic data, CPU, about 5 minutes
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
- Test split (fourth command): refuses to run when `fm_selection.json` is missing, or was made with a different config, split or development data; this is checked on the train and validation rows before the test rows are loaded. It then validates the test rows, checks the test split's counts and classes, embeds the test images, fits on train, takes the threshold on `val_b` and evaluates once on test. `fm_holdout.md` gives the selected backbone as the primary result. The other backbones and the EfficientNet-B0 baseline are secondary rows, labelled as not used for selection. Do not use them to choose a model.
- The config keys covered by the hash are the cohort, target threshold, `subset_patients`, `split`, `fm.backbones`, `fm.image_size`, `fm.Cs`, `fm.n_folds`, `fm.inner_folds`, `eval.n_bootstrap` and `eval.bootstrap_seed`. If one of them changes after the selection, run the third command again first. The same holds when the train or validation rows or their labels change (for example through a `schema` setting or a new label file), when `paths.image_dir` or `paths.image_ext` changes, or when the device changes between GPU (fp16) and CPU (fp32). Output folders, the cache location, batch size and workers can change freely.
- Optional EfficientNet-B0 baseline on the same split (one seed, 512 px): run `python -m brset_fusion.run --config config.local.yaml --preset configs/<preset>.yaml --stage train` before the fourth command.
- `--stage embed` only extracts the train and validation embeddings. The `extraction (s)` column of a report is the time for the images extracted in that run; use the pilot's value to estimate the full runs.

The smoke and pilot results only check the pipeline (the pilot can also show a backbone that lags far behind); they are not results to claim. The full diabetes run is the result for the primary cohort.

Send back only `reports/diabetes_icdr2_fm_pilot/`, `reports/diabetes_icdr2_fm_full/` and `reports/all_icdr2_fm_full/` (each holds `fm_cv.*`, `fm_selection.json`, `fm_holdout.*`, `schema_report.json`). Do not send `runs/` or the embedding cache.

## Replication: Araújo & Navaux 2026

Before our own method is compared with it, the paper we challenge is reproduced: Araújo & Navaux 2026, SBCAS ([doi:10.5753/sbcas_estendido.2026.21203](https://doi.org/10.5753/sbcas_estendido.2026.21203)), MobileNet, experiment 2, referable DR in the BRSET diabetes patients (2,579 images / 1,252 patients / 550 positive, 70/30 patient split, 10 runs of 200 epochs; published mean AUC 0.9229 ± 0.0075 in `experiment_2/results.csv` of the authors' repository).

By the owner's decision the first stage is one run that stops after epoch 100 (`replicate.stop_epoch: 100`, `replicate.n_runs: 1`). The target is then the authors' own value at the same epoch, read from their 10 public MobileNet logs: `val_AUC` 0.9226 ± 0.0083 after epoch 100 (log row index 99, where the `epoch` column, which counts from 0, reads 99; [`experiment_2_mobilenet_val_auc.json`](third_party/sbac-pad2025/experiment_2_mobilenet_val_auc.json)). Pass rule, to be confirmed by the supervisor: our mean AUC over all runs lies within ± 0.02 of that value (0.9026–0.9426). With `replicate.stop_epoch: null` a run trains all 200 epochs and is compared with 0.9229.

Training is done by the authors' own script, vendored unmodified in [`third_party/sbac-pad2025/`](third_party/sbac-pad2025/UPSTREAM.md) (commit `8597843`, MIT) and started as a subprocess: TensorFlow/Keras MobileNet with ImageNet weights, 299 px, raw 0–255 input, Adam (lr 0.01, epsilon 0.1), `--epochs 200`, batch 576, CPU. Where the code and the paper text differ, the code is followed; every difference is listed in the report. `src/brset_fusion/replicate/araujo_shim.py` holds the changes needed to run the script here and documents them. The main one restores TF 2.13's handling of `layer.trainable = True`, without which Keras 3 silently trains only the last layer (1,025 of 3,208,001 weights). The stop after epoch 100 is also the shim's: a callback sets `model.stop_training`, while the script still gets `--epochs 200`, so the learning-rate schedule (decay = lr/200) is that of the full run.

Needs `tensorflow==2.21.0` (`pip install -r requirements.txt`). Run from the repo root, in this order:

```sh
# 1. Counts per candidate definition of "referable" (aggregates only). Compare with 2,579 / 1,252 / 550,
#    then write the chosen name to replicate.label in configs/replicate_araujo.yaml.
python -m brset_fusion.replicate.araujo labels --config config.local.yaml

# 2. Bug check: 200 patients, 1 run, stopped after 2 epochs, a few minutes. Not a result.
python -m brset_fusion.replicate.araujo tfrecords --config config.local.yaml --preset configs/replicate_araujo_smoke.yaml
python -m brset_fusion.replicate.araujo train     --config config.local.yaml --preset configs/replicate_araujo_smoke.yaml
python -m brset_fusion.replicate.araujo aggregate --config config.local.yaml --preset configs/replicate_araujo_smoke.yaml

# 3. One run on the whole cohort (100 epochs), then the report.
python -m brset_fusion.replicate.araujo tfrecords --config config.local.yaml --runs 1
python -m brset_fusion.replicate.araujo train     --config config.local.yaml --runs 1
python -m brset_fusion.replicate.araujo aggregate --config config.local.yaml
```

More repetitions later: run `tfrecords` and `train` with `--runs 2 3` (finished runs are skipped), set `replicate.n_runs` to the number planned, and run `aggregate` again.

- `labels` prints images, patients and positives of the diabetes cohort for `icdr2` (`DR_ICDR >= 2`), `sdrg2` (`DR_SDRG >= 2`), `dr_flag` (`diabetic_retinopathy == 1`) and `icdr2_or_edema`, and saves them to `reports/araujo_replication/araujo_labels.json`. The later stages refuse to start until `replicate.label` is set.
- `tfrecords` makes one fixed 70/30 patient split (stratified on the patient's maximum label, `replicate.split_seed: 42`) and uses it for every run, as the authors did: their 10 runs read one TFRecord set, with 775 test images (165 positive) in every log. The run id only numbers the repetition; runs differ in training randomness alone, and the authors' script sets no random seed. `replicate.split_seed: null` gives a new split per run (seed = run id) instead; the two kinds of run cannot be mixed in one report. The stage writes `runs/araujo_replication/run_NN/tfrec/{train,test}-<n>.tfrec` with the keys `imagem` (JPEG: centre crop to a square, resize to 299 px) and `retinopatia`.
- `train` runs the vendored script once per run with experiment 2's arguments and stops it after `replicate.stop_epoch` epochs. Expect roughly 3 hours for the 100 epochs on the i7-12700H (about 100 s per epoch, extrapolated from a synthetic run at batch 32; batch 576 was not measured) and up to about 20 GB of memory, as the authors measured. If a run fails, for example out of memory, everything stops: report it and do not lower `replicate.batch_size`.
- `aggregate` writes `reports/araujo_replication/araujo_replication.json` and `.md`: AUC per run, mean ± SD, 95% CI of the mean, pass/fail, the counts, the split used (fixed, with its seed) and all differences between code and paper. The compared number is the Keras `val_AUC` of the epoch where training stops (the metric the authors' `results.csv` averages), against the authors' value at the same epoch; the sklearn AUC of the same model is reported next to it. A run whose log does not hold exactly `stop_epoch` epochs is refused.
  - Pass/fail is given only for the replication protocol: cohort `diabetes`, `test_fraction` 0.30, no patient subset and experiment 2's arguments. Anything else, for example a `cohort: all` left in `config.local.yaml`, is reported as "not a result", and the `reason` field names each difference.
  - The report starts with the cohort counts next to the paper's 2,579 / 1,252 / 550 (`counts_match`). If they differ, the pass/fail stays as computed, but `validity` reads "unvalidated: cohort/label counts differ from the paper" and the first line of the report says so. A short reason in `replicate.count_mismatch_note` is printed there and turns the mark into "counts differ, justified: <reason>"; the two sets of numbers are shown either way.
  - The runs table gives the split that was obtained: images, patients and positives per side, with their percentages.

Send back only `reports/araujo_replication/`. The split, TFRecords, checkpoints and ROC points stay in `runs/`.

This 70/30 split exists for the replication only. Its results are never used to select or tune our own models, which keep the 70/15/15 split and the holdout protocol above. The direct comparison (this recipe against our method on the 70/15/15 split) is a separate step.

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

Layout: `src/brset_fusion/{config,data,split,models,train,evaluate,report,run}.py`, frozen-embedding probes in `embed.py` and `probe.py`, the replication in `replicate/araujo.py` and `replicate/araujo_shim.py` (upstream script in `third_party/sbac-pad2025/`), `configs/{default,fm_smoke,fm_pilot,fm_diabetes_full,fm_all_full,replicate_araujo,replicate_araujo_smoke}.yaml`, `tests/`.
