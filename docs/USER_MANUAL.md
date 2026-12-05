# User manual: installation and use

This manual explains how to install the `brset-fusion` pipeline, configure it, run it in the order used in the study, and rebuild the tables of the paper. It is written for a reader of the paper. The project [`README.md`](../README.md) has more detail on every command; parts of it, and some report files and notebooks, are written in Indonesian.

Contents:

1. [What you can do without the data](#1-what-you-can-do-without-the-data)
2. [Requirements](#2-requirements)
3. [Installation](#3-installation)
4. [Data access and data rules](#4-data-access-and-data-rules)
5. [Configuration](#5-configuration)
6. [Running the pipeline](#6-running-the-pipeline)
7. [What each command writes](#7-what-each-command-writes)
8. [Reproducing the tables and figures of the paper](#8-reproducing-the-tables-and-figures-of-the-paper)
9. [Names used in the reports](#9-names-used-in-the-reports)
10. [Troubleshooting](#10-troubleshooting)

## 1. What you can do without the data

BRSET and mBRSET are under credentialed access and are not part of this repository. Without them you can still:

- install the package and run the test suite, which uses synthetic data only (section 3);
- read the aggregate reports of the study in `reports/<run>/` (`*.md` and `*.json`);
- recompute the corrected cross-validation intervals from those reports: `python -m brset_fusion.cv_intervals`;
- rebuild every table of the paper from those reports: `python paper/build.py` (section 8);
- redraw the descriptive figures and the method diagrams (section 8).

To fit or evaluate a model you need the data (section 4). Two commands can be run only once per report folder: the final evaluation on the test split and the external validation. In this repository both have already been run and their lock files are committed, so the software refuses to run them again here. To repeat the whole study you need a copy of the code without the committed `reports/` folders of the full runs, and your own data access.

The fitted models of the study are not part of the repository. They are fitted again by the commands below.

## 2. Requirements

- Python 3.12 or newer.
- An NVIDIA GPU with CUDA for embedding extraction and for the fine-tuned network. The study used one laptop with an RTX 3060 (6 GB). The frozen backbones run in 16-bit floating point on the GPU (peak memory about 1.2 GB at 392 pixels); fine-tuning the EfficientNet-B0 at 512 pixels with batch size 16 needs about 3.7 GB. On a CPU the backbones run in 32-bit floating point; this was not timed.
- The study was developed and run on Windows. The example paths below are Windows paths; use the paths of your own system. Run all commands from the repository root.
- For the manuscript PDF only: a LaTeX distribution with `pdflatex` and `bibtex`.

## 3. Installation

Install the CUDA build of PyTorch first, then the other pinned packages, then the package itself:

```sh
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
python -m pytest
```

The tests use synthetic data, download nothing and take about 10 to 20 minutes. A real run downloads the pre-trained weights once: DINOv2 through the `timm` library, RETFound-Green from its GitHub release (non-commercial research licence), and the ImageNet weights of EfficientNet-B0.

## 4. Data access and data rules

**Access.**

- BRSET version 1.0.2: <https://doi.org/10.13026/mysn-8b26>
- mBRSET version 1.0: <https://doi.org/10.13026/qxpd-1y65>

Both are distributed by PhysioNet under the PhysioNet Credentialed Health Data License 1.5.0. You need a credentialed PhysioNet account and the required training, and you must sign the data use agreement of each project separately. Download the data to a folder outside this repository.

**Rules built into the pipeline.** They follow from the licence and apply to anyone who runs the code.

- Data stay outside the repository. `.gitignore` blocks label files, images, checkpoints, embeddings, `runs/` and `config.local.yaml`.
- Only aggregates are written to `reports/`. Anything per image or per patient (the patient split, predictions, embeddings, checkpoints) is written to `runs/<run>/` or to the caches, which stay on your machine. The pipeline refuses to start if a local-only folder lies inside, contains or equals the reports folder.
- Small cells are protected. Model reports write `suppressed` for subgroup or split cells with fewer than 10 images or patients, and for a second cell when the first could be recovered by subtraction. The descriptive reports (`eda`) merge categories until every cell stands for at least 10 patients and then round every count to the nearest multiple of 5. The external validation report uses the same merge-and-round rule for its counts.
- The free-text `comorbidities` field and `nationality` are never used. Columns beyond the documented ones are listed by name only; their contents are not read.
- The one exception to "no images" is `figures/samples/`: a few example photographs exported by `python -m brset_fusion.samples`, from the training split only, reduced in size and re-encoded without metadata, and checked by the data holder before they are committed.
- Tests and development use synthetic data only (`tests/synth.py`).

Do not share `runs/`, the caches or anything from the data folders.

## 5. Configuration

Settings are merged in this order, later files overriding earlier ones:

1. `configs/default.yaml`: every default, including the split (70/15/15 by patient, seed 42), the column encodings and all analysis settings.
2. `--preset configs/<preset>.yaml`: the cohort and the output folders of one run.
3. `--config config.local.yaml`: your local paths. This file is not committed.

Create the local file from the example:

```sh
cp config.local.example.yaml config.local.yaml
```

Then edit the paths:

| Key | Meaning |
|---|---|
| `paths.labels_csv` | the BRSET label file (`label_brset.csv`) |
| `paths.image_dir` | the folder with the fundus photographs |
| `paths.image_ext` | the file extension of the images (`.jpg`) |
| `paths.cache_dir` | optional: a cache of resized images for the fine-tuned network. In the study it was set. If you set it for the final evaluation, keep it set for the external validation |
| `paths.embed_cache` | optional but recommended: one cache of frozen embeddings shared by all presets, outside the repository |
| `schema.allow_extra_columns` | `true` for BRSET v1.0.2, which has one column beyond the documented ones |
| `train.batch_size` | lower it to 8 if the GPU runs out of memory during fine-tuning |

Presets:

| Preset | Cohort | Report folder |
|---|---|---|
| `configs/fm_smoke.yaml` | about 200 patients with diabetes, error check only | none (stays in `runs/`) |
| `configs/fm_pilot.yaml` | 600 patients with diabetes, pipeline check | `reports/diabetes_icdr2_fm_pilot/` |
| `configs/fm_diabetes_full.yaml` | all patients with diabetes: the main analysis | `reports/diabetes_icdr2_fm_full/` |
| `configs/fm_all_full.yaml` | all patients: the second analysis | `reports/all_icdr2_fm_full/` |

Each preset has its own run folder (`runs/<run>/`) and its own patient split.

## 6. Running the pipeline

Below, `<P>` stands for `--config config.local.yaml --preset configs/<preset>.yaml`. Run the smoke preset first to find errors, then the two full presets. The order is the order of the study; a step needs the steps above it unless stated otherwise.

**Step 1. Schema check.** Checks the columns and value encodings of the label file and decodes every image once. It prints and writes aggregate facts only. If it fails, the message names the column and the unmapped values; fix the encodings in the `schema:` block of `config.local.yaml` and run it again.

```sh
python -m brset_fusion.run <P> --stage schema
```

**Step 2. Patient split.** Splits the patients 70/15/15 into training, validation and test parts, stratified on the patient-level target, and splits the validation part into `val_a` and `val_b`.

```sh
python -m brset_fusion.run <P> --stage split
```

**Step 3. Embeddings and backbone comparison.** Embeds the training and validation images with the three frozen backbones and compares them by 5-fold cross-validation grouped by patient. Test-split rows, images and embeddings are not read. `--stage embed` extracts the embeddings only.

```sh
python -m brset_fusion.probe <P>
```

Do not run `python -m brset_fusion.probe <P> --stage holdout` for the two full presets. It reads the test split, and the final evaluation of step 6 then refuses to run in that folder.

**Step 4. Image-quality labels and fusion ("stage 4").** Compares the quality variants and the fusion variants on the cached DINOv2-B embeddings, by the same folds, and writes the list of models for the final evaluation.

```sh
python -m brset_fusion.stage4 <P>
```

**Step 5. Further analyses on the development data.** None of them reads the test split.

```sh
python -m brset_fusion.preproc <P>     # crop, squash or pad as the input of DINOv2-B; needed by step 6
python -m brset_fusion.k3 <P>          # effect of an image-level split and of a diabetes-status input
python -m brset_fusion.cnn_cv --config config.local.yaml --preset configs/fm_diabetes_full.yaml   # fine-tuned EfficientNet-B0, 5-fold CV, diabetes cohort only
```

`cnn_cv` saves every finished fold; if it is interrupted, run the same command again and it continues. Do not change settings in the middle of a run.

**Step 6. Final evaluation on the test split, with a lock.** Run it once per cohort, after steps 4 and 5, with nothing changed since. The command first fits all models and thresholds on the development data and stores them in a snapshot. It then writes `holdout_lock.json` with hashes of the inputs, the model list, the hyperparameters and the thresholds. Only after that does it read the test rows. **A second run is refused.**

```sh
python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_diabetes_full.yaml
python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_all_full.yaml
```

If a run fails after the lock was written, the plain command is refused. `--resume-after-failure` finishes the run with the stored snapshot as a further attempt, which the lock and the report list. Do not delete `runs/<run>/holdout/`; the external validation needs it.

**Step 7. Analyses after the final evaluation.**

```sh
python -m brset_fusion.preproc_ablation <P>   # post hoc: five inputs for DINOv2-B, cross-validation only
python -m brset_fusion.eda <P>                # descriptive statistics; refuses to run before the lock is completed
```

**Step 8. External validation on mBRSET, with a lock.** Applies the locked models of the diabetes cohort, unchanged, to mBRSET. Run it on the machine of step 6, with the same `config.local.yaml`, and with `runs/diabetes_icdr2_fm_full/holdout/`, the BRSET data and the embedding cache still in place. The analysis plan is [`docs/external/mbrset-protocol.md`](external/mbrset-protocol.md); the command writes the hash of that file into its lock, so do not edit it between the dry run and the run.

```sh
# Dry run: prints column names, distinct label values and rounded counts. Writes nothing; can be repeated.
python -m brset_fusion.external --config config.local.yaml --preset configs/fm_diabetes_full.yaml --dataset mbrset --data-dir C:/data/mbrset/<folder> --dry-run

# The run, once. A second run is refused.
python -m brset_fusion.external --config config.local.yaml --preset configs/fm_diabetes_full.yaml --dataset mbrset --data-dir C:/data/mbrset/<folder>
```

`--data-dir` is the folder that holds `labels_mbrset.csv` and the image folder. Use `--labels <file>` or `--image-dir <folder>` if they have other names. Before any mBRSET label is read, the command checks that the lock of step 6 is completed, that the stored models have the recorded hashes and that they reproduce their stored `val_b` probabilities. After a failure, `--resume-after-failure` scores again with the same label file, protocol and models.

**Step 9. Audit of the test split and corrected intervals.**

```sh
python -m brset_fusion.split_audit <P>    # compares the split of this run with the split of the earlier project phase
python -m brset_fusion.cv_intervals       # needs no data: reads reports/*_fm_full/*.json
```

`split_audit` is specific to the history of this project. It reads the split file of the earlier phase from the run folder of that phase under `runs/`, or from `--phase1-split FILE`; `--runs-root` names another folder that holds the run folders. If that file is gone, it makes the earlier split again from the label file and says so in its report. `cv_intervals` puts the bootstrap interval of the stage reports next to the corrected resampled t-interval for every paired cross-validated difference.

**Step 10. Figures.**

```sh
python -m brset_fusion.eda_figures --lang en   # descriptive charts with English text, from the aggregate reports
python -m brset_fusion.diagrams                # method diagrams (drawn; no patient photograph)
```

**Commands that are not part of the paper's analysis.** `python -m brset_fusion.run --config config.local.yaml` without `--preset` (stages `train` and `eval`) is the pipeline of the earlier project phase, which fused images with clinical metadata; the paper describes that phase under "Study history". `python -m brset_fusion.sim_s1` is a simulation on synthetic data for an analysis plan that was archived. Both are documented in the README.

## 7. What each command writes

`<run>` is `diabetes_icdr2_fm_full` or `all_icdr2_fm_full` for the two full presets. Files under `reports/` hold aggregates and hashes only. Files under `runs/` and in the caches are per image or per patient and stay local.

| Command | Aggregate output (`reports/<run>/`) | Local-only output |
|---|---|---|
| `run --stage schema` | `schema_report.json` | `runs/<run>/unreadable_images.txt` |
| `run --stage split` | – | `runs/<run>/split.csv` |
| `probe` | `fm_cv.json`, `fm_cv.md`, `fm_selection.json` | embeddings in `paths.embed_cache` (or `runs/<run>/embeddings/`) |
| `stage4` | `stage4_cv.json`, `stage4_cv.md`, `stage4_selection.json` | – |
| `preproc` | `preproc_cv.json`, `preproc_cv.md`, `preproc_selection.json` | embeddings of the two extra inputs |
| `k3` | `k3_cv.json`, `k3_cv.md` | – |
| `cnn_cv` | `cnn_cv.json`, `cnn_cv.md` | `runs/<run>/cnn_cv/` (fold results and checkpoints) |
| `holdout` | `holdout_lock.json`, `final_holdout.json`, `final_holdout.md`, `roc.png`, `calibration.png` | `runs/<run>/holdout/` (model snapshot `frozen.joblib`, checkpoints, `predictions.csv`) |
| `preproc_ablation` | `preproc_ablation.json`, `preproc_ablation.md` | embeddings of the extra inputs |
| `eda` | `eda.json`, `eda.md` | – |
| `external --dataset mbrset` | `external_mbrset_lock.json`, `external_mbrset.json`, `external_mbrset.md` | `runs/<run>/external_mbrset/` (embeddings, `predictions.csv`) |
| `split_audit` | `split_audit.json`, `split_audit.md` | – |
| `cv_intervals` | `cv_intervals.json`, `cv_intervals.md` | – |
| `eda_figures` | `figures/eda/*.png` and `*.pdf` (not in `reports/`) | – |
| `diagrams` | `figures/diagrams/*.png`, `*.pdf`, `*.svg` | – |
| `python paper/build.py` | `paper/latex/tables/*.tex` | – |

Every report states the cohort, the counts it used and the settings. The lock files record the attempt, the time, the git commit and the hashes; commit them together with the reports.

## 8. Reproducing the tables and figures of the paper

The tables of the paper are generated, not typed. `paper/build.py` reads the committed aggregate reports (`reports/*/*.json`) and the literature files in `docs/literature/`, and writes one LaTeX file per table. No data access is needed.

```sh
python paper/build.py               # rewrites paper/latex/tables/*.tex
python paper/build.py --wordcount   # words per section of the manuscript
python -m pytest tests/test_paper_numbers.py
```

The test checks that the committed tables equal what `build.py` builds from the reports, and that every number in the text of `paper/latex/main.tex` has a row in `paper/NUMBERS.md`, which names the report file and key each number comes from. Values taken from other papers are constants in `build.py`, each with its source.

To compile the manuscript (Windows, MiKTeX):

```sh
powershell -ExecutionPolicy Bypass -File paper\latex\build.ps1
```

`python paper/latex/make_overleaf_zip.py` makes a zip of the manuscript sources for Overleaf, in a new temporary folder (or `--out <folder>` outside the repository).

Figures:

- ROC and calibration plots: `reports/<run>/roc.png` and `calibration.png`, written by `holdout`.
- Descriptive charts: `figures/eda/en_*.png` and `.pdf`, drawn by `python -m brset_fusion.eda_figures --lang en` from `eda.json` and `docs/literature/eda_literature.json`.
- Method diagrams: `figures/diagrams/`, drawn by `python -m brset_fusion.diagrams`.
- Example photographs: `figures/samples/` (section 4).

To reproduce the numbers themselves from the data, run section 6 in a copy of the code without the committed full-run reports, then `python paper/build.py`. Results can differ slightly between machines and library versions; the cross-validation folds, the split and the bootstrap use fixed seeds.

## 9. Names used in the reports

| Name | Meaning |
|---|---|
| Referable DR | ICDR grade 2 or higher; a patient is referable when any image is |
| Diabetes cohort / all patients | the main analysis and the second analysis |
| train, `val_a`, `val_b`, test | the patient split; `val_a` is used for early stopping, `val_b` for decision thresholds, test only in the final evaluation |
| Development data | train + `val_a` + `val_b`; all cross-validation uses these only |
| Holdout | the final evaluation on the test split |
| K1, K2, K3, K4 | internal codes of the four study questions: image-quality labels, fusion of a patient's images, evaluation choices, sufficiency of a frozen model |
| Q0 | DINOv2-B embedding with logistic regression, per image (final image model) |
| Q1, Q2, Q3 | quality flags as inputs; lower training weight for inadequate images; training on adequate images only |
| S3 | the probe with the settings of step 3, as a reference row |
| F0, F1 | patient score = maximum, or mean (final patient model), of the image probabilities |
| F2, F3 | regression on per-eye embeddings; attention pooling |
| M0, M1, M2 | embedding only; plus age and sex; plus diabetes status. M1', M2': the same without missing-value indicators |
| P, I | folds by patient; folds by image |
| crop, squash, pad | centre crop (used); whole photograph resized to a square; whole photograph padded to a square |
| CNN, F1-CNN | the fine-tuned EfficientNet-B0 per image, and the mean of its probabilities per patient |

Indonesian words that appear in some reports: `kosong` = missing, `tidak konsisten` = inconsistent, `semua` = all, `validasi` = validation, `laki-laki` = male, `perempuan` = female, `kurang` = inadequate.

## 10. Troubleshooting

- **`ModuleNotFoundError: brset_fusion`.** Run `pip install -e .`, or prefix the command with `PYTHONPATH=src`.
- **The schema stage fails.** Read the message: it names the column and the unmapped values. Map a renamed header with `schema.rename` and fix value encodings in the `schema:` block of `config.local.yaml`.
- **"paths ... must not overlap paths.reports_dir".** Move the run folder, the caches or the image folder so that none lies inside the reports folder.
- **A stage stops and asks for `--stage embed`.** A development image has no cached embedding for the current settings. Run `python -m brset_fusion.probe <P> --stage embed`.
- **A later stage refuses to run because a selection file does not match.** A setting, the split or the development data changed after an earlier stage. Run that earlier stage again. The settings covered by the hashes are listed in the README.
- **CUDA out of memory.** For the fine-tuned network set `train.batch_size: 8`; for embedding extraction set `fm.batch_size: 16`. Close other programs that use the GPU.
- **`holdout` or `external` says that a run was already completed.** This is intended. Each may be run once per report folder.
- **Extraction is very slow.** The first pass over the photographs reads them from disk; another program on the GPU can slow extraction about tenfold.
