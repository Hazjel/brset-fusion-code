# EDA: characteristics of the data, patient group `all`, target `DR_ICDR >= 2`

Written by `python -m brset_fusion.eda`; do not edit by hand. Aggregates only: no ids, file names, dates or ages of single persons.

## Small-cell rule

No number is hidden in this report. There are two steps instead:

1. **Categories are merged** until every cell stands for at least 10 patients: the count in the development data, each of its classes (referable and not referable), the count in the test split (column "All" minus column "Total") and column "All" itself.
2. **Every count is rounded to the nearest multiple of 5**, so that no small number can be worked out from a difference or a sum of other numbers. Each count is rounded on its own, so the rows can differ slightly from their total. Percentages are computed from the rounded counts.

Details of step 1:

- Age bands, ICDR grades and numbers of images per patient are merged with their neighbour (for example `< 50` and `50–64` become `< 65`). Other categories are merged with other small categories or with the smallest category.
- A merged label names what it holds, for example `male or inconsistent` or `inadequate (0 or 2)`. A merged row of more than 3 categories is shortened (`A or 3 other categories`). What every merged row holds is listed under "Contents of the merged categories".
- A table per image uses the same merged categories as the table per patient, and each of its cells comes from at least 10 patients.
- Column "All" uses the categories of column "Total", merged further where the test count is small.
- The splits `val_a` and `val_b` are written as one row `validation` when either has a small cell.
- **Total only.** When a table cannot be published with class columns (one class is too small, so that all of its categories would have to be merged), the table is tried once more without class columns: merging uses column "Total", the test count and column "All" only. Its class columns are written "–", with the note "not split by class because one class is too small".
- When that version fails as well (with all categories merged a cell is still below 10 patients, or one category is left after merging), the table is not published and one sentence replaces it.
- The top category of images per patient is always written open-ended (for example `≥ 2`), so the report does not say what the largest number of images per patient is.

Before this report was written, the command checked with interval arithmetic whether the published numbers, alone or together with the report of the other patient group, fit only one count from 1 to 9 (from the rows and their total, the test difference, or the difference between the groups); if they do, the report is not written.

Limitation: merging categories and rounding lower the chance that a small number can be worked out, but they are no absolute guarantee against every combination of the published numbers.

## Notes

- The numbers of the test split were read after the holdout was completed (holdout_lock.json: last attempt `completed`, 2026-11-22T14:29:53+00:00). They are descriptive only and were not used to choose a model, a threshold or any setting.
- Every table names its unit (`unit`: patient or image) and has two parts: `dev` = development data (train + val_a + val_b) and `all` = development data + test split. Part `dev` is counted from the development rows alone: its categories and counts do not depend on the rows of the test split. Only the row `test` of the per-split table and part `all` use rows of the test split.
- Small-cell rule, step 1: no number is hidden. Categories are merged until every cell stands for at least 10 patients: the development cell, each of its classes (referable and not referable), the test cell ("all" minus development) and the "all" cell. Age bands, ICDR grades and numbers of images are merged with their neighbour; other categories are merged with other small categories or with the smallest category. A merged label names what it holds (`male or inconsistent`, `inadequate (0 or 2)`); a merged row of more than 3 categories is shortened. `merged` lists what every merged row holds.
- Small-cell rule, step 2: every count is rounded to the nearest multiple of 5, each on its own (cells, column totals, number of patients, number of images, per-split rows), so that no small number can be worked out from a difference or a sum of other numbers. Rows can therefore differ slightly from their total. Percentages are computed from the rounded counts.
- Age, sex, ICDR and referable are counted per patient and per image with the same merged categories. In a table per image a cell is counted in patients: at least 10 patients own the images of that cell. `inconsistent` is a value per patient: in a table per image, a merged row that names it holds no image of that category.
- Total only: when a table cannot be published with class columns (one class is too small, so that all of its categories would have to be merged), the table is tried once more without class columns. Merging then uses the total cell, the test cell and the "all" cell only (at least 10 patients each). Its cells hold `n` only, and `note.classes` says "not split by class because one class is too small".
- Part `all` uses the categories of part `dev`, merged further where the test cell is small, so it can have fewer categories.
- When the total-only version fails as well (with all categories merged a cell is still below 10 patients, or one category is left after merging), the table (or part) is not published and `note` gives the reason. The top category of images per patient is always written open-ended (`≥ 2`), so the report does not say what the largest number of images is. `class_columns` = false means that one of the patient classes in the development data is below 10, so there are no class columns.
- Referable patient = a patient with at least one referable image. ICDR per patient = the highest grade among the images of that patient. A patient's age and sex = the value recorded on their images; images without a value are ignored, `missing` = no image records it, `inconsistent` = the images of that patient record different values (for age: different bands). Categories without members are not shown.
- Quality label "adequate" = a value in schema.quality_adequate (the definition of stage 4, stage4.quality_flags); any other value, a missing one included, counts as "inadequate".

## Table 1. Characteristics of the development data (train + val_a + val_b)

Cell content: count, rounded to a multiple of 5 (percent of the count of that column). Columns "Not referable" and "Referable" split column "Total". Column "All" = development data + test split. "–" = the table is not split by class, or the category is merged with another category in that column.

### Per patient (class of a patient: referable when any image is referable)

| Characteristic | Total | Not referable | Referable | All (with test) |
|---|---|---|---|---|
| **Number of patients** | 7245 | 6775 | 470 | 8525 |
| **Age (years)** (per patient) | | | | |
| < 50 | 1395 (19.3%) | 1350 (19.9%) | 45 (9.6%) | 1610 (18.9%) |
| 50–64 | 1440 (19.9%) | 1320 (19.5%) | 120 (25.5%) | 1700 (19.9%) |
| ≥ 65 | 1975 (27.3%) | 1820 (26.9%) | 160 (34.0%) | 2335 (27.4%) |
| missing or inconsistent | 2430 (33.5%) | 2285 (33.7%) | 150 (31.9%) | 2880 (33.8%) |
| **Sex** (per patient) | | | | |
| female | 4425 (61.1%) | 4205 (62.1%) | 215 (45.7%) | 5225 (61.3%) |
| male or inconsistent | 2820 (38.9%) | 2565 (37.9%) | 255 (54.3%) | 3300 (38.7%) |
| **Images per patient** (per patient) | | | | |
| 1 | 680 (9.4%) | 615 (9.1%) | 65 (13.8%) | 805 (9.4%) |
| ≥ 2 | 6565 (90.6%) | 6160 (90.9%) | 405 (86.2%) | 7720 (90.6%) |
| **Both eyes photographed** (per patient) | | | | |
| yes | 6555 (90.5%) | 6150 (90.8%) | 405 (86.2%) | 7710 (90.4%) |
| no | 690 (9.5%) | 625 (9.2%) | 65 (13.8%) | 815 (9.6%) |
| **Highest ICDR grade** (per patient) | | | | |
| 0 | 6705 (92.5%) | – | – | 7890 (92.6%) |
| 1 | 70 (1.0%) | – | – | 80 (0.9%) |
| 2 | 220 (3.0%) | – | – | 255 (3.0%) |
| 3 | 35 (0.5%) | – | – | 50 (0.6%) |
| 4 | 215 (3.0%) | – | – | 250 (2.9%) |

### Per image (class of an image: the ICDR grade of that image)

| Characteristic | Total | Not referable | Referable | All (with test) |
|---|---|---|---|---|
| **Number of images** | 13830 | 13040 | 790 | 16265 |
| **ICDR grade** (per image) | | | | |
| 0 | 12905 (93.3%) | – | – | 15185 (93.4%) |
| 1 | 140 (1.0%) | – | – | 160 (1.0%) |
| 2 | 380 (2.7%) | – | – | 450 (2.8%) |
| 3 | 60 (0.4%) | – | – | 80 (0.5%) |
| 4 | 345 (2.5%) | – | – | 395 (2.4%) |
| **Age (years)** (per image) | | | | |
| < 50 | 2700 (19.5%) | 2625 (20.1%) | 70 (8.9%) | 3115 (19.2%) |
| 50–64 | 2780 (20.1%) | 2570 (19.7%) | 205 (25.9%) | 3280 (20.2%) |
| ≥ 65 | 3745 (27.1%) | 3490 (26.8%) | 255 (32.3%) | 4425 (27.2%) |
| missing or inconsistent | 4610 (33.3%) | 4355 (33.4%) | 255 (32.3%) | 5445 (33.5%) |
| **Sex** (per image) | | | | |
| female | 8510 (61.5%) | 8160 (62.6%) | 350 (44.3%) | 10050 (61.8%) |
| male or inconsistent | 5320 (38.5%) | 4880 (37.4%) | 440 (55.7%) | 6215 (38.2%) |
| **Camera** (per image) | | | | |
| Canon CR | 8985 (65.0%) | 8490 (65.1%) | 495 (62.7%) | 10590 (65.1%) |
| NIKON NF5050 | 4845 (35.0%) | 4550 (34.9%) | 295 (37.3%) | 5675 (34.9%) |
| **Eye** (per image) | | | | |
| right | 6900 (49.9%) | 6500 (49.8%) | 395 (50.0%) | 8105 (49.8%) |
| left | 6930 (50.1%) | 6540 (50.2%) | 390 (49.4%) | 8165 (50.2%) |
| **Quality: focus** (per image) | | | | |
| inadequate (0 or 2) | 455 (3.3%) | 440 (3.4%) | 15 (1.9%) | 545 (3.4%) |
| 1 (adequate) | 13375 (96.7%) | 12605 (96.7%) | 770 (97.5%) | 15725 (96.7%) |
| **Quality: illumination** (per image) | | | | |
| *class columns: not split by class because one class is too small* | | | | |
| 1 (adequate) | 13760 (99.5%) | – | – | 16180 (99.5%) |
| 2 (inadequate) | 70 (0.5%) | – | – | 85 (0.5%) |
| **Quality: image_field** (per image) | | | | |
| 1 (adequate) | 12635 (91.4%) | 11900 (91.3%) | 735 (93.0%) | 14865 (91.4%) |
| 2 (inadequate) | 1195 (8.6%) | 1145 (8.8%) | 55 (7.0%) | 1400 (8.6%) |
| **Quality: artifacts** (per image) | | | | |
| *class columns: not split by class because one class is too small* | | | | |
| 1 (adequate) | 13785 (99.7%) | – | – | 16210 (99.7%) |
| 2 (inadequate) | 45 (0.3%) | – | – | 55 (0.3%) |
| **Quality: at least one inadequate label** (per image) | | | | |
| yes | 1685 (12.2%) | 1610 (12.3%) | 70 (8.9%) | 1990 (12.2%) |
| no | 12145 (87.8%) | 11430 (87.7%) | 715 (90.5%) | 14280 (87.8%) |
| **Missing data: diabetes_time** (per image) | | | | |
| missing | 12180 (88.1%) | 11755 (90.1%) | 425 (53.8%) | 14360 (88.3%) |
| recorded | 1650 (11.9%) | 1290 (9.9%) | 365 (46.2%) | 1905 (11.7%) |
| **Missing data: insulin_use** (per image) | | | | |
| missing | 12365 (89.4%) | 11920 (91.4%) | 445 (56.3%) | 14550 (89.5%) |
| recorded | 1465 (10.6%) | 1120 (8.6%) | 345 (43.7%) | 1715 (10.5%) |

### Contents of the merged categories

- age (per patient, development): `missing or inconsistent` = missing, inconsistent
- age (per patient, all): `missing or inconsistent` = missing, inconsistent
- sex (per patient, development): `male or inconsistent` = male, inconsistent
- sex (per patient, all): `male or inconsistent` = male, inconsistent
- images per patient (per patient, development): `≥ 2` = 2, 3 or more
- images per patient (per patient, all): `≥ 2` = 2, 3 or more
- age (per image, development): `missing or inconsistent` = missing, inconsistent
- age (per image, all): `missing or inconsistent` = missing, inconsistent
- sex (per image, development): `male or inconsistent` = male, inconsistent
- sex (per image, all): `male or inconsistent` = male, inconsistent
- quality: focus (per image, development): `inadequate (0 or 2)` = 0 (inadequate), 2 (inadequate)
- quality: focus (per image, all): `inadequate (0 or 2)` = 0 (inadequate), 2 (inadequate)

Missing data for age: the row "missing" under Age (or the merged row that holds it). Median age of the patients in the development data (from the ages recorded on the images of each patient): 61 years (rounded to whole years). The smallest and the largest age are not written, because each is the age of one person.

## Per split

The split is made per patient and stratified by the referable status of the patient, so the referable share should be nearly the same in every split. The numbers of the test split were read after the holdout was completed (holdout_lock.json: last attempt `completed`, 2026-11-22T14:29:53+00:00). They are descriptive only and were not used to choose a model, a threshold or any setting.

| Split | Images | Patients | Referable images | Referable patients |
|---|---|---|---|---|
| train | 11395 | 5965 | 645 (5.7%) | 390 (6.5%) |
| val_a | 1215 | 640 | 65 (5.3%) | 40 (6.2%) |
| val_b | 1225 | 640 | 75 (6.1%) | 40 (6.2%) |
| test | 2435 | 1280 | 135 (5.5%) | 85 (6.6%) |
