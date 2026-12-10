# EDA: characteristics of the data, patient group `diabetes`, target `DR_ICDR >= 2`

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

- The numbers of the test split were read after the holdout was completed (holdout_lock.json: last attempt `completed`, 2026-11-22T14:21:07+00:00). They are descriptive only and were not used to choose a model, a threshold or any setting.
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
| **Number of patients** | 1145 | 845 | 295 | 1345 |
| **Age (years)** (per patient) | | | | |
| < 50 or inconsistent | 250 (21.8%) | 210 (24.9%) | 40 (13.6%) | 295 (21.9%) |
| 50–64 | 330 (28.8%) | 215 (25.4%) | 115 (39.0%) | 380 (28.3%) |
| ≥ 65 | 565 (49.3%) | 425 (50.3%) | 145 (49.2%) | 670 (49.8%) |
| **Sex** (per patient) | | | | |
| female | 685 (59.8%) | 535 (63.3%) | 155 (52.5%) | 815 (60.6%) |
| male or inconsistent | 460 (40.2%) | 315 (37.3%) | 145 (49.2%) | 530 (39.4%) |
| **Images per patient** (per patient) | | | | |
| 1 | 100 (8.7%) | 60 (7.1%) | 40 (13.6%) | 115 (8.6%) |
| ≥ 2 | 1045 (91.3%) | 785 (92.9%) | 260 (88.1%) | 1230 (91.4%) |
| **Both eyes photographed** (per patient) | | | | |
| yes | 1045 (91.3%) | 785 (92.9%) | 260 (88.1%) | 1230 (91.4%) |
| no | 100 (8.7%) | 60 (7.1%) | 40 (13.6%) | 115 (8.6%) |
| **Highest ICDR grade** (per patient) | | | | |
| 0 | 805 (70.3%) | – | – | – |
| 1 | 45 (3.9%) | – | – | – |
| 2 | 140 (12.2%) | – | – | 160 (11.9%) |
| 3 | 30 (2.6%) | – | – | – |
| 4 | 130 (11.4%) | – | – | – |
| 0–1 | – | – | – | 995 (74.0%) |
| 3–4 | – | – | – | 185 (13.8%) |

### Per image (class of an image: the ICDR grade of that image)

| Characteristic | Total | Not referable | Referable | All (with test) |
|---|---|---|---|---|
| **Number of images** | 2190 | 1700 | 490 | 2580 |
| **ICDR grade** (per image) | | | | |
| 0 | 1610 (73.5%) | – | – | – |
| 1 | 85 (3.9%) | – | – | – |
| 2 | 245 (11.2%) | – | – | 290 (11.2%) |
| 3 | 45 (2.1%) | – | – | – |
| 4 | 200 (9.1%) | – | – | – |
| 0–1 | – | – | – | 1995 (77.3%) |
| 3–4 | – | – | – | 295 (11.4%) |
| **Age (years)** (per image) | | | | |
| < 50 or inconsistent | 490 (22.4%) | 425 (25.0%) | 65 (13.3%) | 575 (22.3%) |
| 50–64 | 625 (28.5%) | 430 (25.3%) | 195 (39.8%) | 725 (28.1%) |
| ≥ 65 | 1075 (49.1%) | 845 (49.7%) | 230 (46.9%) | 1275 (49.4%) |
| **Sex** (per image) | | | | |
| female | 1320 (60.3%) | 1070 (62.9%) | 250 (51.0%) | 1570 (60.9%) |
| male or inconsistent | 870 (39.7%) | 630 (37.1%) | 240 (49.0%) | 1010 (39.1%) |
| **Camera** (per image) | | | | |
| *class columns: not split by class because one class is too small* | | | | |
| *all (with test): not published: one category is left after merging* | | | | |
| Canon CR | 2145 (97.9%) | – | – | – |
| NIKON NF5050 | 40 (1.8%) | – | – | – |
| **Eye** (per image) | | | | |
| right | 1095 (50.0%) | 845 (49.7%) | 245 (50.0%) | 1290 (50.0%) |
| left | 1095 (50.0%) | 850 (50.0%) | 245 (50.0%) | 1290 (50.0%) |
| **Quality: focus** (per image) | | | | |
| *class columns: not split by class because one class is too small* | | | | |
| 1 (adequate) | 2115 (96.6%) | – | – | 2490 (96.5%) |
| 2 (inadequate) | 75 (3.4%) | – | – | – |
| inadequate (0 or 2) | – | – | – | 90 (3.5%) |
| **Quality: illumination** (per image) | | | | |
| *development data: not published: one category is left after merging* | | | | |
| *all (with test): not published: one category is left after merging* | | | | |
| **Quality: image_field** (per image) | | | | |
| *all (with test): not published: one category is left after merging* | | | | |
| 1 (adequate) | 2095 (95.7%) | 1620 (95.3%) | 475 (96.9%) | – |
| 2 (inadequate) | 95 (4.3%) | 80 (4.7%) | 15 (3.1%) | – |
| **Quality: artifacts** (per image) | | | | |
| *development data: not published: one category is left after merging* | | | | |
| *all (with test): not published: one category is left after merging* | | | | |
| **Quality: at least one inadequate label** (per image) | | | | |
| yes | 170 (7.8%) | 150 (8.8%) | 25 (5.1%) | 200 (7.8%) |
| no | 2015 (92.0%) | 1550 (91.2%) | 465 (94.9%) | 2380 (92.2%) |
| **Missing data: diabetes_time** (per image) | | | | |
| missing | 590 (26.9%) | 460 (27.1%) | 130 (26.5%) | 670 (26.0%) |
| recorded | 1600 (73.1%) | 1235 (72.6%) | 360 (73.5%) | 1905 (73.8%) |
| **Missing data: insulin_use** (per image) | | | | |
| missing | 750 (34.2%) | 600 (35.3%) | 150 (30.6%) | 865 (33.5%) |
| recorded | 1435 (65.5%) | 1095 (64.4%) | 340 (69.4%) | 1710 (66.3%) |

### Contents of the merged categories

- age (per patient, development): `< 50 or inconsistent` = < 50, inconsistent
- age (per patient, all): `< 50 or inconsistent` = < 50, inconsistent
- sex (per patient, development): `male or inconsistent` = male, inconsistent
- sex (per patient, all): `male or inconsistent` = male, inconsistent
- images per patient (per patient, development): `≥ 2` = 2, 3 or more
- images per patient (per patient, all): `≥ 2` = 2, 3 or more
- highest ICDR (per patient, all): `0–1` = 0, 1
- highest ICDR (per patient, all): `3–4` = 3, 4
- ICDR (per image, all): `0–1` = 0, 1
- ICDR (per image, all): `3–4` = 3, 4
- age (per image, development): `< 50 or inconsistent` = < 50, inconsistent
- age (per image, all): `< 50 or inconsistent` = < 50, inconsistent
- sex (per image, development): `male or inconsistent` = male, inconsistent
- sex (per image, all): `male or inconsistent` = male, inconsistent
- quality: focus (per image, all): `inadequate (0 or 2)` = 0 (inadequate), 2 (inadequate)

Missing data for age: the row "missing" under Age (or the merged row that holds it). Median age of the patients in the development data (from the ages recorded on the images of each patient): 64 years (rounded to whole years). The smallest and the largest age are not written, because each is the age of one person.

## Per split

The split is made per patient and stratified by the referable status of the patient, so the referable share should be nearly the same in every split. The numbers of the test split were read after the holdout was completed (holdout_lock.json: last attempt `completed`, 2026-11-22T14:21:07+00:00). They are descriptive only and were not used to choose a model, a threshold or any setting.

| Split | Images | Patients | Referable images | Referable patients |
|---|---|---|---|---|
| train | 1795 | 940 | 400 (22.3%) | 245 (26.1%) |
| val_a | 200 | 100 | 50 (25.0%) | 25 (25.0%) |
| val_b | 195 | 100 | 40 (20.5%) | 25 (25.0%) |
| test | 390 | 200 | 95 (24.4%) | 50 (25.0%) |
