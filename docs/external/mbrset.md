# mBRSET as external validation data: access, licence, content, labels

Written on 2026-12-04 from public pages only. No mBRSET file was downloaded or opened. What the public pages do not say is marked **not known yet** and is seen only when the owner runs `--dry-run`.

The analysis protocol is in [`mbrset-protocol.md`](mbrset-protocol.md).

## Summary for the owner

- mBRSET v1.0 is on PhysioNet with **credentialed** access, under a licence and a DUA of the same kind as BRSET (PhysioNet Credentialed Health Data License 1.5.0 and Data Use Agreement 1.5.0).
- **A new DUA signature is needed.** A PhysioNet DUA is signed per project, so the DUA of BRSET does not cover mBRSET. The credentialed status and the CITI training "Data or Specimens Only Research" already used for BRSET stay valid as long as they have not expired. Steps: log in, open the mBRSET page, section Files, sign the DUA.
- Its labels use the **ICDR 0–4** scale, the same as `DR_ICDR` in BRSET. The referable target = `final_icdr` ≥ 2 can be used directly, without converting a scale.
- About **281 of the 5,164 images have no `final_icdr`** (empty). These are the cases that cannot be mapped; the protocol says how they are handled.

## Identity of the data set

| Item | Content | Source |
|---|---|---|
| Name | mBRSET, a Mobile Brazilian Retinal Dataset | [PhysioNet](https://physionet.org/content/mbrset/1.0/) |
| Version | 1.0, published 26 June 2024 (the only version) | PhysioNet |
| DOI of version 1.0 | [10.13026/qxpd-1y65](https://doi.org/10.13026/qxpd-1y65) | PhysioNet |
| DOI of the latest version | 10.13026/m10j-dj56 | PhysioNet |
| Citation of the data set | Nakayama LF, Zago Ribeiro L, Restrepo D, Santos Barboza N, Dias Fiterman R, Vieira Sousa ML, Pereira ADA, Regatieri C, Malerbi FK, Andrade R. mBRSET, a Mobile Brazilian Retinal Dataset (version 1.0). PhysioNet; 2024. RRID:SCR_007345 | PhysioNet |
| Data paper | Wu C, Restrepo D, Nakayama LF, et al. A portable retina fundus photos dataset for clinical, demographic, and diabetic retinopathy prediction. Sci Data. 2025;12:323. [doi:10.1038/s41597-025-04627-3](https://doi.org/10.1038/s41597-025-04627-3) | [PMC11846882](https://pmc.ncbi.nlm.nih.gov/articles/PMC11846882/) |
| Authors' code | [github.com/luisnakayama/mBRSET](https://github.com/luisnakayama/mBRSET) (MIT licence for the code; the README holds no label schema) | GitHub |
| Parent project | BRSET v1.0.0; the mBRSET page asks that BRSET be cited as well | PhysioNet |

## Access and licence

| Item | Content |
|---|---|
| Access policy | "Only credentialed users who sign the DUA can access the files." |
| Licence | PhysioNet Credentialed Health Data License 1.5.0 |
| DUA | PhysioNet Credentialed Health Data Use Agreement 1.5.0, signed for the mBRSET project itself |
| Training | CITI Data or Specimens Only Research |
| Ethics | IRB IPTAN, CAAE 64219922.3.0000.9667; written consent from all participants |

The consequence for this project: the data rules that apply to BRSET apply to mBRSET as well. Only the owner downloads and runs, the data stay outside the repository, only aggregates leave, and no row of the mBRSET labels may enter a brief, a log or a commit.

## Size and content

| Item | Content | Note |
|---|---|---|
| Images | 5,164 | PhysioNet and the paper |
| Patients | 1,291, all of them with diabetes | About 4 images per patient (5,164 / 1,291); the number per patient is not given |
| Eyes | left 2,584, right 2,580 | Table of the paper |
| Field of view | "macula-centered or optic disc-centered"; no column tells them apart | PhysioNet |
| Camera | Phelcom Eyer (handheld, based on a Samsung Galaxy S10 phone), 45°, with pharmacological mydriasis | Operated by trained non-medical staff |
| Place and time | Itabuna Diabetes Campaign, Itabuna, Bahia, Brazil, November 2022 | |
| Format | JPEG from the Eyer cloud, without preprocessing | PhysioNet says 1600 × 1600 px; the paper says the stored size varies (height 874–2,304, width 951–2,984 px) |
| Download size | **not known yet**: the section Files is visible only after login and signing the DUA | Rough estimate from the number and resolution of the images: a few GB |
| Label file | `labels_mbrset.csv` (comma-separated) | The name of the image folder and the pattern of the file names are **not known yet**; the CLI accepts `--image-dir` |

## Label columns

From the list of columns on the PhysioNet page and Table 2 of the paper. The CLI reads only the columns marked "read": four for the primary analysis, and three more (`final_edema`, `sex`, `age`) for the secondary analyses when the columns exist.

| Column | Content according to the documentation | Used |
|---|---|---|
| `patient` | patient id (integer) | read: the patient unit, bootstrap |
| `file` | image id / file name (string) | read: to find the image file |
| `final_icdr` | ICDR score: 0 no retinopathy, 1 mild NPDR, 2 moderate NPDR, 3 severe NPDR, 4 proliferative DR **and post-laser status** | read: reference label |
| `final_quality` | final quality rating, `yes` or `no` (`yes` = sufficient for clinical grading; 94.3% `yes`) | read: the policy "ungradable → refer" |
| `final_artifacts` | artifacts present (focus, illumination, dust), `yes` or `no` (82.7% `yes`) | not read |
| `final_edema` | macular oedema, `yes` or `no` (266 empty) | read: secondary analysis, the referable label that includes macular oedema |
| `sex` | 0 female, 1 male (65.1% female) | read: descriptive subgroup |
| `age` | age in years (mean 61.4) | read: descriptive subgroup, bands < 50, 50–64, ≥ 65 |
| `laterality` | `Left` / `Right` | not read |
| `dm_time`, `insulin`, `insulin_time`, `oraltreatment_dm`, `systemic_hypertension`, `insurance`, `educational_level`, `alcohol_consumption`, `smoking`, `obesity`, `vascular_disease`, `acute_myocardial_infarction`, `nephropathy`, `neuropathy`, `diabetic_foot` | clinical and demographic data of the patient | not read |

Distribution reported by the authors (per image, of 5,164):

| `final_icdr` | 0 | 1 | 2 | 3 | 4 | empty |
|---|---|---|---|---|---|---|
| Images | 3,750 | 272 | 568 | 82 | 212 | 281 |

- Referable by our target (`final_icdr` ≥ 2): 568 + 82 + 212 = 862 images, 17.6% of the 4,884 graded images.
- `final_quality`: `yes` 4,872, `no` 292, none empty (table of the paper). The text of the PhysioNet page says 4,833 images (94.3%) are of good quality; both sources say 94.3%, so one of the two counts is wrong. `final_edema`: `no` 4,472, `yes` 427, empty 266.
- The numbers in the text and in the table of the paper are not exactly the same (text: 3,759 without DR, 570 moderate, 4,885 graded; table: 3,750, 568, sum 4,884). The true numbers are known only from `--dry-run`.

## Who graded the labels

- Two ophthalmologists specialised in retina and vitreous graded all images by criteria fixed beforehand.
- When their DR grades differed, a third, senior specialist decided (adjudication).
- Agreement between the graders: weighted kappa 0.863 for ICDR and 0.618 for macular oedema.
- Definition of macular oedema: exudates or thickening within one disc diameter of the fovea.
- The labelling protocol referred to is the one of BRSET (Nakayama et al., [doi:10.31219/osf.io/puznm](https://doi.org/10.31219/osf.io/puznm)).

The difference from BRSET that matters for reading the results: BRSET was graded by one grader; mBRSET by two graders with adjudication. The research group is the same, so mBRSET is not a validation by a fully independent party.

## Risks to know before the run

1. **Images without a grade (about 281).** The public pages do not explain why. A plausible guess: the images could not be graded. If that guess is right, the metrics on the graded images are more optimistic than real use. That is why the protocol also reports the policy "ungradable → refer".
2. **The column `referable_dr`.** The table of the paper holds `referable_dr` (yes 997, no 4,167), which is not in the list of columns and is not defined. Its count is not that of `final_icdr` ≥ 2 (862), so its definition is another one, perhaps including macular oedema. We **do not use** that column. Our numbers cannot be compared directly with the authors' baseline. The secondary analysis uses our own written definition: `final_icdr` ≥ 2 or `final_edema` = yes.
3. **Grade 4 includes post-laser status.** An eye that was lasered and has no active neovascularisation is still grade 4. In BRSET the definition of grade 4 is similar (the same protocol), but its share can differ.
4. **A domain shift that is intended.** A handheld camera, images with artifacts more often (82.7%), two fields of view per eye, and nearly square images. The centre crop that cuts off the left and right edges of a photo in BRSET cuts off almost nothing in mBRSET, so the retina looks smaller in the input of the model.
5. **The value codes are not certain.** The documentation writes `yes`/`no` and `Yes`/`No`; the table writes the grades as `0.0`…`4.0`. The CLI normalises upper and lower case and `2.0` → `2`, and stops before the lock when there is any other value.
6. **The PhysioNet documentation says "labels_mbrset.csv"; the GitHub repository holds `dataframe_brsetmobile.csv`.** If the file name in the download differs, use `--labels`.

## Fallback: Messidor-2 and IDRiD

A summary only. There is no protocol or code for either yet.

| | Messidor-2 | IDRiD (part Disease Grading) |
|---|---|---|
| Page | [adcis.net/en/third-party/messidor2](https://www.adcis.net/en/third-party/messidor2/) | [IEEE DataPort](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid), doi:10.21227/H25W98 |
| Access | Fill in a form (purpose, institution, country); the personal download link is valid for 7 days | Open access; a free IEEE account is needed |
| Licence | Free for research and education; **copying, redistribution and commercial use are forbidden without permission**; "Kindly provided by the Messidor program partners" must be stated and the authors must be told about publications | Creative Commons Attribution 4.0 |
| Size | 874 examinations, 1,748 images (one macula image per eye); there is a table of image pairs | 516 images (413 training, 103 test), download of 203 MB |
| Camera | Topcon TRC NW6 non-mydriatic, 45° (part Extension) | Kowa VX-10α, 50° (from the data paper, not opened again in this session) |
| DR labels | **None in the official release.** Third-party grades: (a) adjudicated grades ICDR 0–4 + DME + gradability from Krause et al. 2018 on [Kaggle](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades); (b) a referable-DR reference standard from Abràmoff et al. The licence and the columns of both are **not verified** (the Kaggle page could not be read in this session) | DR grade 0–4 and DME risk 0–2 per image; the page does not say which scale standard (the challenge paper says the international scale; **not verified** in this session) |
| Mapping to ICDR ≥ 2 | Direct when the grades of Krause et al. (ICDR) are used; ungradable images need a rule as in mBRSET | Direct if the grades 0–4 are indeed ICDR |
| Patient unit | Exists through the pairs of images per examination (2 images) | **No patient id**: the analysis per patient and the F1 fusion cannot be evaluated |
| Note | French population, table-top camera: a domain shift different from mBRSET. Widely used, so there are comparisons in the literature | Small (103 test images; still small if all 516 are used), India, one camera |

Suggested order if mBRSET is not enough: Messidor-2 first (it has a patient unit and comparisons), IDRiD last.
