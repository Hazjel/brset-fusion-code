# Literature review: clinical metadata and fundus images for referable diabetic retinopathy

Version 1.0, 2026-11-17. Research material for the PI, not paper text. Bibliography: [`literature-review.bib`](literature-review.bib) (keys in the form `[@key]`; every key carries the year).

**How to read this document.**

- **Theory / Trends.** Every subsection is labelled. *Theory* covers definitions, grading scales, disease and risk-factor background, the fusion taxonomy and the origin of methods, statistical theory and reporting-guideline principles; it may cite older, original or authoritative sources. *Trends* covers what recent studies report, current performance and the state of the art; it cites only work published or posted in 2021–2026. The section-4 table and section 6 follow the Trends rule.
- **Evidence / Inference / Uncertainty.** Unmarked sentences report what a source says. **[Inference]** marks the writer's own reading or conclusion. **[Uncertain]** marks something that could not be settled from what was read.
- **Read status.** Each reference in the list at the end says whether the writer read the full text, the abstract only, or could not access it. A claim drawn from an abstract says so in the text ("abstract"). "Full text" means the full text was opened and the sections used here were read; it does not mean every supplement was read.
- **Numbers** are copied from the source with the table, figure or section where they appear. Percentages and AUROCs keep the source's own precision and format (some sources report AUROC as a percentage).

---

## 0. Ringkasan (untuk PI)

### 0.1 Celah yang diisi studi ini (Trends)

- Hampir semua studi yang menggabungkan foto fundus dengan metadata klinis untuk DR melaporkan kenaikan performa, tetapi besarnya sangat bervariasi: dari sekitar nol sampai +0,09 balanced accuracy [@raghu2025insight; @hsu2021deep; @chanda2026interpretable; @nderitu2024predicting; @dai2024deep]. Tidak satu pun studi yang ditemukan menetapkan margin ekuivalensi atau non-inferioritas sebelum menguji gain fusi.
- Pada BRSET, empat preprint fusi sudah ada [@raghu2025insight; @chanda2026interpretable; @restrepo2024dfdm; @samanta2025beyond]. Hanya dua yang menyatakan split per pasien [@chanda2026interpretable; @samanta2025beyond], dan tidak satu pun melaporkan interval kepercayaan untuk selisih fusi vs image-only.
- **[Inferensi]** Tiga dari empat preprint BRSET memakai input yang terkait langsung dengan label: status diabetes yang dikoreksi memakai label DR [@raghu2025insight], label okular lain dari grader yang sama sebagai "metadata" [@restrepo2024dfdm], dan teks sintetis yang dibuat dari label penyakit [@samanta2025beyond]. Gain yang dilaporkan karenanya tidak bisa dibaca sebagai nilai tambah metadata klinis rutin.
- Missingness di BRSET bersifat struktural: durasi diabetes dan penggunaan insulin hanya dicatat untuk pasien diabetes [@nakayama2024brset], dan literatur metodologi menunjukkan bahwa indikator missing bisa merugikan bila missingness bergantung pada outcome [@sisk2023imputation].
- Studi prognosis berskala besar dengan CI menunjukkan pola yang sama dengan fase 1 kita: model gambar membawa hampir seluruh sinyal, dan penambahan metadata memberi kenaikan kecil yang CI-nya tumpang tindih [@dai2024deep; @nderitu2024predicting; @bora2021predicting].
- Tidak ditemukan studi fusi DR yang memakai kontrol negatif (misalnya metadata yang dipermutasi, model missingness saja, atau rekalibrasi logit gambar) untuk memisahkan efek metadata dari efek rekalibrasi atau kebocoran.
- **[Inferensi]** Celah yang diisi: uji pra-spesifikasi dengan margin δ, ketidakpastian yang dinyatakan, split per pasien, empat field klinis rutin saja (tanpa label turunan), tiga desain fusi termasuk FiLM, dan kontrol. Hasil nol atau negatif tetap bisa diterbitkan; TMLR tidak mensyaratkan kebaruan (lihat SAP bagian 1).

### 0.2 Daftar bacaan prioritas (10 paper, baca penuh; Theory dan Trends, label per item)

1. Chanda et al. 2026 [@chanda2026interpretable] (Trends): studi fusi BRSET paling dekat dengan kita; split per pasien, lima seed, dan gain fusi keseluruhan hampir nol.
2. Raghu et al. 2025, InSight [@raghu2025insight] (Trends): klaim gain terbesar di BRSET; perhatikan koreksi status diabetes memakai label DR dan model metadata-only yang mengalahkan model gambar.
3. Restrepo et al. 2024, DF-DM [@restrepo2024dfdm] (Trends): "metadata" berisi label okular lain; model metadata saja menyamai fusi; split acak 70/30.
4. Samanta et al. 2025 [@samanta2025beyond] (Trends): teks klinis sintetis dibuat dari label penyakit; ablation image+structured vs vision-only memberi gambaran gain dari data terstruktur saja.
5. Nakayama et al. 2024, paper BRSET [@nakayama2024brset] (Trends): sumber struktur metadata, pola missingness, satu grader, dan baseline yang dipakai pembanding.
6. Hsu et al. 2021 [@hsu2021deep] (Trends): studi image+EHR untuk referable DR dengan CI dan split per subjek; gain AUC terbesar yang dilaporkan dengan ketidakpastian.
7. Dai et al. 2024, DeepDR Plus [@dai2024deep] (Trends): model gabungan hampir sama dengan model fundus saja, dengan CI; contoh pelaporan hasil "tidak lebih baik" yang jujur.
8. Bates, Hastie & Tibshirani 2024 [@bates2024cross] (Trends): apa yang sebenarnya diestimasi oleh CV; dasar target inferensi interval (b) di SAP.
9. Bouckaert & Frank 2004 [@bouckaert2004evaluating] (Theory): sumber "corrected repeated k-fold cv test" yang dipakai aturan keputusan H1.
10. Varoquaux & Cheplygina 2022 [@varoquaux2022machine] (Trends): kegagalan metodologis yang umum di ML pencitraan medis: kebocoran, baseline lemah, salah tafsir uji tidak signifikan.

---

## 1. Diabetic retinopathy and clinical risk factors

### 1.1 Theory: severity grading and the referable-DR definition

The International Clinical Diabetic Retinopathy (ICDR) scale came out of a consensus process of 31 people from 16 countries using a modified Delphi method (abstract). It has five stages: three low-risk stages, a fourth stage of severe non-proliferative DR and a fifth of proliferative DR; diabetic macular edema is rated separately as apparently present or absent [@wilkinson2003proposed] (abstract). BRSET grades every image on both ICDR and the Scottish grading scheme (SDRG) [@nakayama2024brset].

"Referable DR" in the deep-learning literature goes back to the design of Gulshan et al., who defined it as "moderate and worse diabetic retinopathy, referable diabetic macular edema, or both" [@gulshan2016development] (abstract). This project's target, ICDR ≥ 2 per image, matches the retinopathy part of that definition; it does not include macular edema. **[Inference]** Papers that report "referable DR" are therefore not always comparable with an ICDR ≥ 2 label; the definition must be checked per paper.

### 1.2 Theory: risk-factor background

A pooled individual-participant analysis of 35 population-based studies (22,896 people with diabetes) found that every DR end point rose with diabetes duration, HbA1c and blood pressure, and was higher in type 1 than type 2 diabetes; the type-1 excess did not depend on duration [@yau2012global, Results and Discussion]. Duration, glycaemic control and blood pressure are the three classical major risk factors in that analysis. Of these, BRSET records only duration; HbA1c and blood pressure are not in the dataset [@nakayama2024brset, Metadata].

### 1.3 Trends: recent epidemiological evidence (2021–2026)

- **Burden.** A 2021 meta-analysis of 59 population-based studies estimated DR prevalence among people with diabetes at 22.27% (95% CI 19.73–25.03%), about 103.12 million adults in 2020, projected to 160.50 million by 2045; prevalence was lowest in South and Central America (13.37%) [@teo2021global] (abstract).
- **Duration and insulin.** A 2024 meta-analysis of 21 cohort studies (622,490 people with type 2 diabetes) pooled a relative risk of vision-threatening DR of 1.083 per year of diabetes duration (95% CI 1.063–1.104) and 2.88 for insulin treatment (95% CI 1.47–5.64) [@liang2024predicting, Results, Meta-analysis].
- **Sex and age.** Evidence is mixed. Among the 14 candidate predictors in that meta-analysis, sex was not among the eight associated with vision-threatening DR, and "age" was handled as age at diabetes onset because studies defined it inconsistently [@liang2024predicting, Results, meta-analysis]. A separate 2024 meta-analytic model built on 21 cohorts (184,737 people with type 2 diabetes) retained male sex (RR 1.29 [1.17, 1.43]) and duration (RR 1.04 [1.03, 1.05] per year) as predictors of any DR [@guo2024scoring, risk-score table].

### 1.4 Why metadata might help, and why it might not

- **[Inference]** Duration and insulin use are consistent risk factors, so a prior from metadata could in principle shift a classifier on borderline images. Insulin use, however, is also a marker of longer or harder-to-control diabetes, so its effect overlaps with duration.
- **[Inference]** These risk factors describe who is likely to *have or develop* DR in a population. For diagnosis from a photograph, the lesions themselves are visible, so the information the image does not already contain may be small. Prognostic studies with large samples show modest increments even there (section 4).
- **[Uncertain]** The cited meta-analyses are mostly of type 2 diabetes, in Asian or mixed cohorts, and mostly about vision-threatening DR or incident DR; none is Brazilian. How well the effect sizes carry over to BRSET's São Paulo outpatient population is unknown.

---

## 2. Deep learning for DR screening from fundus photographs

### 2.1 Theory: the landmark design

Gulshan et al. trained a convolutional network on 128,175 images graded three to seven times by a panel of ophthalmologists and validated it on EyePACS-1 and Messidor-2, reporting AUROC 0.991 and 0.990 for referable DR [@gulshan2016development] (abstract). This is cited here as the origin of the referable-DR benchmark design (repeated grading, operating points set on development data), not as the current state of the art.

### 2.2 Trends: datasets

- **Public datasets overall.** A 2021 review found 94 open-access ophthalmic imaging datasets (507,724 images, 122,364 patients); DR, glaucoma and AMD were over-represented, most datasets came from Asia, North America and Europe, and reporting of age, sex and ethnicity was poor even in aggregate [@khan2021global] (abstract and full text).
- **EyePACS, Messidor-2, APTOS, IDRiD.** The BRSET paper's comparison table lists EyePACS (88,702 images, ICDR), Messidor-2 (1,748 images) and IDRiD (516 images, ICDR, retina-specialist labels) among DR datasets, and marks whether each was labelled by retina specialists and has anatomical labels [@nakayama2024brset, Table 1]. The RETFound paper summarises their grading: IDRiD by adjudicated consensus of two experts, Messidor-2 by a panel of three retina specialists, APTOS-2019 with little documented grading, possibly by one clinician [@zhou2023foundation, Methods].
- **BRSET.** 16,266 colour fundus photographs from 8,524 patients at three São Paulo outpatient centres, 2010–2020, labelled by one retinal specialist for anatomy, quality and pathologies, with ICDR and SDRG grades [@nakayama2024brset, Methods]. Metadata comes from electronic records and includes age, sex, comorbidities, insulin use and diabetes duration. Missing data: age 33.47%, diabetes duration 88.26%, insulin use 89.46%, and the last two are recorded only for patients with diabetes [@nakayama2024brset, Quality metadata]. This project uses version 1.0.2 (released 27 July 2026) [@nakayama2026brsetphysionet].
- **mBRSET.** 5,164 images from 1,291 patients with diabetes, taken with a handheld smartphone-based camera at the Itabuna Diabetes Campaign (Bahia, November 2022), with metadata including age, sex, diabetes duration, treatments and comorbidities [@wu2025portable, abstract and Data sources]; dataset record [@nakayama2024mbrsetphysionet].

### 2.3 Trends: reported performance and external validation

- **On BRSET itself.** The dataset paper's ConvNeXt V2 baseline reports AUC 0.97 and macro-F1 0.89 for binary DR (normal vs any DR) [@nakayama2024brset, abstract and Results]. Its split was stratified on labels and divided the full image set 70/30, with no mention of grouping by patient [@nakayama2024brset, Data preprocessing]. **[Inference]** That split is image-level, so the baseline is not directly comparable with a patient-level split.
- **On mBRSET.** Benchmarks reach binary-DR F1 87.4 (DINOv2 Large); the same ConvNeXt V2 setup dropped from F1 0.89 on BRSET to 0.86 on mBRSET [@wu2025portable, Results].
- **External, real-world performance varies.** Seven commercial DR algorithms run on 311,604 images from 23,724 US veterans had negative predictive values of 82.72–93.69% but sensitivities ranging from 50.98% to 85.90% [@lee2021multicenter] (abstract). In a prospective Thai national programme (7,651 patients analysed), a deep-learning system had 91.4% sensitivity (95% CI 87.1–95.0) and 95.4% specificity for vision-threatening DR, against 84.8% and 95.5% for retina-specialist over-readers [@ruamviboonsuk2022realtime] (abstract).
- **[Inference]** Internal AUROCs in the high 0.9s are common on curated sets, while sensitivity in deployment can be much lower. A metadata gain measured on one internal split says nothing about transport.

### 2.4 Trends: retinal foundation models

- **RETFound** was pretrained with self-supervision on 1.6 million unlabelled retinal images [@zhou2023foundation] (abstract). For DR it reports AUROC 0.943 (95% CI 0.941, 0.944) on APTOS-2019 and 0.884 (0.88, 0.887) on Messidor-2; trained on APTOS-2019 and tested on Messidor-2 it reaches 0.738 (0.729, 0.747) [@zhou2023foundation, Results].
- **VisionFM** was pretrained on 3.4 million images from more than 500,000 individuals across eight modalities and reports an external AUROC of 0.945 (95% CI 0.934–0.956) for fundus-based DR [@qiu2024development] (abstract).
- **Generalist vs specialist models.** A head-to-head study found DINOv2-Large ahead of RETFound for DR (AUC 0.850–0.952 vs 0.823–0.944, all P ≤ 0.007), while RETFound was better for systemic-disease incidence [@hou2026natural, abstract and Results]. A 2025 preprint from the RETFound group reports that RETFound-DINOv2 (904K AlzEye images) had the highest fine-tuned average AUROC, 0.830, across its ten tasks [@zhou2025generalist, Results] (preprint).
- **[Inference]** The best image backbone for DR is not settled, and differences between backbones (a few AUROC points) are of the same order as the fusion gains reported in section 4. This is why the SAP keeps the backbone fixed within each comparison.

---

## 3. Multimodal fusion of images and tabular or clinical data

### 3.1 Theory: taxonomy

- **Early fusion** joins the inputs (or extracted features) of all modalities into one vector before a single model; **joint or intermediate fusion** joins learned representations from intermediate layers and trains through them; **late fusion** combines the outputs of separate models, which is why it is also called decision-level fusion [@huang2020fusion].
- A 2025 review uses the same three classes plus mixed approaches and adds a criterion: for a design to count as intermediate fusion, at least some weights must be unfrozen during training at least once [@krones2025review]. **[Inference]** Under that criterion the SAP's RETFound probes (frozen encoder, logistic regression on embedding ⊕ metadata) are early fusion on fixed features, not intermediate fusion; the SAP labels them "concat probe", which avoids the issue.
- **Conditioning (FiLM).** Feature-wise linear modulation applies a per-feature affine transformation (scale and shift) whose parameters are computed from the conditioning input [@perez2018film, Abstract]. In medical imaging, DAFT applies the same idea to tabular data and 3D MRI, conditioning a convolutional feature map on both the image and clinical variables; it reported mean balanced accuracy 0.622 for Alzheimer's diagnosis and mean c-index 0.748 for time to dementia, ahead of its baselines [@wolf2022daft] (abstract).

### 3.2 Trends: surveys and evidence on when fusion helps

- A 2022 scoping review of 128 multimodal health-ML papers (2011–2021) found early fusion the most common strategy and noted that few papers compared multimodal with unimodal models; those that did showed an average improvement of 6.4% [@kline2022multimodal]. The review calls this 6.4% "predictive accuracy" in its abstract and "AUC" in its discussion. **[Uncertain]** The underlying metric is therefore unclear.
- A 2025 review of more than 50 studies, mostly imaging plus tabular data, concluded that whether a fusion method helps depends on the specific data and task [@krones2025review] (abstract and Discussion).
- A theoretical ICML paper starts from the observation that the best unimodal network can beat a jointly trained multimodal one. It proves that in late-fusion networks trained jointly by gradient descent, the modalities compete and the encoders may learn only a subset of them ("modality competition") [@huang2022modality, Abstract and Introduction].
- **[Inference]** Fusion gains in health ML are typically reported against weak or unequal baselines and without uncertainty (sections 3.3 and 4). A strong image signal plus a weak, partly redundant tabular signal is the setting in which joint training is least likely to help.

### 3.3 Trends: known pitfalls

- **Leakage.** A survey of ML-based science found leakage in 17 fields affecting 294 papers and proposes eight types [@kapoor2023leakage]. Three matter here: features that are not legitimate predictors at prediction time (L2), non-independence between training and test samples (L3.2), and pre-processing fitted on training and test data together (L1.2) [@kapoor2023leakage, Taxonomy].
- **Repeated measures.** When images of the same person fall on both sides of a split, a model can learn to recognise the person rather than the disease [@varoquaux2022machine, Improper evaluation procedures and leakage]. CLAIM 2024 asks authors to report the level at which partitions are disjoint and says images should generally be disjoint at the patient level or higher (item 20) [@tejani2024claim].
- **Missingness encoding.** In a simulation study of clinical prediction models, missing indicators often helped but could harm performance when missingness depended on the outcome [@sisk2023imputation] (abstract and Results). BRSET's duration and insulin fields are missing for everyone without diabetes [@nakayama2024brset]. **[Inference]** In any cohort that mixes diabetic and non-diabetic patients, the missing indicators encode diabetes status, which is strongly tied to the DR label; the README of this repository already flags this for the full-cohort run.
- **Weak baselines and over-reading significance.** Poorly chosen baselines make improvements look larger; a non-significant result does not show that an effect is absent, and with enough data any trivial effect becomes significant. Recommended practice includes test sets of at least several hundred samples and confidence intervals on the reported metric [@varoquaux2022machine, Incorrectly chosen baselines, and the list of recommended practices].

---

## 4. Image + clinical metadata for DR or retinal disease (Trends)

### 4.1 How the studies were found

Sources: the four BRSET preprints named in the SAP, their reference lists (which led to Hsu et al. 2021), web searches for image-plus-metadata DR studies and their image-only comparisons, and a 2026 survey of multimodal DR models, which reports that multimodal models generally outperform single-modality ones [@qin2026multimodal] (abstract). Two examples in its section on combining images with patient data (a multi-disease ODIR model with age and sex, and a fundus + OCT + EHR model) were not opened and are not in the table. Inclusion: a fundus-image model and the same task with clinical or demographic variables added, with a reported image-only comparison, published or posted 2021–2026. Prognostic studies (future DR) are included and marked, because they are the largest and best-reported comparisons, but they answer a different question from this project's diagnostic one. **[Uncertain]** The search was not a systematic review, so studies may be missing, especially multi-disease and multi-imaging-modality models.

### 4.2 Comparison table

Columns: *Split* = level at which train and test are disjoint, as stated by the paper. *Gain* = fusion minus image-only on the paper's own metric and arms, copied from the location shown. *Uncertainty* = whether the image vs fusion comparison carries a CI or a dispersion measure. *Controls* = metadata-only arm / negative control (permuted metadata, missingness-only model, or recalibration of the image score).

| Study | Dataset | Metadata fields | Split | Model (image; fusion) | Metric | Reported gain (location) | Uncertainty | Controls |
|---|---|---|---|---|---|---|---|---|
| Raghu et al. 2025, InSight [@raghu2025insight] (preprint) | BRSET (+ mBRSET) | age, sex, diabetes diagnosis, diabetes duration, hypertension (parsed from comorbidities) | not stated (random 0.5/0.25/0.25) | ResNet-18 with pretraining; MetaFusion (intermediate) | balanced accuracy, DR | 0.87 → 0.96 (+0.09) (Suppl. Table 3); 6.0 ± 1.6% mean BA over five diseases (Discussion) | partial (mean ± SD over 5-fold CV; no CI) | yes (metadata-only BA 0.94) / no |
| Chanda et al. 2026 [@chanda2026interpretable] (preprint) | BRSET | 25 variables: age, sex, diabetes duration, insulin use, laterality, 20 comorbidity indicators | patient (70/15/15) | multi-label GNN, image; dual-hub GNN and ResNet-50+MLP fusion | AUPRC, DR | +2.1 pp vs multi-label image GNN (86.6 vs 84.5); ResNet-50+MLP 87.2 vs single-label image GNN 87.3 (Table 1); macro AUPRC 76.1 vs 75.9 | partial (mean ± SD over 5 seeds; no CI) | yes (context-only) / no |
| Restrepo et al. 2024, DF-DM [@restrepo2024dfdm] (preprint) | BRSET | selected by a decision tree: diabetes, age, sex, camera, focus, and other image labels (macula, vessels, drusen, macular edema, scar, AMD, myopic fundus, vascular occlusion, other) (Table 1) | not stated (random 70/30) | DINOv2 embeddings + NN; disentangled dense fusion | macro-F1, binary DR | 0.86 → 0.92 (+0.06); metadata-only NN also 0.92 (Table 2) | no | yes / no |
| Samanta et al. 2025 [@samanta2025beyond] (preprint) | BRSET | age, sex, laterality, diabetes duration, insulin use, diabetes type; plus text generated from disease labels | patient (80/10/10) | ViT-B/16; fusion transformer | accuracy, 5-class ICDR | image + structured 94.24 vs vision-only 93.80 (+0.44 pp) (Tables II, III); all three modalities 97.97 | no | partial (text + structured without image: 94.86) / no |
| Hsu et al. 2021 [@hsu2021deep] | Chung Shan Medical University Hospital, Taiwan; 13,410 images, 6,566 patients | 278 EHR features: demographics, smoking, BMI, vital signs, laboratory tests, ICD-derived history | patient (5-fold CV by subject ID) | Inception-v4; MLP + Inception-v4 (joint) | AUC (%), referable DR | 94.63 (94.22, 95.04) → 97.96 (97.72, 98.20), +3.33 (Table 3, model M5) | yes (95% CI) | yes (non-image models) / no |
| Saleem et al. 2026 [@saleem2026clinical] | APTOS 2019, Messidor-2 and "clinical metadata" (source not identified in the text read) | age, sex, diabetes duration, HbA1c, hypertension, hyperlipidemia (Table 4) | not stated | lesion-aware attention network; late fusion | AUC, referable DR | 0.942 → 0.974 (+0.032) (Table 5) | no (none in Table 5) | yes (metadata-only AUC 0.683) / no |
| Bora et al. 2021 [@bora2021predicting] (prognostic) | EyePACS (internal), Thailand (external) | available risk factors (abstract) | validation: one eye per patient; development split not read | 3-field fundus DLS; DLS + risk factors | AUC, DR onset within 2 years | DLS 0.79 (0.77–0.81); DLS + risk factors 0.81 (0.77–0.84) (abstract) | yes (95% CI) | yes (risk factors alone 0.72) / no |
| Nderitu et al. 2024 [@nderitu2024predicting] (prognostic) | South-east London DESP; Birmingham DESP external | age, sex, ethnicity, diabetes type and duration, visual acuity, deprivation index | individual (80/20) | EfficientNet-V2-s image DLS; multimodal DLS | AUROC, emergent referable DR/maculopathy at 1–3 years | +0.01 to +0.06 across outcomes (Results); referable DR at 1 year internal: image 0.96 (0.93–0.98) vs multimodal 0.95 (0.92–0.98); referable DR vs image, p = 0.067–0.546 in all six internal/external comparisons (Table 1) | yes (95% CI and DeLong p, Bonferroni threshold 0.017) | yes (tabular DLS) / no |
| Dai et al. 2024, DeepDR Plus [@dai2024deep] (prognostic) | DRPS cohort (China) + 8 external sets | age, sex, smoking, diabetes duration, baseline DR level, BMI, HbA1c, blood pressure, lipids | patient (9:1) | fundus model; combined model | C-index, time to DR progression | 0.823 (0.796–0.850) → 0.833 (0.807–0.857), +0.010 (Results, internal validation) | yes (95% CI) | yes (metadata model 0.696) / no |

### 4.3 Notes per study (what the table cannot show)

- **InSight.** Before training, patients with DR recorded as not having diabetes were changed to diabetic, so that the diabetes input agreed with the DR label [@raghu2025insight, Data preprocessing]. The metadata-only model reached balanced accuracy 0.94 for DR, above the pretrained image model's 0.87 [@raghu2025insight, Suppl. Table 3]. **[Inference]** A metadata model that beats a fundus model at detecting DR points to label information entering through the edited diabetes field (and through diabetes status itself, which is only defined for part of BRSET); the +0.09 cannot be attributed to routine clinical metadata. The paper reports no image-only vs fusion AUROC.
- **Chanda et al.** The image-only arm keeps eye laterality, and decision thresholds are tuned on validation F1 [@chanda2026interpretable, Sections 2.1, 2.4]. **[Inference]** The headline +2.1 pp DR gain is against the multi-label image GNN; the single-label image GNN (87.3 ± 2.0) is level with the conventional fusion baseline (87.2 ± 1.3) in the same table, so the gain depends on which image arm is the reference. The authors themselves describe the overall result as comparable performance.
- **DF-DM.** **[Inference]** Most selected "metadata" variables are other labels given by the same grader to the same image (macular edema, drusen, vessel status, and so on), so they are not clinical metadata in this project's sense and are likely to be correlated with DR grade. The metadata-only network equals the best fusion model on macro-F1 (0.92), and the split is random over images.
- **Samanta et al.** BRSET has no clinical notes; the authors generated sentences such as "Diabetic retinopathy is present." from the dataset's binary disease indicators and used them as the text modality [@samanta2025beyond, Section III-A]. **[Inference]** The text input contains the label, which explains the 97.97% three-modality accuracy; the closest comparison to this project is image + structured vs vision-only (+0.44 pp, no uncertainty). **[Uncertain]** The paper does not say explicitly whether the generated text was also given at test time.
- **Hsu et al.** Non-image inputs include ICD-derived disease history; removing the clinical classification (CCS) features lowered the non-image MLP's AUC from 79.17 (M1) to 72.09 (M3) [@hsu2021deep, Table 3]. The authors excluded a time-difference feature because it reflected physician judgement and revisit frequency [@hsu2021deep, Data fusion]. **[Inference]** Coded history recorded around the imaging date may partly encode eye diagnoses; the paper does not show that these codes were restricted to information available before grading. P values compare models with the logistic-regression baseline, not fusion with image-only.
- **Saleem et al.** The abstract reports referable-DR AUC 0.963, the ablation table 0.974 for the same proposed model [@saleem2026clinical, abstract and Table 5]. **[Uncertain]** APTOS 2019 and Messidor-2 are public image sets; the text read does not say where the six patient-level clinical variables for these images came from.
- **Prognostic studies (Bora, Nderitu, Dai).** All three find that the image model carries most of the signal and that adding risk factors gives a small increment, with per-arm confidence intervals that overlap between image-only and combined models [@bora2021predicting; @nderitu2024predicting; @dai2024deep]. Nderitu et al. also test the difference: for referable DR none of the six multimodal-vs-image comparisons reaches their Bonferroni threshold (p = 0.067 to 0.546), while four internal comparisons do (referable maculopathy and the combined outcome at 2 and 3 years, p = 0.001 to 0.004) [@nderitu2024predicting, Table 1]. DeepDR Plus's authors describe the combined model as similar to the fundus model [@dai2024deep, Results]. Its metadata includes baseline DR level, which is legitimate for prognosis but would be label leakage in a diagnostic task.

### 4.4 Synthesis

- **Evidence.** Across nine comparisons, reported gains range from about zero (DeepDR Plus, Chanda et al. depending on the reference arm, Nderitu et al. for referable DR at 1 year) to +3.3 AUC points (Hsu et al.) and +0.09 balanced accuracy (InSight). Four studies give CIs for both arms: in the three prognostic ones the intervals overlap, in Hsu et al. they do not. Overlapping per-arm intervals are not a test of the paired difference; only Nderitu et al. report one against the image model. None of the nine pre-specifies a margin, tests equivalence or non-inferiority, or uses a negative control.
- **[Inference]** The largest gains coincide with inputs that are close to the label (edited diabetes status, same-grader ocular labels, label-derived text, possibly coded diagnoses) or with unstated split levels. Where splits are by patient and the metadata is routine (Chanda, Samanta's structured arm, Nderitu), gains are small.
- **[Uncertain]** No study isolates the four fields this project uses (age, sex, duration, insulin) on a diabetic-only cohort with a patient split. Chanda et al. is the closest but adds 20 comorbidity indicators.

---

## 5. Evaluation methodology for null and equivalence results

### 5.1 Theory: equivalence and non-inferiority

A non-significant difference is not evidence of no difference. Equivalence testing reverses the burden: the analyst sets bounds from the smallest effect size of interest and uses two one-sided tests (TOST) to reject effects at least that large [@lakens2017equivalence] (abstract). Lakens recommends fixing the bounds in advance and justifying them [@lakens2017equivalence]. **[Inference]** The SAP's one-sided rule (exclude a gain of δ or more) is the upper half of this logic, applied to a superiority-type question ("does fusion add at least δ?"), so only one bound is needed.

### 5.2 Theory: variance of cross-validation estimates

- When comparing learning algorithms, the variance must include the variability due to the choice of training set, not only that due to test examples; ignoring it can grossly underestimate variance and make an algorithm look significantly better when it is not. Nadeau and Bengio show that variance estimators based only on one cross-validation experiment are biased and propose corrected estimators [@nadeau2003inference] (abstract).
- Bouckaert and Frank add replicability (whether a test's outcome depends on the particular random partition) as a criterion and evaluate the "corrected repeated k-fold cv test", whose variance term uses the ratio of test to training sizes, n2/n1 [@bouckaert2004evaluating, Section 3.3].
- No universal unbiased estimator of the variance of K-fold cross-validation exists, and naive estimators that ignore the overlap between training sets underestimate it [@bengio2004no, Abstract].

### 5.3 Theory: paired and clustered AUROC comparison

- DeLong et al. compare areas under correlated ROC curves (two tests on the same individuals) nonparametrically, using generalised U-statistics to estimate the covariance matrix [@delong1988comparing] (abstract).
- Obuchowski extends that structural-components approach to clustered data (several test results per patient); in simulation, tests that assume independence had inflated size under intracluster correlation [@obuchowski1997nonparametric] (abstract). **[Inference]** BRSET has about two images per patient, so image-level AUROC comparisons need patient-clustered inference (the SAP uses a patient-level bootstrap; Obuchowski's method is the analytic counterpart).

### 5.4 Theory: reporting-guideline principles

- TRIPOD+AI replaces TRIPOD 2015 for prediction models built with regression or machine learning and has 27 main items, with added emphasis on fairness and open science [@collins2024tripod, Box 2 and Table 2].
- CLAIM 2024 covers AI in medical imaging; among its items, it asks for the data partitions and the level at which they are disjoint, generally patient level or higher (item 20) [@tejani2024claim]. The SAP's reporting map (section 11) already maps both checklists item by item.

### 5.5 Trends: recent evidence on variance, CV targets, pre-registration and negative results

- **What CV estimates.** For linear models fitted by least squares, cross-validation estimates the average prediction error of models fitted on other training sets from the same population, not the error of the model at hand; naive CV confidence intervals can cover far below their nominal level, and a nested CV scheme gives approximately correct coverage in many examples [@bates2024cross, Abstract]. **[Inference]** This supports the SAP's choice of an unconditional target for interval (b) and its caution about coverage.
- **Benchmark variance.** Variance from data sampling, parameter initialisation and hyperparameter choice changes benchmark conclusions markedly; adding more sources of variation to an imperfect estimator brings it closer to the ideal one at much lower compute cost, and the authors give recommendations for performance comparisons [@bouthillier2021accounting, Abstract].
- **Pre-registration in ML.** In the NeurIPS 2020 pre-registration pilot, 73 proposals were submitted without results, 38 (53%) were accepted, 25 (66%) of those submitted a results paper, and 23 (92%) passed confirmatory review [@bertinetto2021preregistration].
- **Negative results.** An ICML 2024 position paper argues that predictive performance alone is a poor measure of a paper's worth and calls for publishing negative results, defined as results where the usual null hypothesis (that a proposed method is not better than existing ones) cannot be rejected [@karl2024position, Abstract and Introduction].
- **Medical imaging practice.** See section 3.3: confidence intervals, adequate test sets and strong baselines are recommended, and non-significance must not be read as absence of an effect [@varoquaux2022machine].

---

## 6. Gap and positioning (Trends)

**What is missing.** Among the nine image-versus-image-plus-metadata comparisons found for DR (section 4), none pre-specifies the size of gain that would matter, none tests whether a gain of that size can be excluded, and none uses a negative control that separates a metadata effect from recalibration or from missingness [@raghu2025insight; @chanda2026interpretable; @restrepo2024dfdm; @samanta2025beyond; @hsu2021deep; @saleem2026clinical; @bora2021predicting; @nderitu2024predicting; @dai2024deep]. On BRSET specifically, two of the four fusion preprints do not state a patient-level split, none reports a confidence interval for the fusion-minus-image difference, and **[Inference]** three use inputs that carry label information, so the BRSET literature cannot yet say whether routine clinical fields add anything to a fundus model [@raghu2025insight; @restrepo2024dfdm; @samanta2025beyond; @nakayama2024brset]. The well-powered prognostic studies with CIs point to small increments [@dai2024deep; @nderitu2024predicting], and the methodological literature warns that such small differences are easily produced or hidden by leakage, structural missingness, weak baselines and under-estimated variance [@kapoor2023leakage; @varoquaux2022machine; @sisk2023imputation; @bates2024cross].

**How this study addresses it, and what it does not claim.** **[Inference]** The study asks a narrower and testable question: on the BRSET diabetes cohort, with a patient split and only four routine fields, can a gain of δ AUROC or more be excluded for late, concatenation and FiLM fusion, with pre-specified intervals and controls (SAP sections 1, 2, 6, 7)? Its contribution is a controlled, pre-registered estimate with stated uncertainty, which is publishable whether the answer is a gain, no gain or a loss [@karl2024position; @bertinetto2021preregistration]. It does not claim that clinical information is useless in general (only these four fields), that the result transfers to other populations or cameras (one dataset; mBRSET is descriptive only), or that fusion cannot help prognosis, where the evidence above is separate. Prior work is positioned here from full reads of the four BRSET preprints and of the other studies' relevant sections; Bora et al. was read in abstract only.

---

## References

Primary source = journal article, conference proceedings paper, thesis or research monograph that is peer-reviewed. Preprints, datasets and the proceedings preface are counted as non-primary. Guidelines published as peer-reviewed journal articles (TRIPOD+AI, CLAIM 2024) count as primary.

| Key | Reference | Year | Type | Read status | Used in | DOI / URL |
|---|---|---|---|---|---|---|
| `bates2024cross` | Bates, Hastie and Tibshirani. Cross-Validation: What Does It Estimate and How Well Does It Do It? *Journal of the American Statistical Association* 119(546):1434–1445. | 2024 | peer-reviewed | full text | Trends | [doi:10.1080/01621459.2023.2197686](https://doi.org/10.1080/01621459.2023.2197686) |
| `bengio2004no` | Bengio and Grandvalet. No Unbiased Estimator of the Variance of K-Fold Cross-Validation. *Journal of Machine Learning Research* 5:1089–1105. | 2004 | peer-reviewed | full text | Theory | [https://www.jmlr.org/papers/v5/grandvalet04a.html](https://www.jmlr.org/papers/v5/grandvalet04a.html) |
| `bertinetto2021preregistration` | Bertinetto et al. NeurIPS 2020 Preregistration Workshop: Preface. *Proceedings of Machine Learning Research, vol. 148*. | 2021 | proceedings-preface | full text | Trends | [https://proceedings.mlr.press/v148/bertinetto21a.html](https://proceedings.mlr.press/v148/bertinetto21a.html) |
| `bora2021predicting` | Bora et al. Predicting the risk of developing diabetic retinopathy using deep learning. *The Lancet Digital Health* 3(1):e10–e19. | 2021 | peer-reviewed | abstract only | Trends | [doi:10.1016/S2589-7500(20)30250-8](https://doi.org/10.1016/S2589-7500(20)30250-8) |
| `bouckaert2004evaluating` | Bouckaert and Frank. Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms. *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)* 3056:3–12. | 2004 | peer-reviewed | full text | Theory | [doi:10.1007/978-3-540-24775-3_3](https://doi.org/10.1007/978-3-540-24775-3_3) |
| `bouthillier2021accounting` | Bouthillier et al. Accounting for Variance in Machine Learning Benchmarks. *Proceedings of Machine Learning and Systems* 3. | 2021 | peer-reviewed | full text | Trends | [https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html) |
| `chanda2026interpretable` | Chanda et al. Interpretable Context-Aware Multi-Label Retinal Classification with Dual-Hub Heterogeneous Graph Neural Network. *arXiv preprint arXiv:2611.09309 (v2)*. | 2026 | preprint | full text | Trends | [https://arxiv.org/abs/2611.09309](https://arxiv.org/abs/2611.09309) |
| `collins2024tripod` | Collins et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 385:e078378. | 2024 | guideline | full text | Theory | [doi:10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378) |
| `dai2024deep` | Dai et al. A deep learning system for predicting time to progression of diabetic retinopathy. *Nature Medicine* 30(2):584–594. | 2024 | peer-reviewed | full text | Trends | [doi:10.1038/s41591-023-02702-z](https://doi.org/10.1038/s41591-023-02702-z) |
| `delong1988comparing` | DeLong, DeLong and Clarke-Pearson. Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach. *Biometrics* 44(3):837–845. | 1988 | peer-reviewed | abstract only | Theory | [doi:10.2307/2531595](https://doi.org/10.2307/2531595) |
| `gulshan2016development` | Gulshan et al. Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs. *JAMA* 316(22):2402–2410. | 2016 | peer-reviewed | abstract only | Theory | [doi:10.1001/jama.2016.17216](https://doi.org/10.1001/jama.2016.17216) |
| `guo2024scoring` | Guo et al. Scoring and validation of a simple model for predicting diabetic retinopathy in patients with type 2 diabetes based on a meta-analysis approach of 21 cohorts. *Annals of Medicine* 56(1):2413920. | 2024 | peer-reviewed | full text | Trends | [doi:10.1080/07853890.2024.2413920](https://doi.org/10.1080/07853890.2024.2413920) |
| `hou2026natural` | Hou et al. Can a Natural Image-Based Foundation Model Outperform a Retina-Specific Model in Detecting Ocular and Systemic Diseases? *Ophthalmology Science* 6(1):100923. | 2026 | peer-reviewed | full text | Trends | [doi:10.1016/j.xops.2025.100923](https://doi.org/10.1016/j.xops.2025.100923) |
| `hsu2021deep` | Hsu et al. Deep Learning for Automated Diabetic Retinopathy Screening Fused With Heterogeneous Data From EHRs Can Lead to Earlier Referral Decisions. *Translational Vision Science & Technology* 10(9):18. | 2021 | peer-reviewed | full text | Trends | [doi:10.1167/tvst.10.9.18](https://doi.org/10.1167/tvst.10.9.18) |
| `huang2020fusion` | Huang et al. Fusion of medical imaging and electronic health records using deep learning: a systematic review and implementation guidelines. *npj Digital Medicine* 3:136. | 2020 | peer-reviewed | full text | Theory | [doi:10.1038/s41746-020-00341-z](https://doi.org/10.1038/s41746-020-00341-z) |
| `huang2022modality` | Huang et al. Modality Competition: What Makes Joint Training of Multi-modal Network Fail in Deep Learning? (Provably). *Proceedings of the 39th International Conference on Machine Learning* 162:9226–9259. | 2022 | peer-reviewed | full text | Trends | [https://proceedings.mlr.press/v162/huang22e.html](https://proceedings.mlr.press/v162/huang22e.html) |
| `kapoor2023leakage` | Kapoor and Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9):100804. | 2023 | peer-reviewed | full text | Trends | [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) |
| `karl2024position` | Karl et al. Position: Embracing Negative Results in Machine Learning. *Proceedings of the 41st International Conference on Machine Learning* 235:23256–23265. | 2024 | peer-reviewed | full text | Trends | [https://proceedings.mlr.press/v235/karl24a.html](https://proceedings.mlr.press/v235/karl24a.html) |
| `khan2021global` | Khan et al. A global review of publicly available datasets for ophthalmological imaging: barriers to access, usability, and generalisability. *The Lancet Digital Health* 3(1):e51–e66. | 2021 | peer-reviewed | full text | Trends | [doi:10.1016/S2589-7500(20)30240-5](https://doi.org/10.1016/S2589-7500(20)30240-5) |
| `kline2022multimodal` | Kline et al. Multimodal machine learning in precision health: A scoping review. *npj Digital Medicine* 5(1):171. | 2022 | peer-reviewed | full text | Trends | [doi:10.1038/s41746-022-00712-8](https://doi.org/10.1038/s41746-022-00712-8) |
| `krones2025review` | Krones et al. Review of multimodal machine learning approaches in healthcare. *Information Fusion* 114:102690. | 2025 | peer-reviewed | full text | Trends | [doi:10.1016/j.inffus.2024.102690](https://doi.org/10.1016/j.inffus.2024.102690) |
| `lakens2017equivalence` | Lakens. Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses. *Social Psychological and Personality Science* 8(4):355–362. | 2017 | peer-reviewed | full text | Theory | [doi:10.1177/1948550617697177](https://doi.org/10.1177/1948550617697177) |
| `lee2021multicenter` | Lee et al. Multicenter, Head-to-Head, Real-World Validation Study of Seven Automated Artificial Intelligence Diabetic Retinopathy Screening Systems. *Diabetes Care* 44(5):1168–1175. | 2021 | peer-reviewed | abstract only | Trends | [doi:10.2337/dc20-1877](https://doi.org/10.2337/dc20-1877) |
| `liang2024predicting` | Liang et al. Predicting vision-threatening diabetic retinopathy in patients with type 2 diabetes mellitus: Systematic review, meta-analysis, and prospective validation study. *Journal of Global Health* 14:04192. | 2024 | peer-reviewed | full text | Trends | [doi:10.7189/jogh.14.04192](https://doi.org/10.7189/jogh.14.04192) |
| `nadeau2003inference` | Nadeau and Bengio. Inference for the Generalization Error. *Machine Learning* 52(3):239–281. | 2003 | peer-reviewed | abstract only | Theory | [doi:10.1023/A:1024068626366](https://doi.org/10.1023/A:1024068626366) |
| `nakayama2026brsetphysionet` | Nakayama et al. A Brazilian Multilabel Ophthalmological Dataset (BRSET) (version 1.0.2). *PhysioNet*. | 2026 | dataset | full text | Trends | [doi:10.13026/mysn-8b26](https://doi.org/10.13026/mysn-8b26) |
| `nakayama2024mbrsetphysionet` | Nakayama et al. mBRSET, a Mobile Brazilian Retinal Dataset (version 1.0). *PhysioNet*. | 2024 | dataset | full text | Trends | [doi:10.13026/qxpd-1y65](https://doi.org/10.13026/qxpd-1y65) |
| `nakayama2024brset` | Nakayama et al. BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. *PLOS Digital Health* 3(7):e0000454. | 2024 | peer-reviewed | full text | Trends | [doi:10.1371/journal.pdig.0000454](https://doi.org/10.1371/journal.pdig.0000454) |
| `nderitu2024predicting` | Nderitu et al. Predicting 1, 2 and 3 year emergent referable diabetic retinopathy and maculopathy using deep learning. *Communications Medicine* 4(1):167. | 2024 | peer-reviewed | full text | Trends | [doi:10.1038/s43856-024-00590-z](https://doi.org/10.1038/s43856-024-00590-z) |
| `obuchowski1997nonparametric` | Obuchowski. Nonparametric Analysis of Clustered ROC Curve Data. *Biometrics* 53(2):567–578. | 1997 | peer-reviewed | abstract only | Theory | [doi:10.2307/2533958](https://doi.org/10.2307/2533958) |
| `perez2018film` | Perez et al. FiLM: Visual Reasoning with a General Conditioning Layer. *Proceedings of the AAAI Conference on Artificial Intelligence* 32. | 2018 | peer-reviewed | full text | Theory | [doi:10.1609/aaai.v32i1.11671](https://doi.org/10.1609/aaai.v32i1.11671) |
| `qin2026multimodal` | Qin et al. Multimodal Deep Learning for Diabetic Retinopathy: A Survey. *Journal of Ophthalmology* 2026(1):4612172. | 2026 | peer-reviewed | full text | Trends | [doi:10.1155/joph/4612172](https://doi.org/10.1155/joph/4612172) |
| `qiu2024development` | Qiu et al. Development and Validation of a Multimodal Multitask Vision Foundation Model for Generalist Ophthalmic Artificial Intelligence. *NEJM AI* 1(12):AIoa2300221. | 2024 | peer-reviewed | abstract only | Trends | [doi:10.1056/AIoa2300221](https://doi.org/10.1056/AIoa2300221) |
| `raghu2025insight` | Raghu et al. InSight: AI Mobile Screening Tool for Multiple Eye Disease Detection using Multimodal Fusion. *arXiv preprint arXiv:2507.12669 (v1)*. | 2025 | preprint | full text | Trends | [https://arxiv.org/abs/2507.12669](https://arxiv.org/abs/2507.12669) |
| `restrepo2024dfdm` | Restrepo et al. DF-DM: A foundational process model for multimodal data fusion in the artificial intelligence era. *arXiv preprint arXiv:2404.12278 (v2)*. | 2024 | preprint | full text | Trends | [https://arxiv.org/abs/2404.12278](https://arxiv.org/abs/2404.12278) |
| `ruamviboonsuk2022realtime` | Ruamviboonsuk et al. Real-time diabetic retinopathy screening by deep learning in a multisite national screening programme: a prospective interventional cohort study. *The Lancet Digital Health* 4(4):e235–e244. | 2022 | peer-reviewed | abstract only | Trends | [doi:10.1016/S2589-7500(22)00017-6](https://doi.org/10.1016/S2589-7500(22)00017-6) |
| `saleem2026clinical` | Saleem et al. Clinical-guided deep learning framework for diabetic retinopathy: integrating lesion-aware attention, adversarial augmentation, and uncertainty quantification. *Scientific Reports* 16(1):24161. | 2026 | peer-reviewed | full text | Trends | [doi:10.1038/s41598-026-58690-w](https://doi.org/10.1038/s41598-026-58690-w) |
| `samanta2025beyond` | Samanta et al. Beyond CLIP: Knowledge-Enhanced Multimodal Transformers for Cross-Modal Alignment in Diabetic Retinopathy Diagnosis. *arXiv preprint arXiv:2512.19663 (v1)*. | 2025 | preprint | full text | Trends | [https://arxiv.org/abs/2512.19663](https://arxiv.org/abs/2512.19663) |
| `sisk2023imputation` | Sisk et al. Imputation and missing indicators for handling missing data in the development and deployment of clinical prediction models: A simulation study. *Statistical Methods in Medical Research* 32(8):1461–1477. | 2023 | peer-reviewed | full text | Trends | [doi:10.1177/09622802231165001](https://doi.org/10.1177/09622802231165001) |
| `tejani2024claim` | Tejani et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiology: Artificial Intelligence* 6(4):e240300. | 2024 | guideline | full text | Trends | [doi:10.1148/ryai.240300](https://doi.org/10.1148/ryai.240300) |
| `teo2021global` | Teo et al. Global Prevalence of Diabetic Retinopathy and Projection of Burden through 2045: Systematic Review and Meta-analysis. *Ophthalmology* 128(11):1580–1591. | 2021 | peer-reviewed | abstract only | Trends | [doi:10.1016/j.ophtha.2021.04.027](https://doi.org/10.1016/j.ophtha.2021.04.027) |
| `varoquaux2022machine` | Varoquaux and Cheplygina. Machine learning for medical imaging: methodological failures and recommendations for the future. *npj Digital Medicine* 5(1):48. | 2022 | peer-reviewed | full text | Trends | [doi:10.1038/s41746-022-00592-y](https://doi.org/10.1038/s41746-022-00592-y) |
| `wilkinson2003proposed` | Wilkinson et al. Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales. *Ophthalmology* 110(9):1677–1682. | 2003 | peer-reviewed | abstract only | Theory | [doi:10.1016/S0161-6420(03)00475-5](https://doi.org/10.1016/S0161-6420(03)00475-5) |
| `wolf2022daft` | Wolf, Pölsterl and Wachinger. DAFT: A universal module to interweave tabular data and 3D images in CNNs. *NeuroImage* 260:119505. | 2022 | peer-reviewed | abstract only | Theory | [doi:10.1016/j.neuroimage.2022.119505](https://doi.org/10.1016/j.neuroimage.2022.119505) |
| `wu2025portable` | Wu et al. A portable retina fundus photos dataset for clinical, demographic, and diabetic retinopathy prediction. *Scientific Data* 12(1):323. | 2025 | peer-reviewed | full text | Trends | [doi:10.1038/s41597-025-04627-3](https://doi.org/10.1038/s41597-025-04627-3) |
| `yau2012global` | Yau et al. Global Prevalence and Major Risk Factors of Diabetic Retinopathy. *Diabetes Care* 35(3):556–564. | 2012 | peer-reviewed | full text | Theory | [doi:10.2337/dc11-1909](https://doi.org/10.2337/dc11-1909) |
| `zhou2023foundation` | Zhou et al. A foundation model for generalizable disease detection from retinal images. *Nature* 622(7981):156–163. | 2023 | peer-reviewed | full text | Trends | [doi:10.1038/s41586-023-06555-x](https://doi.org/10.1038/s41586-023-06555-x) |
| `zhou2025generalist` | Zhou et al. Generalist versus Specialist Vision Foundation Models for Ocular Disease and Oculomics. *arXiv preprint arXiv:2509.03421 (v1)*. | 2025 | preprint | full text | Trends | [https://arxiv.org/abs/2509.03421](https://arxiv.org/abs/2509.03421) |

---

## Checks (run by the writer)

Command: `python -I litcheck.py docs/literature-review.md docs/literature-review.bib` (script kept outside the repository; output below).

```text
A1 headings (`grep -n '^## '`):
    ## 0. Ringkasan (untuk PI)
    ## 1. Diabetic retinopathy and clinical risk factors
    ## 2. Deep learning for DR screening from fundus photographs
    ## 3. Multimodal fusion of images and tabular or clinical data
    ## 4. Image + clinical metadata for DR or retinal disease (Trends)
    ## 5. Evaluation methodology for null and equivalence results
    ## 6. Gap and positioning (Trends)
    ## References
    ## Checks (run by the writer)
    sections 0-6 in order: PASS
A2 reading list: 10 items, keys ['chanda2026interpretable', 'raghu2025insight', 'restrepo2024dfdm', 'samanta2025beyond', 'nakayama2024brset', 'hsu2021deep', 'dai2024deep', 'bates2024cross', 'bouckaert2004evaluating', 'varoquaux2022machine']; all in .bib: PASS
A4 cited keys: 48; .bib entries: 48; cited but not in .bib: none; in .bib but never cited: none -> PASS
A5a trend-part citations dated before 2021: 0  -> PASS
A5b pre-2021 references cited outside 'Theory' subsections: 0  -> PASS
A5c read status: {'abstract only': 11, 'full text': 37}; entries without year/readstatus/reftype: none
A5d theory vs trend: 13 references cited only in Theory parts (11 of them before 2021); 35 references cited in at least one Trends part (all 2021-2026)
    years: 1988-2026; before 2021: ['bengio2004no', 'bouckaert2004evaluating', 'delong1988comparing', 'gulshan2016development', 'huang2020fusion', 'lakens2017equivalence', 'nadeau2003inference', 'obuchowski1997nonparametric', 'perez2018film', 'wilkinson2003proposed', 'yau2012global']
A8 reftype: {'peer-reviewed': 38, 'dataset': 2, 'preprint': 5, 'proceedings-preface': 1, 'guideline': 2}; primary (peer-reviewed incl. guideline articles) 40/48 = 83.3% (>= 80%: PASS); total >= 15: PASS
    non-primary: ['bertinetto2021preregistration', 'chanda2026interpretable', 'nakayama2024mbrsetphysionet', 'nakayama2026brsetphysionet', 'raghu2025insight', 'restrepo2024dfdm', 'samanta2025beyond', 'zhou2025generalist']
    Wikipedia/blog/lecture-note references: 0  -> PASS
```

