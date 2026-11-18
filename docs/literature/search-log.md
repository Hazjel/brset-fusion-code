# Search log: BRSET literature map 2023–2026

All searches were run on 2026-11-17 by the reviewer agent from public endpoints. No BRSET data were opened, listed or downloaded; only papers, preprints, abstracts, code READMEs and the public PhysioNet project page were read.

## 1. Dataset record and versions

| Source | What was read | Result |
|---|---|---|
| https://physionet.org/content/brazilian-ophthalmological/1.0.2/ (public page) | versions, DOIs, citation box, "cited by" | Versions 1.0.0 (8 Mar 2023), 1.0.1 (14 Aug 2024), 1.0.2 (27 Jul 2026). DOI v1.0.2 `10.13026/mysn-8b26`; DOI (latest) `10.13026/z9zv-g542`. Page asks users to also cite Nakayama et al., PLOS Digit Health 2024;3(7):e0000454 (`10.1371/journal.pdig.0000454`, PMID 38991014, PMCID PMC11239107). "Cited by 89 publications" (citation data from OpenAlex). |
| Version DOIs seen in citing papers | | v1.0.0 `10.13026/xcxw-8198` (e.g. dos Reis et al. 2024 reference list); v1.0.1 `10.13026/1pht-2b69` (e.g. Tabibu & Abhyankar 2026, Tan et al. 2026). |
| https://physionet.org/content/brazilian-ophthalmological/citations/1.0.2/ | full "cited by" list | 89 publications of any version or the primary paper (OpenAlex-based; subsumed by the OpenAlex queries below). |
| OpenAlex work records | | PLOS DH paper = `W4400525832` (cited_by_count 86 at query time); PhysioNet record = `W6884850852` (60; the 1.0.0 and 1.0.2 DOIs resolve to this one work). |
| Related records | | Medrxiv preprint of the dataset paper (`10.1101/2024.01.23.24301660`); DR labelling protocol, OSF `10.31219/osf.io/puznm` (2023); mBRSET on PhysioNet `10.13026/qxpd-1y65` and Scientific Data `10.1038/s41597-025-04627-3`; "Embedding-Based Representations for BRSET and mBRSET" PhysioNet `10.13026/evz5-0948` (2026). |

## 2. Citation and keyword queries

| # | Source | Query | Hits | Notes |
|---|---|---|---|---|
| 1 | OpenAlex | `filter=cites:W4400525832` | 85 | all retrieved |
| 2 | OpenAlex | `filter=cites:W6884850852` | 59 | all retrieved |
| 3 | Semantic Scholar | `paper/DOI:10.1371/journal.pdig.0000454/citations?fields=title,year,externalIds,venue,abstract&limit=1000` | 21 | paper record: citationCount 21 (index lags OpenAlex); all 21 already in the OpenAlex set |
| 4 | Semantic Scholar | `paper/search?query=BRSET` and `BRSET fundus` | n/a | HTTP 429 (rate limit) on both attempts; not available without an API key |
| 5 | OpenAlex | `search=BRSET` | 342 | all retrieved (2 pages) |
| 6 | OpenAlex | `search=Brazilian Multilabel Ophthalmological Dataset` | 130 | all retrieved |
| 7 | OpenAlex | `search=Brazilian ophthalmological dataset fundus` | 928 | first 200 by relevance retrieved; kept only records whose title/abstract mention BRSET / Brazilian Multilabel |
| 8 | OpenAlex | `search=mBRSET` | 129 | all retrieved; used to find BRSET+mBRSET papers |
| 9 | OpenAlex | `filter=fulltext.search:BRSET,from_publication_date:2023-01-01` | 170 | full-text n-gram index; many false positives ("Brøset Violence Checklist", oncology papers) |
| 10 | OpenAlex | combined terms, from 2023: `BRSET diabetic retinopathy` / `multi-label` / `foundation model` / `fairness` / `sex prediction` / `image quality` / `macular edema` | 115 / 98 / 95 / 52 / 41 / 111 / 61 | counts only; these are subsets of query 5 by construction (same `BRSET` token), which was screened in full |
| 11 | Europe PMC | `"BRSET"` | 43 | searches full text of OA articles and preprints |
| 12 | Europe PMC | `"Brazilian Multilabel"` | 18 | first attempt returned HTTP 503; retried |
| 13 | PubMed | `BRSET[tiab] OR "Brazilian Multilabel Ophthalmological"` | 15 | |
| 14 | arXiv API | `all:BRSET` | 7 | http endpoint returned empty; https worked |
| 15 | arXiv API | `all:"Brazilian Multilabel Ophthalmological"` | 2 | |
| 16 | arXiv API | `all:mBRSET` | 4 | |
| 17 | GitHub | repository search `BRSET` | 33 | about half unrelated ("BRSetup", "BRSettings"); code-only repos are listed in section 4, not as studies |
| 18 | Papers with Code | `paperswithcode.com/dataset/brset` | n/a | site redirects to huggingface.co/papers/trending (service retired); not searchable |
| 19 | Web search (6 queries) | "BRSET fundus dataset diabetic retinopathy benchmark foundation model evaluation"; "BRSET sex prediction fundus fairness deep learning"; "BRSET retinal foundation model RETFound linear probe results"; "BRSET Brazilian dataset diabetic macular edema foundation model arXiv 2510.07277"; "BRSET image quality assessment fundus deep learning"; "BRSET multi-label retinal disease classification ResNet ViT results 2025" | 4 new candidates | arXiv 2509.03421, 2506.22149, 2507.09640, 2510.07277; all checked in full text (none included, see excluded list) |
| 20 | Crossref | `api.crossref.org/works/<doi>` for 37 paywalled candidates | 25 abstracts improved | used only to read abstracts |

## 3. Screening flow (counts checked with a script against the CSV files)

| Step | n |
|---|---|
| Records retrieved (queries 1–3, 5–9, 11–16, 19; GitHub excluded) | 1,229 |
| Unique records after de-duplication, year 2023–2026 and relevance pre-filter (citing work, or title/abstract/full-text hit for BRSET) | 211 (207 database + 4 web) |
| Removed before screening: obvious full-text-index false positives (non-ophthalmic papers matching "BRSET") | 36 |
| Screened on title/abstract | 175 |
| Excluded at title/abstract | 66 |
| Assessed on full text (or abstract only when full text was inaccessible) | 109 |
| Excluded after full-text assessment | 19 |
| **Included studies** | **90** (68 full text, 22 abstract-only) |

Excluded reasons (`brset-excluded.csv`, 85 rows): review/survey 20; full text inaccessible and abstract does not state BRSET use 20; code/data/registration deposits 9 (+1 registration duplicate); OSF project or registration without a public manuscript 2 (kpszm, apzjx; OpenAlex labels both as preprints, checked through the OSF API on 2026-11-18); BRSET only in references 9; mBRSET only 9 (incl. 2 found in full text) plus the mBRSET dataset paper; other dataset / off-topic 9; web-search hits without BRSET 3; dataset documentation 1; protocol 1.

Full text was obtained from arXiv, Europe PMC / PMC, medRxiv, Research Square, publisher open-access pages and OpenAlex `best_oa_location`. Extraction was keyword-guided (windows around BRSET, split, metric, calibration, code terms), not a line-by-line read of every paper; fields marked `nr` mean "not found in the sections searched".

## 4. Access problems

- MDPI (`mdpi.com`): HTTP 403 for automated access. Affected: Rispoli et al. 2026 (MAKE 8:299) and Mwavu et al. 2026 (Information 17:552); both kept as abstract-only.
- Wiley (`onlinelibrary.wiley.com`) and Royal Society (`royalsocietypublishing.org`): HTTP 403; Zhang et al. 2026 (IJIST) and Nielsen et al. 2025 (Proc R Soc B) are abstract-only.
- IEEE Xplore, Springer LNCS, ACM, SPIE, Elsevier, IOP: paywalled; abstract-only where the abstract states BRSET use, otherwise listed as unverifiable.
- OSF records kpszm and apzjx: OpenAlex lists them as preprints, but the OSF API (checked 2026-11-18) shows kpszm is a project page (protocol PDF, code, outputs) and apzjx is a registration; neither has a public manuscript. Both moved to the excluded list.
- Semantic Scholar search API: rate-limited (429).
- No attempt was made to bypass any block (no browser spoofing, no mirrors).

## 5. Code-only GitHub repositories mentioning BRSET (not counted as studies)

`luisnakayama/BRSET` (official), `luisnakayama/mBRSET`, `dsrestrepo/mBRSET`, `dewigould/BRSETMultiLabelOpthalmology`, `gabjp/few-shot-BRSET`, `hulmanlab/brset_mlcp`, `MarcosMF86/OCDR-Classification`, `ikhan-apu/BRSET-multilabel-benchmark`, `ikhan-apu/brset-fairness-audit` (BECITHCON 2026; paper not found), `abayomiallia/brset-reliability-quality-camera-uncertainty` (pre-registration only), `nadiryounes/brset-fellow-eye-reliability`, `Sahith59/brset-convnextv2`, `senaye-hindeya/EfficientNet-B4_for_Multi-Label_Retinal_Pathology_Classification`, `AmirForootanAC/BRSET-Multimodal-SSL`, `smartlele9388/brset-mbrset-transfer-analysis`, `Kwakuabu/brset-dp-pipeline`, `diwakardkk/BRSET_metadata`, `alexsalman/brset_project`, `andrvet1996/Retinopatia-diabetica`, `nikhithachaparla/brset-retinopathy-analysis`, `Dhruv2422/Reliable-Clinical-Decision-Support-A-Failure-Aware-Multi-Agent-System`. Repository READMEs were not used as evidence for any number in the tables.
