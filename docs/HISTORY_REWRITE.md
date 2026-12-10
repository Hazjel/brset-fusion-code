# History rewrite of 2026-12-10

On 10 December 2026 the git history of this repository was rewritten. This file records what was done and maps every old commit hash to its new one.

## Reasons

There are two reasons, one for each folder that was removed.

- **`figures/samples/`: credentialed data.** BRSET is distributed through PhysioNet under the PhysioNet Credentialed Health Data License 1.5.0, and its data use agreement does not allow the photographs to be shared. Five BRSET fundus photographs had been committed on 2026-11-19 as examples. The repository is now public, so they had to be removed from the whole history, not only from the latest commit.
- **`paper/`: double-blind review.** The manuscript of the study is under double-blind peer review. The public repository holds the code only, and the manuscript was moved to a separate private repository.

The owner of the repository and the supervisor approved the rewrite.

## What was removed

- The folder `figures/samples/` in every commit: five fundus photographs (`icdr0_1.png` to `icdr4_1.png`, one per ICDR grade) and their `README.md`.
- In every version of `notebooks/fm_results.ipynb`: the outputs of the one code cell that displayed those photographs (the cell whose source reads `SAMPLES` / `figures/samples`). The cell sources were not changed by the rewrite.
- The folder `paper/` in every commit: the manuscript, its tables and notes, the script that built the tables, and the submission files.

Nothing else was removed or changed by the rewrite. The commit after the rewrite makes the working tree follow: it replaces that notebook cell with a note, makes `.gitignore` ignore `figures/samples/` and `paper/` as whole folders, leaves the export command (`python -m brset_fusion.samples`) for the local use of the data holder only, and removes the test that checked the manuscript against the reports (`tests/test_paper_numbers.py`), because the manuscript is no longer here.

## Tool

[git filter-repo](https://github.com/newren/git-filter-repo), run on a mirror clone of the original history, with:

- a path filter that drops `figures/samples/` and `paper/`;
- a blob callback that parses each version of the notebook and empties the outputs of the cells whose source reads `SAMPLES` or `figures/samples`. A notebook version without such outputs is left byte for byte as it was.

## What did not change

- Dates: the author date and the committer date of every commit are the same before and after the rewrite. The same holds for the author, the committer and the commit message, with one exception: where a commit message cites the hash of a rewritten commit, git filter-repo replaced the cited hash with the new one (10 messages). This was checked for all 130 commits that remain, when this file was written.
- Content: for every commit, the files of the old and the new commit differ only in `figures/samples/`, `paper/` and `notebooks/fm_results.ipynb`. This was also checked for all 130 commits.
- The 61 commits that are not descendants of the commit that added the photographs keep their hashes, and so do the tags, which all point to such commits.

What did change:

- 4 commits no longer exist, because they changed nothing outside the removed folders and nothing was left of them:

| Date | Old hash | Touched only |
|---|---|---|
| 2026-11-19T14:23:13+07:00 | `db65232b178a41501c2320ac50c22a958cdc5b49` | `figures/samples/` |
| 2026-12-04T22:59:03+07:00 | `692d9c66fb4de3ee70ebc59f331f23ddb842f7d6` | `paper/` |
| 2026-12-10T17:58:27+07:00 | `a235b20c0bb033987f66052400d1f66514fc889e` | `paper/` |
| 2026-12-10T18:57:04+07:00 | `a22dc1aec99890f45bc3cdc397a2f3096332718c` | `paper/` |

- The first of them, `db65232b178a41501c2320ac50c22a958cdc5b49`, is the commit that added the photographs. Every commit after it that remains has a new hash (69 commits), because a commit hash covers the content of the commit and the hashes of its parents. These are all the commits of the branches `main` and `Hazjel/revisi-jiim` made after 2026-11-19T14:23:13+07:00. Commits made before that time keep their hashes.

## Old hashes inside committed files

Some report files that were committed before the rewrite record a commit hash inside their content, as evidence of which code produced them or of what was locked before a result was seen. Examples are `reports/*/holdout_lock.json`, `reports/*/final_holdout.json` and `final_holdout.md`, the `*_selection.json` and `*_cv.json` reports, `reports/*/split_audit.json` and `split_audit.md`, and the lock and report of the external validation (`external_mbrset_lock.json`, `external_mbrset.json`, `external_mbrset.md`; these are on the branch `Hazjel/revisi-jiim`). These files were not edited: they record the history as it was, and the hashes in them are the **old** ones. A few comments in `src/` and `tests/` also cite old hashes. Use the table below to find the commit that an old hash names today. The commit it leads to has the same date and the same content, apart from the removals listed above.

`docs/STATUS.md` cites the **new** hashes.

One later edit, made on 2026-12-10 when the repository was put into English: the note on the backbone in eight of these report files named a person, and the name was removed from that one line (it now reads `a supervisor decision (2026-11-21)`). No number and no other line changed. The eight files are `stage4_cv.json`, `stage4_cv.md`, `final_holdout.json` and `final_holdout.md` in `reports/diabetes_icdr2_fm_full/` and in `reports/all_icdr2_fm_full/`. The two `stage4_selection.json` files keep the original wording of that note, because `holdout_lock.json` records their sha256; the recorded hashes still match.

## Branches

| Branch | Old tip | New tip (after the rewrite, before the follow-up commit) |
|---|---|---|
| `Hazjel/revisi-jiim` | `a22dc1aec99890f45bc3cdc397a2f3096332718c` | `9bd6e4ef4ab83e8de76bd49aa7be547ac1d982f9` |
| `arsip-2026-11-17` | `643539c63c08bc76c47d6ecb77b5ee55064e5ada` | `643539c63c08bc76c47d6ecb77b5ee55064e5ada` |
| `main` | `4552abeb04c7f3374cfe8bf798afda1f8f787506` | `301393ed4ef6bfbe60f4e4a05914ae464b810ff8` |

The old tip of a branch can be a commit that no longer exists; the new tip is then the last commit before it that remains. The tags (`arsip-2026-11-17`, `sap-phase2-v1`, `sap-phase2-v2`, `sap-phase2-v3`, `sap-phase2-v4`) did not move.

## Commit map

All 134 commits that the repository had before the rewrite (all branches), oldest first: 61 unchanged, 69 with a new hash and 4 removed. The date is the committer date as stored in the commit. "same" in the new-hash column means that the hash did not change. The message is the one the commit has now.

| Date | Old hash | New hash | First line of the commit message |
|---|---|---|---|
| 2026-11-13T01:47:49+07:00 | `1291aae3c4b9b66131bba721ee4b74138b883a90` | same | chore: initial commit |
| 2026-11-13T02:07:15+07:00 | `5d9258b04183d5aeb7a24d8d1e260de5538184e6` | same | feat: phase 1 pipeline with synthetic tests |
| 2026-11-13T02:31:45+07:00 | `26f2c96b1f5e9df4fbb035c88e1b8cf57bcde032` | same | fix: review round 1 (output paths, schema allowlist, suppression, val split) |
| 2026-11-13T02:54:45+07:00 | `2be061a9760549c91aa04fb143822233a9861fcd` | same | fix: review round 2 (export gate, schema.numeric allowlist, split preflight) |
| 2026-11-13T03:06:32+07:00 | `78b3733eb530232788937e0bc1bc647cc806d9f2` | same | Merge branch 'Hazjel/p1-pipeline': phase 1 pipeline with synthetic tests |
| 2026-11-13T03:27:23+07:00 | `e31cafa571c742a8f179c36ea023abe3a6f1e629` | same | docs: point example config at the physionet CLI output folder |
| 2026-11-14T11:00:22+07:00 | `6c27d3b19373f5d440291413e0a7a1a7f3d224be` | same | feat: schema.rename for v1.0.2 headers; list extra columns when columns are missing |
| 2026-11-14T11:15:27+07:00 | `fdf2e8930b9bcbae4699a04c52039db856410a7c` | same | fix: schema.rename review round 1 (mapping guard, duplicate message, null-to-disable note) |
| 2026-11-14T15:54:47+07:00 | `c3984b51a37b2ab1c3d3e231cc11dbb7d74b828d` | same | feat: accept decimal-comma numerics; count unreadable images and keep them out of the cohort |
| 2026-11-14T16:09:10+07:00 | `99e66bf90c8afcf601ec90ceb6bf97de21d7da82` | same | fix: review round 1 (hint when the unreadable list is absent, close image handles, tighter decimal-comma test) |
| 2026-11-15T03:15:53+07:00 | `d9f11fdadd368dbd8f01c227d900c35f108d2846` | same | docs: add full-run results (aggregate reports for diabetes_icdr2, diabetes_icdr1, all_icdr2) |
| 2026-11-15T03:53:49+07:00 | `a24cc5d337d587a79dd4e2bc8062ecac9662d65d` | same | docs: phase-2 protocol and statistical analysis plan (draft for PI approval) |
| 2026-11-15T04:12:07+07:00 | `092bb6f1302b89036e94f763e5e290bbaea9564e` | same | docs: SAP phase 2 v0.2, review round 1 (inference rule, margin as PI decision, three-state outcomes, calibrator spec, citation and mapping fixes) |
| 2026-11-15T04:24:52+07:00 | `352beac19257e00f68622bf960d989984c86edc0` | same | docs: SAP phase 2 v0.3, review round 2 (frozen S1 gate with binomial bound, stop-and-reapprove fallback, two-step freeze, H5/H7 wording, logit thresholds, metadata canonicalisation, citation fixes) |
| 2026-11-15T04:36:28+07:00 | `0b2cd45281596747e9a8c96a4999727e46fce117` | same | docs: SAP phase 2 v1.0, design approved by PI (D1 delta 0.02, D2-D18 as recommended) |
| 2026-11-15T05:13:26+07:00 | `ee1250a251c2be5e357b65748db41beee376ea2f` | same | feat: S1 intervals (a, b), joint H1 rule, Clopper-Pearson bound and the frozen S1 generator with tests |
| 2026-11-15T11:07:52+07:00 | `aac805550b89af5023311e6b1ad882a9963a18b3` | same | feat: S1 feasibility check and timing-only benchmark; README subsection on running S1 |
| 2026-11-15T11:16:09+07:00 | `0a08cf3e9ef0d0cf8cdb1c1e99120ec4bbf5e103` | same | docs: SAP phase 2 v1.1, S1 generator revision after infeasibility (pre-run version change; design re-approval needed, tag sap-phase2-v2) |
| 2026-11-15T11:33:52+07:00 | `b93835e491e673ed26c7411e5e9ad95c61487b02` | same | docs: SAP phase 2 v1.2, S1 truth accounting with independent reference populations, fixed tau/lambda search, surrogate qualification, citation fixes (pre-run version change) |
| 2026-11-15T11:44:11+07:00 | `7a329a3d25ccadc1f91edb4b92b17624e7c5b662` | same | docs: SAP phase 2 v1.2 design re-approved by PI (D19, D20 as recommended) |
| 2026-11-15T11:44:50+07:00 | `dcc70ff5c251c6ca6a6f24d365330afc3cbda56d` | same | Merge remote-tracking branch 'origin/main' into Hazjel/office-brset-s1-sim |
| 2026-11-15T12:36:58+07:00 | `340d8549a3f7dbd8c4ec14358c8da17c8fc0eaec` | same | feat: S1 v1.2 generator (second latent, lambda knob, F missingness by diabetes status), fixed lambda/sigma/tau search, truth on 10 reference populations; tuned params |
| 2026-11-15T12:47:23+07:00 | `b3d2014e506d13053e0d136ad9326fc23513f87d` | same | docs: S1 v1.2 truth estimates (scenario 9 inconclusive after retune), timing and benchmark |
| 2026-11-15T12:55:10+07:00 | `0fcb40a1dff2f443b182cce06c5762df0fb9959f` | same | docs: SAP phase 2 v1.3, S1 tuning rule with two-stage search and SD-sized placement draws after v1.2 S1 was inconclusive (pre-run version change; re-approval needed, tag sap-phase2-v3) |
| 2026-11-15T13:04:19+07:00 | `992c33b0842a30b1d51c788376c6d658ebeebf35` | same | docs: SAP phase 2 v1.3 pre-approval revision (truth draw budget 20,000, Stage B precision wording, cost labels) |
| 2026-11-15T13:08:57+07:00 | `b1e81945a331ee088309d855f6eb9ab9c8e84c67` | same | docs: SAP phase 2 v1.3 cost wording correction (truth cost cases, four-candidate adverse case) |
| 2026-11-15T16:34:08+07:00 | `21986b085a668bcd33960d5d43a6f54c4b43e654` | same | docs: SAP phase 2 v1.3 design re-approved by PI |
| 2026-11-15T16:35:07+07:00 | `54dbefe8e11906e73b504e313f0154f8aedec528` | same | Merge remote-tracking branch 'origin/main' into Hazjel/office-brset-s1-sim |
| 2026-11-15T16:59:24+07:00 | `32ac679e764863aa9a3dc614c481708755760458` | same | feat: S1 v1.3 two-stage search, confirmation loop with cumulative counters, 20,000-draw truth budget, late-like truth, confirmed-candidate routing, overall gate, resume and timing split; v1.2 outputs moved to sim/s1/superseded_v12 |
| 2026-11-15T19:50:23+07:00 | `3afa031e965d5bf335fbec0fcd83f12725241732` | same | docs: S1 v1.3 Stage A results (params.json) |
| 2026-11-15T22:19:00+07:00 | `73e82b289e128264a634e9deab9ba6bb1e165f3b` | same | docs: S1 v1.3 truth confirmations (18/18 pass; scenario 18 on its retune), timing and benchmark |
| 2026-11-15T22:19:13+07:00 | `21e458561f3549676aa59b0be9966f892443c312` | same | chore: ignore S1 progress files |
| 2026-11-15T22:46:34+07:00 | `497bbb624ec501980f2b2d4ea7b777fe0e32b7b1` | same | fix: S1 overall decision needs confirmed truth for all 18 scenarios; resume survives interrupted writes (truncated final record, atomic JSON); Stage-B chunks streamed to the store; truth-calculation counter; regression tests for reference attempt and no-recompute |
| 2026-11-15T23:15:08+07:00 | `d362f587e5f13a476754707f0dea6494c89dbf16` | same | docs: clarify the task as image-level classification, not object detection (editorial, PI request) |
| 2026-11-16T09:49:26+07:00 | `af1228474b7b069a45e8df3713fb9a982df73db0` | same | docs: SAP phase 2 v1.4, H1 decided by interval (b) at one-sided 0.0125, S1 v2 re-validation with boundary truth at delta, pre-specified fallback to nominal intervals (pre-run version change; re-approval needed, tag sap-phase2-v4) |
| 2026-11-16T10:05:21+07:00 | `d6ba754cd4a100473b362e76c2ed2af5f01b55a7` | same | docs: SAP phase 2 v1.4 pre-approval revision (boundary gate counts against a conservative upper truth bound, 40 reference populations, Holm levels) |
| 2026-11-16T12:01:14+07:00 | `6b7f389d18121a027cb70fd1b93612b562c21f48` | same | docs: SAP phase 2 v1.4 final pre-approval edits (S1 v2 confidence layers, KEP ethics gate in D15, phase-1 ethics limitation) |
| 2026-11-16T12:02:17+07:00 | `202a814896c000d7e05e167d8bc6098c0f460c2e` | same | docs: SAP phase 2 v1.4 design re-approved by PI |
| 2026-11-17T01:29:57+07:00 | `307e795c1ca8ecc766282b195fa087065e17edc9` | same | docs: literature review on image + clinical metadata fusion for referable DR (48 references, Theory/Trends split, BibTeX) |
| 2026-11-17T02:03:45+07:00 | `103d0a6b663856bf557f955846df8d719431acf0` | same | docs: literature review fix round 1 (own-words rewrites, citation corrections C-1..C-8, Bai 2021 added, four screened exclusions, SAP limits in 0.1/5.1/6, H1 null stated) |
| 2026-11-17T03:39:44+07:00 | `cca2ad62aad2e1d867b1b0b0ac5407086a091eba` | same | docs: literature review r2 nits (Rom comparators, Lakens/Simonsohn attribution, CLAIM item 20 quoted, Nderitu sentence reworded) |
| 2026-11-17T10:51:58+07:00 | `66394ce79ca80252ab37640abd7da9a4440f6e8c` | same | docs: literature review table in the Telkom form format (11 Scopus-indexed papers, 4 gap papers, index verification notes) |
| 2026-11-17T11:01:24+07:00 | `f48abd8a40b0db26ca76b8031828c00eb6d172b5` | same | docs: literature review table limited to 2022-2026 papers (Hou 2026, Kline 2022, Krones 2025, Wolf 2022 replace Wilkinson, Perez, Hsu, Bora) |
| 2026-11-17T11:10:50+07:00 | `643539c63c08bc76c47d6ecb77b5ee55064e5ada` | same | docs: literature review table citation fixes (Wolf 2022 baselines and repeatability t-test, FiLM vs concat margin, Rezaei percentage points, Kline wording, Dai problem cell, Bai exclusion note) |
| 2026-11-17T16:44:47+07:00 | `bc8c10e9061ccae04941024240df71c04145ec26` | same | chore: restart project; archive SAP, literature review, simulation outputs and reports in arsip-2026-11-17 |
| 2026-11-18T18:44:28+07:00 | `7bbaeaa8de4dcde77f027aaffc58208bbb0d2b1e` | same | feat: frozen foundation-model embeddings + logistic-regression probes (DINOv2-S/B, RETFound-Green) |
| 2026-11-18T19:41:16+07:00 | `5ad71cee1a8da239b41c869c1a909599b8a4bc02` | same | feat: full-data FM presets, test split only after selection, shared embedding cache |
| 2026-11-18T20:14:20+07:00 | `cbd4cf442d4dfc3ed6528b0380d03d3f1522f5ea` | same | fix: no test label or cached test embedding before selection; selection bound to the development data |
| 2026-11-18T20:37:35+07:00 | `21abc99aeab025aaca3d6d34e1bb9bff37dbc163` | same | fix: probe drops test patients' raw rows before the schema check; image ids validated as cache file names |
| 2026-11-18T22:27:41+07:00 | `aff366679a7997e6eca7241dd5955a132e23ea6b` | same | docs: literature review on main and a single project status file |
| 2026-11-19T01:19:30+07:00 | `3bb7b19e8abf42511f2044d4fa8a9b0e33f5a43b` | same | docs(status): smoke and pilot passed on real data (aggregate CV results) |
| 2026-11-19T02:16:03+07:00 | `9e0b74b6afeee99ea1245721161a0cd09aabcd9a` | same | docs(status): full diabetes-cohort CV selection (RETFound-Green) |
| 2026-11-19T03:39:20+07:00 | `37affcf9f5dc842d57096ec5929725cbed7f2f95` | same | docs(status): all-patient CV selection; stage 3 done (RETFound-Green) |
| 2026-11-19T03:47:29+07:00 | `cc2000616810db8c558b576fafe2916688e00853` | same | results: notebook of the stage-3 CV selection and the aggregate reports |
| 2026-11-19T03:57:53+07:00 | `95bd6377fd4fc35c2be1d115c4b46780e78e0f55` | same | docs(readme): repository map in Indonesian (folders, where to start, what is not in the repo) |
| 2026-11-19T03:58:08+07:00 | `3d41c7e736767baa06bf569afb0381246137fbee` | same | chore: MIT license for the code (BRSET data excluded, PhysioNet licence applies) |
| 2026-11-19T04:13:36+07:00 | `f20ac61d2aa915738dbc5a8d30ade25b67a71e69` | same | docs(status): target confirmed as AUROC >= 0.99; supervisor asks for sample fundus photos |
| 2026-11-19T04:32:31+07:00 | `59121d3fb3f0b11383c08f366c7d5c56ef788a8b` | same | feat(samples): owner-run export of de-identified example fundus photos per ICDR grade |
| 2026-11-19T04:53:00+07:00 | `7ea997b52260070df65d94bd3b447c106f4b3874` | same | fix(samples): fill every grade that can be filled; failed export changes nothing |
| 2026-11-19T05:11:56+07:00 | `ad54eb0e55ae29970e0c62b57c420bb9b282c560` | same | fix(samples): install the samples as one folder swap with rollback |
| 2026-11-19T13:43:52+07:00 | `ec3012a9f4834e0b2c42e69ebecbb39b0d251e98` | same | docs(status): sample fundus export merged; owner export and check steps |
| 2026-11-19T14:23:13+07:00 | `db65232b178a41501c2320ac50c22a958cdc5b49` | removed (no new commit) | (removed; it touched only `figures/samples/`) |
| 2026-11-19T14:23:29+07:00 | `dcfbd79efcff6539a5e91971af2ea61cceff80fd` | `be5a3da0c38796a0da80095d74bd29dd48889425` | docs(status): sample photos committed |
| 2026-11-20T11:26:50+07:00 | `e4a95cd11327e7bcbc75ffec6f9a531f002002f1` | `76067bec5845b24145a8b85a8d18e6f3c71f1d1b` | feat(replicate): Araujo & Navaux 2026 MobileNet replication (labels, tfrecords, train, aggregate) |
| 2026-11-20T11:57:13+07:00 | `b98f7f9ebf3ea7abba4fae3d6bf7aba779410937` | `2192fd4a2b15feec8cc6f2e3a7af09cd945d0515` | feat(replicate): one fixed split, stop after epoch 100, target read at the same epoch |
| 2026-11-20T12:22:05+07:00 | `b4db19091b8a80706faa51dffe0d48945c34366c` | `af4e5cd41a8eea75b9f39a0620c8428ffa73a7f3` | fix(replicate): verdict only for the paper's protocol; flag cohort counts that differ |
| 2026-11-20T14:23:58+07:00 | `6db8a0968ad932d06991637ca40500d7c88aedf8` | `d476b21daabb9c7cff6fd11a94fa826fdd239694` | replicate: choose label icdr2 (585 vs paper 550) with count-mismatch note; add aggregate label counts |
| 2026-11-21T10:29:20+07:00 | `5399287c3ecaaf408573b1ed324c82743be5a6cd` | `b46a3cb98c1f04b98eb25462d97d20143287f1a5` | docs(status): replication skipped with supervisor approval (measured compute); DINOv2-B chosen for stage 4 |
| 2026-11-21T10:44:42+07:00 | `0b6851a787a2e3dac09a5c2b182a245b5c79a9a4` | `998cc315d59de2c13885c1bf3a7190906e21b605` | chore: remove the Araujo replication code (skipped with supervisor approval; recoverable from d476b21) |
| 2026-11-21T12:01:13+07:00 | `83fe67f2684f41f1240dff34fd21a20719b00744` | `e98f9db22dd7c1510ec36c5f733813356224328e` | feat(stage4): quality labels (K1) and two-eye fusion (K2) on DINOv2-B embeddings, tuned inside each CV fold |
| 2026-11-21T12:33:51+07:00 | `2c5e037bb7e87a18e810b15d723be98597388ae7` | `fc8c60d2b1fac65606df473bb8d35263bcdc5bfb` | fix(stage4): isolate inner-CV preprocessing, require a complete embedding cache, mark QF exploratory |
| 2026-11-21T13:36:12+07:00 | `1602795be89c8de08b0450db558ed5f6df06ba5c` | `5491d7763b37e8904d61d44ff3deec0fc6da145c` | results(stage4): CV on real data (owner run); K1 no gain, K2 mean fusion F1 > max F0; final list Q0 + F1; notebook section 6 |
| 2026-11-21T15:04:18+07:00 | `1927314bd3f1468b48c6cc5f169a6e6d0315cc3a` | `2507ba0540f1c2e085eaef6bd4d5a86990b16cdc` | figures: method diagrams (7-step workflow, architecture, encoder block), drawn schematic fundus only; captions |
| 2026-11-21T15:23:03+07:00 | `1b5229d732c966ef877cf868f737e041a7875d5d` | `2fce48ab899c10c8b02152df21c6e4399eaf1af3` | feat(preproc): DINOv2-B preprocessing check, centre crop vs squash vs pad, on the stage-3 folds |
| 2026-11-21T15:49:31+07:00 | `5715aea38652567f8c3626668b4f9d4fc0353ce1` | `8600712d71a09b7d23710691146912b9386f9ab0` | fix(preproc, stage4): hide small cache counts in the preproc reports; variant provenance and cache message in stage 4 |
| 2026-11-21T16:01:41+07:00 | `543220ca359d1e8816b7b2abde11f6c4c43dcb95` | `8b4f6eb7a6c400096f87b90d0af4bf89a4d5fef2` | fix(stage4): variant backbone note states the input neutrally and quotes the preprocessing selection |
| 2026-11-21T17:21:57+07:00 | `43aacb53bd3de389b9f5f8b641e021bb491fdd49` | `ef29dbdff8adb8920c71a3b9783c909a7848d4a8` | results(preproc): crop vs squash vs pad on real data (owner run); crop stays, no difference; sensitivity analysis |
| 2026-11-21T17:28:28+07:00 | `fc8c56b4f7a9213cecce877ecc43302ad88dd528` | `50fdc58b7f4f5c6a9c4bb96f92b424d1c2c53913` | docs(status): contribution status K1-K4 after stage 4 and the preprocessing check |
| 2026-11-21T17:31:33+07:00 | `aeb57d3daff13acca002bbf111a8db421645998c` | `1c7733ced85c5e86785dc3b27e80e5cf81d9739b` | docs(readme): methodology and architecture figures with short descriptions |
| 2026-11-21T17:31:54+07:00 | `cb54a4d2494c24d5114918dc8d013b9c2e297c2b` | `93c8319a0aa8f5253f9653b7837dbc2dd9678442` | docs(readme): methodology and architecture figures with short descriptions; diagrams folder in the table |
| 2026-11-21T17:45:30+07:00 | `223fbc12345f3e692a7c2b6760ed77a0d2ef6265` | `df04fa771f9275004fb49aebc515ed0a0b985cbb` | notebook: show the owner-checked sample photos as a cell output (GitHub does not resolve relative markdown images); guard allows figures/samples only; README: new research question |
| 2026-11-21T18:16:29+07:00 | `8e918ce97af58d54d2e502f9d834e54e4592b30f` | `923508324b414bd69f4218fbb6b08bef1b5e8c7c` | k3: effect of evaluation choices on AUROC (K3a image-level vs patient-level split, K3b diabetes status as input) |
| 2026-11-21T18:39:45+07:00 | `30a5d94bd8b8e97ec86110206a7780ced2a1b88f` | `e346cbff54e94e72853884ee5d6f6990e71b4aa2` | k3: K3b sensitivity pair without missing indicators, age-missing row, no 'lower bound' claim (review) |
| 2026-11-21T18:52:22+07:00 | `2b3c75ea2adc39e018a4114c340af8927b507b20` | `d1aee650d677e92d64e8cc645be846734a9e04bd` | k3: wording only (review r2): the primary difference CAN be smaller when the age-missing indicator carries diabetes information; the sensitivity pair drops ALL missing indicators (age and sex), so it is not an age-only ablation |
| 2026-11-21T21:41:13+07:00 | `a70cb825e78947f7eae5f024ddabdd57275ea870` | `189064f5a2de6145aa2c0e2fa959d3330ce561d7` | results(k3): image-level split and diabetes-status input on real data (owner run); STATUS |
| 2026-11-22T01:02:53+07:00 | `feb825570b1a25eee3f98b4b61ef6275a0906942` | `3d50b206600f88a00055160d11c88f0f54da629c` | cnn_cv: fine-tuned EfficientNet-B0 baseline on the stage-3 CV folds, against the frozen DINOv2-B probe (Q0) |
| 2026-11-22T01:22:53+07:00 | `9373cb91241d8871673fdb0388584d3303f6566a` | `aa7116e63a7906899dc530a2f9269cde93789cfe` | cnn_cv: resume fingerprint covers device, AMP in use, num_workers and the image cache; a mismatch names what changed (review) |
| 2026-11-22T12:49:53+07:00 | `cf3471caf139eb6c73efc7aafef7f26142c3d121` | `fd43449215d8d607408c67e4bd49251b24fe3b0d` | results(cnn_cv): EfficientNet-B0 fine-tuned vs frozen DINOv2-B on the stage-3 folds (owner run); no significant difference |
| 2026-11-22T18:28:42+07:00 | `13aa6518cb766a743d398b26f17c737c68e6a864` | `5d52783338237d6dc151fffc94f09651f49362d0` | holdout: final holdout, once per patient group (Q0 per image, F1 per patient; F0, RETFound-Green and the fine-tuned CNN as secondary rows) |
| 2026-11-22T18:28:42+07:00 | `141259575a9d130e6cdfa9747dd87096291807cd` | `a5856fa665ba9b62bfc9c0dfeb50490c7d201e78` | probe: fit_probe returns the fitted stage-3 probe; fit_predict calls it (no change in behaviour) |
| 2026-11-22T19:12:34+07:00 | `706ef0b87e9b0fdf73203dfc3e00f23b60216a29` | `fa005fee949efd6a3d4161f597b4a808b4d181e4` | holdout: review round 1 (what the lock claims, run mutex, frozen snapshot for a resume, CNN checkpoint checked before the lock, crash-safe finalisation) |
| 2026-11-22T19:23:13+07:00 | `b25dcc5db27af11af90d7975e089d1aee268ce88` | `4806274d255385325297c292de70105620ae6f5e` | requirements: pin filelock and joblib, which holdout.py imports directly (review r2) |
| 2026-11-22T20:54:05+07:00 | `4dc48b9c4a222fce7049d1e1db2f1ecf23f2415c` | `a608d595bc33af69f308c1badc61e1cd17c25761` | notebook: plain-language pass (glossary, how to read, what it means; 'beda nyata' instead of 'bermakna'); notes updated |
| 2026-11-22T21:40:52+07:00 | `05449318682d2f0772a0a529a645afb16fcc6bd8` | `b5665f3d12f49aed34eafeafa141c157f56f97d8` | results(holdout): final test-split evaluation, attempt 1 of both cohorts (owner run); lock files committed |
| 2026-11-23T01:20:46+07:00 | `89d5b4c43ee55b9fac40c04eaec3814295c12a6e` | `43db6a76db42c41313f3ef6e4b211c8f96ea6603` | docs(readme): legend of codes and terms (K, Q, F, M/D/A, P/I, crop/squash/pad, splits, metrics); holdout marked done |
| 2026-11-23T12:57:05+07:00 | `f17922434dcc758e0b63dfab08c31951f7804a6f` | `354d2089689aa8b3ac01f81a0d79612a14d62e43` | preproc ablation (CV only, after the holdout): retina crop, CLAHE, Ben Graham, 518 px |
| 2026-11-23T12:57:12+07:00 | `fb72109a85bebf52cd11585b026c8ea972a4b4fd` | `62952b92ef1873794e1a1ded1e8c4f781661997b` | notebook: preprocessing.ipynb (crop/squash/pad and the ablation, plain language); README and STATUS for the ablation |
| 2026-11-23T14:02:09+07:00 | `ac6567071cea4101e09d6e3296cc253108432d78` | `6da58df5fe4da1939d7c1537d66ab5eb1b01f1f4` | review round 1: Graham edge bands, notebook guard at execution time, no equivalence wording |
| 2026-11-23T14:20:05+07:00 | `f5b3b65e6ba7f2bad4bcde545dc559f18ae826da` | `46a1eaed4e376509e189ee1e407fa78b2f8f17c6` | review round 2: Graham blur normalised inside the retina field (no lost band); STATUS wording |
| 2026-11-23T14:58:52+07:00 | `7dd714d30654c274fbc4edbd957a3bf4aa33a476` | `b763c42edc4f7679a1970ae4f846ef7de2a3cd0d` | notebook guard: decide on the state at the time of the access (QA round 2), relative PYTHONPATH (review round 2) |
| 2026-11-23T15:48:24+07:00 | `3c205b53d9e5ef8c26b2c9b909a3d6e2c6951008` | `98a5c08c12ad974bf16c2dca0b94c147677bdde3` | notebook guard: a listing outside the root only in library folders or a start-up sys.path folder (QA round 3) |
| 2026-11-23T17:28:01+07:00 | `25f041571d7db4b75e36c75198a3d35f2ff2a6bf` | `cd50c9d287fdac09b8be9f83e0fb888493201d9b` | EDA: aggregate data statistics (Table 1), literature statistics, figures and notebook |
| 2026-11-23T18:51:02+07:00 | `899dd14848d1ac278970fe0e0e0a4c2a784fb83a` | `63f3a6ccb5fa7708349d1c050c80269103a0c9b6` | EDA review round 1: cross-table suppression, development part from development rows only, endpoint evidence |
| 2026-11-23T19:49:38+07:00 | `36a9e74b48cd6766d9d60769599e3acf8731e6d6` | `09c5315e7b96cac3302d622edd8961397ead7d11` | EDA review round 2: small categories are merged, nothing is hidden (Manager decision) |
| 2026-11-24T00:20:42+07:00 | `d1381ce4b2012c17bb067ab4bb537937223b3a75` | `e0f314d0e041a07d1c0aeee6c0691d6f741ddc58` | EDA review round 3: every count rounded to a multiple of 5 on the way out (owner decision) |
| 2026-11-24T09:53:25+07:00 | `2ef2490d47900ec71157959a3c5aedc329b87442` | `dc0a5aa268fe221d2148a794a1f156ab96ee1c83` | EDA QA round 4: open-ended top category, no table with one category, stated limit |
| 2026-11-24T11:22:17+07:00 | `a0da32ba4948ec80efaeb32ba5453c70a0e53fdf` | `81c031ba699db8ce8a14f695551c9cfba393aa1a` | results: preprocessing ablation (CV only, after the holdout), both cohorts; preprocessing notebook re-executed; STATUS |
| 2026-11-24T13:03:09+07:00 | `df7fdc6490fc8068234ffb87b3b08c24a765fa0a` | `affe90a9473246a47dc7b8fe11cd5df598bdb8cd` | EDA labels: a merged row names what it holds, total-only tables, guard on recorded merges (owner decision 2026-11-24) |
| 2026-11-24T14:33:25+07:00 | `39df452b96a271e55ea09ab89a1e8f1193f915c1` | `d91593a38946aad795cf6018991d6ada7b8c2c22` | EDA detector: stop before writing when the printed counts fit one small count (owner decision after review + QA) |
| 2026-11-25T17:56:17+07:00 | `558e44e248053e4dc3909f4d1dfa302846e454cd` | `2babc04f2b1d84c9208a79f79ec8edcf6ba5a375` | results: EDA on the real data (owner run, both cohorts; detector passed), figures, notebook, STATUS |
| 2026-11-30T21:47:52+07:00 | `b3513a390878a00a0fa1376f7a16932889633200` | `4e2fcdb218eb4be303bb7203ccd2d81acfcad6a7` | paper: draft 1 (frozen foundation model vs fine-tuned CNN, referable DR on BRSET), tables built from reports/, NUMBERS map, number check |
| 2026-11-30T22:44:13+07:00 | `4552abeb04c7f3374cfe8bf798afda1f8f787506` | `301393ed4ef6bfbe60f4e4a05914ae464b810ff8` | paper: review round 1 (framing of clinical inputs and of the test split, primary analyses, final settings table) |
| 2026-12-01T04:00:24+07:00 | `1bf34a6a1c1d06844e71777ed9e8afb58452872e` | `ceecb9a31517165504a226bdd6472eb5b8cc4477` | paper: LaTeX is the manuscript source (Springer Nature sn-jnl), draft 1 archived |
| 2026-12-01T04:33:02+07:00 | `5eff034a13f57b279e8843ef2f4a3b456de762f9` | `e7ffb42bfbff391ed053e06d17166abe99429c86` | paper: build from a clean checkout, English EDA figures at print size, full article numbers (review + QA) |
| 2026-12-04T15:58:02+07:00 | `c7e664b28f03186d20a880a3eb5be3841e3dbe84` | `75857736614cffa0fe1fce01825ccdb2fcb44ac8` | paper: JIIM revision 1, points 1-2 (test-split history, corrected CV intervals) |
| 2026-12-04T16:18:48+07:00 | `6ff6a0f60feb66adec6fc77cc2e5a4a457a76bdb` | `88a3b80741ad72d12962af131940e1d97ca7729d` | paper: review fixes on 7585773 (both test estimates selection-contaminated, Figure 1 redrawn, one time zone) |
| 2026-12-04T17:07:02+07:00 | `9e35615b8139a79efa251579d49dd9f02108fd95` | `8763fd552604519344c82baea6b84a9e5d7e5404` | external: validation of the locked models on mBRSET (research note, protocol, CLI, tests; owner runs it) |
| 2026-12-04T17:09:28+07:00 | `8e28caf7c26b603c365ced998e3afdd243a392f2` | `1e4ddcc45352de9d098db309e3f0f81d917d4370` | results: split audit of both cohorts (owner run); paper states that the test patients of both phases are identical |
| 2026-12-04T17:30:12+07:00 | `f6c46a9ff7c7e950df9564a6f5c78504848b12a0` | `c99aab96f198840cbcd2ee19bc5b85e53e7a3fee` | external: two secondary analyses fixed before the data are opened (label with macular oedema, sex and age subgroups) |
| 2026-12-04T18:45:46+07:00 | `213423e3d87e070b81e65c77a1c2d05a90263f35` | `53f00b3fc05431bd70d2c077c7d9fcef0c3fd801` | external: reproduce the holdout's image cache for the CNN input; margin reasons and H-ext1 scope corrected (review) |
| 2026-12-04T19:27:40+07:00 | `3c2b546739280217c4461e3548c391a64694e9e0` | `743e2b9a62154ddd7abfd3082a7507fef2151681` | merge: external validation on mBRSET (protocol, CLI, tests; owner runs it) into the JIIM revision |
| 2026-12-04T19:34:07+07:00 | `d246522f01227782b17c90a6491445305107c839` | `8739f5e875f9b1cbbcd99f9cddd4868482d4927b` | test: phase-1 guard compares data.py statement by statement, so the mBRSET change to FundusDataset passes |
| 2026-12-04T21:32:48+07:00 | `fb8596a49e016677d60cd9f14b5a6d254bcfe05f` | `12d4200b07904bb3c6a1c4d8983c82472fa4b312` | results: external validation on mBRSET (owner run, attempt 1 completed) |
| 2026-12-04T22:34:31+07:00 | `82cdc3cc6e3abab7b335d88b0274b35bc772854f` | `937716d3a3a35ffdf1de03a63ab4f757be8c9a84` | paper: external validation on mBRSET in the manuscript (draft 4) |
| 2026-12-04T22:59:03+07:00 | `692d9c66fb4de3ee70ebc59f331f23ddb842f7d6` | removed (no new commit) | (removed; it touched only `paper/`) |
| 2026-12-05T19:35:52+07:00 | `3f53f3d0adbebe915ff290827d2e77a1b3287503` | `f99901e2f681d3e205efb29e353127ba099fc026` | paper: JIIM submission documents (TRIPOD+AI and CLAIM 2024 checklists, cover letter, title page, English user manual) |
| 2026-12-05T20:16:30+07:00 | `9fe00dbd7dd3c339711402cbea1b1a2081597c82` | `114e9446b8d7262167df4dfdeec2aacc2b93aec0` | paper: JIIM revision 2 (evaluation-protocol frame, stage hypotheses, JIIM structure) |
| 2026-12-05T20:16:44+07:00 | `0fc239e4936a33e576787ef8985470ef66166cd6` | `78145504a92d27156ba1eab35a70e86af495d122` | merge jiim-docs: TRIPOD+AI and CLAIM checklists, cover letter, title page, English user manual |
| 2026-12-05T20:39:15+07:00 | `bea8f4222329d3e89d259daec0fcf99579fec0da` | `529660641ad7c0c2b2e50201e3982d0e134908e7` | paper: Word build for JIIM and checklists aligned to revision 2 |
| 2026-12-05T20:52:35+07:00 | `1cd90d57c8daab2532a87049ef5933bfb67cacd2` | `f951b9f662acbae640f13cbbd840094ab33ca736` | paper: JIIM revision 2, fix round 1 (review of 7814550) |
| 2026-12-10T17:55:24+07:00 | `4e73c9342b4bfa1bbc731338291f1c0dfce12f98` | `545f17c9a9f028fb07e956ca498800ed69498fdf` | paper: owner placeholders filled, abstract on page 1, example-photo figure removed |
| 2026-12-10T17:58:27+07:00 | `a235b20c0bb033987f66052400d1f66514fc889e` | removed (no new commit) | (removed; it touched only `paper/`) |
| 2026-12-10T18:24:21+07:00 | `92cb237fb04f98f655d3afa6bac91367641eff27` | `9bd6e4ef4ab83e8de76bd49aa7be547ac1d982f9` | paper: Figure 2 reproduces Fig 1 of the BRSET data paper (CC BY 4.0) |
| 2026-12-10T18:57:04+07:00 | `a22dc1aec99890f45bc3cdc397a2f3096332718c` | removed (no new commit) | (removed; it touched only `paper/`) |
