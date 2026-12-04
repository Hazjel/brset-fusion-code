# Test-split audit, phase 1 against phase 2: cohort `diabetes`, target `DR_ICDR >= 2`

- Phase 1: refs/tags/arsip-2026-11-17; its test split was evaluated on 2026-11-15 (results commit d9f11fd).
- Compared with: the phase-1 split file `diabetes_icdr2/split.csv` (source: **file**).
- Phase 2: `diabetes_icdr2_fm_full/split.csv`.
- Aggregate counts only. Image counts are rows of this run's cohort table that belong to the test patients of a phase.

| | phase 1 | phase 2 |
|---|---|---|
| test patients | 202 | 202 |
| test images | 390 | 390 |
| test patients without a row in the cohort table | 0 | 0 |

- Test patients in both phases: 202.
- Test patients in one phase only (symmetric difference): 0.
- **Test patients identical: yes.**
- Train, val_a, val_b and test all identical: yes.

Written 2026-12-04T10:05:59+00:00, commit `6ff6a0f60feb`.
