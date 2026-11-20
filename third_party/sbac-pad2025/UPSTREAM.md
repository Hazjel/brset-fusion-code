# sbac-pad2025 (vendored)

Source: https://github.com/tsilvaaraujo/sbac-pad2025
Commit: 8597843db4500c86921184cdb62699c65922e7c1 (2025-10-24)
Licence: MIT, Copyright (c) 2025 Thiago Araujo (see `LICENSE`)

| file | git blob id at that commit | sha256 |
|---|---|---|
| `diabetic_retinopathy.py` | `50efaae91e99c57e747d4bd03520b87b358ab6d3` | `0db5d50adbc13b4c7fd6df91568b699e890dd8cceceef754033638fea435bb2f` |
| `LICENSE` | `cfaa380da0759a55cabfaa833020cd5be0bb8af1` | `547b7c87d8f931a5aecc691362b2e9a1eec5b63888b0066dcefb272f00a580f4` |

`experiment_2_mobilenet_val_auc.json` is not a copy but an extract, made by us: the `val_AUC` column of the ten
logs `experiment_2/MobileNet/<run>/MobileNet-<run>.csv` at the same commit, one value per epoch, with the git blob
id of each log. List position = the log's `epoch` column, which counts from 0, so position 99 is the value after the
100th epoch. Mean and SD at position 199 are the pair upstream publishes in `experiment_2/results.csv`
(0.92290, 0.00754); the test checks that. It gives the replication its target at the epoch where our runs stop.

Only these two files were copied (`git cat-file blob <id>`, so the bytes are the stored ones, with LF line
endings). The repository holds no BRSET data.

Do not edit the two copied files. `.gitattributes` turns line-ending conversion off for this folder, so a checkout on Windows
keeps the same bytes, and `tests/test_replicate_araujo.py` compares the blob ids. Anything needed to run the
script here goes into `src/brset_fusion/replicate/araujo_shim.py`, which documents each change.

Check against upstream: `git ls-tree 8597843 diabetic_retinopathy.py LICENSE` in a clone of the source repository.
