# sbac-pad2025 (vendored, unmodified)

Source: https://github.com/tsilvaaraujo/sbac-pad2025
Commit: 8597843db4500c86921184cdb62699c65922e7c1 (2025-10-24)
Licence: MIT, Copyright (c) 2025 Thiago Araujo (see `LICENSE`)

| file | git blob id at that commit | sha256 |
|---|---|---|
| `diabetic_retinopathy.py` | `50efaae91e99c57e747d4bd03520b87b358ab6d3` | `0db5d50adbc13b4c7fd6df91568b699e890dd8cceceef754033638fea435bb2f` |
| `LICENSE` | `cfaa380da0759a55cabfaa833020cd5be0bb8af1` | `547b7c87d8f931a5aecc691362b2e9a1eec5b63888b0066dcefb272f00a580f4` |

Only these two files were copied (`git cat-file blob <id>`, so the bytes are the stored ones, with LF line
endings). The repository holds no BRSET data.

Do not edit them. `.gitattributes` turns line-ending conversion off for this folder, so a checkout on Windows
keeps the same bytes, and `tests/test_replicate_araujo.py` compares the blob ids. Anything needed to run the
script here goes into `src/brset_fusion/replicate/araujo_shim.py`, which documents each change.

Check against upstream: `git ls-tree 8597843 diabetic_retinopathy.py LICENSE` in a clone of the source repository.
