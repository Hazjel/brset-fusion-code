"""Preprocessing check (crop vs squash vs pad) on synthetic data only. No weights are downloaded."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image

from brset_fusion import embed, preproc, probe, stage4
from brset_fusion.config import load_config
from synth import make_labels, write_images
from test_probe import STAGE3, mock, synth_run  # noqa: F401  (mock is a fixture)
from test_stage4 import SMALL, _counts_in

VARIANTS = {"crop": "dinov2_b", "squash": "dinov2_b_squash", "pad": "dinov2_b_pad"}
# embed.BACKBONES of origin/main (1602795): timm model, dim, squash flag, mean, std
MAIN = {"dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 384, False, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "retfound_green": ("vit_small_patch14_reg4_dinov2", 384, True, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 768, False, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))}


def main_input(path, squash, mean, std, s):
    """Images.__getitem__ of origin/main (1602795), copied verbatim."""
    img = Image.open(path).convert("RGB")
    img = TF.resize(img, [s, s]) if squash else TF.center_crop(TF.resize(img, s), s)
    return TF.normalize(TF.to_tensor(img), mean, std)


def pixels(name, image_id, folder, size, ext=".png"):
    """The model input of one image as RGB in 0..1 (normalisation undone), shape (3, size, size)."""
    spec = embed.BACKBONES[name]
    x = embed.Images([image_id], {"paths": {"image_dir": str(folder), "image_ext": ext}}, spec, size)[0]
    return x * torch.tensor(spec["std"])[:, None, None] + torch.tensor(spec["mean"])[:, None, None]


def test_crop_cuts_the_side_edges_squash_and_pad_keep_them_and_pad_keeps_the_aspect_ratio(tmp_path):
    # 120 x 60 photo: red strip on the left edge, blue strip on the right edge, green in between
    a = np.zeros((60, 120, 3), np.uint8)
    a[:, :20, 0], a[:, 20:100, 1], a[:, 100:, 2] = 255, 255, 255
    Image.fromarray(a).save(tmp_path / "wide.png")
    Image.fromarray(a.transpose(1, 0, 2)).save(tmp_path / "tall.png")  # 60 x 120: red on top, blue at the bottom
    crop, squash, pad = (pixels(b, "wide", tmp_path, 30) for b in VARIANTS.values())
    lit = lambda x: x.max(0).values > 0.4  # noqa: E731  (30, 30): not black

    assert crop[0].max() < 0.05 and crop[2].max() < 0.05 and crop[1].min() > 0.95  # only the green middle is left
    for x, rows in ((squash, slice(None)), (pad, slice(8, 22))):
        assert x[0, rows, 0].min() > 0.9 and x[2, rows, -1].min() > 0.9  # both edges of the photo reach the model
    assert lit(squash).all()  # squash: the photo fills the square (aspect ratio 2:1 -> 1:1), no black
    assert pad[:, :7].max() < 0.05 and pad[:, 23:].max() < 0.05  # pad: black bands above and below
    content = lit(pad).any(1)
    assert 14 <= int(content.sum()) <= 16 and lit(pad)[content].all()  # 30 wide, 15 high: still 2:1
    tall = pixels("dinov2_b_pad", "tall", tmp_path, 30)
    assert tall[:, :, :7].max() < 0.05 and tall[:, :, 23:].max() < 0.05  # a tall photo gets its bands left and right
    assert tall[0, 0, 8:22].min() > 0.9 and tall[2, -1, 8:22].min() > 0.9


@pytest.mark.parametrize("name", list(MAIN))
def test_existing_backbones_get_the_same_input_as_on_main(name, tmp_path):
    timm_name, dim, squash, mean, std = MAIN[name]
    spec = embed.BACKBONES[name]
    assert (spec["timm"], spec["dim"], spec["mean"], spec["std"]) == (timm_name, dim, mean, std)
    assert embed.PREPROC_VERSION == 1  # raising it would orphan the caches of stage 3
    lab = make_labels(3, seed=2)
    write_images(lab, tmp_path, size=96)  # 124 x 96 .jpg, like the wide BRSET photos
    cfg = {"paths": {"image_dir": str(tmp_path), "image_ext": ".jpg"}}
    for size in (28, 392):
        ds = embed.Images(lab["image_id"], cfg, spec, size)
        for k, i in enumerate(lab["image_id"]):
            assert torch.equal(ds[k], main_input(tmp_path / f"{i}.jpg", squash, mean, std, size))


def test_variants_share_the_dinov2_b_weights_and_have_their_own_cache_folder(tmp_path):
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"paths": {"image_dir": str(tmp_path / "img"),
                                                               "embed_cache": str(tmp_path / "cache")},
                                                     "train": {"device": "cpu"}}))
    cfg = load_config(tmp_path / "c.yaml", preset=Path(__file__).resolve().parents[1] / "configs" / "fm_diabetes_full.yaml")
    # the entries after these five belong to the preprocessing ablation (test_preproc_ablation.py)
    assert preproc.VARIANTS == VARIANTS and list(embed.BACKBONES)[:5] == [*STAGE3, "dinov2_b_squash", "dinov2_b_pad"]
    same = ("timm", "dim", "params_m", "mean", "std")
    for how, b in VARIANTS.items():
        assert embed.BACKBONES[b]["resize"] == how
        assert {k: embed.BACKBONES[b][k] for k in same} == {k: embed.BACKBONES["dinov2_b"][k] for k in same}
        assert "url" not in embed.BACKBONES[b]
    dirs = [embed.embed_dir(cfg, b) for b in VARIANTS.values()]
    assert len(set(dirs)) == 3 and {d.parent for d in dirs} == {tmp_path / "cache"}
    # the stage-3 folder name is what it was on main: backbone, size, precision, version 1, image source
    assert dirs[0].name == f"dinov2_b_392px_fp32_v1_{embed.source_id(cfg)[:12]}"
    assert cfg["stage4"]["backbone"] == "dinov2_b" and cfg["fm"]["backbones"] == STAGE3  # defaults untouched


@pytest.mark.parametrize("name", ["dinov2_b", "dinov2_b_squash", "dinov2_b_pad"])
def test_stage4_names_the_command_that_fills_a_missing_cache(name, tmp_path):
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"paths": {"image_dir": str(tmp_path / "img"),
                                                               "embed_cache": str(tmp_path / "cache")},
                                                     "train": {"device": "cpu"}}))
    cfg = load_config(tmp_path / "c.yaml", preset=Path(__file__).resolve().parents[1] / "configs" / "fm_diabetes_full.yaml")
    with pytest.raises(SystemExit, match=rf"1 of 1 development images have no cached `{name}` embedding") as e:
        stage4.require_cache(name, ["img00001"], cfg)
    variant = name != "dinov2_b"  # stage 3 (probe --stage embed) extracts dinov2_b only; preproc extracts the variants
    assert ("python -m brset_fusion.preproc" in str(e.value)) == variant
    assert ("python -m brset_fusion.probe ... --stage embed" in str(e.value)) == (not variant)


@pytest.mark.parametrize("name", ["dinov2_b_squash", "dinov2_b_pad"])
def test_stage4_note_quotes_the_preprocessing_selection_and_claims_nothing_itself(name, tmp_path, capsys):
    how, s3 = name.removeprefix("dinov2_b_"), "The stage-3 selection rule chose `retfound_green`."
    claim = f"selected `{name}`"  # may only appear as what preproc_selection.json says

    def note(selection=None):
        f = tmp_path / "preproc_selection.json"
        f.unlink(missing_ok=True)
        if selection:
            f.write_text(json.dumps(selection))
        capsys.readouterr()
        text = stage4.variant_note(name, tmp_path, s3)
        assert text.startswith(f"Backbone: `{name}` (stage4.backbone): DINOv2-B with the `{how}` input")  # neutral
        assert "DINOv2-B is a supervisor decision (Pak Rifki, 2026-11-21)" in text and text.count(s3) == 1
        assert "chosen" not in text and text.count("selected `") == bool(selection)  # no claim besides the file's
        return text, capsys.readouterr().out

    text, out = note()  # no file
    assert "No `preproc_selection.json` is in this folder, so no preprocessing check backs this input here." in text
    assert claim not in text and "NOTE" not in text and "WARNING" not in out
    text, out = note({"role": "primary", "backbone": name})  # the primary check selected this variant
    assert f"`preproc_selection.json` (primary analysis) {claim}." in text and "NOTE" not in text and "WARNING" not in out
    text, out = note({"role": "primary", "backbone": "dinov2_b"})  # the primary check kept crop
    assert "(primary analysis) selected `dinov2_b`." in text and claim not in text
    assert text.endswith(f" NOTE: the primary preprocessing check in this folder did not select `{name}`.")
    assert "WARNING" in out and "selected `dinov2_b`, not" in out
    text, out = note({"role": "supporting", "backbone": "dinov2_b"})  # a supporting run decides nothing: quoted only
    assert "(supporting analysis) selected `dinov2_b`." in text and claim not in text
    assert "NOTE" not in text and "WARNING" not in out


@pytest.mark.parametrize("reused,extracted,hidden", [(3, 9, True), (9, 404, True), (404, 9, True), (1, 412, True),
                                                     (0, 413, False), (413, 0, False), (10, 403, False), (0, 5, False)])
def test_cache_counts_hide_a_small_cell_and_its_complement(reused, extracted, hidden):
    b = {"dim": 768, "n_reused": reused, "n_extracted": extracted, "extract_seconds": 1.5}
    shown = ("suppressed", "suppressed") if hidden else (reused, extracted)  # both or neither: they add up to a total
    assert preproc.cache_counts(b, 10) == {**b, "n_reused": shown[0], "n_extracted": shown[1]}
    assert b["n_reused"] == reused  # the entry probe.header made is not changed in place


def test_partial_cache_counts_under_min_cell_do_not_reach_the_reports(tmp_path, mock):
    args, _ = synth_run(tmp_path, suffix="pc", subset_patients=None, paths={"embed_cache": str(tmp_path / "embed_cache")},
                        fm={"export": True}, eval={"n_bootstrap": 40})
    rep = tmp_path / "reports" / "diabetes_icdr2_pc"
    cfg = load_config(args[1], preset=args[3])
    ids = list(probe._with_split(cfg, probe.DEV)["image_id"])
    n = len(ids)
    embed.extract("dinov2_b_squash", ids[:3], cfg)  # squash: 3 reused, the rest extracted by the run
    embed.extract("dinov2_b_pad", ids[9:], cfg)     # pad: 9 left to extract
    embed.extract("dinov2_b", ids[:10], cfg)        # crop: 10 reused, exactly eval.min_cell, so shown
    preproc.main(args)
    b = json.loads((rep / "preproc_cv.json").read_text())["header"]["backbones"]
    counts = {v: (b[name]["n_reused"], b[name]["n_extracted"]) for v, name in VARIANTS.items()}
    assert counts == {"crop": (10, n - 10), "squash": ("suppressed",) * 2, "pad": ("suppressed",) * 2}
    assert b["dinov2_b_pad"]["dim"] == 768 and b["dinov2_b_pad"]["extract_seconds"] >= 0  # the rest of the entry stays
    rows = {line.split(" | ")[0]: line for line in (rep / "preproc_cv.md").read_text(encoding="utf-8").splitlines()
            if " | dinov2_b" in line}
    assert f"| dinov2_b | 10 | {n - 10} |" in rows["| crop"]
    assert all(f"| {VARIANTS[v]} | suppressed | suppressed |" in rows[f"| {v}"] for v in ("squash", "pad"))


def cv_result(crop, squash, pad, ci_squash, ci_pad) -> dict:
    """What probe.cv returns for the three backbone entries, with made-up AUROCs and CIs against crop."""
    m = lambda a: {"auroc_folds": [a], "auroc_mean": a, "auroc_sd": 0.01, "auprc_mean": 0.8, "auprc_sd": 0.02}  # noqa: E731
    p = lambda ci: {"delta": sum(ci) / 2, "ci95": list(ci), "n_skipped": 0, "flagged": False}  # noqa: E731
    return {"n_folds": 5, "models": {"dinov2_b_squash": m(squash), "dinov2_b_pad": m(pad), "dinov2_b": m(crop)},
            "pairs": {"dinov2_b_squash - dinov2_b_pad": p((-0.01, 0.01)), "dinov2_b_squash - dinov2_b": p(ci_squash),
                      "dinov2_b_pad - dinov2_b": p(ci_pad)},
            "selected": "dinov2_b", "tied_with_best": ["dinov2_b"], "selection_rule": "stage 3's, not used here"}


@pytest.mark.parametrize("auc,ci_squash,ci_pad,expected", [
    ((0.959, 0.965, 0.961), (0.001, 0.011), (-0.002, 0.006), "squash"),   # best, CI above 0
    ((0.959, 0.961, 0.966), (0.001, 0.003), (0.002, 0.012), "pad"),       # both above 0: the higher AUROC
    ((0.959, 0.965, 0.961), (-0.0001, 0.011), (0.0005, 0.004), "crop"),   # the best one's CI includes 0; pad's is not asked
    ((0.959, 0.965, 0.961), (0.0, 0.011), (-0.002, 0.006), "crop"),       # a lower limit of exactly 0 is not above 0
    ((0.959, 0.950, 0.955), (-0.02, -0.001), (-0.01, 0.002), "crop"),     # crop has the highest AUROC
    ((0.959, 0.959, 0.950), (0.001, 0.002), (-0.02, -0.001), "crop"),     # a tie with crop stays with crop
])
def test_decision_rule_on_synthetic_intervals(auc, ci_squash, ci_pad, expected):
    res = preproc.summarise(cv_result(*auc, ci_squash, ci_pad), {"cohort": "diabetes", "subset_patients": None})
    assert res["selected"] == expected and res["role"] == "primary" and res["decision_rule"] == preproc.DECISION_RULE
    assert list(res["variants"]) == ["crop", "squash", "pad"] and set(res["deltas"]) == {
        "squash - pad", "squash - crop", "pad - crop"}
    assert res["deltas"]["squash - crop"]["ci95"] == list(ci_squash) and res["deltas"]["pad - crop"]["ci95"] == list(ci_pad)
    assert [res["variants"][v]["backbone"] for v in res["variants"]] == list(VARIANTS.values())
    assert not {"tied_with_best", "selection_rule"} & set(res)  # stage 3's selection is not carried over
    assert ("lies above 0" in res["reason"]) == (expected != "crop")


def test_only_the_whole_diabetes_cohort_decides():
    raw = cv_result(0.959, 0.965, 0.961, (0.001, 0.011), (-0.002, 0.006))
    roles = [preproc.summarise(raw, {"cohort": c, "subset_patients": n})["role"]
             for c, n in (("diabetes", None), ("all", None), ("diabetes", 600))]
    assert roles == ["primary", "supporting", "supporting"]
    b = {"n_reused": 0, "n_extracted": 50, "extract_seconds": 1.0, "peak_gpu_mb": None, "device": "cpu"}
    header = {"cohort": "all", "target": "DR_ICDR >= 2", "counts": {}, "image_size": 392, "n_bootstrap": 2000,
              "backbones": dict.fromkeys(VARIANTS.values(), b), "stage3_auroc_mean": None,
              "crop_reproduces_stage3": None, "fm_holdout_report_existed": False, "checks": {}}
    md = preproc.results_md({"header": header, **preproc.summarise(raw, {"cohort": "all", "subset_patients": None})})
    assert "Supporting analysis" in md and "decides nothing" in md and "## Decision" not in md and "**squash**" in md
    md = preproc.results_md({"header": header, **preproc.summarise(raw, {"cohort": "diabetes", "subset_patients": None})})
    assert "Primary analysis" in md and "## Decision" in md


def test_preproc_end_to_end_same_folds_as_stage3_no_test_patient_aggregates_only(tmp_path, mock, monkeypatch, capsys):
    cache = tmp_path / "embed_cache"
    args, run = synth_run(tmp_path, suffix="pp", subset_patients=None, paths={"embed_cache": str(cache)},
                          fm={"export": True}, eval={"n_bootstrap": 40, "min_cell": 20})
    rep = tmp_path / "reports" / "diabetes_icdr2_pp"
    cfg = load_config(args[1], preset=args[3])
    split = pd.read_csv(run / "split.csv", dtype=str)
    test_patients = set(split.loc[split["split"] == "test", "patient_id"])
    lab = pd.read_csv(tmp_path / "labels.csv", dtype=str, keep_default_na=False)
    is_test = lab["patient_id"].isin(test_patients)
    test_ids = set(lab.loc[is_test, "image_id"])
    # poison everything that belongs to a test patient: labels, images and cached embeddings of every variant
    lab.loc[is_test, ["DR_ICDR", "patient_age"]] = "TEST_READ_SENTINEL"
    lab.to_csv(tmp_path / "labels.csv", index=False)
    dirs = {v: embed.embed_dir(cfg, b) for v, b in VARIANTS.items()}
    for d in dirs.values():
        d.mkdir(parents=True)
    for i in test_ids:
        (tmp_path / "img" / f"{i}.jpg").write_bytes(b"not an image")
        for d in dirs.values():
            np.save(d / f"{i}.npy", np.full(768, np.nan, np.float32))

    probe.main(args)  # stage 3: fm_cv.json and fm_selection.json, DINOv2-B (crop) embeddings in the cache
    stage3 = {f: (rep / f).read_bytes() for f in ("fm_cv.json", "fm_cv.md", "fm_selection.json")}
    rows = probe._with_split(cfg, probe.DEV)
    dev_ids = set(rows["image_id"])
    assert mock["loads"] == STAGE3 and mock["images"] == 3 * len(dev_ids)

    loaded, cv_calls, real_load, real_cv = [], [], np.load, probe.cv
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (loaded.append(Path(f)), real_load(f, *a, **k))[1])
    monkeypatch.setattr(probe, "cv", lambda df, emb, c: (cv_calls.append((df, list(emb), c)), real_cv(df, emb, c))[1])
    capsys.readouterr()
    preproc.main(args)
    said = [line for line in capsys.readouterr().out.splitlines() if "preproc_cv" in line]
    assert len(said) == 2 and "primary analysis: " in said[1] and all(s.isascii() for s in said)  # cp1252 consoles

    # crop comes from the stage-3 cache; only squash and pad go through the backbone, development images only
    assert mock["loads"] == [*STAGE3, "dinov2_b_squash", "dinov2_b_pad"] and mock["images"] == 5 * len(dev_ids)
    assert {f.parent for f in loaded} == {dirs["crop"]} and sorted(f.stem for f in loaded) == sorted(dev_ids)
    for d in dirs.values():  # one folder per variant; the test patients' files were neither read nor rewritten
        assert {f.stem for f in d.glob("*.npy")} == dev_ids | test_ids
        assert all(np.isnan(real_load(d / f"{i}.npy")).all() for i in test_ids)
    one = sorted(dev_ids)[0]
    E = [real_load(d / f"{one}.npy") for d in dirs.values()]
    assert not any(np.array_equal(E[a], E[b]) for a, b in ((0, 1), (0, 2), (1, 2)))  # three different inputs

    # stage 3's files are untouched; the new reports sit next to them and hold aggregates only
    assert all((rep / f).read_bytes() == b for f, b in stage3.items())
    assert sorted(f.name for f in rep.rglob("*")) == ["fm_cv.json", "fm_cv.md", "fm_selection.json", "preproc_cv.json",
                                                      "preproc_cv.md", "preproc_selection.json", "schema_report.json"]
    assert not list(run.rglob("preproc*")) and {f.suffix for f in cache.rglob("*") if f.is_file()} == {".npy"}
    text = "".join((rep / f).read_text(encoding="utf-8") for f in ("preproc_cv.json", "preproc_cv.md", "preproc_selection.json"))
    assert not any(i in text for i in [*lab["image_id"], *lab["patient_id"]]) and str(tmp_path) not in text
    res = json.loads((rep / "preproc_cv.json").read_text())
    h = res["header"]
    assert list(h["counts"]) == list(probe.DEV) and h["checks"]["splits_checked"] == list(probe.DEV)
    counts = list(_counts_in(res))
    assert len(counts) == 9 and all(c == "suppressed" or (isinstance(c, int) and c >= 20) for c in counts)
    n_pos = int(rows.loc[rows["split"] == "val_a", "y"].sum())
    assert 0 < n_pos < 20 and h["counts"]["val_a"]["positives"] == "suppressed"  # a cell under eval.min_cell is hidden

    # same folds and probe as stage 3: probe.cv itself, on the development rows; the crop row is stage 3's DINOv2-B row
    assert len(cv_calls) == 1 and cv_calls[0][1] == ["dinov2_b_squash", "dinov2_b_pad", "dinov2_b"]
    pd.testing.assert_frame_equal(cv_calls[0][0], rows)
    fm_cv = json.loads(stage3["fm_cv.json"])
    assert res["n_folds"] == fm_cv["n_folds"] == cfg["fm"]["n_folds"]
    crop = res["variants"]["crop"]
    assert {k: crop[k] for k in fm_cv["models"]["dinov2_b"]} == fm_cv["models"]["dinov2_b"]  # every fold AUROC, AUPRC
    assert h["stage3_auroc_mean"] == crop["auroc_mean"] and h["crop_reproduces_stage3"] is True
    assert h["backbones"]["dinov2_b"]["n_extracted"] == 0 and h["backbones"]["dinov2_b"]["n_reused"] == len(dev_ids)
    assert all(c == 0 or c >= 20 for b in h["backbones"].values() for c in (b["n_reused"], b["n_extracted"]))
    assert all(h["backbones"][VARIANTS[v]]["n_extracted"] == len(dev_ids) for v in ("squash", "pad"))
    assert all(len(v["auroc_folds"]) == 3 and 0.5 < v["auroc_mean"] <= 1 for v in res["variants"].values())
    assert set(res["deltas"]) == {"squash - pad", "squash - crop", "pad - crop"}
    for v in ("squash", "pad"):  # the reported delta is the difference of the two rows, in the direction of the rule
        assert res["deltas"][f"{v} - crop"]["delta"] == pytest.approx(res["variants"][v]["auroc_mean"] - crop["auroc_mean"])

    # the decision follows the rule from the numbers in the report, and the selection carries the right hashes
    sel = json.loads((rep / "preproc_selection.json").read_text())
    expected = stage4.decide({v: m["auroc_mean"] for v, m in res["variants"].items()},
                             {v: res["deltas"][f"{v} - crop"]["ci95"] for v in ("squash", "pad")}, "crop")
    assert (res["selected"], res["reason"]) == expected == (sel["selected"], sel["reason"])
    assert sel["backbone"] == VARIANTS[sel["selected"]] and sel["role"] == res["role"] == "primary"
    assert sel["decision_rule"] == res["decision_rule"] == preproc.DECISION_RULE and not sel["fm_holdout_report_existed"]
    fm_sel = json.loads(stage3["fm_selection.json"])
    variants_cfg = {**cfg, "fm": {**cfg["fm"], "backbones": ["dinov2_b_squash", "dinov2_b_pad", "dinov2_b"]}}
    assert sel["config_hash"] == probe.config_hash(variants_cfg) != fm_sel["config_hash"]  # covers the three variants
    assert sel["config"] == probe.selection_inputs(variants_cfg)
    assert {k: v for k, v in sel["config"].items() if k != "fm"} == {k: v for k, v in fm_sel["config"].items() if k != "fm"}
    assert sel["split_sha256"] == hashlib.sha256((run / "split.csv").read_bytes()).hexdigest() == fm_sel["split_sha256"]
    assert sel["dev_inputs"] == probe.dev_inputs(rows, cfg) == fm_sel["dev_inputs"]  # the development data of stage 3
    assert len(sel["git_commit"]) == 40 or sel["git_commit"] == "unknown"
    md = (rep / "preproc_cv.md").read_text(encoding="utf-8")
    assert "Primary analysis" in md and "## Decision" in md and f"**{sel['selected']}**" in md and "(reproduced)" in md
    assert "| test |" not in md and "The test split is not read" in md and preproc.DECISION_RULE in md

    # stage 4 runs on a variant by changing stage4.backbone only: nothing is extracted, S3 is that variant's row
    conf = yaml.safe_load(Path(args[1]).read_text())
    s4 = tmp_path / "stage4.yaml"
    s4.write_text(yaml.safe_dump({**conf, "stage4": {**SMALL["stage4"], "backbone": "dinov2_b_squash"}}))
    n_loads, n_images = len(mock["loads"]), mock["images"]
    stage4.main(["--config", str(s4), "--preset", args[3]])
    assert len(mock["loads"]) == n_loads and mock["images"] == n_images
    r4 = json.loads((rep / "stage4_cv.json").read_text())
    assert r4["header"]["backbone"] == "dinov2_b_squash" and r4["header"]["embeddings"]["n_extracted"] == 0
    assert r4["K1"]["variants"]["S3"]["auroc_folds"] == res["variants"]["squash"]["auroc_folds"]
    assert json.loads((rep / "stage4_selection.json").read_text())["backbone"] == "dinov2_b_squash"
    # the report carries variant_note: which input is used and what this folder's preprocessing check selected
    note = r4["header"]["backbone_note"]
    assert json.loads((rep / "stage4_selection.json").read_text())["backbone_note"] == note
    assert note == stage4.variant_note("dinov2_b_squash", rep, f"The stage-3 selection rule chose `{fm_sel['selected']}`.")
    assert f"`preproc_selection.json` (primary analysis) selected `{sel['backbone']}`" in note
    assert ("did not select `dinov2_b_squash`" in note) == (sel["backbone"] != "dinov2_b_squash")
    assert all((rep / f).read_bytes() == b for f, b in stage3.items())
