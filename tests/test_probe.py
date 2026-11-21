"""Frozen-embedding probes on synthetic data. No weights are downloaded: backbones are mocked or built untrained."""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import UnidentifiedImageError

from brset_fusion import embed, probe
from brset_fusion import run as run_mod
from brset_fusion.config import load_config
from brset_fusion.run import main as run_main
from synth import make_labels, write_images

ROOT = Path(__file__).resolve().parents[1]
STAGE3 = ["dinov2_s", "retfound_green", "dinov2_b"]  # fm.backbones; embed.BACKBONES also holds the preprocessing variants


class MockBackbone(torch.nn.Module):
    """Pooled colour statistics through a fixed random projection: deterministic, carries the synthetic signal."""

    def __init__(self, dim):
        super().__init__()
        self.pool = torch.nn.AdaptiveAvgPool2d(4)
        self.proj = torch.nn.Linear(48, dim)
        torch.nn.init.normal_(self.proj.weight, generator=torch.Generator().manual_seed(dim))

    def forward(self, x):
        return self.proj(self.pool(x).flatten(1))


@pytest.mark.parametrize("name", list(embed.BACKBONES))
def test_backbone_architectures_build_offline(name):
    m = embed.load_backbone(name, 392, pretrained=False)
    with torch.inference_mode():
        out = m(torch.randn(1, 3, 392, 392))
    assert out.shape == (1, embed.BACKBONES[name]["dim"])
    assert m.global_pool == ("avg" if name == "retfound_green" else "token")


def test_selection_rule_prefers_lighter_when_ci_crosses_zero():
    models = {"dinov2_b": {"auroc_mean": 0.90}, "dinov2_s": {"auroc_mean": 0.88}, "retfound_green": {"auroc_mean": 0.80}}
    pairs = {"dinov2_s - dinov2_b": {"ci95": [-0.05, 0.01]},           # CI includes 0 -> tied with the best
             "dinov2_s - retfound_green": {"ci95": [0.02, 0.14]},
             "dinov2_b - retfound_green": {"ci95": [0.04, 0.16]}}       # clearly behind
    assert probe.select(models, pairs) == ("dinov2_s", ["dinov2_b", "dinov2_s"])
    pairs["dinov2_s - dinov2_b"] = {"ci95": [-0.05, -0.001]}            # best clearly ahead -> keep it
    assert probe.select(models, pairs)[0] == "dinov2_b"
    models = {"dinov2_s": {"auroc_mean": 0.85}, "retfound_green": {"auroc_mean": 0.86}}
    assert probe.select(models, {"dinov2_s - retfound_green": {"ci95": [-0.03, 0.01]}})[0] == "retfound_green"


def test_embedding_checks():
    E = np.ones((4, 3), np.float32)
    with pytest.raises(SystemExit, match="identical"):
        embed.check_embeddings(E, 4, 3, "x")
    E = np.random.default_rng(0).normal(size=(4, 3))
    embed.check_embeddings(E, 4, 3, "x")
    with pytest.raises(SystemExit, match="shape"):
        embed.check_embeddings(E, 4, 5, "x")
    E[1, 2] = np.nan
    with pytest.raises(SystemExit, match="NaN"):
        embed.check_embeddings(E, 4, 3, "x")


def test_check_split_rejects_shared_patient():
    df = pd.DataFrame({"patient_id": ["a", "a", "b", "c"], "split": ["train", "test", "val_a", "val_b"], "y": [1, 0, 1, 0]})
    with pytest.raises(SystemExit, match="more than one split"):
        probe.check_split(df)


def test_preset_paths_and_smoke_reports_ignored(tmp_path):
    (tmp_path / "c.yaml").write_text("{}")
    cfg = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_pilot.yaml")
    assert cfg["paths"]["run_dir"] == "runs/diabetes_icdr2_fm_pilot" and cfg["subset_patients"] == 600
    assert cfg["train"]["seeds"] == [0] and cfg["fm"]["export"]
    smoke = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_smoke.yaml")
    assert smoke["paths"]["reports_dir"].endswith("_smoke") and not smoke["fm"]["export"]
    assert 100 <= smoke["subset_patients"] <= 200


@pytest.mark.parametrize("preset,cohort", [("fm_diabetes_full", "diabetes"), ("fm_all_full", "all")])
def test_full_presets_split_on_synthetic_data(preset, cohort, tmp_path, monkeypatch, capsys):
    labels = make_labels(120, seed=5)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"paths": {"labels_csv": str(tmp_path / "labels.csv")}}))
    monkeypatch.chdir(tmp_path)  # the presets' own relative runs/ and reports/ folders land in tmp_path
    args = ["--config", "c.yaml", "--preset", str(ROOT / "configs" / f"{preset}.yaml")]
    run_main([*args, "--stage", "split"])
    cfg = load_config(args[1], preset=args[3])
    assert cfg["cohort"] == cohort and cfg["subset_patients"] is None and cfg["fm"]["export"]
    assert cfg["split"] == yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["split"]
    assert cfg["split"]["seed"] == 42 and cfg["split"]["fractions"] == [0.70, 0.15, 0.15]
    assert cfg["paths"]["run_dir"] == f"runs/{cohort}_icdr2_fm_full"
    assert cfg["paths"]["reports_dir"] == f"reports/{cohort}_icdr2_fm_full"
    split = pd.read_csv(tmp_path / "runs" / f"{cohort}_icdr2_fm_full" / "split.csv", dtype=str)
    n = labels["patient_id"].nunique() if cohort == "all" else labels.loc[labels["diabetes"] == "yes", "patient_id"].nunique()
    assert len(split) == n and set(split["split"]) == set(probe.SPLITS)  # every patient of the cohort, no subset


def test_full_presets_use_different_folders(tmp_path):
    (tmp_path / "c.yaml").write_text("{}")
    cfgs = [load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / f"{p}.yaml")
            for p in ("fm_diabetes_full", "fm_all_full", "fm_pilot", "fm_smoke")]
    for k in ("run_dir", "reports_dir"):
        assert len({c["paths"][k] for c in cfgs}) == 4


def test_embed_cache_may_not_overlap_reports(tmp_path):
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"paths": {"embed_cache": "reports/diabetes_icdr2_fm_pilot/emb"}}))
    with pytest.raises(SystemExit, match="embed_cache"):
        load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_pilot.yaml")


def test_selection_hash_covers_only_keys_that_change_the_selection(tmp_path):
    (tmp_path / "c.yaml").write_text("{}")
    cfg = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_pilot.yaml")
    h = probe.config_hash(cfg)
    same = {"paths": {"embed_cache": "x"}, "fm": {"batch_size": 4, "num_workers": 0, "export": False},
            "train": {"seeds": [1]}, "eval": {"min_cell": 20}}
    differ = [{"cohort": "all"}, {"target_threshold": 1}, {"subset_patients": 500}, {"split": {"seed": 1}},
              {"fm": {"backbones": ["dinov2_s", "dinov2_b"]}}, {"fm": {"image_size": 224}}, {"fm": {"Cs": [1.0]}},
              {"fm": {"n_folds": 4}}, {"fm": {"inner_folds": 2}}, {"eval": {"n_bootstrap": 100}},
              {"eval": {"bootstrap_seed": 1}}]
    for over in [same, *differ]:
        (tmp_path / "c.yaml").write_text(yaml.safe_dump(over))
        other = probe.config_hash(load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_pilot.yaml"))
        assert (other == h) == (over is same), over


@pytest.fixture
def mock(monkeypatch):
    """Mock backbones; records which were loaded and how many images went through them."""
    seen = {"loads": [], "images": 0}

    class Counting(MockBackbone):
        def forward(self, x):
            seen["images"] += len(x)
            return super().forward(x)

    def fake_load(name, image_size, pretrained=True):
        seen["loads"].append(name)
        return Counting(embed.BACKBONES[name]["dim"]).eval()

    monkeypatch.setattr(embed, "load_backbone", fake_load)
    return seen


def synth_run(tmp_path, suffix="fm_smoke", n_patients=320, **over):
    """Synthetic labels + images (written once per tmp_path), a local config, then schema and split."""
    if not (tmp_path / "labels.csv").exists():
        labels = make_labels(n_patients, seed=3)
        labels.to_csv(tmp_path / "labels.csv", index=False)
        write_images(labels, tmp_path / "img", size=40)
    conf = {"paths": {"labels_csv": str(tmp_path / "labels.csv"), "image_dir": str(tmp_path / "img"),
                      "run_dir": str(tmp_path / "runs" / f"{{tag}}_{suffix}"),
                      "reports_dir": str(tmp_path / "reports" / f"{{tag}}_{suffix}")},
            "train": {"device": "cpu"}, "fm": {"image_size": 28}}
    for k, v in over.items():
        conf[k] = {**conf.get(k, {}), **v} if isinstance(v, dict) else v
    local = tmp_path / f"config_{suffix}.yaml"
    local.write_text(yaml.safe_dump(conf))
    args = ["--config", str(local), "--preset", str(ROOT / "configs" / "fm_smoke.yaml")]
    run_main([*args, "--stage", "schema"])
    run_main([*args, "--stage", "split"])
    return args, tmp_path / "runs" / f"diabetes_icdr2_{suffix}"


def cached_ids(cfg, name="dinov2_s") -> list[str]:
    return sorted(f.stem for f in embed.embed_dir(cfg, name).glob("*.npy"))


def test_probe_end_to_end_with_mock_backbones(tmp_path, mock, capsys):
    args, run = synth_run(tmp_path)
    split = pd.read_csv(run / "split.csv", dtype=str)
    assert split["patient_id"].is_unique and len(split) == 200  # subset_patients of the smoke preset
    names = STAGE3
    probe.main(args)  # no --stage: embed + cv
    assert mock["loads"] == names
    assert not (run / "fm_holdout.json").exists()
    cvr = json.loads((run / "fm_cv.json").read_text())
    sel = json.loads((run / "fm_selection.json").read_text())
    assert not (tmp_path / "reports" / "diabetes_icdr2_fm_smoke" / "fm_cv.json").exists()  # smoke stays local
    assert cvr["selected"] in names and len(cvr["pairs"]) == 3
    assert all(0 <= m["auroc_mean"] <= 1 for m in cvr["models"].values())
    assert "Selected:" in (run / "fm_cv.md").read_text(encoding="utf-8")
    cfg = load_config(args[1], preset=args[3])
    assert sel["selected"] == cvr["selected"] and sel["config_hash"] == probe.config_hash(cfg)
    assert sel["selection_rule"] == probe.SELECTION_RULE and not sel["holdout_report_existed"]
    assert len(sel["git_commit"]) == 40 or sel["git_commit"] == "unknown"

    # holdout: the selected backbone is primary; the others and an EfficientNet-B0 predictions.csv are secondary
    df = probe._with_split(cfg)
    ev = df[df["split"] != "train"]
    pd.DataFrame({"image_id": ev["image_id"], "image_s0": np.random.default_rng(0).random(len(ev))}).to_csv(
        run / "predictions.csv", index=False)
    probe.main([*args, "--stage", "holdout"])
    ho = json.loads((run / "fm_holdout.json").read_text())
    assert ho["primary"] == sel["selected"] == next(iter(ho["models"]))
    assert set(ho["secondary_not_used_for_selection"]) == {*names, "efficientnet_b0"} - {sel["selected"]}
    assert set(ho["models"]) == {*names, "efficientnet_b0"} and len(ho["pairs"]) == 6
    assert ho["selection"]["config_hash"] == sel["config_hash"] and ho["header"]["backbones"]["dinov2_b"]["dim"] == 768
    md = (run / "fm_holdout.md").read_text(encoding="utf-8")
    assert md.count("primary (selected by CV)") == 1 and md.count("secondary (not used for selection)") == 3
    assert f"| {sel['selected']} | primary (selected by CV)" in md
    for n in names:  # per-run cache: every image once, test images added by holdout
        assert embed.embed_dir(cfg, n).parent == run / "embeddings"
        assert cached_ids(cfg, n) == sorted(df["image_id"])
    b = ho["header"]["backbones"]["dinov2_s"]
    assert (b["n_reused"], b["n_extracted"]) == (int((df["split"] != "test").sum()), int((df["split"] == "test").sum()))

    # a third run loads no backbone; a selection made after a holdout report exists is flagged
    n_loads = len(mock["loads"])
    probe.main(args)
    assert len(mock["loads"]) == n_loads
    assert json.loads((run / "fm_selection.json").read_text())["holdout_report_existed"]


def test_holdout_refuses_without_matching_selection(tmp_path, mock):
    args, run = synth_run(tmp_path)
    with pytest.raises(SystemExit, match="fm_selection.json not found.*before the test split is read") as e:
        probe.main([*args, "--stage", "holdout"])
    assert e.value.code not in (None, 0)  # a message string: the process exits with status 1
    assert mock["images"] == 0 and not (run / "embeddings").exists()  # refused before anything was embedded
    probe.main(args)
    n_dev = mock["images"]

    conf = yaml.safe_load(Path(args[1]).read_text())
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump({**conf, "fm": {**conf["fm"], "Cs": [0.01, 1.0]}}))
    with pytest.raises(SystemExit, match=r"different config \(differs in: fm\)") as e:
        probe.main(["--config", str(changed), "--preset", args[3], "--stage", "holdout"])
    assert e.value.code not in (None, 0)
    assert mock["images"] == n_dev and not (run / "fm_holdout.json").exists()  # no test image was embedded

    # batch size, workers and the cache location cannot change the selection
    changed.write_text(yaml.safe_dump({**conf, "fm": {**conf["fm"], "batch_size": 8, "num_workers": 0},
                                       "paths": {**conf["paths"], "embed_cache": str(tmp_path / "other_cache")}}))
    probe.main(["--config", str(changed), "--preset", args[3], "--stage", "holdout"])
    assert (run / "fm_holdout.json").exists()

    run_main([*args, "--stage", "split"])  # same split again: still accepted
    cfg = load_config(args[1], preset=args[3])
    probe.load_selection(cfg, probe._with_split(cfg))
    s = pd.read_csv(run / "split.csv", dtype=str)
    s.iloc[::-1].to_csv(run / "split.csv", index=False)  # a different split file
    with pytest.raises(SystemExit, match="different split.csv"):
        probe.main([*args, "--stage", "holdout"])


def test_default_stage_never_reads_the_test_split(tmp_path, mock):
    args, run = synth_run(tmp_path)
    cfg = load_config(args[1], preset=args[3])
    df = probe._with_split(cfg)
    te = df["split"] == "test"
    for i in df.loc[te, "image_id"]:  # poison: any attempt to open a test image fails
        (tmp_path / "img" / f"{i}.jpg").write_bytes(b"not an image")
    probe.main(args)
    assert (run / "fm_cv.json").exists() and (run / "fm_selection.json").exists()
    for n in STAGE3:
        assert cached_ids(cfg, n) == sorted(df.loc[~te, "image_id"])  # no test row cached
    assert mock["images"] == 3 * int((~te).sum())
    probe.main([*args, "--stage", "embed"])
    assert mock["images"] == 3 * int((~te).sum())
    with pytest.raises(UnidentifiedImageError):  # holdout is the first stage that reads them
        probe.main([*args, "--stage", "holdout"])


def test_cv_never_reads_test_rows(tmp_path, mock):
    args, _ = synth_run(tmp_path)
    cfg = load_config(args[1], preset=args[3])
    df = probe._with_split(cfg)
    te = (df["split"] == "test").to_numpy()
    emb = {}
    for n in ("dinov2_s", "retfound_green"):
        E = np.random.default_rng(1).normal(size=(len(df), embed.BACKBONES[n]["dim"])) + df["y"].to_numpy()[:, None]
        E[te] = np.nan  # any use of a test row would make the logistic regression fail
        emb[n] = (E, {})
    res = probe.cv(df, emb, cfg)
    assert res["models"]["dinov2_s"]["auroc_mean"] > 0.9 and res["selected"] in emb
    with pytest.raises(ValueError, match="NaN"):  # holdout does read them
        probe.holdout(df, emb, cfg, {"selected": "dinov2_s"})


def test_shared_cache_reuses_overlap_and_extracts_only_new_images(tmp_path, mock):
    cache = tmp_path / "embed_cache"
    args1, run1 = synth_run(tmp_path, paths={"embed_cache": str(cache)})
    probe.main(args1)
    cfg1 = load_config(args1[1], preset=args1[3])
    first = set(cached_ids(cfg1))
    assert mock["images"] == 3 * len(first) and not (run1 / "embeddings").exists()

    # a larger patient set with its own run/report folders and the same cache; exported like the pilot and full runs
    args2, run2 = synth_run(tmp_path, suffix="fm_big", subset_patients=None, paths={"embed_cache": str(cache)},
                            fm={"export": True})
    df2 = probe._with_split(load_config(args2[1], preset=args2[3]))
    dev2 = set(df2.loc[df2["split"] != "test", "image_id"])
    assert len(dev2) > len(first) and dev2 & first and dev2 - first
    mock["images"] = 0
    probe.main(args2)
    assert mock["images"] == 3 * len(dev2 - first)  # only the new images went through the backbones
    assert set(cached_ids(cfg1)) == first | dev2
    rep = tmp_path / "reports" / "diabetes_icdr2_fm_big"
    for b in json.loads((rep / "fm_cv.json").read_text())["header"]["backbones"].values():
        assert (b["n_reused"], b["n_extracted"]) == (len(dev2 & first), len(dev2 - first))
    assert f"| {len(dev2 & first)} | {len(dev2 - first)} |" in (rep / "fm_cv.md").read_text(encoding="utf-8")

    # per-image output stays in run_dir / embed_cache; the report folder holds aggregates only
    probe.main([*args2, "--stage", "holdout"])
    assert sorted(f.name for f in rep.rglob("*")) == ["fm_cv.json", "fm_cv.md", "fm_holdout.json", "fm_holdout.md",
                                                      "fm_selection.json", "schema_report.json"]
    text = "".join(f.read_text(encoding="utf-8") for f in rep.iterdir())
    assert not any(i in text for i in [*df2["image_id"], *df2["patient_id"]])
    assert not (run2 / "embeddings").exists() and {f.suffix for f in cache.rglob("*") if f.is_file()} == {".npy"}
    produced = {f.relative_to(tmp_path).parts[0] for f in tmp_path.rglob("*.np[yz]")}
    assert produced == {"embed_cache"}


def test_cache_not_reused_for_other_size_backbone_or_preprocessing(tmp_path, mock, monkeypatch):
    args, run = synth_run(tmp_path, paths={"embed_cache": str(tmp_path / "embed_cache")})
    cfg = load_config(args[1], preset=args[3])
    ids = probe._with_split(cfg)["image_id"][:12]

    def n_extracted(name, c=cfg, ids=ids):
        return embed.extract(name, ids, c)[1]["n_extracted"]

    assert n_extracted("dinov2_s") == 12 and n_extracted("dinov2_s") == 0
    E = embed.extract("dinov2_s", ids[::-1], cfg)[0]
    assert np.array_equal(E[::-1], embed.extract("dinov2_s", ids, cfg)[0])  # rows follow the requested ids
    assert n_extracted("retfound_green") == 12  # same dim, other backbone
    other_size = {**cfg, "fm": {**cfg["fm"], "image_size": 42}}
    assert n_extracted("dinov2_s", other_size) == 12 and n_extracted("dinov2_s", other_size) == 0

    # same ids under another extension are other files: extracted from them, never served from the .jpg embeddings
    lab = pd.read_csv(tmp_path / "labels.csv", dtype=str)
    write_images(lab[lab["image_id"].isin(ids)], tmp_path / "img", size=40, ext=".png", seed=9)
    png = {**cfg, "paths": {**cfg["paths"], "image_ext": ".png"}}
    assert n_extracted("dinov2_s", png) == 12 and n_extracted("dinov2_s", png) == 0
    assert not np.array_equal(embed.extract("dinov2_s", ids, png)[0], embed.extract("dinov2_s", ids, cfg)[0])
    moved = {**cfg, "paths": {**cfg["paths"], "image_dir": str(tmp_path / "elsewhere")}}
    assert len({embed.embed_dir(c, "dinov2_s") for c in (cfg, png, moved)}) == 3  # other folder: other cache key too

    monkeypatch.setattr(embed, "PREPROC_VERSION", embed.PREPROC_VERSION + 1)
    assert n_extracted("dinov2_s") == 12
    assert len(list((tmp_path / "embed_cache").iterdir())) == 5 and mock["images"] == 60


def test_default_stage_never_reads_test_labels(tmp_path, mock, monkeypatch, capsys):
    args, run = synth_run(tmp_path)  # schema + split: the owner's preflight, before the poisoning
    split = pd.read_csv(run / "split.csv", dtype=str)
    test_patients = set(split.loc[split["split"] == "test", "patient_id"])
    labels = tmp_path / "labels.csv"
    original = labels.read_bytes()
    lab = pd.read_csv(labels, dtype=str, keep_default_na=False)
    # raw values of the test patients: the schema check fails on them and no target can be built from them
    lab.loc[lab["patient_id"].isin(test_patients), ["DR_ICDR", "patient_age"]] = "TEST_READ_SENTINEL"
    lab.to_csv(labels, index=False)

    seen = []  # patient ids handed to the schema check and to target construction
    for fn in ("schema_report", "prepare"):
        def spy(raw, cfg, real=getattr(run_mod, fn)):
            seen.append(set(raw["patient_id"]))
            return real(raw, cfg)

        monkeypatch.setattr(run_mod, fn, spy)
    capsys.readouterr()
    probe.main(args)
    out = capsys.readouterr().out
    assert len(seen) == 2 and not (seen[0] | seen[1]) & test_patients  # only development patients' rows
    assert re.search(r"^train: ", out, re.M) and not re.search(r"^test: ", out, re.M)  # no label check on test
    cvr = json.loads((run / "fm_cv.json").read_text())
    assert list(cvr["header"]["counts"]) == list(probe.DEV)  # development counts only
    assert cvr["header"]["checks"]["splits_checked"] == list(probe.DEV)
    md = (run / "fm_cv.md").read_text(encoding="utf-8")
    assert "| test |" not in md and "test split is not read at this stage" in md

    seen.clear()
    with pytest.raises(SystemExit, match=r"(?s)DR_ICDR has values outside 0-4.*patient_age has non-numeric values"):
        probe.main([*args, "--stage", "holdout"])  # holdout does read them
    assert not (run / "fm_holdout.json").exists()
    assert not seen[0] & test_patients and seen[-1] & test_patients  # selection accepted on development rows first

    labels.write_bytes(original)  # with the real labels the holdout report has all four splits
    probe.main([*args, "--stage", "holdout"])
    ho = json.loads((run / "fm_holdout.json").read_text())
    assert list(ho["header"]["counts"]) == list(probe.SPLITS)
    assert ho["header"]["checks"]["splits_checked"] == list(probe.SPLITS)


def test_holdout_uses_the_development_rows_the_selection_was_checked_on(tmp_path, mock, monkeypatch):
    args, run = synth_run(tmp_path)
    cfg = load_config(args[1], preset=args[3])
    real = probe._with_split
    full = real(cfg)
    dev = full[full["split"] != "test"].reset_index(drop=True)
    pd.testing.assert_frame_equal(real(cfg, probe.DEV), dev)  # the development loader gives the full loader's rows
    probe.main(args)

    def other_rows(cfg, splits=None):  # the full loader returns one development row less than the selection saw
        return real(cfg, splits) if splits else full.drop(index=full.index[full["split"] == "train"][0]).reset_index(drop=True)

    monkeypatch.setattr(probe, "_with_split", other_rows)
    with pytest.raises(SystemExit, match="split.csv does not match"):
        probe.main([*args, "--stage", "holdout"])
    assert not (run / "fm_holdout.json").exists()


def test_image_ids_that_are_not_plain_names_never_become_cache_paths(tmp_path, mock):
    lab = make_labels(4, seed=1)
    write_images(lab, tmp_path / "data" / "img", size=40)
    good = list(lab["image_id"][:3])
    (tmp_path / "reports").mkdir()
    # the image an unguarded run would open for the traversal id, so it would get as far as writing the embedding
    shutil.copy(tmp_path / "data" / "img" / f"{good[0]}.jpg", tmp_path / "reports" / "synthetic_leak.jpg")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({
        "paths": {"image_dir": str(tmp_path / "data" / "img"), "embed_cache": str(tmp_path / "embed_cache")},
        "train": {"device": "cpu"}, "fm": {"image_size": 28}}))
    cfg = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_smoke.yaml")
    d = embed.embed_dir(cfg, "dinov2_s")
    assert (d / "../../reports/synthetic_leak.npy").resolve() == tmp_path / "reports" / "synthetic_leak.npy"

    before = set(tmp_path.rglob("*"))
    for bad in ["../../reports/synthetic_leak", "..\\..\\reports\\synthetic_leak", str(tmp_path / "reports" / "abs"),
                "/abs", "C:evil", "a/b", "a\\b", "a..b", "..", ".", ".hidden", "", " "]:
        with pytest.raises(SystemExit, match="not a plain file name"):
            embed.extract("dinov2_s", [*good, bad], cfg)
        with pytest.raises(SystemExit, match="not a plain file name"):
            embed.read_row(d, bad)
    assert set(tmp_path.rglob("*")) == before and mock["images"] == 0  # refused before anything was created

    embed.extract("dinov2_s", good, cfg)
    new = {f for f in set(tmp_path.rglob("*")) - before if f.is_file()}
    assert new == {d / f"{i}.npy" for i in good}  # every written file is in the cache folder


def test_holdout_refuses_when_development_inputs_changed(tmp_path, mock, monkeypatch):
    args, run = synth_run(tmp_path)
    probe.main(args)
    n_dev = mock["images"]
    sel = json.loads((run / "fm_selection.json").read_text())
    assert set(sel["dev_inputs"]) == {"rows_sha256", "image_source_sha256", "precision"}
    assert str(tmp_path) not in json.dumps(sel)  # hashes, not local paths

    # the same ids as other files: another extension, another folder (both exist, so the schema check passes)
    lab = pd.read_csv(tmp_path / "labels.csv", dtype=str, keep_default_na=False)
    write_images(lab, tmp_path / "img", size=40, ext=".png")
    shutil.copytree(tmp_path / "img", tmp_path / "img2")
    conf = yaml.safe_load(Path(args[1]).read_text())
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump({**conf, "paths": {**conf["paths"], "image_ext": ".png"}}))
    with pytest.raises(SystemExit, match=r"different development data \(differs in: image_source_sha256\)"):
        probe.main(["--config", str(other), "--preset", args[3], "--stage", "holdout"])
    other.write_text(yaml.safe_dump({**conf, "paths": {**conf["paths"], "image_dir": str(tmp_path / "img2")}}))
    with pytest.raises(SystemExit, match=r"differs in: image_source_sha256"):
        probe.main(["--config", str(other), "--preset", args[3], "--stage", "holdout"])

    with monkeypatch.context() as m:  # selection made on fp32, holdout would run on fp16
        m.setattr(probe, "precision", lambda cfg: "fp16")
        with pytest.raises(SystemExit, match=r"differs in: precision"):
            probe.main([*args, "--stage", "holdout"])

    # the label of one development row changes; split.csv is untouched
    df = probe._with_split(load_config(args[1], preset=args[3]))
    row = df[df["split"] == "train"].iloc[0]
    split_before = (run / "split.csv").read_bytes()
    lab.loc[lab["image_id"] == row["image_id"], "DR_ICDR"] = "0" if row["y"] else "4"
    lab.to_csv(tmp_path / "labels.csv", index=False)
    assert probe._with_split(load_config(args[1], preset=args[3]))["y"].sum() != df["y"].sum()
    assert (run / "split.csv").read_bytes() == split_before
    with pytest.raises(SystemExit, match=r"different development data \(differs in: rows_sha256\)") as e:
        probe.main([*args, "--stage", "holdout"])
    assert e.value.code not in (None, 0)
    assert mock["images"] == n_dev and not (run / "fm_holdout.json").exists()  # no test image was embedded

    probe.main(args)  # selecting again on the changed labels makes holdout runnable
    probe.main([*args, "--stage", "holdout"])
    assert (run / "fm_holdout.json").exists()


def test_selection_refuses_schema_change_affecting_the_cv_cohort(tmp_path, mock):
    args, run = synth_run(tmp_path, subset_patients=None)  # whole synthetic diabetes cohort
    probe.main(args)
    cfg = load_config(args[1], preset=args[3])
    conf = yaml.safe_load(Path(args[1]).read_text())
    changed = tmp_path / "schema.yaml"  # DR_ICDR == 4 now counts as missing, so those rows leave the cohort
    changed.write_text(yaml.safe_dump({**conf, "schema": {"missing_markers": [*cfg["schema"]["missing_markers"], "4"]}}))
    cargs = ["--config", str(changed), "--preset", args[3]]
    cfg2 = load_config(cargs[1], preset=cargs[3])

    def n_dev(c):
        return int((probe._with_split(c)["split"] != "test").sum())

    assert n_dev(cfg2) < n_dev(cfg)  # fewer train + validation rows ...
    assert probe.config_hash(cfg2) == probe.config_hash(cfg)  # ... under the same config hash and split.csv
    with pytest.raises(SystemExit, match=r"different development data \(differs in: rows_sha256\)") as e:
        probe.main([*cargs, "--stage", "holdout"])
    assert e.value.code not in (None, 0) and not (run / "fm_holdout.json").exists()
    probe.main([*args, "--stage", "holdout"])  # the config used for the selection is still accepted
    assert (run / "fm_holdout.json").exists()


def test_default_stage_does_not_load_cached_test_embeddings(tmp_path, mock, monkeypatch):
    args, run = synth_run(tmp_path, paths={"embed_cache": str(tmp_path / "embed_cache")})
    cfg = load_config(args[1], preset=args[3])
    df = probe._with_split(cfg)
    test_ids = set(df.loc[df["split"] == "test", "image_id"])
    dev_ids = set(df["image_id"]) - test_ids
    for n, spec in embed.BACKBONES.items():  # warm cache: test rows left by an earlier holdout or another run
        d = embed.embed_dir(cfg, n)
        d.mkdir(parents=True)
        for i in test_ids:
            np.save(d / f"{i}.npy", np.full(spec["dim"], np.nan, np.float32))  # sentinel

    loaded, real = [], np.load

    def spy(file, *a, **k):  # every cache read goes through np.load
        loaded.append(Path(file).stem)
        return real(file, *a, **k)

    monkeypatch.setattr(np, "load", spy)
    probe.main(args)  # extracts the development images; the sentinels are left alone
    assert not loaded and mock["images"] == 3 * len(dev_ids)
    probe.main(args)  # warm run: reads the development rows only
    assert set(loaded) == dev_ids and len(loaded) == 3 * len(dev_ids) and not set(loaded) & test_ids
    for n, spec in embed.BACKBONES.items():  # writing new rows did not rewrite the others
        assert all(np.isnan(real(embed.embed_dir(cfg, n) / f"{i}.npy")).all() for i in test_ids)
    with pytest.raises(SystemExit, match="NaN"):  # holdout is the first stage that loads them
        probe.main([*args, "--stage", "holdout"])
    assert set(loaded) >= test_ids
