"""Frozen-embedding probes on synthetic data. No weights are downloaded: backbones are mocked or built untrained."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from brset_fusion import embed, probe
from brset_fusion.config import load_config
from brset_fusion.run import main as run_main
from synth import make_labels, write_images

ROOT = Path(__file__).resolve().parents[1]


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


@pytest.fixture
def fm_run(tmp_path, monkeypatch):
    calls = []

    def fake_load(name, image_size, pretrained=True):
        calls.append(name)
        return MockBackbone(embed.BACKBONES[name]["dim"]).eval()

    monkeypatch.setattr(embed, "load_backbone", fake_load)
    labels = make_labels(320, seed=3)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    write_images(labels, tmp_path / "img", size=40)
    conf = {"paths": {"labels_csv": str(tmp_path / "labels.csv"), "image_dir": str(tmp_path / "img"),
                      "run_dir": str(tmp_path / "runs" / "{tag}_fm_smoke"),
                      "reports_dir": str(tmp_path / "reports" / "{tag}_fm_smoke")},
            "train": {"device": "cpu"}, "fm": {"image_size": 28}}
    local = tmp_path / "config.yaml"
    local.write_text(yaml.safe_dump(conf))
    args = ["--config", str(local), "--preset", str(ROOT / "configs" / "fm_smoke.yaml")]
    run_main([*args, "--stage", "schema"])
    run_main([*args, "--stage", "split"])
    return tmp_path, args, calls


def test_probe_end_to_end_with_mock_backbones(fm_run, capsys):
    tmp_path, args, calls = fm_run
    run = tmp_path / "runs" / "diabetes_icdr2_fm_smoke"
    split = pd.read_csv(run / "split.csv", dtype=str)
    assert split["patient_id"].is_unique and len(split) == 200  # subset_patients of the smoke preset
    probe.main(args)
    names = list(embed.BACKBONES)
    assert calls == names
    for n in names:
        E, ids = np.load(run / "embeddings" / f"{n}.npy"), (run / "embeddings" / f"{n}.ids.txt").read_text().split()
        assert E.shape == (len(ids), embed.BACKBONES[n]["dim"]) and np.isfinite(E).all()
    cvr = json.loads((run / "fm_cv.json").read_text())
    ho = json.loads((run / "fm_holdout.json").read_text())
    assert not (tmp_path / "reports" / "diabetes_icdr2_fm_smoke" / "fm_cv.json").exists()  # smoke stays local
    assert cvr["selected"] in names and len(cvr["pairs"]) == 3
    assert all(0 <= m["auroc_mean"] <= 1 for m in cvr["models"].values())
    assert set(ho["models"]) == set(names) and len(ho["pairs"]) == 3
    assert ho["header"]["backbones"]["dinov2_b"]["dim"] == 768
    assert "Selected:" in (run / "fm_cv.md").read_text(encoding="utf-8")

    # second run reuses the saved embeddings; an EfficientNet-B0 predictions.csv joins the holdout comparison
    df = probe._with_split(load_config(args[1], preset=args[3]))
    ev = df[df["split"] != "train"]
    pd.DataFrame({"image_id": ev["image_id"], "image_s0": np.random.default_rng(0).random(len(ev))}).to_csv(
        run / "predictions.csv", index=False)
    probe.main([*args, "--stage", "holdout"])
    assert calls == names  # no backbone loaded again
    ho = json.loads((run / "fm_holdout.json").read_text())
    assert "efficientnet_b0" in ho["models"] and len(ho["pairs"]) == 6


def test_cv_never_reads_test_rows(fm_run):
    tmp_path, args, _ = fm_run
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
