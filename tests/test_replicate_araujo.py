"""Araújo & Navaux 2026 replication on synthetic data. The full upstream training (200 epochs, batch 576) is not a
test; the smoke config runs the vendored script for 2 epochs on synthetic TFRecords, without ImageNet weights."""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import yaml

from brset_fusion.replicate import araujo as A
from synth import make_labels, write_images

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "replicate_araujo_smoke.yaml"
THIRD = ROOT / "third_party" / "sbac-pad2025"
SYNTH_ID = re.compile(r"img\d{5}|\bP\d{4}\b")  # synthetic image and patient ids
UPSTREAM_AUCS = [0.9165871143341064, 0.9347093105316162, 0.9170143008232117, 0.9162145256996155, 0.9259364604949951,
                 0.9329707622528076, 0.9249975681304932, 0.9276254773139954, 0.9205066561698914, 0.9123893976211548]


def local_config(tmp, **replicate) -> Path:
    conf = {"paths": {"labels_csv": str(tmp / "labels.csv"), "image_dir": str(tmp / "img")}, "replicate": replicate}
    (tmp / "c.yaml").write_text(yaml.safe_dump(conf))
    return tmp / "c.yaml"


def diabetic(labels: pd.DataFrame) -> pd.DataFrame:
    return labels[labels["diabetes"] == "yes"]


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    """labels -> tfrecords -> train -> aggregate with configs/replicate_araujo_smoke.yaml, in an empty folder."""
    tmp = tmp_path_factory.mktemp("araujo")
    labels = make_labels(320, seed=7)  # more than 200 diabetes patients, so subset_patients: 200 is a real subset
    labels.to_csv(tmp / "labels.csv", index=False)
    write_images(labels, tmp / "img", size=48)
    conf = local_config(tmp, label="icdr2", pretrained=False)  # the only change to the smoke config: no download
    inputs = {f for f in tmp.rglob("*") if f.is_file()}
    out = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(out):
        mp.chdir(tmp)  # the preset's relative runs/ and reports/ folders land in tmp
        for stage in ("labels", "tfrecords", "train", "aggregate"):
            A.main([stage, "--config", str(conf), "--preset", str(SMOKE)])
        cfg = A.load(conf, SMOKE)
    run, rep = tmp / "runs" / "araujo_replication_smoke", tmp / "reports" / "araujo_replication_smoke"
    return type("E2E", (), dict(tmp=tmp, labels=labels, conf=conf, cfg=cfg, run=run, rep=rep, stdout=out.getvalue(),
                                inputs=inputs, result=json.loads((rep / "araujo_replication.json").read_text())))


def test_smoke_config_runs_end_to_end(e2e):
    res = e2e.result
    assert res["n_runs_done"] == res["n_runs_planned"] == 1 and res["complete"]
    assert res["recipe"] == {**A.RECIPE, "epochs": 2, "batch_size": 32, "pretrained": False}
    assert res["data_settings"]["subset_patients"] == 200 and res["label"] == {"name": "icdr2", "rule": "DR_ICDR >= 2"}
    assert res["verdict"] == "not_applicable" and not res["full_recipe"] and res["sklearn_in_band"] is None
    (r,) = res["runs"]
    assert r["epochs"] == 2 and r["split_seed"] == 1 and 0 <= r["auc_keras"] <= 1 and 0 <= r["auc_sklearn"] <= 1
    assert res["auc_keras"] == {"n": 1, "mean": r["auc_keras"], "sd": None, "ci95": None}
    assert r["total"]["patients"] == 200 and r["counts"]["train"]["patients"] + r["counts"]["test"]["patients"] == 200
    assert "NOT A RESULT" in (e2e.rep / "araujo_replication.md").read_text(encoding="utf-8")
    assert set(res["environment"]) >= {"tensorflow", "keras"}


def test_reports_are_aggregate_and_everything_else_stays_in_runs(e2e):
    made = {f for f in e2e.tmp.rglob("*") if f.is_file()} - e2e.inputs
    outside = {f.relative_to(e2e.tmp).as_posix() for f in made if e2e.run not in f.parents}
    assert outside == {f"reports/araujo_replication_smoke/{n}" for n in
                       ("araujo_labels.json", "araujo_replication.json", "araujo_replication.md")}
    for f in e2e.rep.iterdir():
        assert not SYNTH_ID.search(f.read_text(encoding="utf-8")), f.name
    assert not SYNTH_ID.search(e2e.stdout)

    def number_lists(x):  # per-image values would show up as a long list of numbers
        if isinstance(x, list) and x and all(isinstance(v, (int, float)) for v in x):
            yield x
        for v in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
            yield from number_lists(v)

    assert all(len(v) <= 2 for v in number_lists(e2e.result))  # only ci95 and the target band
    assert len(e2e.result["runs"]) == 1
    # the per-image material exists, but only in the run folder
    d = e2e.run / "run_01"
    assert {"thresholds", "tpr", "fpr"} <= set(pd.read_csv(d / "results" / "unifesp-1-thresholds.csv"))  # ROC points
    assert SYNTH_ID.search((d / "split.csv").read_text())


def test_tfrecords_are_read_by_the_vendored_reader(e2e):
    import tensorflow as tf

    spec = importlib.util.spec_from_file_location("upstream_dr", THIRD / "diabetic_retinopathy.py")
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)  # not __main__: defines the functions only
    up.IMAGE_SIZE = [299, 299]  # upstream sets this global from --img_sizes
    d = e2e.run / "run_01"
    counts = json.loads((d / "data.json").read_text())["counts"]
    side = e2e.labels["patient_id"].map(pd.read_csv(d / "split.csv", dtype=str).set_index("patient_id")["split"])
    referable = e2e.labels["DR_ICDR"].astype(int) >= 2
    assert side.notna().sum() < (e2e.labels["diabetes"] == "yes").sum()  # subset_patients left patients out
    for name in ("train", "test"):
        (f,) = (d / "tfrec").glob(f"{name}-*.tfrec")
        ds = tf.data.TFRecordDataset(str(f)).map(lambda e: up.read_labeled_tfrecord(e, False))  # as load_dataset does
        n = pos = 0
        for image, label in ds:
            assert image.shape == (299, 299, 3) and image.dtype == tf.float32 and label.dtype == tf.int32
            assert int(label) in (0, 1)
            n, pos = n + 1, pos + int(label)
        assert float(tf.reduce_max(image)) > 1.0  # raw 0-255 floats, as upstream feeds them
        assert n == counts[name]["images"] == up.count_data_items([f.name]) and pos == counts[name]["positives"]
        # every image of a patient is on that patient's side of split.csv, with its own label
        assert n == (side == name).sum() and pos == (referable & (side == name)).sum()


def test_finished_stages_are_skipped_and_other_settings_refused(e2e, capsys, monkeypatch):
    monkeypatch.chdir(e2e.tmp)  # the config's runs/ folder is relative
    f = next((e2e.run / "run_01" / "tfrec").glob("train-*.tfrec"))
    before = f.stat().st_mtime_ns
    A.stage_tfrecords(e2e.cfg, [1])
    assert "skipped" in capsys.readouterr().out and f.stat().st_mtime_ns == before
    other = {**e2e.cfg, "replicate": {**e2e.cfg["replicate"], "label": "dr_flag"}}
    with pytest.raises(SystemExit, match="other settings"):
        A.stage_tfrecords(other, [1])
    A.stage_train(e2e.cfg, [1])
    assert "already trained" in capsys.readouterr().out


def test_split_70_30_keeps_patients_apart_and_is_stratified():
    labels = make_labels(400, seed=11)
    df = pd.DataFrame({"patient_id": labels["patient_id"], "y": (labels["DR_ICDR"].astype(int) >= 2).astype(int)})
    s = A.split_patients_70_30(df, seed=1)
    assert s.index.is_unique and set(s.index) == set(df["patient_id"]) and set(s) == {"train", "test"}
    side = df["patient_id"].map(s)
    assert (df.assign(side=side).groupby("patient_id")["side"].nunique() == 1).all()  # no patient on both sides
    assert not set(df.loc[side == "train", "patient_id"]) & set(df.loc[side == "test", "patient_id"])
    pat = df.groupby("patient_id")["y"].max()
    n_test = (s == "test").sum()
    assert n_test == -(-len(pat) * 3 // 10)  # ceil(0.30 * patients), sklearn's rule
    assert abs(pat[s[s == "test"].index].sum() - 0.30 * pat.sum()) <= 1  # positives split 70/30 too
    assert abs(pat[s == "test"].mean() - pat[s == "train"].mean()) < 0.01
    assert s.equals(A.split_patients_70_30(df, seed=1)) and not s.equals(A.split_patients_70_30(df, seed=2))


def test_labels_stage_gives_counts_only(tmp_path, monkeypatch, capsys):
    labels = make_labels(150, seed=5)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    d = diabetic(labels)
    icdr, edema = d["DR_ICDR"].astype(int), d["macular_edema"].astype(int)
    expected = {"icdr2": icdr >= 2, "sdrg2": d["DR_SDRG"].astype(int) >= 2,
                "dr_flag": d["diabetic_retinopathy"] == "1", "icdr2_or_edema": (icdr >= 2) | (edema == 1)}
    monkeypatch.setattr(A, "PAPER", {"images": len(d), "patients": d["patient_id"].nunique(),
                                     "positives": int(expected["dr_flag"].sum())})
    monkeypatch.chdir(tmp_path)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"paths": {"labels_csv": str(tmp_path / "labels.csv")}}))
    A.main(["labels", "--config", "c.yaml"])
    out = capsys.readouterr().out
    saved = (tmp_path / "reports" / "araujo_replication" / "araujo_labels.json").read_text()
    assert not SYNTH_ID.search(out) and not SYNTH_ID.search(saved)
    defs = json.loads(saved)["definitions"]
    assert list(defs) == list(A.LABELS) == list(expected)
    for name, y in expected.items():
        assert defs[name] == {"rule": A.LABELS[name][1], "images": len(d), "patients": d["patient_id"].nunique(),
                              "positives": int(y.sum()), "n_missing_label": 0, "matches_paper": name == "dr_flag"}
        assert all(isinstance(v, (int, str, bool)) for v in defs[name].values())  # scalars only
    assert out.count("<- matches the paper") == 1
    assert defs["icdr2_or_edema"]["positives"] > defs["icdr2"]["positives"]  # the candidates really differ
    assert not any(f.is_file() for f in (tmp_path / "runs").rglob("*"))  # this stage writes nothing per image


def test_small_cells_are_suppressed():
    d = pd.DataFrame({"patient_id": [f"p{i // 2}" for i in range(40)], "y": [1] * 5 + [0] * 35})
    assert A._cell(d, 10) == {"images": 40, "patients": 20, "positives": "suppressed"}
    assert A._cell(d.assign(y=1 - d["y"]), 10)["positives"] == "suppressed"  # 5 negatives
    assert A._cell(d.head(8), 10) == {"images": "suppressed", "patients": "suppressed", "positives": "suppressed"}


def test_label_must_be_chosen_before_tfrecords(tmp_path):
    cfg = A.load(local_config(tmp_path))
    assert cfg["replicate"]["label"] is None and A._recipe(cfg) == A.RECIPE and cfg["replicate"]["n_runs"] == 10
    assert (cfg["replicate"]["target_auc"], cfg["replicate"]["tolerance"]) == (0.923, 0.02)
    with pytest.raises(SystemExit, match="labels"):
        A.labelled(pd.DataFrame({"DR_ICDR": [0.0, 2.0]}), cfg["replicate"]["label"])
    smoke = A.load(local_config(tmp_path), SMOKE)
    assert smoke["paths"]["reports_dir"].endswith("_smoke") and smoke["paths"]["run_dir"].endswith("_smoke")
    if shutil.which("git"):
        assert subprocess.run(["git", "check-ignore", "-q", "--no-index", smoke["paths"]["reports_dir"] + "/x.json"],
                              cwd=ROOT).returncode == 0


def git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_vendored_script_is_byte_identical_to_upstream():
    """Blob ids of tsilvaaraujo/sbac-pad2025 @ 8597843 (`git ls-tree 8597843`)."""
    assert git_blob(THIRD / "diabetic_retinopathy.py") == "50efaae91e99c57e747d4bd03520b87b358ab6d3"
    assert git_blob(THIRD / "diabetic_retinopathy.py") == A.UPSTREAM["script_git_blob"]
    assert git_blob(THIRD / "LICENSE") == "cfaa380da0759a55cabfaa833020cd5be0bb8af1"
    assert A.UPSTREAM["commit"].startswith("8597843") and A.UPSTREAM["commit"] in (THIRD / "UPSTREAM.md").read_text()
    assert "third_party/sbac-pad2025/** -text" in (ROOT / ".gitattributes").read_text()  # no line-ending conversion


def test_summary_and_pass_rule():
    s = A.summarize(UPSTREAM_AUCS)  # the 10 last-epoch val_AUC values of upstream's MobileNet logs
    assert round(s["mean"], 4) == 0.9229 and round(s["sd"], 4) == 0.0075 and s["n"] == 10
    assert s["ci95"][0] < s["mean"] < s["ci95"][1] and round(s["ci95"][1] - s["mean"], 4) == 0.0054  # 2.262*SD/sqrt(10)
    assert A.summarize([0.9]) == {"n": 1, "mean": 0.9, "sd": None, "ci95": None}
    verdicts = {m: A.verdict(m, 0.923, 0.02) for m in (0.9029, 0.903, 0.923, 0.943, 0.9431)}
    assert verdicts == {0.9029: "fail", 0.903: "pass", 0.923: "pass", 0.943: "pass", 0.9431: "fail"}


def fake_run(cfg, run_id, auc_keras, auc_sklearn=0.9, epochs=200, test_positives=165, **recipe):
    """What tfrecords + train leave in a run folder, with synthetic numbers."""
    d = A._run_dir(cfg, run_id)
    (d / "results").mkdir(parents=True)
    cell = {"images": 775, "patients": 376, "positives": test_positives}
    (d / "data.json").write_text(json.dumps({"settings": A._data_settings(cfg, run_id), "total": cell,
                                             "counts": {"train": cell, "test": cell}}))
    (d / "train.json").write_text(json.dumps({"recipe": {**A._recipe(cfg), **recipe}, "wall_seconds": 1.0,
                                              "environment": {"tensorflow": "x", "keras": "y"}}))
    pd.DataFrame({"epoch": range(epochs), "val_AUC": [0.5] * (epochs - 1) + [auc_keras],
                  "time_elapsed": 10.0}).to_csv(d / "results" / f"MobileNet-{run_id}.csv", index=False)
    pd.DataFrame({"thresholds": [2, 0.5, 0], "tpr": [0, 2 * auc_sklearn - 1, 1], "fpr": [0, 0, 1]}).to_csv(
        d / "results" / f"unifesp-{run_id}-thresholds.csv", index=False)  # area = auc_sklearn


def aggregate(tmp_path, aucs, **kw) -> dict:
    conf = {"paths": {"run_dir": str(tmp_path / "runs"), "reports_dir": str(tmp_path / "reports")},
            "replicate": {"label": "icdr2"}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(conf))
    cfg = A.load(tmp_path / "c.yaml")
    for i, a in enumerate(aucs, 1):
        fake_run(cfg, i, a, **kw)
    A.stage_aggregate(cfg)
    return json.loads((tmp_path / "reports" / "araujo_replication.json").read_text())


@pytest.mark.parametrize("aucs,verdict", [(UPSTREAM_AUCS, "pass"), ([0.90, 0.91, 0.905], "pass"),
                                          ([0.90, 0.90, 0.905], "fail"), ([0.95, 0.94, 0.945], "fail")])
def test_aggregate_pass_fail_on_synthetic_aucs(tmp_path, aucs, verdict):
    res = aggregate(tmp_path, aucs)
    assert res["verdict"] == verdict and res["full_recipe"] and res["target"]["band"] == [0.903, 0.943]
    assert res["n_runs_done"] == len(aucs) and res["complete"] == (len(aucs) == 10)
    assert res["auc_keras"]["mean"] == pytest.approx(sum(aucs) / len(aucs))
    assert [r["auc_keras"] for r in res["runs"]] == pytest.approx(aucs)
    assert res["sklearn_in_band"] is False  # 0.9 is under 0.903
    assert res["auc_sklearn"]["mean"] == pytest.approx(0.9) and res["mean_training_seconds"] == 2000
    md = (tmp_path / "reports" / "araujo_replication.md").read_text(encoding="utf-8")
    assert f"**Verdict: {verdict.upper()}**" in md and ("interim" in md) == (len(aucs) < 10)
    assert len(res["deviations_code_vs_paper"]) == 7 and res["shim_patches"] and res["assumptions"]


def test_changed_recipe_is_never_a_result(tmp_path):
    assert aggregate(tmp_path, [0.92, 0.93], epochs=5, batch_size=64)["verdict"] == "not_applicable"


def test_aggregate_refuses_mixed_recipes_and_small_test_cells(tmp_path):
    conf = {"paths": {"run_dir": str(tmp_path / "runs"), "reports_dir": str(tmp_path / "reports")},
            "replicate": {"label": "icdr2"}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(conf))
    cfg = A.load(tmp_path / "c.yaml")
    fake_run(cfg, 1, 0.92)
    fake_run(cfg, 2, 0.92, batch_size=64)
    with pytest.raises(SystemExit, match="cannot be averaged"):
        A.stage_aggregate(cfg)
    shutil.rmtree(A._run_dir(cfg, 2))
    fake_run(cfg, 3, 0.92, test_positives="suppressed")
    with pytest.raises(SystemExit, match="Disclosure gate"):
        A.stage_aggregate(cfg)
    assert not (tmp_path / "reports" / "araujo_replication.json").exists()


def test_failed_training_stops_without_retry(tmp_path, monkeypatch):
    conf = {"paths": {"run_dir": str(tmp_path / "runs"), "reports_dir": str(tmp_path / "reports")},
            "replicate": {"label": "icdr2"}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(conf))
    cfg, calls = A.load(tmp_path / "c.yaml"), []
    for i in (1, 2):
        A._run_dir(cfg, i).mkdir(parents=True)
        (A._run_dir(cfg, i) / "data.json").write_text("{}")

    def run(cmd, env):
        calls.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(A.subprocess, "run", run)
    monkeypatch.setenv(A.RANDOM_INIT_ENV, "1")  # a stray variable must not reach a pretrained run
    with pytest.raises(SystemExit, match="do not lower replicate.batch_size"):
        A.stage_train(cfg, [1, 2])
    ((cmd, env),) = calls  # run 2 was not started, nothing was retried
    assert not (A._run_dir(cfg, 1) / "train.json").exists() and A.RANDOM_INIT_ENV not in env
    assert cmd[1:3] == [str(A.SHIM), str(A.VENDORED)]
    args = dict(zip(cmd[3::2], cmd[4::2]))  # upstream experiment 2: --epochs 200 --batch_size 576 --model MobileNet
    assert (args["--epochs"], args["--batch_size"], args["--img_sizes"], args["--model"], args["--dataset"],
            args["--exec"]) == ("200", "576", "299", "MobileNet", "unifesp", "1")
