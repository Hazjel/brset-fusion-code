"""Final holdout (holdout.py) on synthetic data only. No weights are downloaded: backbones are mocked, and the CNN is
either replaced (logic tests) or an untrained EfficientNet-B0 on small images for one epoch (end-to-end test)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import roc_auc_score, roc_curve

from brset_fusion import cnn_cv, embed, holdout, probe, stage4, train
from brset_fusion import run as run_mod
from brset_fusion.config import load_config
from brset_fusion.evaluate import youden
from brset_fusion.holdout import FROZEN, LOCK, RFG
from brset_fusion.preproc import VARIANTS
from synth import make_labels, write_images
from test_cnn_cv import fake  # noqa: F401  (fixture: stands in for the training and the prediction of a network)
from test_k3 import toy, toy_cfg
from test_probe import mock, synth_run  # noqa: F401  (mock is a fixture)
from test_stage4 import _counts_in, row_ids

ROOT = Path(__file__).resolve().parents[1]
DEV = probe.DEV
ALL_MODELS = ["Q0", "F1", "F0", RFG, "CNN", "F1-CNN"]
# a small grid: stage 4 and the holdout tune Q0 with it
FAST4 = {"Cs": [0.01, 1.0], "class_weight": [None, "balanced"], "quality_weights": [1.0], "f3": {"epochs": 1, "n_seeds": 1}}


@pytest.fixture
def steady(mock, monkeypatch):  # noqa: F811
    """The mock backbones with a fixed bias as well (test_probe's mock draws a new one at every load). A real backbone
    gives the same embedding at every load, which is what holdout.recheck checks."""
    load = embed.load_backbone

    def same(name, image_size, pretrained=True):
        m = load(name, image_size, pretrained)
        torch.nn.init.zeros_(m.proj.bias)
        return m

    monkeypatch.setattr(embed, "load_backbone", same)
    return mock


@pytest.fixture
def fake_cnn(fake, monkeypatch):  # noqa: F811
    """test_cnn_cv's stand-in for training and prediction, extended to the two steps the holdout uses: load_net reads
    the checkpoint file (and fails when it is gone), predict_net is the fake prediction of that checkpoint."""
    monkeypatch.setattr(cnn_cv, "load_net", lambda cfg, ckpt: (Path(ckpt).read_text(), Path(ckpt))[1])
    monkeypatch.setattr(cnn_cv, "predict_net", lambda model, rows, cfg: cnn_cv.predict_rows(rows, cfg, model))
    return fake


def folder(tmp_path, name="work") -> Path:
    (tmp_path / name).mkdir(parents=True, exist_ok=True)
    return tmp_path / name


def toy_run(tmp_path, cohort="diabetes"):
    """Rows of the four splits with camera, age and sex; two embeddings that carry the label; a config."""
    df, E = toy()
    df["camera"] = np.where(pd.factorize(df["patient_id"])[0] % 4 == 0, "NIKON", "Canon")
    R = np.random.default_rng(1).normal(size=(len(df), 6)) + 0.8 * df["y"].to_numpy()[:, None]
    cfg = toy_cfg(tmp_path, paths={"image_dir": str(tmp_path / "img")}, cohort=cohort)
    return df, {"dinov2_b": E, RFG: R}, cfg


def dev_part(df, emb):
    dev = (df["split"] != "test").to_numpy()
    return df[dev].reset_index(drop=True), {b: X[dev] for b, X in emb.items()}


def stand_in_selection() -> dict:
    """What load_selections returns, without files."""
    stamp = {"git_commit": "0" * 40, "created_utc": "2026-11-21T00:00:00+00:00"}
    return {"stage4": {"final_models": [{"contribution": "K1", "variant": "Q0", "unit": "image", "reason": "reason of K1"},
                                        {"contribution": "K2", "variant": "F1", "unit": "patient", "reason": "reason of K2"}],
                       "decision_rule": stage4.DECISION_RULE, "backbone": "dinov2_b", "backbone_note": "Backbone: note.",
                       "config_hash": "c" * 64, "split_sha256": "s" * 64, "dev_inputs": {"rows_sha256": "r" * 64}, **stamp},
            "preproc": {"selected": "crop", "backbone": "dinov2_b", "role": "primary", "reason": "reason of crop",
                        "config_hash": "p" * 64, **stamp},
            "stage3_selected": RFG, "files_sha256": {"stage4_selection.json": "f" * 64}}


def facts(n):
    return (None, {"dim": 10, "image_size": 392, "device": "cpu", "fp16": False, "n_reused": n, "n_extracted": 0,
                   "extract_seconds": 0.0, "peak_gpu_mb": None})


def write_lock(out, *statuses) -> list[dict]:
    attempts = [{"attempt": k + 1, "id": f"{k + 1:032x}", "status": s, "started_utc": "2026-11-23T01:00:00+00:00",
                 **({"finished_utc": "2026-11-23T02:00:00+00:00"} if s != "started" else {})} for k, s in enumerate(statuses)]
    (out / LOCK).write_text(json.dumps({"attempts": attempts}))
    return attempts


def test_a_second_holdout_is_refused_and_resume_is_accepted_only_after_a_failed_run(tmp_path):
    assert holdout.prior_attempts(tmp_path, False) == ([], None)  # a first run
    with pytest.raises(SystemExit, match="--resume-after-failure was given, but .* does not exist.*without the flag"):
        holdout.prior_attempts(tmp_path, True)

    # an earlier test-split report of another command: never, with or without the flag
    for name, command in (("fm_holdout.json", "probe"), ("metrics.json", "run")):
        (tmp_path / name).write_text("{}")
        for resume in (False, True):
            with pytest.raises(SystemExit, match=rf"{name} exists: the test split of this run was already evaluated by "
                                                 rf"`python -m brset_fusion.{command} .*Nothing was read"):
                holdout.prior_attempts(tmp_path, resume)
        (tmp_path / name).unlink()
    for name in holdout.OWN:  # a holdout report without its lock
        (tmp_path / name).write_text("x")
        with pytest.raises(SystemExit, match=rf"holds {name} but no {LOCK}"):
            holdout.prior_attempts(tmp_path, False)
        (tmp_path / name).unlink()

    write_lock(tmp_path, "completed")
    with pytest.raises(SystemExit, match="was completed on 2026-11-23T02:00:00.*evaluated once; nothing was read") as e:
        holdout.prior_attempts(tmp_path, False)
    assert "--resume-after-failure" not in str(e.value) and e.value.code not in (None, 0)
    with pytest.raises(SystemExit, match="was completed on .*--resume-after-failure applies only after a failed run"):
        holdout.prior_attempts(tmp_path, True)
    write_lock(tmp_path, "failed", "completed")  # completed on the second attempt: closed as well
    with pytest.raises(SystemExit, match=r"was completed on .* \(attempt 2\)"):
        holdout.prior_attempts(tmp_path, True)

    for status, read_back in (("failed", "failed"), ("started", "interrupted")):  # `started`: killed without a traceback
        write_lock(tmp_path, status)
        with pytest.raises(SystemExit, match=rf"attempt 1 started on .* did not finish \(status `{status}`\).*may have "
                                             "been read.*add --resume-after-failure"):
            holdout.prior_attempts(tmp_path, False)
        attempts, recovery = holdout.prior_attempts(tmp_path, True)  # the caller holds the mutex: no run is alive
        assert [a["status"] for a in attempts] == [read_back]
        assert recovery == {"of_attempt": 1, "status_found": status,
                            "mutex": "no live holdout process held the mutex of this run folder"}
    write_lock(tmp_path, "failed", "started")
    attempts, recovery = holdout.prior_attempts(tmp_path, True, stale="4242")  # a killed run had left its PID file
    assert [(a["attempt"], a["status"]) for a in attempts] == [(1, "failed"), (2, "interrupted")]
    assert recovery["of_attempt"] == 2 and recovery["mutex"].endswith("; a killed run (PID 4242) had left it behind")
    assert json.loads((tmp_path / LOCK).read_text())["attempts"][1]["status"] == "started"  # reading changes nothing


def disk(out) -> list[tuple]:
    return [(a["id"], a["status"]) for a in json.loads((out / LOCK).read_text())["attempts"]]


def test_save_lock_never_overwrites_a_completed_lock_or_one_that_another_run_changed(tmp_path):
    # the first attempt creates the lock and never replaces one
    (tmp_path / LOCK).write_text("first")
    with pytest.raises(SystemExit, match="another holdout run of this folder got there first"):
        holdout.save_lock(tmp_path, {"attempts": []}, new=True)
    assert (tmp_path / LOCK).read_text() == "first"

    one = write_lock(tmp_path, "failed")
    two = [*one, {"attempt": 2, "id": "b" * 32, "status": "started"}]
    refused = "was completed, or changed by another run, since this run read it. It is not overwritten"
    with pytest.raises(SystemExit, match=refused):  # the attempts on disk are not the ones this run read
        holdout.save_lock(tmp_path, {"attempts": [{**one[0], "id": "f" * 32}, two[1]]})
    with pytest.raises(SystemExit, match=refused):  # two attempts more than on disk: another run is missing in between
        holdout.save_lock(tmp_path, {"attempts": [*two, {"attempt": 3, "id": "c" * 32, "status": "started"}]})
    assert disk(tmp_path) == [(one[0]["id"], "failed")]
    holdout.save_lock(tmp_path, {"attempts": two})  # a further attempt
    done = [two[0], {**two[1], "status": "completed"}]
    holdout.save_lock(tmp_path, {"attempts": done})  # the final status of the current attempt
    assert disk(tmp_path) == [(one[0]["id"], "failed"), ("b" * 32, "completed")] and not list(tmp_path.glob("*.tmp"))
    # a slower run that read the lock before it was completed: not as a failure, not as a further attempt
    for late in ([two[0], {**two[1], "status": "failed"}], [*two, {"attempt": 3, "id": "c" * 32, "status": "started"}], done):
        with pytest.raises(SystemExit, match=refused):
            holdout.save_lock(tmp_path, {"attempts": late})
    assert disk(tmp_path)[-1] == ("b" * 32, "completed")

    # a replace that fails leaves the lock as it was and no temporary file in the report folder
    write_lock(tmp_path, "started")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            holdout.save_lock(tmp_path, {"attempts": [{**one[0], "status": "completed"}]})
    assert disk(tmp_path) == [(one[0]["id"], "started")] and [p.name for p in tmp_path.iterdir()] == [LOCK]


def test_mutex_one_holdout_process_per_run_folder_and_a_killed_one_does_not_block(tmp_path):
    held = rf"is held: another holdout run of this folder is running \(PID {os.getpid()}\).*Nothing was read"
    with holdout.mutex(tmp_path) as stale:
        assert stale is None and (tmp_path / holdout.PID).read_text() == str(os.getpid())
        with pytest.raises(SystemExit, match=held):  # a second run while the first is alive
            with holdout.mutex(tmp_path):
                pytest.fail("two runs hold the mutex")
        assert (tmp_path / holdout.PID).read_text() == str(os.getpid())  # the refused run did not touch it
    assert not (tmp_path / holdout.PID).exists()
    with pytest.raises(RuntimeError):  # released when the run ends with an error, too
        with holdout.mutex(tmp_path):
            raise RuntimeError
    with holdout.mutex(tmp_path) as stale:
        assert stale is None

    # another process holds it; killed, it leaves its PID file, and the operating system has released the lock
    code = ("import sys, pathlib; from brset_fusion import holdout\n"
            "with holdout.mutex(pathlib.Path(sys.argv[1])):\n    print('held', flush=True); sys.stdin.read()")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    child = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True, env=env)
    try:
        assert child.stdout.readline().strip() == "held"
        with pytest.raises(SystemExit, match=rf"another holdout run of this folder is running \(PID {child.pid}\)"):
            with holdout.mutex(tmp_path):
                pytest.fail("two processes hold the mutex")
    finally:
        child.kill()
        child.wait()
    assert (tmp_path / holdout.PID).read_text() == str(child.pid)
    with holdout.mutex(tmp_path) as stale:
        assert stale == str(child.pid)
    assert not (tmp_path / holdout.PID).exists()


def write_reports(out, attempt, status="completed"):
    """The four report files of an attempt, as run() leaves them: final_holdout.json names the attempt."""
    done = {**attempt, "status": status, "finished_utc": "2026-11-23T03:00:00+00:00"}
    for name in ("roc.png", "calibration.png"):
        (out / name).write_bytes(b"png")
    (out / "final_holdout.md").write_text(f"Report of attempt {attempt['attempt']}, id `{attempt['id']}`.")
    (out / "final_holdout.json").write_text(json.dumps({"lock": {"attempts": [done]}}))
    return done


def test_complete_reports_with_an_open_lock_are_finalised_without_running_anything(tmp_path, capsys):
    assert holdout.finish(tmp_path) is False  # no lock
    (open_,) = write_lock(tmp_path, "started")
    assert holdout.finish(tmp_path) is False and holdout.reports_of(tmp_path, open_) is None  # no reports

    # the reports of the open attempt are complete: the process died, or the lock could not be replaced, after them
    done = write_reports(tmp_path, open_)
    assert holdout.reports_of(tmp_path, open_)["lock"]["attempts"] == [done]
    capsys.readouterr()
    assert holdout.finish(tmp_path) is True
    assert "reports of attempt 1 were complete" in capsys.readouterr().out
    assert json.loads((tmp_path / LOCK).read_text()) == {"attempts": [done]}
    assert holdout.finish(tmp_path) is False  # completed: nothing to do, and prior_attempts refuses every further run
    with pytest.raises(SystemExit, match="was completed on 2026-11-23T03:00:00"):
        holdout.prior_attempts(tmp_path, True)

    # an attempt recorded as failed whose reports are complete (interrupted after the last report file) is finalised too
    (failed,) = write_lock(tmp_path, "failed")
    assert holdout.finish(tmp_path) is True and disk(tmp_path) == [(failed["id"], "completed")]

    # not complete, or not of this attempt: nothing is finalised, and the run stays open for --resume-after-failure
    for break_it in (lambda: (tmp_path / "final_holdout.md").unlink(),
                     lambda: (tmp_path / "roc.png").unlink(),
                     lambda: (tmp_path / "final_holdout.json").write_text('{"lock": {"attempts": [{"id": "0000'),  # cut off
                     lambda: (tmp_path / "final_holdout.md").write_text("report of another attempt"),
                     lambda: write_reports(tmp_path, {**open_, "id": "e" * 32}),  # reports of an earlier attempt
                     lambda: write_reports(tmp_path, open_, status="started")):
        write_lock(tmp_path, "started")
        write_reports(tmp_path, open_)
        break_it()
        assert holdout.finish(tmp_path) is False and disk(tmp_path) == [(open_["id"], "started")]
        attempts, recovery = holdout.prior_attempts(tmp_path, True)
        assert attempts[0]["status"] == "interrupted" and recovery["status_found"] == "started"


def test_models_are_fitted_on_train_the_cnn_uses_val_a_and_thresholds_come_from_val_b(tmp_path, monkeypatch, fake):
    df, emb, cfg = toy_run(tmp_path)
    rows, dev_emb = dev_part(df, emb)
    sp, y, g, img = (rows[c].to_numpy() for c in ("split", "y", "patient_id", "image_id"))
    tr, va, vb = (sp == s for s in DEV)
    fitted, cut, real_search, real_probe, real_youden = {}, [], stage4.search, probe.fit_probe, holdout.youden
    ids = {b: row_ids(X) for b, X in dev_emb.items()}

    def search(X, y, g, cfg, sw=None):
        fitted["Q0"] = (ids["dinov2_b"](X), tuple(y), tuple(g), sw)
        return real_search(X, y, g, cfg, sw)

    def fit_probe(X, y, g, fm, seed):
        fitted[RFG] = (ids[RFG](X), tuple(y), tuple(g), seed)
        return real_probe(X, y, g, fm, seed)

    monkeypatch.setattr(stage4, "search", search)
    monkeypatch.setattr(probe, "fit_probe", fit_probe)
    monkeypatch.setattr(holdout, "youden", lambda y, p: (cut.append((list(y), list(p))), real_youden(y, p))[1])
    fake["auc"] = lambda fold, lr: {1e-4: 0.9, 3e-4: 0.6}[lr]  # the val_a AUROC a training reports
    fixed = holdout.fit_models(rows, dev_emb, cfg, folder(tmp_path))

    # Q0 (stage-4 tuning) and RETFound-Green (stage-3 probe): the train rows, their labels and patients, nothing else
    train_rows = tuple(np.flatnonzero(tr))
    assert fitted["Q0"] == (train_rows, tuple(y[tr]), tuple(g[tr]), None)
    assert fitted[RFG] == (train_rows, tuple(y[tr]), tuple(g[tr]), cfg["split"]["seed"])
    assert set(fixed["chosen"]["Q0"]) == {"C", "class_weight"} and fixed["chosen"]["Q0"]["C"] in cfg["stage4"]["Cs"]
    assert fixed["chosen"][RFG]["C"] in cfg["fm"]["Cs"]

    # CNN: one training per learning rate on (train, val_a); the best val_a AUROC wins; that network alone predicts val_b
    ev = fake["events"]
    assert [e[:3] for e in ev] == [("train", 0, 1e-4), ("train", 0, 3e-4), ("predict", 0, 1e-4)]
    assert all(e[3:] == (tuple(img[tr]), tuple(img[va])) for e in ev[:2]) and ev[2][3] == tuple(img[vb])
    assert fixed["chosen"]["CNN"] == {"lr": 1e-4, "val_a_auroc": [0.9, 0.6], "epochs": [3, 3]}
    assert fixed["cnn"]["ckpt"] == tmp_path / "work" / "fold0_lr0.pt" and fixed["cnn"]["lr"] == 1e-4
    assert fixed["cnn"]["sha256"] == holdout._sha(fixed["cnn"]["ckpt"]) and fixed["cnn"]["key"]["fold"] == 0
    assert np.array_equal(fixed["val_b"]["CNN"], ev[2][4])

    # thresholds: Youden on val_b, per image for the image models and per patient (label = any image) for F0 / F1
    p = fixed["val_b"]
    assert np.array_equal(p["Q0"], fixed["fitted"]["Q0"][0].predict_proba(dev_emb["dinov2_b"][vb])[:, 1])
    assert np.array_equal(p[RFG], fixed["fitted"][RFG][0].predict_proba(dev_emb[RFG][vb])[:, 1])
    thr = fixed["thresholds"]
    assert list(thr) == ["Q0", RFG, "CNN", "F1", "F0", "F1-CNN"]
    by = pd.DataFrame({"y": y[vb], **p}).groupby(g[vb])
    for name in ("Q0", RFG, "CNN"):
        assert thr[name] == youden(y[vb], p[name])
    for name, (src, how) in holdout.FUSION.items():
        assert thr[name] == youden(by["y"].max(), by[src].agg(how))
    assert thr["F1"] != thr["Q0"]  # a threshold of its own
    image_labels, patient_labels = list(y[vb]), list(by["y"].max())
    assert len(cut) == 6 and [c[0] for c in cut] == [image_labels] * 3 + [patient_labels] * 3  # val_b labels only
    assert np.allclose(sorted(cut[3][1]), sorted(by["Q0"].mean())) and np.allclose(sorted(cut[4][1]), sorted(by["Q0"].max()))

    # nothing of the above depends on rows outside train (fits), val_a (CNN) and val_b (thresholds)
    seen = {i for e in ev for part in e[3:5] if isinstance(part, tuple) for i in part}
    assert seen == set(img) and not seen & set(df.loc[df["split"] == "test", "image_id"])

    # after the lock, only the chosen network predicts the test rows
    test = df[df["split"] == "test"]
    cnn_cv.predict_rows(test, cfg, fixed["cnn"]["ckpt"])
    assert ev[3][:3] == ("predict", 0, 1e-4) and ev[3][3] == tuple(test["image_id"])

    # a tie between learning rates goes to the earlier one, as in cnn_cv.run_fold, and the checkpoint follows
    fake["auc"] = lambda fold, lr: 0.75
    tied = holdout.fit_models(rows, dev_emb, cfg, folder(tmp_path, "tied"))
    assert tied["cnn"]["lr"] == 1e-4 and tied["cnn"]["ckpt"].name == "fold0_lr0.pt"
    fake["auc"] = lambda fold, lr: {1e-4: 0.6, 3e-4: 0.9}[lr]
    other = holdout.fit_models(rows, dev_emb, cfg, folder(tmp_path, "other"))
    assert other["cnn"]["lr"] == 3e-4 and other["cnn"]["ckpt"].name == "fold0_lr1.pt"

    # a finished CNN whose chosen checkpoint is gone stops here (run_fold reads the fold back without opening it)
    n_events = len(ev)
    fixed["cnn"]["ckpt"].unlink()
    with pytest.raises(SystemExit, match=r"fold0_lr0.pt is missing, but .*fold0.json lists the CNN as trained"):
        holdout.fit_models(rows, dev_emb, cfg, tmp_path / "work")
    assert len(ev) == n_events  # nothing was trained or predicted

    # a train patient among the validation rows stops the run
    leaked = rows.assign(patient_id=rows["patient_id"].where(~va, rows.loc[tr, "patient_id"].iloc[0]))
    with pytest.raises(SystemExit, match="fitted on a patient it is evaluated on"):
        holdout.fit_models(leaked, dev_emb, cfg, folder(tmp_path, "leak"))


def boot_ci(y, p, g, n_boot, seed):
    """95% percentile interval of the AUROC over patient resamples, written out independently."""
    codes, uniq = pd.factorize(np.asarray(g))
    rows_of = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    rng, aucs = np.random.default_rng(seed), []
    for _ in range(n_boot):
        r = np.concatenate([rows_of[k] for k in rng.integers(0, len(uniq), len(uniq))])
        if y[r].min() != y[r].max():
            aucs.append(roc_auc_score(y[r], p[r]))
    return np.percentile(aucs, [2.5, 97.5])


def test_test_metrics_f0_f1_and_paired_comparisons(tmp_path, monkeypatch):
    df, _, cfg = toy_run(tmp_path)
    test = df[df["split"] == "test"].reset_index(drop=True)
    y, g = test["y"].to_numpy(), test["patient_id"].to_numpy()
    rng = np.random.default_rng(5)
    p = {n: np.clip(k * y + rng.random(len(y)), 0, 2) / 2 for n, k in (("Q0", 0.7), (RFG, 0.5), ("CNN", 0.9))}
    thr = {"Q0": 0.45, RFG: 0.4, "CNN": 0.5, "F1": 0.42, "F0": 0.5, "F1-CNN": 0.47}
    pairs, real = [], holdout.paired_bootstrap_delta

    def spy(y, a, b, groups, n_boot, seed):
        pairs.append((np.asarray(a), np.asarray(b), np.asarray(groups), n_boot, seed))
        return real(y, a, b, groups, n_boot, seed)

    monkeypatch.setattr(holdout, "paired_bootstrap_delta", spy)
    res, units = holdout.evaluate_test(test, p, thr, cfg)
    assert list(res["models"]) == ALL_MODELS and set(res) == {"models", "pairs", "subgroups"}

    # per image: the given threshold is applied as it is; AUROC CI from whole-patient resamples
    for name in ("Q0", RFG, "CNN"):
        m, s = res["models"][name], p[name]
        pred = s >= thr[name]
        assert m["threshold"] == thr[name] and m["auroc"] == pytest.approx(roc_auc_score(y, s))
        assert m["sensitivity"] == pytest.approx(pred[y == 1].mean()) and m["specificity"] == pytest.approx((~pred[y == 0]).mean())
        assert m["ppv"] == pytest.approx(y[pred].mean()) and m["npv"] == pytest.approx(1 - y[~pred].mean())
        fpr, tpr, _ = roc_curve(y, s)
        assert m["sens_at_spec90"] == pytest.approx(tpr[fpr <= 0.10].max())
        assert m["auroc_ci95"] == pytest.approx(boot_ci(y, s, g, 40, 0)) and m["auroc_ci95"][0] <= m["auroc"] <= m["auroc_ci95"][1]
        assert m["brier"] == pytest.approx(np.mean((s - y) ** 2)) and 0 <= m["ece"] <= 1

    # per patient: label = any image positive; F1 = mean and F0 = max of the patient's Q0 image probabilities
    by = pd.DataFrame({"y": y, **p}).groupby(g)
    yp = by["y"].max().to_numpy()
    assert set(yp) == {0, 1} and len(yp) == test["patient_id"].nunique() < len(y)
    for name, (src, how) in holdout.FUSION.items():
        m, s = res["models"][name], by[src].agg(how).to_numpy()
        pred = s >= thr[name]
        assert m["auroc"] == pytest.approx(roc_auc_score(yp, s)) and m["threshold"] == thr[name]
        assert m["sensitivity"] == pytest.approx(pred[yp == 1].mean()) and m["ppv"] == pytest.approx(yp[pred].mean())
        assert m["auroc_ci95"] == pytest.approx(boot_ci(yp, s, np.arange(len(yp)), 40, 0))  # every patient one unit
        assert np.allclose(units["patient"][0][name], s) and np.array_equal(units["patient"][0]["y"], yp)
    assert res["models"]["F1"]["auroc"] != res["models"]["F0"]["auroc"]

    # paired comparisons: a - b on the same images (patients as groups) or the same patients
    assert list(res["pairs"]) == ["F1 - F0", f"{RFG} - Q0", "CNN - Q0", "F1-CNN - F1"]
    for key, d in res["pairs"].items():
        a, b = key.split(" - ")
        assert d["delta"] == pytest.approx(res["models"][a]["auroc"] - res["models"][b]["auroc"])
        assert d["ci95"][0] <= d["delta"] <= d["ci95"][1] and d["unit"] == ("patient" if a.startswith("F1") else "image")
    compared = [c for c in pairs if c[1].any()]  # the others are the AUROC CIs (against a constant score)
    assert len(compared) == 4 and len(pairs) == 4 + 6 and all(c[3:] == (40, 0) for c in pairs)
    (f1, f0, gp, *_), (rfg, q0, gi, *_) = compared[:2]
    assert np.allclose(f1, by["Q0"].mean()) and np.allclose(f0, by["Q0"].max()) and len(set(gp)) == len(gp) == len(yp)
    assert np.array_equal(rfg, p[RFG]) and np.array_equal(q0, p["Q0"]) and np.array_equal(gi, g)

    # all patients: no CNN row and no CNN comparison
    _, _, cfg_all = toy_run(tmp_path, cohort="all")
    res_all, _ = holdout.evaluate_test(test, {n: p[n] for n in ("Q0", RFG)}, thr, cfg_all)
    assert list(res_all["models"]) == ALL_MODELS[:4] and list(res_all["pairs"]) == ["F1 - F0", f"{RFG} - Q0"]
    assert res_all["models"]["F1"] == res["models"]["F1"]


def test_subgroups_of_the_primary_model_hide_small_cells_and_their_complement(tmp_path):
    df, _, cfg = toy_run(tmp_path)
    test = df[df["split"] == "test"].reset_index(drop=True)
    rng = np.random.default_rng(2)
    n = len(test)
    assert n > 80
    test["y"] = np.tile([0, 1], n)[:n]
    test["patient_id"] = [f"P{k:04d}" for k in range(n)]  # one image per patient: both tables count the same rows
    test["camera"] = ["rare"] * 6 + ["Canon"] * 30 + ["NIKON"] * (n - 36)
    test["female"], test["age"] = [1.0] * 40 + [0.0] * (n - 40), 60.0
    p = {m: np.clip(0.4 * test["y"] + rng.random(n) * 0.6, 0, 1).to_numpy() for m in ("Q0", RFG, "CNN")}
    res, _ = holdout.evaluate_test(test, p, dict.fromkeys(ALL_MODELS, 0.5), cfg)
    assert set(res["subgroups"]) == {"Q0", "F1"}
    assert all(set(t) == {"sex", "age_band", "camera"} for t in res["subgroups"].values())
    for name in ("Q0", "F1"):
        cam = res["subgroups"][name]["camera"]
        assert cam["rare"] == {"n": "suppressed", "n_pos": "suppressed", "models": "suppressed"}  # 6 < min_cell
        assert cam["Canon"]["n"] == "suppressed" and cam["Canon"]["models"] == "suppressed"  # or 6 = total - the others
        assert cam["Canon"]["n_pos"] == "suppressed"  # a cell with hidden counts has hidden metrics
        assert cam["NIKON"]["n"] == n - 36 and cam["NIKON"]["n_pos"] == (n - 36) // 2
        assert 0 <= cam["NIKON"]["models"][name]["auroc"] <= 1
        sex = res["subgroups"][name]["sex"]
        assert sex["female"]["n"] == 40 and sex["female"]["n_pos"] == 20 and set(sex["female"]["models"]) == {name}
        assert set(sex["female"]["models"][name]) == {"auroc", "sensitivity", "specificity", "auroc_sd"}
        assert list(res["subgroups"][name]["age_band"]) == ["50-64"]
    counts = list(_counts_in(res["subgroups"]))
    assert len(counts) == 2 * 2 * 6 and all(c == "suppressed" or c >= 10 for c in counts)


@pytest.mark.parametrize("cohort", ["diabetes", "all"])
def test_report_lists_models_roles_selection_lock_and_attempts(cohort, tmp_path, fake_cnn):
    fake = fake_cnn
    df, emb, cfg = toy_run(tmp_path, cohort)
    rows, dev_emb = dev_part(df, emb)
    sel = stand_in_selection()
    inputs = holdout.lock_inputs(sel)
    fixed = holdout.freeze(holdout.fit_models(rows, dev_emb, cfg, folder(tmp_path)), inputs, cfg, tmp_path / "work")
    assert (fixed["cnn"] is None) == (cohort == "all") and (len(fake["events"]) == 0) == (cohort == "all")
    earlier = [{"attempt": 1, "id": "1" * 32, "status": "failed", "error": "RuntimeError",
                "started_utc": "2026-11-23T01:00:00+00:00", "finished_utc": "2026-11-23T01:05:00+00:00",
                "git_commit": "a" * 40}]
    checks = {"backbone_recheck_min_cosine": {"dinov2_b": 1.0, RFG: 0.9999995},
              "val_b_reproduced_max_abs_diff": holdout.verify(fixed, rows, dev_emb, cfg)[1]}
    recovery = {"of_attempt": 1, "status_found": "failed", "mutex": "no live holdout process held the mutex"}
    lock = holdout.new_lock(earlier, inputs, fixed, checks, cfg, recovery)
    names = ALL_MODELS if cohort == "diabetes" else ALL_MODELS[:4]
    assert [m["name"] for m in lock["models"]] == names == [m["name"] for m in holdout.model_list(cfg)]
    assert [(m["name"], m["unit"]) for m in lock["models"] if m["role"] == "primary"] == [("Q0", "image"), ("F1", "patient")]
    now = lock["attempts"][-1]
    assert lock["attempts"][0] == earlier[0] and now["attempt"] == 2 and now["status"] == "started"
    assert len(now["id"]) == 32 and now["id"] != holdout.new_lock(earlier, inputs, fixed, checks, cfg)["attempts"][-1]["id"]
    assert now["resumes"] == recovery and "resumes" not in holdout.new_lock([], inputs, fixed, checks, cfg)["attempts"][0]
    frozen = now["fixed_before_test"]
    assert frozen["thresholds_val_b"] == fixed["thresholds"] and set(fixed["thresholds"]) == set(names)
    assert frozen["hyperparameters"] == fixed["chosen"] and frozen["snapshot_sha256"] == holdout._sha(tmp_path / "work" / FROZEN)
    assert frozen["cnn_checkpoint_sha256"] == (fixed["cnn"] and holdout._sha(fixed["cnn"]["ckpt"]))
    assert set(frozen["val_b_reproduced_max_abs_diff"]) == set(names) - set(holdout.FUSION)
    assert max(frozen["val_b_reproduced_max_abs_diff"].values()) == 0  # the frozen models, applied again to val_b
    assert now["inputs"]["stage4_selection"]["config_hash"] == "c" * 64 and now["inputs"]["stage3_selected"] == RFG
    assert now["inputs"]["preproc_selection"]["selected"] == "crop" and len(now["git_commit"]) in (7, 40)
    assert lock["note"] == holdout.LOCK_NOTE and lock["cohort"] == cohort

    # the dry run before the lock goes through the evaluation, the plots and both report texts, and keeps nothing
    dev_facts = {b: facts(len(rows)) for b in emb}
    holdout.rehearse(rows, dev_facts, sel, fixed, lock, cfg, tmp_path / "work")
    assert not [f for f in (tmp_path / "work").iterdir() if f.is_dir()] and not list(tmp_path.rglob("*.png"))

    test = df[df["split"] == "test"].reset_index(drop=True)
    p = {n: m.predict_proba(emb[b][(df["split"] == "test").to_numpy()])[:, 1] for n, (m, b) in fixed["fitted"].items()}
    if fixed["cnn"]:
        p["CNN"] = cnn_cv.predict_rows(test, cfg, fixed["cnn"]["ckpt"])
    core, units = holdout.evaluate_test(test, p, fixed["thresholds"], cfg)
    holdout.plots(units, core, cfg, tmp_path, 2)
    assert all((tmp_path / f).stat().st_size > 5000 for f in ("roc.png", "calibration.png"))
    now.update(status="completed", finished_utc="2026-11-23T03:00:00+00:00")
    meta = holdout.embedding_facts(dev_facts, {b: facts(len(test)) for b in emb}, 10)
    res, md = holdout.build(core, cfg, sel, fixed, lock, meta, {"ok": True}, holdout.split_counts(df, "test", 10),
                            {"before_lock": 7, "after_lock": 3})
    json.dumps(res)
    h = res["header"]
    assert h["analysis"] == "second" and h["notes"] == holdout.NOTES and res["lock"] is lock  # toy_cfg is a patient subset
    assert h["counts"]["test_patients"] == test["patient_id"].nunique()
    referable = test.groupby("patient_id")["y"].max()
    assert h["counts"]["test_patients_referable"] == stage4._show(int(referable.sum()), len(referable), 10)
    assert (res["cnn"] is None) == (cohort == "all") and not {"ckpt", "key"} & set(res["cnn"] or {})
    assert str(tmp_path) not in json.dumps(res) + md  # the checkpoint and its recipe key (local paths) stay local
    assert "SUBSET RUN" in md and "Second analysis" in md
    # a report of a retry does not say "once": it names the attempt and the earlier openings of the test split
    assert md.startswith("# Final holdout (test split, evaluation completed at attempt 2): cohort")
    assert "**Evaluation completed at attempt 2.** The test split was opened before this attempt: attempt 1 (started " \
           "2026-11-23T01:00:00+00:00, failed: RuntimeError)." in md and "evaluated once" not in md
    assert f"Report of attempt 2, id `{now['id']}`." in md
    assert "Attempt 2 resumed after attempt 1 (found as `failed`): no live holdout process held the mutex." in md
    assert ("| 1 | `111111111111` | 2026-11-23T01:00:00+00:00 | 2026-11-23T01:05:00+00:00 | failed (RuntimeError) | "
            "`aaaaaaaaaaaa` |") in md
    assert f"| 2 | `{now['id'][:12]}` | " in md and "| completed | `" in md and holdout.LOCK_NOTE in md
    assert holdout.SHARED in md and holdout.SHARED in holdout.LOCK_NOTE  # the label file is read whole: said, not hidden
    assert f"snapshot `{frozen['snapshot_sha256'][:12]}`" in md and ("CNN checkpoint `" in md) == (cohort == "diabetes")
    assert "gave their stored val_b probabilities: largest absolute difference `Q0` 0.0e+00" in md
    first = holdout.new_lock([], inputs, fixed, checks, cfg)  # a first attempt: once
    first["attempts"][0].update(status="completed", finished_utc="2026-11-23T03:00:00+00:00")
    once = holdout.build(core, cfg, sel, fixed, first, meta, {}, res["header"]["counts"], res["header"]["seconds"])[1]
    assert once.startswith("# Final holdout (test split, evaluated once): cohort")
    assert "The test split was evaluated once, after `holdout_lock.json` was written." in once
    assert "Evaluation completed at attempt" not in once and "resumed after" not in once
    assert (holdout._once(1), holdout._once(3)) == ("evaluated once", "evaluation completed at attempt 3")
    for m in lock["models"]:
        assert f"| {m['name']} | {m['role']} | {m['unit']} | {m['what']} |" in md  # list and roles
        assert md.count(f"| {m['name']} | {m['role']} | ") == 2  # ... and one row of results
    assert "- K1 = **Q0** (per image), `stage4_selection.json`" in md and "reason of K1." in md and "reason of K2." in md
    assert "- Input: **crop**, `preproc_selection.json` (primary analysis" in md and "- Backbone: note." in md
    assert "| F1 − F0 | patient |" in md and f"| {RFG} − Q0 | image |" in md
    assert ("| CNN − Q0 | image |" in md) == ("## CNN training" in md) == (cohort == "diabetes")
    assert ("evaluated in the diabetes cohort only (computing time); it was not trained" in md) == (cohort == "all")
    assert "### Q0, per image" in md and "### F1, per patient" in md and all(f"- {n}" in md for n in holdout.NOTES)
    assert "`dinov2_b`: lowest cosine similarity 1.000000" in md and "7 s before the lock" in md
    whole = {**cfg, "subset_patients": None}
    full = holdout.build(core, whole, sel, fixed, lock, h["embeddings"], {}, h["counts"], h["seconds"])[1]
    assert ("Primary analysis (diabetes cohort)." in full) == (cohort == "diabetes") and "SUBSET RUN" not in full
    assert f"(this folder's `fm_selection.json`: `{RFG}`)" in full
    bare = holdout.build(core, cfg, {**sel, "stage3_selected": None}, fixed, lock, meta, {}, h["counts"], h["seconds"])[1]
    assert "(no `fm_selection.json` is in this folder)" in bare and "`None`" not in bare


def test_resume_reuses_the_frozen_snapshot_and_refuses_anything_else(tmp_path, monkeypatch, fake_cnn):
    df, emb, cfg = toy_run(tmp_path)
    rows, dev_emb = dev_part(df, emb)
    work, inputs = folder(tmp_path), holdout.lock_inputs(stand_in_selection())
    fixed = holdout.freeze(holdout.fit_models(rows, dev_emb, cfg, work), inputs, cfg, work)
    assert fixed["snapshot_sha256"] == holdout._sha(work / FROZEN) and not list(work.glob("*.tmp"))
    earlier = holdout.new_lock([], inputs, fixed, {}, cfg)["attempts"]  # what the lock of the first attempt recorded

    # a resumed run: nothing is fitted or trained; models, hyperparameters, thresholds and checkpoint are the frozen ones
    n_events = len(fake_cnn["events"])
    for name in ("search", "fit"):
        monkeypatch.setattr(stage4, name, lambda *a, **k: pytest.fail("Q0 was fitted again"))
    monkeypatch.setattr(probe, "fit_probe", lambda *a, **k: pytest.fail("the probe was fitted again"))
    monkeypatch.setattr(cnn_cv, "run_fold", lambda *a, **k: pytest.fail("the CNN was trained again"))
    again = holdout.thaw(earlier, inputs, rows, cfg, work)
    assert len(fake_cnn["events"]) == n_events and again["snapshot_sha256"] == fixed["snapshot_sha256"]
    assert again["thresholds"] == fixed["thresholds"] and again["chosen"] == fixed["chosen"]
    assert again["cnn"] == fixed["cnn"] and again["cnn"]["ckpt"].parent == work and again["cnn"]["ckpt"].is_file()
    vb, te = (rows["split"] == "val_b").to_numpy(), (df["split"] == "test").to_numpy()
    for name, (model, backbone) in again["fitted"].items():
        assert backbone == fixed["fitted"][name][1] and np.array_equal(again["val_b"][name], fixed["val_b"][name])
        for X in (dev_emb[backbone][vb], emb[backbone][te]):  # the same model: the same probabilities, test rows included
            assert np.array_equal(model.predict_proba(X), fixed["fitted"][name][0].predict_proba(X))
    assert np.array_equal(again["val_b"]["CNN"], fixed["val_b"]["CNN"])
    net, diff = holdout.verify(again, rows, dev_emb, cfg)
    assert net == fixed["cnn"]["ckpt"] and diff == {"Q0": 0.0, RFG: 0.0, "CNN": 0.0}
    n_events = len(fake_cnn["events"])  # with the one val_b prediction of verify

    # anything that differs from the snapshot is a protocol deviation, not a resume
    deviation = "Continuing would be a protocol deviation, not a resume.*No test-split value was used"

    def refused(what, *a):
        with pytest.raises(SystemExit, match=rf"(?s){what}.*{deviation}") as e:
            holdout.thaw(*a)
        assert e.value.code not in (None, 0) and len(fake_cnn["events"]) == n_events

    remade = {**inputs, "selection_files_sha256": {"stage4_selection.json": "0" * 64},
              "stage4_selection": {**inputs["stage4_selection"], "created_utc": "2026-11-24T00:00:00+00:00"}}
    refused(r"differs from the snapshot frozen before attempt 1 in: inputs \(selection_files_sha256, stage4_selection\)",
            earlier, remade, rows, cfg, work)  # a selection made again after the first attempt
    other_split = {**inputs, "stage4_selection": {**inputs["stage4_selection"], "split_sha256": "9" * 64}}
    refused(r"in: inputs \(stage4_selection\)", earlier, other_split, rows, cfg, work)
    recipe = {**cfg, "train": {**cfg["train"], "batch_size": 4}}  # no selection hash covers the CNN recipe
    refused(r"in: cnn \(train.batch_size\)", earlier, inputs, rows, recipe, work)
    flipped = rows.assign(y=rows["y"].where(rows.index != 0, 1 - rows["y"]))
    refused(r"in: cnn \(development rows of the fold \(ids, labels\)\)", earlier, inputs, flipped, cfg, work)
    _, _, cfg_all = toy_run(tmp_path, cohort="all")  # another model list
    refused(r"in: models\.", earlier, inputs, rows, cfg_all, work)
    saved = (work / FROZEN).read_bytes()
    (work / FROZEN).write_bytes(saved + b" ")  # not the file the lock recorded
    refused(rf"{FROZEN} is missing or is not the snapshot recorded in {LOCK} \(sha256\)", earlier, inputs, rows, cfg, work)
    (work / FROZEN).unlink()
    refused(rf"{FROZEN} is missing or is not the snapshot", earlier, inputs, rows, cfg, work)
    (work / FROZEN).write_bytes(saved)
    no_record = [{**earlier[0], "fixed_before_test": {}}]  # a lock without a snapshot hash vouches for no file
    refused(rf"{FROZEN} is missing or is not the snapshot", no_record, inputs, rows, cfg, work)
    assert holdout.thaw(earlier, inputs, rows, cfg, work)["thresholds"] == fixed["thresholds"]  # restored: accepted


def test_frozen_models_must_reproduce_val_b_and_the_cnn_checkpoint_is_checked_before_the_lock(tmp_path, monkeypatch, fake_cnn):
    df, emb, cfg = toy_run(tmp_path)
    rows, dev_emb = dev_part(df, emb)
    work = folder(tmp_path)
    fixed = holdout.fit_models(rows, dev_emb, cfg, work)
    ckpt, img = fixed["cnn"]["ckpt"], rows["image_id"].to_numpy()
    loaded, real_load = [], cnn_cv.load_net
    monkeypatch.setattr(cnn_cv, "load_net", lambda cfg, f: (loaded.append(Path(f)), real_load(cfg, f))[1])
    n_events = len(fake_cnn["events"])

    # the chosen checkpoint is loaded once and predicts val_b through the path used for the test rows
    net, diff = holdout.verify(fixed, rows, dev_emb, cfg)
    assert loaded == [ckpt] and net == ckpt and diff == {"Q0": 0.0, RFG: 0.0, "CNN": 0.0}
    (event,) = fake_cnn["events"][n_events:]
    assert event[:3] == ("predict", 0, fixed["cnn"]["lr"]) and event[3] == tuple(img[(rows["split"] == "val_b").to_numpy()])
    # ... and that loaded network, not the file, predicts the test rows after the lock
    test = df[df["split"] == "test"]
    assert np.array_equal(cnn_cv.predict_net(net, test, cfg), cnn_cv.predict_rows(test, cfg, ckpt)) and loaded == [ckpt]

    def stops(match, f=fixed, E=dev_emb):
        state = (len(loaded), len(fake_cnn["events"]))
        with pytest.raises(SystemExit, match=rf"(?s){match}.*No test-split value was used") as e:
            holdout.verify(f, rows, E, cfg)
        assert e.value.code not in (None, 0)
        return (len(loaded), len(fake_cnn["events"])) == state  # True: stopped before the checkpoint was loaded

    # a damaged, replaced or missing checkpoint stops before it is loaded
    saved = ckpt.read_bytes()
    ckpt.write_bytes(saved + b"x")
    assert stops(rf"{ckpt.name} is missing or is not the checkpoint that was frozen \(sha256 ")
    ckpt.unlink()
    assert stops(rf"{ckpt.name} is missing or is not the checkpoint that was frozen")
    ckpt.write_bytes(saved)

    # stored val_b probabilities that the models do not give any more: the thresholds would not fit the predictions
    for name, shift, limit in (("Q0", 1e-5, holdout.ATOL), (RFG, 1e-5, holdout.ATOL), ("CNN", 2e-3, holdout.ATOL_CNN)):
        moved = {**fixed, "val_b": {**fixed["val_b"], name: np.asarray(fixed["val_b"][name], float) + shift}}
        stops(rf"no longer give their stored val_b probabilities \(largest difference: \{{'{name}': ", f=moved)
        assert shift > limit
        within = {**fixed, "val_b": {**fixed["val_b"], name: np.asarray(fixed["val_b"][name], float) + limit / 10}}
        assert holdout.verify(within, rows, dev_emb, cfg)[1][name] == pytest.approx(limit / 10, rel=0.05)
    other = {b: X + (0.5 if b == "dinov2_b" else 0) for b, X in dev_emb.items()}  # the cache gives other embeddings
    stops(r"no longer give their stored val_b probabilities \(largest difference: \{'Q0': ", E=other)

    # all patients: no CNN, nothing to load
    _, _, cfg_all = toy_run(tmp_path, cohort="all")
    fixed_all = holdout.fit_models(rows, dev_emb, cfg_all, work)
    n = len(loaded)
    assert holdout.verify(fixed_all, rows, dev_emb, cfg_all) == (None, {"Q0": 0.0, RFG: 0.0}) and len(loaded) == n


def test_split_counts_hide_the_test_patients_when_the_split_is_hidden():
    rows = [(s, f"{s}{i}", i % 2) for s, n in (("train", 200), ("val_a", 40), ("val_b", 40), ("test", 50)) for i in range(n)]
    df = pd.DataFrame(rows, columns=["split", "patient_id", "y"])
    c = holdout.split_counts(df, "test", 10)
    assert c["test_patients"] == 50 and c["test_patients_referable"] == 25 and c["splits"]["test"]["images"] == 50
    small = pd.concat([df[df["split"] != "test"], df[df["split"] == "test"].iloc[:8]])
    c = holdout.split_counts(small, "test", 10)
    assert c["splits"]["test"]["patients"] == c["test_patients"] == c["test_patients_referable"] == "suppressed"
    few = df.assign(y=df["y"].where((df["split"] != "test") | (np.arange(len(df)) % 9 == 0), 0))  # 6 referable test patients
    assert holdout.split_counts(few, "test", 10)["test_patients_referable"] == "suppressed"
    # cache counts: a small number of reused or extracted embeddings is hidden together with its complement
    e = holdout.embedding_facts({"b": facts(300)}, {"b": (None, {**facts(0)[1], "n_reused": 4, "n_extracted": 90})}, 10)
    assert e["b"]["development"]["n_reused"] == 300 and e["b"]["test"]["n_reused"] == e["b"]["test"]["n_extracted"] == "suppressed"


def test_recheck_stops_when_the_backbone_no_longer_reproduces_the_cached_embeddings(tmp_path, steady):
    mock = steady
    lab = make_labels(30, seed=1)
    write_images(lab, tmp_path / "img", size=40)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({
        "paths": {"image_dir": str(tmp_path / "img"), "embed_cache": str(tmp_path / "embed_cache")},
        "train": {"device": "cpu"}, "fm": {"image_size": 28}}))
    cfg = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_smoke.yaml")
    rows = pd.DataFrame({"image_id": lab["image_id"], "split": np.where(np.arange(len(lab)) % 3 == 0, "val_b", "train")})
    E, _ = embed.extract("dinov2_b", rows["image_id"], cfg)
    cached, n_images = set((tmp_path / "embed_cache").rglob("*")), mock["images"]
    work = folder(tmp_path, "runs/holdout")
    assert holdout.recheck("dinov2_b", rows, E, cfg, work) == pytest.approx(1.0)
    n_train = int((rows["split"] == "train").sum())
    assert mock["images"] == n_images + min(holdout.RECHECK_N, n_train) and mock["loads"] == ["dinov2_b"] * 2  # train only
    assert set((tmp_path / "embed_cache").rglob("*")) == cached and list(work.iterdir()) == []  # the cache is not touched
    other = E.copy()
    other[np.flatnonzero(rows["split"] == "train")[3]] *= -1  # one train image no longer matches its cached embedding
    with pytest.raises(SystemExit, match=r"dinov2_b: \d+ train images extracted again differ.*lowest cosine similarity "
                                         r"-1\.0.*No test-split value was used"):
        holdout.recheck("dinov2_b", rows, other, cfg, work)
    assert list(work.iterdir()) == []
    other = E.copy()
    other[(rows["split"] == "val_b").to_numpy()] *= -1  # rows that are not train are not looked at
    assert holdout.recheck("dinov2_b", rows, other, cfg, work) == pytest.approx(1.0)


@pytest.mark.parametrize("preset,run", [("fm_diabetes_full", "diabetes_icdr2_fm_full"), ("fm_all_full", "all_icdr2_fm_full")])
def test_committed_selections_are_what_the_holdout_accepts(preset, run, tmp_path):
    """The aggregate selection files in reports/ (no row-level data) against the presets of this checkout: a change
    to configs/default.yaml that would make the holdout refuse, or evaluate another list, shows up here."""
    rep = ROOT / "reports" / run
    if not (rep / "stage4_selection.json").exists():
        pytest.skip("no stage-4 selection committed for this run")
    (tmp_path / "c.yaml").write_text("{}")
    cfg = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / f"{preset}.yaml")
    s4, pre = (json.loads((rep / f).read_text()) for f in ("stage4_selection.json", "preproc_selection.json"))
    assert s4["config_hash"] == stage4.config_hash(cfg) and s4["config"] == stage4.selection_inputs(cfg)
    assert {m["contribution"]: m["variant"] for m in s4["final_models"]} == {"K1": "Q0", "K2": "F1"}
    assert pre["selected"] == "crop" and s4["backbone"] == pre["backbone"] == VARIANTS["crop"] == cfg["stage4"]["backbone"]
    assert pre["split_sha256"] == s4["split_sha256"]  # same split.csv and development rows behind both selections
    assert pre["dev_inputs"] == {k: v for k, v in s4["dev_inputs"].items() if k != "quality_eye_sha256"}
    assert not s4["fm_holdout_report_existed"] and not pre["fm_holdout_report_existed"]
    assert not [f for f in (*holdout.EARLIER, *holdout.OWN, LOCK) if (rep / f).exists()] or (rep / LOCK).exists()
    assert set(cfg["cnn_cv"]) == {"lrs", "inner_val_frac", "seed"} and cfg["cnn_cv"]["lrs"] == [1e-4, 3e-4]
    assert cfg["eval"]["n_bootstrap"] == 2000 and cfg["fm"]["export"] and RFG in cfg["fm"]["backbones"]


def test_gitignore_keeps_the_holdout_reports_and_ignores_the_local_files():
    if not shutil.which("git"):
        pytest.skip("git not available")

    def ignored(path):
        return subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0

    for f in (LOCK, *holdout.OWN):
        assert not ignored(f"reports/diabetes_icdr2_fm_full/{f}"), f
    for f in ("runs/diabetes_icdr2_fm_full/holdout/predictions.csv", "runs/diabetes_icdr2_fm_full/holdout/fold0_lr0.pt",
              "runs/diabetes_icdr2_fm_full/holdout/frozen.joblib", "reports/diabetes_icdr2_fm_full/frozen.joblib",
              "reports/diabetes_icdr2_fm_full/predictions.csv", "reports/diabetes_icdr2_fm_full/fold0_lr0.pt"):
        assert ignored(f), f


def write_preproc(rep, cfg, rows, selected="crop"):
    """Stands in for preproc.main, whose rule may pick another variant on synthetic data: the keys of
    preproc.write, with the real hashes of this run."""
    (rep / "preproc_selection.json").write_text(json.dumps({
        "selected": selected, "backbone": VARIANTS[selected], "reason": "stand-in: crop stays", "role": "primary",
        "decision_rule": "stand-in", "config_hash": "0" * 64, "config": {}, "split_sha256": probe._split_hash(cfg),
        "dev_inputs": probe.dev_inputs(rows, cfg), "git_commit": probe._git_commit(),
        "created_utc": "2026-11-22T00:00:00+00:00", "fm_holdout_report_existed": False}))


def test_holdout_end_to_end_checks_then_lock_then_test_split_once(tmp_path, steady, monkeypatch, capsys):
    mock = steady
    labels = make_labels(450, seed=3)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    write_images(labels, tmp_path / "img", size=40)
    cache = tmp_path / "embed_cache"
    args, run = synth_run(tmp_path, suffix="ho", subset_patients=None, paths={"embed_cache": str(cache)},
                          fm={"export": True}, eval={"n_bootstrap": 40}, stage4=FAST4,
                          train={"pretrained": False, "image_size": 64})  # preset: 1 epoch, batch 8, 3 folds
    rep, work = tmp_path / "reports" / "diabetes_icdr2_ho", run / "holdout"
    cfg = load_config(args[1], preset=args[3])
    split = pd.read_csv(run / "split.csv", dtype=str)
    test_patients = set(split.loc[split["split"] == "test", "patient_id"])
    original = (tmp_path / "labels.csv").read_bytes()
    lab = pd.read_csv(tmp_path / "labels.csv", dtype=str, keep_default_na=False)
    is_test = lab["patient_id"].isin(test_patients)
    test_ids = set(lab.loc[is_test, "image_id"])
    # poison everything that belongs to a test patient: label rows, images and cached embeddings
    poisoned = lab.copy()
    poisoned.loc[is_test, ["DR_ICDR", "patient_age", "patient_sex", "focus", "exam_eye"]] = "TEST_READ_SENTINEL"
    poisoned.to_csv(tmp_path / "labels.csv", index=False)
    dirs = [embed.embed_dir(cfg, b) for b in ("dinov2_b", RFG)]
    for d in dirs:
        d.mkdir(parents=True)
    for i in test_ids:
        (tmp_path / "img" / f"{i}.jpg").write_bytes(b"not an image")
        for d, dim in zip(dirs, (768, 384)):
            np.save(d / f"{i}.npy", np.full(dim, np.nan, np.float32))

    probe.main(args)   # stage 3: development embeddings in the cache, fm_selection.json
    stage4.main(args)  # stage 4: stage4_selection.json with the hashes of this run
    s4_file = rep / "stage4_selection.json"
    s4 = json.loads(s4_file.read_text())
    for m, variant in zip(s4["final_models"], ("Q0", "F1")):  # whatever the synthetic CV picked: the real list
        m["variant"] = variant
    s4_file.write_text(json.dumps(s4, indent=2))
    rows = probe._with_split(cfg, DEV)
    write_preproc(rep, cfg, rows)
    for f in ("k3_cv.json", "cnn_cv.md"):  # stand-ins for other reports of the same folder
        (rep / f).write_text(f"SENTINEL {f}")
    before = {f.name: f.read_bytes() for f in rep.iterdir()}
    ids = {s: tuple(rows.loc[rows["split"] == s, "image_id"]) for s in DEV}
    dev_ids = set(rows["image_id"])
    assert not dev_ids & test_ids and len(test_ids) > 60

    opened, loaded, made, scored, asked, used, fits, nets = [], [], [], [], [], [], [], []
    real_open, real_load, real_auc, real_rows = Image.open, np.load, train.roc_auc_score, holdout._with_split

    class Spy(train.FundusDataset):
        def __init__(self, image_ids, meta, y, cfg, aug):
            made.append((tuple(image_ids), bool(aug)))
            super().__init__(image_ids, meta, y, cfg, aug)

    def lock_status():
        return json.loads((rep / LOCK).read_text())["attempts"][-1]["status"] if (rep / LOCK).exists() else None

    def with_split(cfg, splits=None):  # which rows are asked for, and whether the lock is on disk at that moment
        asked.append((splits, lock_status()))
        return real_rows(cfg, splits)

    def read(log, real):
        def spy(f, *a, **k):
            log.append((Path(f).stem, lock_status()))
            return real(f, *a, **k)
        return spy

    def call(log, real, what=lambda *a: None):  # every call, with what it was given and the lock status at that moment
        def spy(*a, **k):
            log.append((what(*a), lock_status()))
            return real(*a, **k)
        return spy

    def has_test(raw, cfg):  # the rows whose values are used: schema check, targets, quality labels, eyes
        return bool(set(raw["patient_id"].str.strip()) & test_patients)

    monkeypatch.setattr(train, "FundusDataset", Spy)
    monkeypatch.setattr(train, "roc_auc_score", lambda y, s: (scored.append([int(v) for v in y]), real_auc(y, s))[1])
    monkeypatch.setattr(holdout, "_with_split", with_split)
    monkeypatch.setattr(Image, "open", read(opened, real_open))
    monkeypatch.setattr(np, "load", read(loaded, real_load))
    for module, name in ((run_mod, "schema_report"), (run_mod, "prepare"), (stage4, "quality_flags"), (stage4, "eyes")):
        monkeypatch.setattr(module, name, call(used, getattr(module, name), has_test))
    for module, name in ((stage4, "search"), (probe, "fit_probe"), (cnn_cv, "run_fold")):
        monkeypatch.setattr(module, name, call(fits, getattr(module, name)))
    monkeypatch.setattr(cnn_cv, "load_net", call(nets, cnn_cv.load_net))

    held = [*args]  # the arguments of the run that finds the mutex taken

    def test_reads():
        return ([x for x in (*opened, *loaded) if x[0] in test_ids], [a for a in asked if a[0] is None],
                [u for u in used if u[0]])

    def files():  # everything under tmp_path but the folder of the mutex, which every run creates
        return {p for p in tmp_path.rglob("*") if p != work and p.name != holdout.MUTEX}

    def refused(match, argv=args, lock=None, rechecked=0):
        state = (files(), len(made), len(fits), len(nets), mock["images"] + rechecked, test_reads())
        with pytest.raises(SystemExit, match=match) as e:
            holdout.main(argv)
        assert e.value.code not in (None, 0)
        # no file, no fit, no training, no backbone pass (but the dry run on `rechecked` train images); no test value
        # used, no test image or embedding touched
        assert (files(), len(made), len(fits), len(nets), mock["images"], test_reads()) == state
        assert ((rep / LOCK).read_bytes() if (rep / LOCK).exists() else None) == lock  # no lock, or the lock as it was
        assert not (work / holdout.PID).exists() or argv is held

    # ---- 1. the checks stop the run before the lock: no test value is used, no test image or embedding is read.
    # (The label file itself is read whole, as in every stage: the sentinels in its test rows stay unused.) ----
    conf = yaml.safe_load(Path(args[1]).read_text())
    other = tmp_path / "other.yaml"
    for over, part in (({"stage4": {**FAST4, "Cs": [0.1]}}, "stage4"), ({"fm": {**conf["fm"], "Cs": [0.01, 1.0]}}, "fm"),
                       ({"eval": {"n_bootstrap": 41}}, "eval")):
        other.write_text(yaml.safe_dump({**conf, **over}))
        refused(rf"(?s)stage4_selection.json was made with a different config \(differs in: {part}\).*No test-split "
                "value was used", ["--config", str(other), "--preset", args[3]])
    saved = (run / "split.csv").read_bytes()
    split.iloc[::-1].to_csv(run / "split.csv", index=False)  # the same patients in another file
    refused(r"(?s)stage4_selection.json was made with a different split_sha256.*no test image, embedding")
    (run / "split.csv").write_bytes(saved)
    row = rows[rows["split"] == "train"].iloc[0]
    focus = lab.loc[lab["image_id"] == row["image_id"], "focus"].item()
    for column, value, part in (("DR_ICDR", "0" if row["y"] else "4", "rows_sha256"),
                                ("focus", "2" if focus == "1" else "1", "quality_eye_sha256")):
        changed = poisoned.copy()  # one development row changes; the test rows stay poisoned
        changed.loc[changed["image_id"] == row["image_id"], column] = value
        changed.to_csv(tmp_path / "labels.csv", index=False)
        refused(rf"(?s)stage4_selection.json was made with a different dev_inputs \(differs in: {part}\).*No test-split "
                "value was used")
    poisoned.to_csv(tmp_path / "labels.csv", index=False)
    for variants in (("Q1", "F1"), ("Q0", "F0"), ("Q0", "F2")):  # another final list than the one this command evaluates
        s4_file.write_text(json.dumps({**s4, "final_models": [{**m, "variant": v} for m, v in zip(s4["final_models"], variants)]}))
        refused(rf"lists \{{'K1': '{variants[0]}', 'K2': '{variants[1]}'\}} as the final models.*No test-split value was used")
    s4_file.unlink()
    refused(r"stage4_selection.json not found.*python -m brset_fusion.stage4.*No test-split value was used")
    s4_file.write_bytes(before["stage4_selection.json"])
    write_preproc(rep, cfg, rows, "squash")
    refused(r"preproc_selection.json selected `squash`.*evaluates the crop input \(`dinov2_b`\) only.*No test-split value")
    (rep / "preproc_selection.json").write_text(json.dumps(
        {**json.loads(before["preproc_selection.json"]), "split_sha256": "0" * 64}))
    refused(r"(?s)preproc_selection.json was made with a different split_sha256.*No test-split value was used")
    (rep / "preproc_selection.json").unlink()
    refused(r"preproc_selection.json not found.*python -m brset_fusion.preproc.*No test-split value was used")
    (rep / "preproc_selection.json").write_bytes(before["preproc_selection.json"])
    (rep / "fm_holdout.json").write_text("SENTINEL old holdout")  # `probe --stage holdout` ran in this folder
    refused(r"fm_holdout.json exists: the test split of this run was already evaluated by `python -m brset_fusion.probe")
    refused(r"fm_holdout.json exists", [*args, "--resume-after-failure"])
    assert (rep / "fm_holdout.json").read_text() == "SENTINEL old holdout"
    (rep / "fm_holdout.json").unlink()
    refused(r"--resume-after-failure was given, but .* does not exist", [*args, "--resume-after-failure"])
    with holdout.mutex(work):  # a holdout run of this folder is alive (here: this process holds the mutex)
        refused(r"is held: another holdout run of this folder is running \(PID \d+\).*Nothing was read", held)
    assert {f.name: f.read_bytes() for f in rep.iterdir()} == before and not made and not fits and not nets
    assert len(asked) == 13 and all(a == (DEV, None) for a in asked)  # development rows only, in every refused run
    assert len(used) == 13 * 4 and not any(test for test, _ in used)  # no value of a test row was checked or used

    # ---- 2. first attempt: everything is fitted and fixed on development rows, the lock is written, and only then
    # the test rows are asked for (they are poisoned, so the run fails there) ----
    capsys.readouterr()
    with pytest.raises(SystemExit, match="DR_ICDR has values outside 0-4"):
        holdout.main(args)
    out = capsys.readouterr().out
    assert "FAILED after the lock was written" in out and "--resume-after-failure" in out
    assert all(line.isascii() for line in out.splitlines() if "lock" in line or "CNN" in line or "Q0" in line)
    lock = json.loads((rep / LOCK).read_text())
    first = lock["attempts"][0]
    assert [(a["attempt"], a["status"], a.get("error")) for a in lock["attempts"]] == [(1, "failed", "SystemExit")]
    assert asked[-2:] == [(DEV, None), (None, "started")]  # test rows: asked for once, with the lock on disk
    assert test_reads()[0] == [] and {i for i, _ in (*opened, *loaded)} == dev_ids  # and nothing else of the test split
    assert all(status is None for _, status in (*opened, *loaded))  # all of it before the lock
    # values of test rows: none was checked or used before the lock; the first use is the schema check after it
    assert [u for u in used if u[0]] == [(True, "started")] and used[-1] == (True, "started")
    assert not any(test for test, status in used if status is None) and len([u for u in used if u[1] is None]) == 14 * 4
    assert not any((rep / f).exists() for f in holdout.OWN)
    # the CNN: per learning rate fitted on train (augmented) with val_a for early stopping; the chosen one predicts
    # val_b; before the lock the chosen checkpoint is loaded, once, and predicts val_b again through the test path
    assert made == [(ids["train"], True), (ids["val_a"], False)] * 2 + [(ids["val_b"], False)] * 2
    # Q0, RETFound-Green and the CNN were fitted once; the chosen network was loaded by run_fold and then by verify
    assert len(fits) == 3 and nets == [(None, None)] * 2
    label = dict(zip(rows["image_id"], rows["y"].tolist()))
    assert scored == [[label[i] for i in ids["val_a"]]] * 2  # early stopping and the lr choice score val_a only
    hp = first["fixed_before_test"]["hyperparameters"]
    assert hp["CNN"]["lr"] == cfg["cnn_cv"]["lrs"][int(np.argmax(hp["CNN"]["val_a_auroc"]))] and hp["CNN"]["epochs"] == [1, 1]
    assert hp["Q0"]["C"] in FAST4["Cs"] and set(first["fixed_before_test"]["thresholds_val_b"]) == set(ALL_MODELS)
    assert first["fixed_before_test"]["backbone_recheck_min_cosine"] == {"dinov2_b": pytest.approx(1.0), RFG: pytest.approx(1.0)}
    assert first["inputs"]["stage4_selection"]["config_hash"] == stage4.config_hash(cfg) == s4["config_hash"]
    assert first["inputs"]["stage4_selection"]["split_sha256"] == probe._split_hash(cfg)
    assert set(first["inputs"]["selection_files_sha256"]) == {"stage4_selection.json", "preproc_selection.json",
                                                              "fm_selection.json"}
    assert first["inputs"]["stage3_selected"] == json.loads(before["fm_selection.json"])["selected"]
    assert len(first["git_commit"]) == 40 or first["git_commit"] == "unknown"
    # frozen before the lock: the snapshot (models, thresholds, recipe) and the chosen checkpoint, by sha256
    frozen = first["fixed_before_test"]
    assert len(first["id"]) == 32 and "resumes" not in first and frozen["snapshot_sha256"] == holdout._sha(work / FROZEN)
    chosen = work / f"fold0_lr{int(np.argmax(hp['CNN']['val_a_auroc']))}.pt"
    assert frozen["cnn_checkpoint_sha256"] == holdout._sha(chosen)
    assert set(frozen["val_b_reproduced_max_abs_diff"]) == {"Q0", RFG, "CNN"}
    assert max(frozen["val_b_reproduced_max_abs_diff"].values()) <= 1e-6

    # ---- 3. a locked run is refused; --resume-after-failure records further attempts ----
    (tmp_path / "labels.csv").write_bytes(original)
    n_asked = len(asked)
    with pytest.raises(SystemExit, match=r"attempt 1 started on .* did not finish \(status `failed`\).*add --resume-"):
        holdout.main(args)
    assert len(asked) == n_asked and json.loads((rep / LOCK).read_text()) == lock  # refused before anything is read
    resume = [*args, "--resume-after-failure"]
    locked = (rep / LOCK).read_bytes()
    with holdout.mutex(work):  # resume while a holdout run of this folder is alive: the flag alone proves no failure
        refused(r"is held: another holdout run of this folder is running.*--resume-after-failure applies only when no "
                "run is alive", held, lock=locked)
    held = [*resume]
    with holdout.mutex(work):
        refused(r"is held: another holdout run of this folder is running", held, lock=locked)

    # a resume runs with the snapshot frozen before attempt 1, or not at all
    deviation = r"(?s){}.*would be a protocol deviation, not a resume.*No test-split value was used"
    remade = {**s4, "created_utc": "2026-11-24T00:00:00+00:00"}  # a selection made again: valid hashes, another file
    s4_file.write_text(json.dumps(remade, indent=2))
    refused(deviation.format(r"differs from the snapshot frozen before attempt 1 in: inputs \(selection_files_sha256, "
                             r"stage4_selection\)"), resume, lock=locked)
    s4_file.write_bytes(before["stage4_selection.json"])
    other.write_text(yaml.safe_dump({**conf, "train": {**conf["train"], "batch_size": 4}}))  # in no selection hash
    refused(deviation.format(r"in: cnn \(train.batch_size\)"),
            ["--config", str(other), "--preset", args[3], "--resume-after-failure"], lock=locked)
    snapshot = (work / FROZEN).read_bytes()
    for change in (lambda: (work / FROZEN).write_bytes(snapshot + b" "), lambda: (work / FROZEN).unlink()):
        change()
        refused(deviation.format(rf"{FROZEN} is missing or is not the snapshot recorded in {LOCK}"), resume, lock=locked)
        (work / FROZEN).write_bytes(snapshot)
    weights = chosen.read_bytes()
    for change in (lambda: chosen.write_bytes(weights[:-1] + b"x"), lambda: chosen.unlink()):  # damaged, missing
        change()
        refused(rf"(?s){chosen.name} is missing or is not the checkpoint that was frozen.*No test-split value was used",
                resume, lock=locked, rechecked=2 * holdout.RECHECK_N)
        chosen.write_bytes(weights)
    assert len(fits) == 3 and len(made) == 6 and len(nets) == 2  # none of them fitted, trained or loaded anything

    (work / holdout.PID).write_text("999999")  # as a killed run leaves it: its PID file, no live owner of the mutex
    capsys.readouterr()
    with pytest.raises(SystemExit, match=r"dinov2_b: \d+ embedding\(s\) contain NaN"):  # the cached test embeddings
        holdout.main(resume)
    assert "an earlier holdout run (PID 999999) was killed" in capsys.readouterr().out
    assert not (work / holdout.PID).exists()
    second = json.loads((rep / LOCK).read_text())["attempts"][1]
    assert second["resumes"] == {"of_attempt": 1, "status_found": "failed", "mutex": "no live holdout process held "
                                 "the mutex of this run folder; a killed run (PID 999999) had left it behind"}
    assert second["id"] != first["id"] and second["attempt"] == 2
    seen = [x for x in loaded if x[0] in test_ids]
    assert {i for i, _ in seen} == test_ids and all(status == "started" for _, status in seen)  # loaded after the lock
    assert not [x for x in opened if x[0] in test_ids]
    # nothing was fitted or trained again: the frozen checkpoint was loaded and predicted val_b, before the lock
    assert len(fits) == 3 and made[6:] == [(ids["val_b"], False)] and nets[2:] == [(None, "failed")]
    for d in dirs:
        for i in test_ids:
            (d / f"{i}.npy").unlink()
    with pytest.raises(UnidentifiedImageError):  # the test images
        holdout.main(resume)
    seen = [x for x in opened if x[0] in test_ids]
    assert seen and all(status == "started" for _, status in seen)  # opened after the lock
    write_images(labels[labels["image_id"].isin(test_ids)], tmp_path / "img", size=40)
    lock = json.loads((rep / LOCK).read_text())
    assert [(a["status"], a["error"]) for a in lock["attempts"]] == [("failed", "SystemExit"), ("failed", "SystemExit"),
                                                                    ("failed", "UnidentifiedImageError")]
    assert not any((rep / f).exists() for f in holdout.OWN) and len(made) == 8 and len(fits) == 3

    # ---- 4. the run that finishes. Fault injection: the lock cannot be replaced after the reports were written ----
    real_replace = os.replace

    def no_completed_lock(src, dst):
        if Path(dst).name == LOCK and '"completed"' in Path(src).read_text():
            raise OSError("fault injection: the lock file cannot be replaced")
        return real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", no_completed_lock)
        with pytest.raises(OSError, match="fault injection"):
            holdout.main(resume)
    reports = {f: (rep / f).read_bytes() for f in holdout.OWN}  # complete, and they say completed ...
    res = json.loads(reports["final_holdout.json"])
    assert [a["status"] for a in res["lock"]["attempts"]] == ["failed"] * 3 + ["completed"]
    lock = json.loads((rep / LOCK).read_text())  # ... while the lock on disk still lists the attempt as open
    assert [a["status"] for a in lock["attempts"]] == ["failed"] * 3 + ["started"] and not list(rep.glob("*.tmp"))
    assert lock["attempts"][3]["id"] == res["lock"]["attempts"][3]["id"]
    full = probe._with_split(cfg)
    te = full[full["split"] == "test"]
    # the frozen CNN: val_b again before the lock, then the test rows, once, by the network loaded before the lock
    assert made[8:] == [(ids["val_b"], False), (tuple(te["image_id"]), False)] and len(scored) == 2
    assert [status for _, status in nets] == [None, None, "failed", "failed", "failed"] and len(fits) == 3

    # the next run, with or without the flag, only finalises the lock: no inference, no evaluation, no further attempt
    state = (len(asked), len(opened), len(loaded), len(made), len(used), len(nets), mock["images"])
    capsys.readouterr()
    holdout.main(args)
    assert "the reports of attempt 4 were complete" in capsys.readouterr().out
    assert (len(asked), len(opened), len(loaded), len(made), len(used), len(nets), mock["images"]) == state
    assert {f: (rep / f).read_bytes() for f in holdout.OWN} == reports
    assert sorted(f.name for f in rep.rglob("*")) == sorted([*before, LOCK, *holdout.OWN])
    assert {f.name: f.read_bytes() for f in rep.iterdir() if f.name in before} == before  # the other reports are untouched
    assert {f.name for f in work.iterdir()} - {holdout.MUTEX} == {"fold0.json", "fold0_lr0.pt", "fold0_lr1.pt", FROZEN,
                                                                  "predictions.csv"}
    lock = json.loads((rep / LOCK).read_text())
    md = (rep / "final_holdout.md").read_text(encoding="utf-8")
    text = (rep / "final_holdout.json").read_text() + md + (rep / LOCK).read_text()
    assert not any(i in text for i in [*lab["image_id"], *lab["patient_id"]]) and str(tmp_path) not in text
    assert "SENTINEL" not in text and '"p"' not in text and '"key"' not in text and "ckpt" not in text
    assert res["lock"] == lock and [a["status"] for a in lock["attempts"]] == ["failed"] * 3 + ["completed"]
    assert len({a["id"] for a in lock["attempts"]}) == 4 and [bool(a.get("resumes")) for a in lock["attempts"]] == [0, 1, 1, 1]
    # a report of attempt 4 does not say "evaluated once": it names the attempt and the earlier openings of the test split
    assert md.startswith("# Final holdout (test split, evaluation completed at attempt 4): cohort `diabetes`")
    assert "**Evaluation completed at attempt 4.** The test split was opened before this attempt: attempt 1 (started " in md
    assert md.count("failed: SystemExit)") == 2 and "failed: UnidentifiedImageError)" in md and "evaluated once" not in md
    assert md.count("| failed (") == 3 and "| completed |" in md and md.count(" resumed after attempt ") == 3
    assert f"Report of attempt 4, id `{lock['attempts'][3]['id']}`." in md and holdout.SHARED in md
    # what was frozen before the first (failed) attempt used anything of the test split is what every attempt ran with
    def same(a):  # all but the measured difference of the dry run, which every attempt records for itself
        return {k: v for k, v in a["fixed_before_test"].items() if k != "val_b_reproduced_max_abs_diff"}

    assert all(same(a) == same(first) and a["inputs"] == first["inputs"] for a in lock["attempts"])
    assert all(max(a["fixed_before_test"]["val_b_reproduced_max_abs_diff"].values()) <= 1e-6 for a in lock["attempts"])

    h = res["header"]
    assert h["analysis"] == "primary" and "Primary analysis (diabetes cohort)." in md and "SUBSET RUN" not in md
    assert list(h["counts"]["splits"]) == list(probe.SPLITS) and h["checks"]["splits_checked"] == list(probe.SPLITS)
    assert set(te["image_id"]) == test_ids and h["counts"]["splits"]["test"]["images"] == len(te)
    assert h["counts"]["test_patients"] == len(test_patients) == te["patient_id"].nunique()
    assert h["counts"]["test_patients_referable"] == int(te.groupby("patient_id")["y"].max().sum())
    counts = [*_counts_in(res), h["counts"]["test_patients"], h["counts"]["test_patients_referable"]]
    assert len(counts) > 30 and all(c == "suppressed" or (isinstance(c, int) and c >= 10) for c in counts)
    hidden = [c for t in res["subgroups"].values() for groups in t.values() for c in groups.values() if c["n_pos"] == "suppressed"]
    assert hidden and all(c["models"] == "suppressed" for c in hidden)  # small cells of this run, and their metrics
    for b in ("dinov2_b", RFG):  # development embeddings from the cache, test embeddings extracted here
        e = h["embeddings"][b]
        assert (e["development"]["n_reused"], e["development"]["n_extracted"]) == (len(dev_ids), 0)
        assert (e["test"]["n_reused"], e["test"]["n_extracted"]) == (0, len(test_ids))
    assert h["selection"]["stage4"]["final_models"] == s4["final_models"] and h["selection"]["preproc"]["selected"] == "crop"

    # the numbers, recomputed from the local per-image file: thresholds from val_b, metrics on the test rows
    pred = pd.read_csv(work / "predictions.csv", dtype={"image_id": str, "patient_id": str})
    vb, tt = pred[pred["split"] == "val_b"], pred[pred["split"] == "test"]
    assert set(pred["split"]) == {"val_b", "test"} and set(vb["image_id"]) == set(ids["val_b"]) and set(tt["image_id"]) == test_ids
    assert list(res["models"]) == ALL_MODELS and list(res["pairs"]) == ["F1 - F0", f"{RFG} - Q0", "CNN - Q0", "F1-CNN - F1"]
    fixed_thr = first["fixed_before_test"]["thresholds_val_b"]
    for name in ("Q0", RFG, "CNN"):
        m = res["models"][name]
        assert m["threshold"] == fixed_thr[name] == pytest.approx(youden(vb["y"], vb[name]), rel=1e-6)  # float32 in the file
        assert m["auroc"] == pytest.approx(roc_auc_score(tt["y"], tt[name]))
        assert m["sensitivity"] == pytest.approx((tt.loc[tt["y"] == 1, name] >= m["threshold"]).mean())
    for name, (src, how) in holdout.FUSION.items():
        a, b = (d.groupby("patient_id").agg(y=("y", "max"), s=(src, how)) for d in (vb, tt))
        m = res["models"][name]
        assert m["threshold"] == fixed_thr[name] == pytest.approx(youden(a["y"], a["s"]), rel=1e-6)
        assert m["auroc"] == pytest.approx(roc_auc_score(b["y"], b["s"]))
        assert m["specificity"] == pytest.approx((b.loc[b["y"] == 0, "s"] < m["threshold"]).mean())
    assert all(0 <= m[k] <= 1 for m in res["models"].values() for k in ("auroc", "auprc", "brier", "ece", "sens_at_spec90"))
    assert res["cnn"]["lr"] == hp["CNN"]["lr"] and res["cnn"]["inner_auroc"] == hp["CNN"]["val_a_auroc"]
    assert res["cnn"]["sha256"] == frozen["cnn_checkpoint_sha256"]
    assert all((rep / f).stat().st_size > 5000 for f in ("roc.png", "calibration.png"))

    # ---- 5. done: never again, with or without the flag; nothing changes ----
    done = {f.name: f.read_bytes() for f in rep.iterdir()}
    state = (len(asked), len(opened), len(loaded), len(made), len(used), len(nets), mock["images"])
    with pytest.raises(SystemExit, match="was completed on .*evaluated once; nothing was read"):
        holdout.main(args)
    with pytest.raises(SystemExit, match="--resume-after-failure applies only after a failed run"):
        holdout.main(resume)
    assert {f.name: f.read_bytes() for f in rep.iterdir()} == done

    # Fault injection: the process dies right after the reports were written. The lock keeps `started`, without a
    # finish time; the reports of that attempt are complete. The next run finalises the lock and does nothing else.
    died = json.loads(done[LOCK])
    died["attempts"][3] = {k: v for k, v in died["attempts"][3].items() if k != "finished_utc"} | {"status": "started"}
    (rep / LOCK).write_text(json.dumps(died, indent=2))
    holdout.main(resume)
    assert {f.name: f.read_bytes() for f in rep.iterdir()} == done
    # reports that belong to another attempt finalise nothing: the run stays open, and a plain run is refused
    died["attempts"][3]["id"] = "0" * 32
    (rep / LOCK).write_text(json.dumps(died, indent=2))
    with pytest.raises(SystemExit, match=r"attempt 4 started on .* did not finish \(status `started`\)"):
        holdout.main(args)
    assert json.loads((rep / LOCK).read_text()) == died
    (rep / LOCK).write_bytes(done[LOCK])
    assert (len(asked), len(opened), len(loaded), len(made), len(used), len(nets), mock["images"]) == state
    assert not (work / holdout.PID).exists()

