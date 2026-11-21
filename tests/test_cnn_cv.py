"""Fine-tuned CNN baseline (cnn_cv) on synthetic data only. No weights are downloaded: the logic tests replace the two
functions that touch images; the end-to-end test trains an untrained EfficientNet-B0 on small images for one epoch."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from brset_fusion import cnn_cv, embed, k3, probe, train
from brset_fusion import run as run_mod
from brset_fusion.config import load_config
from synth import make_labels, write_images
from test_k3 import OTHER_REPORTS, dev_arrays, spy_fits, toy, toy_cfg
from test_probe import mock, synth_run  # noqa: F401  (mock is a fixture)
from test_stage4 import _counts_in

ROOT = Path(__file__).resolve().parents[1]
LRS = [1e-4, 3e-4]


def cfg_of(tmp_path, **over):
    return toy_cfg(tmp_path, paths={"image_dir": str(tmp_path / "img")}, **over)  # 3 folds, seed 42, no export


def out_dir(tmp_path, name="cnn_cv") -> Path:
    (tmp_path / name).mkdir()
    return tmp_path / name


@pytest.fixture
def fake(monkeypatch):
    """Stands in for the training and the prediction of a network. Every call is logged in order with the rows it
    was given. fake["auc"](fold, lr) is the inner-val AUROC a training reports; the prediction carries the label."""
    log = {"events": [], "auc": lambda fold, lr: 0.5 + lr}

    def train_one(rows_fit, rows_val, cfg, lr, ckpt, tag):
        fold = int(Path(ckpt).name[4])
        log["events"].append(("train", fold, lr, tuple(rows_fit["image_id"]), tuple(rows_val["image_id"])))
        Path(ckpt).write_text(repr(lr))
        return log["auc"](fold, lr), 3

    def predict_rows(rows, cfg, ckpt):
        lr = float(Path(ckpt).read_text())
        rng = np.random.default_rng(int(lr * 1e6) + len(rows))
        p = np.clip(0.4 * rows["y"].to_numpy() + 0.6 * rng.random(len(rows)), 0, 1)
        log["events"].append(("predict", int(Path(ckpt).name[4]), lr, tuple(rows["image_id"]), p))
        return p

    monkeypatch.setattr(cnn_cv, "train_one", train_one)
    monkeypatch.setattr(cnn_cv, "predict_rows", predict_rows)
    return log


def test_default_config_has_the_cnn_cv_block():
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    assert cfg["cnn_cv"] == {"lrs": [1e-4, 3e-4], "inner_val_frac": 0.15, "seed": 0}
    assert all(k in cfg["train"] for k in cnn_cv.RECIPE)


def test_outer_folds_are_probe_cv_q0_is_the_stage3_probe_and_inner_val_is_patient_disjoint(tmp_path, monkeypatch, fake):
    df, E = toy()
    cfg = cfg_of(tmp_path)
    _, y, g, dev = dev_arrays(df, E)
    calls = spy_fits(monkeypatch, E)
    pr = probe.cv(df, {"dinov2_b": (E, {})}, cfg)["models"]["dinov2_b"]
    stage3 = calls.copy()
    calls.clear()
    res = cnn_cv.cv(df, E, cfg, out_dir(tmp_path))

    # Q0: the same fitting rows, test rows, inner groups and seed as probe.cv, hence its numbers exactly
    assert calls == stage3 and len(stage3) == 3
    q0 = res["image"]["models"]["Q0"]
    assert {k: q0[k] for k in pr} == pr

    # CNN: per fold one training per learning rate on the same fit / inner-val rows, then one prediction of the test rows
    img, patient = df["image_id"].to_numpy(), dict(zip(df["image_id"], df["patient_id"]))
    label = dict(zip(df["image_id"], df["y"]))
    ev = fake["events"]
    assert [(e[0], e[1], e[2]) for e in ev] == [x for k in range(3) for x in
                                                (("train", k, 1e-4), ("train", k, 3e-4), ("predict", k, 3e-4))]
    for k, (tr, te, *_) in enumerate(stage3):
        (_, _, _, fit, val), second, (_, _, _, predicted, _) = ev[3 * k:3 * k + 3]
        assert second[3:] == (fit, val)
        assert predicted == tuple(img[list(te)])  # the outer test rows of probe.cv, same order
        assert sorted(fit + val) == sorted(img[list(tr)]) and not set(fit) & set(val)  # only the fold's training rows
        fit_p, val_p, test_p = ({patient[i] for i in ids} for ids in (fit, val, predicted))
        assert not fit_p & val_p and not (fit_p | val_p) & test_p  # whole patients on one side
        assert 0.10 < len(val_p) / len(fit_p | val_p) < 0.20  # about cnn_cv.inner_val_frac of the patients
        assert {label[i] for i in val} == {0, 1} and {label[i] for i in fit} == {0, 1}
    assert sorted(i for e in ev if e[0] == "predict" for i in e[3]) == sorted(img[dev])  # every dev image once

    # the inner split is fixed by the seed and stratified on the patient label
    tr = np.flatnonzero(np.arange(len(y)) % 3 > 0)
    a, b = cnn_cv.inner_split(y, g, tr, 0.15, 42), cnn_cv.inner_split(y, g, tr, 0.15, 42)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], cnn_cv.inner_split(y, g, tr, 0.15, 43)[1])
    pat = pd.Series(y[tr]).groupby(g[tr]).max()
    assert abs(pat[np.unique(g[a[1]])].mean() - pat.mean()) < 0.05


def test_learning_rate_is_chosen_by_the_inner_val_auroc_alone_and_only_that_network_predicts(tmp_path, fake):
    df, E = toy()
    table = {(0, 1e-4): 0.70, (0, 3e-4): 0.80, (1, 1e-4): 0.90, (1, 3e-4): 0.60, (2, 1e-4): 0.75, (2, 3e-4): 0.75}
    fake["auc"] = lambda fold, lr: table[fold, lr]
    res = cnn_cv.cv(df, E, cfg_of(tmp_path), out_dir(tmp_path))
    assert [r["lr"] for r in res["folds"]] == [3e-4, 1e-4, 1e-4]  # the best inner-val AUROC; a tie: the earlier entry
    assert [r["inner_auroc"] for r in res["folds"]] == [[0.70, 0.80], [0.90, 0.60], [0.75, 0.75]]
    assert all(r["epochs"] == [3, 3] and set(r) == {"lr", "inner_auroc", "epochs", "seconds", "peak_gpu_mb"}
               for r in res["folds"])
    predicted = [(e[1], e[2]) for e in fake["events"] if e[0] == "predict"]
    assert predicted == [(0, 3e-4), (1, 1e-4), (2, 1e-4)]  # one prediction per fold, by the chosen network
    # a training is given no row of its fold's test rows, so the choice cannot depend on them
    for k in range(3):
        tested = {i for e in fake["events"] if e[:2] == ("predict", k) for i in e[3]}
        assert all(not tested & set(e[3] + e[4]) for e in fake["events"] if e[:2] == ("train", k))


def test_cv_never_uses_test_rows(tmp_path, fake):
    df, E = toy()
    te = (df["split"] == "test").to_numpy()
    assert te.sum() > 50
    cfg = cfg_of(tmp_path)
    clean = cnn_cv.cv(df, E, cfg, out_dir(tmp_path, "clean"))
    seen = {i for e in fake["events"] for ids in e[3:5] if isinstance(ids, tuple) for i in ids}
    assert seen == set(df.loc[~te, "image_id"])  # no test image is trained on, validated on or predicted
    E2 = E.copy()
    E2[te] = np.nan  # any use of a test row would break a fit, move a fold or change a count
    poisoned = df.assign(y=df["y"].where(~te, 7), image_id=df["image_id"].where(~te, "TEST_" + df["image_id"]))
    assert cnn_cv.cv(poisoned, E2, cfg, out_dir(tmp_path, "poisoned")) == clean
    assert clean["patient"]["n"] == df.loc[~te, "patient_id"].nunique()


def test_resume_trains_only_the_folds_that_are_not_finished(tmp_path, fake, monkeypatch):
    df, E = toy()
    cfg = cfg_of(tmp_path)
    full = cnn_cv.cv(df, E, cfg, out_dir(tmp_path, "full"))
    ev, out, n_train = fake["events"], out_dir(tmp_path, "resumed"), [0]
    assert len(ev) == 9
    ev.clear()
    whole = cnn_cv.train_one

    def dies(*a):
        n_train[0] += 1
        if n_train[0] == 4:  # the run is cut off in the second training of the second fold
            raise KeyboardInterrupt
        return whole(*a)

    with monkeypatch.context() as m:
        m.setattr(cnn_cv, "train_one", dies)
        with pytest.raises(KeyboardInterrupt):
            cnn_cv.cv(df, E, cfg, out)
    assert sorted(f.name for f in out.glob("fold*.json")) == ["fold0.json"] and not list(out.glob("*.tmp"))
    saved = (out / "fold0.json").read_bytes()
    ev.clear()
    res = cnn_cv.cv(df, E, cfg, out)
    assert [e[:2] for e in ev] == [("train", 1), ("train", 1), ("predict", 1), ("train", 2), ("train", 2), ("predict", 2)]
    assert res == full and (out / "fold0.json").read_bytes() == saved  # the result of an uninterrupted run
    ev.clear()
    assert cnn_cv.cv(df, E, cfg, out) == full and not ev  # all folds finished: nothing is trained or predicted

    # folds saved with another recipe, device, loader, image cache or image folder, or for other rows, are refused
    # with the name of what changed; nothing is retrained and no saved fold is touched
    files = {f.name: f.read_bytes() for f in out.iterdir()}
    cache = str((tmp_path / "cache").resolve() / str(cfg["train"]["image_size"]))
    for block, key, value, changed in (
            ("train", "device", "cuda", "device (cpu -> cuda), amp in use (False -> True)"),  # no CUDA call is made
            ("train", "num_workers", 4, "train.num_workers (0 -> 4)"),
            ("paths", "cache_dir", str(tmp_path / "cache"), f"paths.cache_dir (image cache folder) (None -> {cache})"),
            ("paths", "image_dir", str(tmp_path / "other_img"), "paths.image_dir / paths.image_ext"),
            ("train", "amp", False, "train.amp (True -> False)"),
            ("train", "epochs", 7, "train.epochs (1 -> 7)"),
            ("train", "batch_size", 4, "train.batch_size (8 -> 4)"),
            ("train", "patience", 2, "train.patience (4 -> 2)"),
            ("train", "image_size", 96, "train.image_size (128 -> 96)"),
            ("train", "pretrained", False, "train.pretrained (True -> False)"),
            ("cnn_cv", "lrs", [1e-4], "cnn_cv.lrs ([0.0001, 0.0003] -> [0.0001])"),
            ("cnn_cv", "seed", 1, "cnn_cv.seed (0 -> 1)")):
        other = copy.deepcopy(cfg)
        other[block][key] = value
        with pytest.raises(SystemExit, match="cannot be resumed") as e:
            cnn_cv.cv(df, E, other, out)
        said = str(e.value)
        assert said.split("Changed: ")[1].split(". Restore")[0] == changed, (key, said)  # that key and no other
        assert "fold0.json" in said and f"delete {out} to start over" in said and "Restore these settings" in said
    for unused in ("lr", "seeds"):  # train.lr and train.seeds play no part in cnn_cv: changing them keeps the folds
        other = copy.deepcopy(cfg)
        other["train"][unused] = [7] if unused == "seeds" else 0.5
        assert cnn_cv.cv(df, E, other, out) == full
    flipped = df.assign(y=df["y"].where(df["image_id"] != first_test_id(df), 1 - df["y"]))
    with pytest.raises(SystemExit, match=r"cannot be resumed.*Changed: .*development rows of the fold \(ids, labels\)"):
        cnn_cv.cv(flipped, E, cfg, out)
    old = json.loads(files["fold0.json"])
    (out / "fold0.json").write_text(json.dumps({**old, "key": "0" * 64}))  # a fold file without named settings
    with pytest.raises(SystemExit, match=r"cannot be resumed.*train.num_workers \(not recorded -> 0\)"):
        cnn_cv.cv(df, E, cfg, out)
    (out / "fold0.json").write_bytes(files["fold0.json"])
    assert not ev and {f.name: f.read_bytes() for f in out.iterdir()} == files


def first_test_id(df) -> str:
    """An image of the first fold's test rows."""
    d = df[df["split"] != "test"]
    _, te = next(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(d, d["y"], d["patient_id"]))
    return d["image_id"].iloc[te[0]]


def test_deltas_are_taken_on_the_same_images_and_the_same_patients(tmp_path, fake, monkeypatch):
    df, E = toy()
    cfg = cfg_of(tmp_path)
    _, y, g, dev = dev_arrays(df, E)
    seen, real = [], k3.paired_bootstrap_delta

    def spy(y, a, b, groups, n_boot, seed):
        seen.append((np.asarray(y), a, b, np.asarray(groups), n_boot, seed))
        return real(y, a, b, groups, n_boot, seed)

    monkeypatch.setattr(k3, "paired_bootstrap_delta", spy)
    res = cnn_cv.cv(df, E, cfg, out_dir(tmp_path))
    assert len(seen) == 2
    (yi, cnn, q0, gi, *how), (yp, f_cnn, f_q0, gp, *how_p) = seen
    # per image: one OOF probability per development image for both models, same row order, patients as groups
    assert np.array_equal(yi, y) and np.array_equal(gi, g) and how == how_p == [40, 0]
    assert cnn.shape == q0.shape == y.shape and np.isfinite(cnn).all() and np.isfinite(q0).all()
    by_id = {i: p for e in fake["events"] if e[0] == "predict" for i, p in zip(e[3], e[4])}
    assert np.array_equal(cnn, [by_id[i] for i in df["image_id"].to_numpy()[dev]])  # what the chosen networks predicted
    im = res["image"]
    for name, scores in (("CNN", cnn), ("Q0", q0)):  # the arrays that were compared are the ones behind each model's row
        assert roc_auc_score(yi, scores) == pytest.approx(im["models"][name]["auroc_oof"])
    assert im["delta"]["delta"] == pytest.approx(im["models"]["CNN"]["auroc_oof"] - im["models"]["Q0"]["auroc_oof"])
    assert im["delta"]["ci95"][0] <= im["delta"]["delta"] <= im["delta"]["ci95"][1]
    assert len(im["models"]["CNN"]["auroc_folds"]) == len(im["models"]["Q0"]["auroc_folds"]) == 3
    # per patient: F1 = mean of the patient's image probabilities, label = any image positive, one row per patient
    order = pd.unique(g)
    for scores, image_scores in ((f_cnn, cnn), (f_q0, q0)):
        assert np.allclose(scores, pd.Series(image_scores).groupby(g).mean()[order])
    assert np.array_equal(yp, pd.Series(y).groupby(g).max()[order]) and len(set(gp)) == len(gp) == len(order)
    pa = res["patient"]
    assert pa["n"] == len(order) and pa["positives"] == int(yp.sum())
    assert pa["delta"]["delta"] == pytest.approx(pa["models"]["F1-CNN"]["auroc_oof"] - pa["models"]["F1-Q0"]["auroc_oof"])
    assert list(pa["models"]) == ["F1-CNN", "F1-Q0"] and list(im["models"]) == ["CNN", "Q0"]


def test_cnn_cv_end_to_end_loads_no_test_image_resumes_and_reports_aggregates_only(tmp_path, mock, monkeypatch, capsys):
    labels = make_labels(450, seed=3)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    write_images(labels, tmp_path / "img", size=40)
    cache = tmp_path / "embed_cache"
    args, _ = synth_run(tmp_path, suffix="cnn", subset_patients=None, paths={"embed_cache": str(cache)},
                        fm={"export": True, "backbones": ["dinov2_b"]}, eval={"n_bootstrap": 40},
                        train={"pretrained": False, "image_size": 64})  # preset: 1 epoch, batch 8, 3 folds
    run, rep = tmp_path / "runs" / "diabetes_icdr2_cnn", tmp_path / "reports" / "diabetes_icdr2_cnn"
    cfg = load_config(args[1], preset=args[3])
    split = pd.read_csv(run / "split.csv", dtype=str)
    test_patients = set(split.loc[split["split"] == "test", "patient_id"])
    lab = pd.read_csv(tmp_path / "labels.csv", dtype=str, keep_default_na=False)
    is_test = lab["patient_id"].isin(test_patients)
    test_ids = set(lab.loc[is_test, "image_id"])
    # poison everything that belongs to a test patient: label, images and cached embeddings
    lab.loc[is_test, ["DR_ICDR", "patient_age", "patient_sex"]] = "TEST_READ_SENTINEL"
    lab.to_csv(tmp_path / "labels.csv", index=False)
    d = embed.embed_dir(cfg, "dinov2_b")
    d.mkdir(parents=True)
    for i in test_ids:
        (tmp_path / "img" / f"{i}.jpg").write_bytes(b"not an image")
        np.save(d / f"{i}.npy", np.full(768, np.nan, np.float32))
    probe.main(args)  # stage 3: fm_cv.json and the development embeddings in the cache
    for f in (*OTHER_REPORTS, "k3_cv.json", "k3_cv.md"):  # stand-ins for the other reports of the same folder
        (rep / f).write_text(f"SENTINEL {f}")
    before = {f.name: f.read_bytes() for f in rep.iterdir()}
    n_loads, n_images, cached = mock["loads"].copy(), mock["images"], set(cache.rglob("*"))

    made, opened, loaded, real_open, real_load = [], [], [], Image.open, np.load
    scored, real_auc = [], train.roc_auc_score  # the labels behind every AUROC that training computes

    class Spy(train.FundusDataset):
        def __init__(self, image_ids, meta, y, cfg, aug):
            made.append((tuple(image_ids), bool(aug)))
            super().__init__(image_ids, meta, y, cfg, aug)

    def boom(*a, **k):
        raise AssertionError("run.stage_train / train.train_net predict the test split: not to be used here")

    monkeypatch.setattr(train, "FundusDataset", Spy)
    monkeypatch.setattr(train, "train_net", boom)
    monkeypatch.setattr(train, "roc_auc_score", lambda y, s: (scored.append([int(v) for v in y]), real_auc(y, s))[1])
    monkeypatch.setattr(run_mod, "train_net", boom)
    monkeypatch.setattr(Image, "open", lambda f, *a, **k: (opened.append(Path(f).stem), real_open(f, *a, **k))[1])
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (loaded.append(Path(f).stem), real_load(f, *a, **k))[1])
    capsys.readouterr()
    cnn_cv.main(args)
    out = capsys.readouterr().out
    assert "cnn_cv.json / .md written" in out and "inner-val AUROC" in out
    assert all(line.isascii() for line in out.splitlines() if "fold" in line or "Q0" in line)

    # Q0 comes from the cache: no backbone, nothing extracted; development embeddings and images only
    rows = probe._with_split(cfg, probe.DEV)
    dev_ids = set(rows["image_id"])
    assert mock["loads"] == n_loads and mock["images"] == n_images and set(cache.rglob("*")) == cached
    assert set(loaded) == dev_ids and set(opened) == dev_ids and not (set(loaded) | set(opened)) & test_ids
    assert all(np.isnan(real_load(d / f"{i}.npy")).all() for i in test_ids)  # the sentinels were left alone

    # every image dataset: per fold (fit, inner-val) once per learning rate, then the fold's test rows, once.
    # The folds are probe.cv's; no dataset holds an image of a test-split patient
    y, g, ids = rows["y"].to_numpy(), rows["patient_id"].to_numpy(), rows["image_id"].to_numpy()
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(rows, y, g))
    patient, label = dict(zip(ids, g)), dict(zip(ids, y.tolist()))
    assert len(scored) == 3 * 2 and len(made) == 3 * 5 and not {i for m, _ in made for i in m} & test_ids
    for k, (tr, te) in enumerate(folds):
        (fit, a1), (val, a2), again_fit, again_val, (tested, a5) = made[5 * k:5 * k + 5]
        assert (a1, a2, a5) == (True, False, False) and again_fit == (fit, True) and again_val == (val, False)
        assert tested == tuple(ids[te]) and sorted(fit + val) == sorted(ids[tr]) and not set(fit) & set(val)
        assert not {patient[i] for i in fit} & {patient[i] for i in val}
        assert not {patient[i] for i in fit + val} & {patient[i] for i in tested}
        # early stopping and the learning-rate choice score the inner-val rows and nothing else
        assert scored[2 * k] == scored[2 * k + 1] == [label[i] for i in val]

    # per-image output stays in the run dir; the other reports are untouched; the two new files hold aggregates only
    assert sorted(f.name for f in (run / "cnn_cv").iterdir()) == sorted(
        [f"fold{k}.json" for k in range(3)] + [f"fold{k}_lr{j}.pt" for k in range(3) for j in range(2)])
    assert {f.name: f.read_bytes() for f in rep.iterdir() if f.name in before} == before
    assert sorted(f.name for f in rep.rglob("*")) == sorted([*before, "cnn_cv.json", "cnn_cv.md"])
    text = (rep / "cnn_cv.json").read_text() + (rep / "cnn_cv.md").read_text(encoding="utf-8")
    assert not any(i in text for i in [*lab["image_id"], *lab["patient_id"]]) and str(tmp_path) not in text
    assert "SENTINEL" not in text and '"p"' not in text and '"key"' not in text
    res = json.loads((rep / "cnn_cv.json").read_text())
    h, im, pa = res["header"], res["image"], res["patient"]
    assert list(h["counts"]) == list(probe.DEV) and h["checks"]["splits_checked"] == list(probe.DEV)
    assert h["embeddings"]["n_extracted"] == 0 and h["embeddings"]["n_reused"] == len(dev_ids)
    assert h["backbone"] == "dinov2_b" and h["cnn_cv"] == cfg["cnn_cv"] and h["train"]["image_size"] == 64
    counts = [*_counts_in(res), pa["n"], pa["positives"]]
    assert len(counts) >= 11 and all(c == "suppressed" or (isinstance(c, int) and c >= 10) for c in counts)
    assert pa["n"] == rows["patient_id"].nunique() and pa["positives"] == int(rows.groupby("patient_id")["y"].max().sum())

    # Q0 is the stage-3 DINOv2-B row; the CNN rows are complete
    fm_cv = json.loads(before["fm_cv.json"])["models"]["dinov2_b"]
    assert {k: im["models"]["Q0"][k] for k in fm_cv} == fm_cv
    assert h["stage3_auroc_mean"] == fm_cv["auroc_mean"] and h["q0_reproduces_stage3"] is True
    assert all(0 <= m[k] <= 1 for m in (*im["models"].values(), *pa["models"].values()) for k in ("auroc_oof", "auroc_mean"))
    assert len(res["folds"]) == 3 and all(r["lr"] in LRS and r["epochs"] == [1, 1] and len(r["inner_auroc"]) == 2
                                          for r in res["folds"])
    assert [r["lr"] for r in res["folds"]] == [LRS[int(np.argmax(r["inner_auroc"]))] for r in res["folds"]]
    assert res["train_seconds"] == sum(r["seconds"] for r in res["folds"])

    md = (rep / "cnn_cv.md").read_text(encoding="utf-8")
    assert cnn_cv.NOTE in md and res["note"] == cnn_cv.NOTE and "not a selection rule" in md
    assert "The test split is not read" in md and "| test |" not in md and "(reproduced)" in md
    assert all(s in md for s in ("| CNN |", "| Q0 |", "| F1-CNN |", "| F1-Q0 |", "ΔAUROC CNN − Q0", "ΔAUROC F1-CNN − F1-Q0"))
    assert all(s in md for s in cnn_cv.LIMITATIONS) and "## CNN training per fold" in md

    # a second run finds every fold finished: no image is loaded, no network trained, the same results
    n_made, n_opened = len(made), len(opened)
    cnn_cv.main(args)
    assert (len(made), len(opened)) == (n_made, n_opened) and "already done" in capsys.readouterr().out
    again = json.loads((rep / "cnn_cv.json").read_text())
    assert {k: v for k, v in again.items() if k != "header"} == {k: v for k, v in res.items() if k != "header"}


def test_cnn_cv_stops_on_an_incomplete_cache_before_any_training(tmp_path, mock, monkeypatch):
    args, run = synth_run(tmp_path, suffix="cnn", paths={"embed_cache": str(tmp_path / "embed_cache")},
                          fm={"backbones": ["dinov2_b"]})
    monkeypatch.setattr(cnn_cv, "train_one", lambda *a: pytest.fail("a network was trained"))
    before = set(tmp_path.rglob("*"))
    with pytest.raises(SystemExit, match=r"(?s)development images have no cached `dinov2_b` embedding.*--stage embed"):
        cnn_cv.main(args)
    assert mock["loads"] == [] and mock["images"] == 0 and set(tmp_path.rglob("*")) == before
