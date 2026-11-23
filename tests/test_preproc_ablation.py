"""Preprocessing ablation (retina crop, CLAHE, Ben Graham, 518 px) on synthetic data only. No weights are downloaded."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter

from brset_fusion import diagrams, embed, holdout, preproc, preproc_ablation, probe
from brset_fusion.config import load_config
from synth import make_labels, write_images
from test_holdout import write_lock
from test_preproc import cv_result, main_input
from test_probe import STAGE3, mock, synth_run  # noqa: F401  (mock is a fixture)
from test_stage4 import _counts_in

ROOT = Path(__file__).resolve().parents[1]
P = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["preproc_ablation"]
VARIANTS = {"crop392": "dinov2_b", "retina392": "dinov2_b_retina", "clahe392": "dinov2_b_clahe",
            "graham392": "dinov2_b_graham", "crop518": "dinov2_b_518"}
NEW = list(VARIANTS.values())[1:]
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
# embed.BACKBONES and embed.RESIZE of origin/main (89d5b4c), copied verbatim
MAIN = {"dinov2_s": {"timm": "vit_small_patch14_dinov2.lvd142m", "dim": 384, "params_m": 22,
                     "mean": IMAGENET[0], "std": IMAGENET[1], "resize": "crop"},
        "retfound_green": {"timm": "vit_small_patch14_reg4_dinov2",
                           "url": "https://github.com/justinengelmann/RETFound_Green/releases/download/v0.1/"
                                  "retfoundgreen_statedict.pth",
                           "dim": 384, "params_m": 22, "mean": (0.5,) * 3, "std": (0.5,) * 3, "resize": "squash"},
        "dinov2_b": {"timm": "vit_base_patch14_dinov2.lvd142m", "dim": 768, "params_m": 86,
                     "mean": IMAGENET[0], "std": IMAGENET[1], "resize": "crop"}}
MAIN["dinov2_b_squash"] = {**MAIN["dinov2_b"], "resize": "squash"}
MAIN["dinov2_b_pad"] = {**MAIN["dinov2_b"], "resize": "pad"}
MAIN_RESIZE = {
    "crop": lambda img, s: TF.center_crop(TF.resize(img, s), s),
    "squash": lambda img, s: TF.resize(img, [s, s]),
    "pad": lambda img, s: TF.resize(TF.center_crop(img, max(img.size)), [s, s]),
}


def photo(w=200, h=120, centre=(60, 60), r=45, noise=8, marks=True) -> Image.Image:
    """A dark photo (noise up to `noise`, under the threshold) with an orange disc as the retina. marks: one pixel
    block at each extreme point of the disc, left red, right blue (red channel 0: only the channel mean finds it),
    top green, bottom white."""
    a = np.random.default_rng(0).integers(0, noise + 1, (h, w, 3)).astype(np.uint8)
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    (cx, cy) = centre
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(200, 90, 40))
    if marks:
        for (x, y), col in (((cx - r, cy), (255, 0, 0)), ((cx + r, cy), (0, 0, 255)), ((cx, cy - r), (0, 255, 0)),
                            ((cx, cy + r), (255, 255, 255))):
            d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=col)
    return img


def fundus_like(s=392) -> Image.Image:
    """A low-contrast retina with structure at several scales (drawn, diagrams.fundus), on a wide dark photo."""
    a = (diagrams.fundus(s, seed=1) * 0.45 + 0.2 * (diagrams.fundus(s, seed=1).sum(2, keepdims=True) > 0)) * 255
    wide = np.zeros((s, int(s * 1.3), 3), np.uint8)
    wide[:, 40:40 + s] = a.astype(np.uint8)
    return Image.fromarray(wide)


def test_parameters_are_fixed_in_the_config():
    assert P == {"retina_threshold": 10, "clahe_clip_limit": 2.0, "clahe_tile": 8, "graham_sigma_div": 30,
                 "graham_mask_radius": 0.9}
    assert preproc_ablation.VARIANTS == VARIANTS and list(preproc_ablation.VARIANTS)[0] == preproc_ablation.REF
    assert list(embed.BACKBONES) == [*MAIN, *NEW] and list(embed.FUNDUS) == ["retina", "clahe", "graham"]
    same = ("timm", "dim", "params_m", "mean", "std")  # same weights, pooling and normalisation as dinov2_b
    for b in NEW:
        assert {k: embed.BACKBONES[b][k] for k in same} == {k: MAIN["dinov2_b"][k] for k in same}
        assert "url" not in embed.BACKBONES[b]
    assert [embed.BACKBONES[b]["resize"] for b in NEW] == ["retina", "clahe", "graham", "crop"]
    (ROOT / "requirements.txt").read_text().index("opencv-contrib-python==")  # the library CLAHE and Graham use is pinned


def test_retina_crop_removes_the_black_margins_and_cuts_nothing_of_the_retina():
    s = 91  # the disc with its marks is 93 px wide and high
    out = np.asarray(embed.retina(photo(), s, P)).astype(int)
    assert out.shape == (s, s, 3)
    lit = out.sum(2) > 3 * 40
    # the four extreme points of the retina are on the four edges of the input: nothing is cut, no margin is left
    left, right, top, bottom = out[s // 2, 0], out[s // 2, -1], out[0, s // 2], out[-1, s // 2]
    assert left[0] > 150 and left[1:].max() < 90 and right[2] > 150 and right[:2].max() < 90
    assert top[1] > 150 and top[[0, 2]].max() < 120 and bottom.min() > 150
    assert lit[0].any() and lit[-1].any() and lit[:, 0].any() and lit[:, -1].any()
    assert abs(lit.mean() - np.pi / 4) < 0.05  # the whole disc fills its bounding square (marks: 1 px wider)
    # the centre crop of the pipeline so far loses the left of this off-centre retina; the retina crop does not
    crop = np.asarray(embed.RESIZE["crop"](photo(), s)).astype(int)
    assert not ((crop[..., 0] > 200) & (crop[..., 1] < 60) & (crop[..., 2] < 60)).any()  # the red mark is gone
    assert ((out[..., 0] > 200) & (out[..., 1] < 60) & (out[..., 2] < 60)).any()

    # a retina cut by the photo at the top and bottom (wider than high): padded to a square, aspect ratio kept
    cut = np.asarray(embed.retina(photo(centre=(100, 60), r=70, marks=False), 94, P)).astype(int)
    lit = cut.sum(2) > 3 * 40
    rows = np.flatnonzero(lit.any(1))
    assert lit[47, 0] and lit[47, -1] and 78 <= len(rows) <= 82  # 141 x 120 -> 94 x 80
    assert abs(rows[0] - (93 - rows[-1])) <= 1 and cut[:rows[0] - 1].max() <= 12 and cut[rows[-1] + 2:].max() <= 12

    # the threshold: a pixel at 10 is not retina, one above is; red alone or the channel mean alone is enough
    flat = lambda rgb: Image.new("RGB", (60, 40), rgb)  # noqa: E731
    for rgb, found in (((10, 10, 10), False), ((11, 0, 0), True), ((0, 0, 30), False), ((0, 0, 34), True)):
        img = flat((0, 0, 0))
        img.paste(flat(rgb).crop((0, 0, 10, 10)), (5, 5))
        box = np.asarray(embed.retina(img, 20, P))
        assert (box == np.asarray(rgb)).all() == found, rgb  # found: the 10 x 10 patch is the whole input
    dark = np.asarray(embed.retina(Image.new("RGB", (60, 40)), 20, P))
    assert dark.shape == (20, 20, 3) and dark.max() == 0  # nothing above the threshold: the photo is left whole


def test_clahe_works_on_the_l_channel_of_the_retina_crop_with_the_fixed_parameters(monkeypatch):
    made, real, s = [], cv2.createCLAHE, 392
    monkeypatch.setattr(cv2, "createCLAHE", lambda **k: (made.append(k), real(**k))[1])
    img = fundus_like(s)
    before, out = np.asarray(embed.retina(img, s, P)), np.asarray(embed.clahe(img, s, P))
    assert made == [{"clipLimit": 2.0, "tileGridSize": (8, 8)}]
    assert out.shape == (s, s, 3) and out.dtype == np.uint8 and out.min() >= 0 and out.max() <= 255
    lab0, lab1 = (cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(int) for a in (before, out))
    retina = before.sum(2) > 3 * 40
    assert lab1[..., 0][retina].std() > 1.3 * lab0[..., 0][retina].std()  # more local contrast in L
    assert np.percentile(np.abs(lab1[..., 1:] - lab0[..., 1:])[retina], 99) <= 3  # a and b (the colour) are kept
    assert before[:20, :20].max() == 0 and out[:20, :20].max() <= 12  # the black corners stay black
    assert not np.array_equal(out, before)
    x = embed.Images(["x"], {"paths": {"image_dir": ".", "image_ext": ".png"}, "preproc_ablation": P},
                     embed.BACKBONES["dinov2_b_clahe"], s)
    assert x.params == P


def graham_parts(img, s):
    """The retina crop as floats, the Graham input, and every pixel's distance to the centre of the input."""
    yy, xx = np.mgrid[:s, :s]
    return (np.asarray(embed.retina(img, s, P)).astype(float), np.asarray(embed.graham(img, s, P)).astype(int),
            np.hypot(yy - (s - 1) / 2, xx - (s - 1) / 2))


def retina_mask(a, s):
    """The m of embed.graham, made with scipy: the retina field with the dark spots inside it filled in, shrunk by
    s / 128 px (not at the border of the input: a retina that fills the frame is not shrunk)."""
    field = binary_fill_holes((a[..., 0] > P["retina_threshold"]) | (a.mean(2) > P["retina_threshold"]))
    k = round(s * embed.GRAHAM_RIM)
    return binary_erosion(field, np.ones((2 * k + 1, 2 * k + 1), bool), border_value=1)


def graham_formula(a, m, sigma):
    """4 * img - 4 * (Gaussian local average of the pixels in m) + 128, cut to 0..255; a blur that is not OpenCV's."""
    m = m.astype(float)
    blur = (gaussian_filter(a * m[..., None], (sigma, sigma, 0), mode="mirror")
            / np.maximum(gaussian_filter(m, sigma, mode="mirror"), 1e-6)[..., None])
    return np.clip(4 * a - 4 * blur + 128, 0, 255)


def texture(h, w) -> np.ndarray:
    """A bright photo with detail at the scale of the blur, values 30..150."""
    tex = gaussian_filter(np.random.default_rng(0).normal(size=(h, w, 3)), (6, 6, 0))
    return (90 + 60 * tex / np.abs(tex).max()).astype(np.uint8)


def test_ben_graham_is_the_local_average_subtraction_with_a_grey_circular_mask():
    s = 392
    img = Image.fromarray(texture(400, 400))  # fills the frame, square: no black background, only the circle masks
    a, out, r = graham_parts(img, s)
    m = retina_mask(a, s)
    assert a.min() > P["retina_threshold"] and m.all() and embed.GRAHAM_RIM == 1 / 128
    assert out.shape == (s, s, 3) and out.min() >= 0 and out.max() <= 255
    assert np.asarray(embed.graham(img, s, P)).dtype == np.uint8
    assert (out[r > 0.9 * s / 2 + 0.01] == 128).all()  # grey outside 90% of the radius
    inside = r <= 0.9 * s / 2 - 1
    assert (out[inside] != 128).mean() > 0.5
    diff = np.abs(out - graham_formula(a, m, s / 30))[inside]
    assert np.percentile(diff, 99) <= 1.5 and diff.max() <= 3  # rounding, kernel cut at 4 sigma
    assert np.percentile(np.abs(out - graham_formula(a, m, s / 10))[inside], 99) > 12  # another sigma is another image
    flat = np.asarray(embed.graham(Image.new("RGB", (80, 80), (180, 90, 60)), 60, P))
    assert (flat == 128).all()  # a flat photo has no local detail: everything is the offset


def test_ben_graham_averages_inside_the_retina_field_and_keeps_its_edge():
    s = 392
    photo = texture(240, 400)  # a textured retina on black that the photo cuts at the top and bottom
    yy, xx = np.mgrid[:240, :400]
    photo[np.hypot(yy - 119.5, xx - 199.5) > 170] = 0
    a, out, r = graham_parts(Image.fromarray(photo), s)
    m, circle = retina_mask(a, s), r <= 0.9 * s / 2
    rows = np.flatnonzero(m.any(1))
    assert rows[0] > 40 and rows[-1] < s - 41 and not m.all()  # black padding above and below, black corners
    kept = m & circle
    assert (out[~kept] == 128).all()  # grey outside the retina field and outside the circle, and nowhere else:
    assert (out[kept] != 128).mean() > 0.9 and 0.55 < kept.mean() < 0.7
    # the retina is shown right up to its edge: nothing inside the circle is masked to hide a band
    depth = distance_transform_edt(m)
    edge, core = kept & (depth <= 3 * s / 30), kept & (depth > 4 * s / 30)
    assert edge.sum() > 0.3 * kept.sum() and (out[edge] != 128).mean() > 0.9  # the band within 3 sigma of the edge: 35%
    # where it is kept, it is the formula with the local average of retina pixels
    diff = np.abs(out - graham_formula(a, m, s / 30))[kept]
    assert np.percentile(diff, 99) <= 1.5 and diff.max() <= 3
    # and it has no band: the edge looks like the core, while a plain blur (retina averaged with black) is far off there
    plain = np.clip(4 * a - 4 * gaussian_filter(a, (s / 30, s / 30, 0), mode="mirror") + 128, 0, 255)
    dev = lambda x, where: float(np.abs(x - 128)[where].mean())  # noqa: E731
    assert dev(out, edge) < 1.15 * dev(out, core) and dev(plain, edge) > 1.25 * dev(out, edge)  # measured: 1.04 and 1.39


def clipped_disc(*spots) -> Image.Image:
    """A flat retina (no local detail) that the photo cuts at the top and bottom, on a dark noisy background, with
    black spots of radius 3 at the given (x, y)."""
    img = Image.fromarray(np.random.default_rng(0).integers(0, 9, (120, 200, 3)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.ellipse([30, -10, 170, 130], fill=(180, 90, 60))
    for x, y in spots:
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(0, 0, 0))
    return img


def test_ben_graham_leaves_no_band_where_the_photo_cuts_the_retina():
    s = 392
    a, out, r = graham_parts(clipped_disc(), s)
    field, circle = a.sum(2) > 3 * 40, r <= 0.9 * s / 2
    rows = np.flatnonzero(field.any(1))
    assert rows[0] > 20 and rows[-1] < s - 21  # black padding above and below: the retina is cut there
    assert np.abs(out - 128).max() <= 1  # a flat retina has no detail: no band, the whole input is the offset
    # the plain formula (blur over retina and black together) has the bands, inside the retina and inside the circle
    a8 = a.astype(np.uint8)
    plain = cv2.addWeighted(a8, 4, cv2.GaussianBlur(a8, (0, 0), s / 30), -4, 128).astype(int)
    assert (np.abs(plain - 128).max(2) > 40)[field & circle].mean() > 0.05

    # dark spots inside the retina are detail, not background: they stay, and no grey hole is cut around them.
    # One in the centre, one 17 px inside the cut edge (inside the circle): the retina is shown right up to its edge.
    _, spot, _ = graham_parts(clipped_disc((100, 60), (100, 6)), s)
    yy, xx = np.mgrid[:s, :s]
    centre, near_edge, m = (s - 1) / 2, rows[0] + 17, retina_mask(a, s)
    for cy in (centre, near_edge):
        d = np.hypot(yy - cy, xx - centre)
        assert r[int(cy), int(centre)] < 0.9 * s / 2 - 20
        assert spot[d <= 6].max() < 60 and (spot[(d > 14) & (d <= 24) & m] > 128).mean() > 0.9  # dark, brighter surround
    far = np.minimum(np.hypot(yy - centre, xx - centre), np.hypot(yy - near_edge, xx - centre)) > 14 + 4 * s / 30
    assert far.mean() > 0.3 and np.abs(spot[far] - 128).max() <= 1  # and still no band anywhere else
    dark = np.asarray(embed.graham(Image.new("RGB", (60, 40)), 40, P))
    assert (dark == 128).all()  # nothing above the threshold: all background


def test_crop518_is_the_crop_of_main_at_518_px_with_its_own_cache_folder(tmp_path, monkeypatch):
    spec = embed.BACKBONES["dinov2_b_518"]
    assert spec == {**MAIN["dinov2_b"], "image_size": 518}
    lab = make_labels(4, seed=2)
    write_images(lab, tmp_path / "img", size=96)
    ids = list(lab["image_id"])
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"paths": {"image_dir": str(tmp_path / "img"),
                                                               "embed_cache": str(tmp_path / "cache")},
                                                     "train": {"device": "cpu"}, "fm": {"num_workers": 0}}))
    cfg = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_diabetes_full.yaml")
    assert cfg["fm"]["image_size"] == 392 and embed.input_size(cfg, "dinov2_b_518") == 518
    assert all(embed.input_size(cfg, b) == 392 for b in embed.BACKBONES if b != "dinov2_b_518")
    x = embed.Images(ids, cfg, spec, embed.input_size(cfg, "dinov2_b_518"))[0]
    assert x.shape == (3, 518, 518)
    assert torch.equal(x, main_input(tmp_path / "img" / f"{ids[0]}.jpg", False, *IMAGENET, 518))

    src = embed.source_id(cfg)[:12]
    d518, d392 = embed.embed_dir(cfg, "dinov2_b_518"), embed.embed_dir(cfg, "dinov2_b")
    assert d518.name == f"dinov2_b_518_518px_fp32_v1_{src}" and d392.name == f"dinov2_b_392px_fp32_v1_{src}"
    at518 = {**cfg, "fm": {**cfg["fm"], "image_size": 518}}  # even dinov2_b at fm.image_size 518 is another folder
    assert embed.embed_dir(at518, "dinov2_b").name == f"dinov2_b_518px_fp32_v1_{src}" != d518.name
    assert embed.embed_dir(at518, "dinov2_b_518") == d518

    seen = []

    class Net(torch.nn.Module):
        def forward(self, x):
            seen.append(tuple(x.shape[1:]))
            return x.mean((2, 3)).repeat(1, 256) + torch.arange(768) * x.std((1, 2, 3))[:, None]

    monkeypatch.setattr(embed, "load_backbone", lambda name, size, pretrained=True: (seen.append((name, size)), Net())[1])
    E, meta = embed.extract("dinov2_b_518", ids, cfg)
    assert seen == [("dinov2_b_518", 518), (3, 518, 518)] and meta["image_size"] == 518 and E.shape == (len(ids), 768)
    assert sorted(f.stem for f in d518.glob("*.npy")) == sorted(ids) and not d392.exists()
    embed.extract("dinov2_b", ids, cfg)
    assert seen[2:] == [("dinov2_b", 392), (3, 392, 392)] and sorted(f.stem for f in d392.glob("*.npy")) == sorted(ids)


def test_fundus_inputs_have_their_own_cache_folders_which_follow_the_parameters(tmp_path, monkeypatch):
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"paths": {"image_dir": str(tmp_path / "img"),
                                                               "embed_cache": str(tmp_path / "cache")},
                                                     "train": {"device": "cpu"}}))
    cfg = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_diabetes_full.yaml")
    assert cfg["preproc_ablation"] == P
    dirs = {b: embed.embed_dir(cfg, b) for b in embed.BACKBONES}
    assert len(set(dirs.values())) == len(embed.BACKBONES) and {d.parent for d in dirs.values()} == {tmp_path / "cache"}
    src = embed.source_id(cfg)[:12]
    for how in ("retina", "clahe", "graham"):
        assert dirs[f"dinov2_b_{how}"].name.startswith(f"dinov2_b_{how}_392px_fp32_v1_{src}_p")
    other = {**cfg, "preproc_ablation": {**P, "retina_threshold": 20}}  # other parameters: never the same embeddings
    for b in embed.BACKBONES:
        assert (embed.embed_dir(other, b) != dirs[b]) == (embed.BACKBONES[b]["resize"] in embed.FUNDUS)
    assert embed.FUNDUS_VERSION == 2  # 2: the blur of graham is normalised inside the retina field
    monkeypatch.setattr(embed, "FUNDUS_VERSION", 3)  # a changed method: never the same embeddings either
    for b in embed.BACKBONES:
        assert (embed.embed_dir(cfg, b) != dirs[b]) == (embed.BACKBONES[b]["resize"] in embed.FUNDUS)


@pytest.mark.parametrize("name", list(MAIN))
def test_backbones_of_main_keep_their_entry_their_input_and_their_cache_folder(name, tmp_path):
    spec = embed.BACKBONES[name]
    assert spec == MAIN[name] and embed.PREPROC_VERSION == 1  # nothing added to the entry, e.g. no image_size
    assert set(embed.RESIZE) == set(MAIN_RESIZE)
    lab = make_labels(3, seed=2)
    write_images(lab, tmp_path / "img", size=96)  # 124 x 96 .jpg, like the wide BRSET photos
    for i in lab["image_id"]:  # a tall photo as well
        Image.open(tmp_path / "img" / f"{i}.jpg").transpose(Image.Transpose.ROTATE_90).save(tmp_path / "img" / f"t{i}.jpg")
    ids = [*lab["image_id"], *("t" + lab["image_id"])]
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"paths": {"image_dir": str(tmp_path / "img"),
                                                               "embed_cache": str(tmp_path / "cache")},
                                                     "train": {"device": "cpu"}}))
    full = load_config(tmp_path / "c.yaml", preset=ROOT / "configs" / "fm_diabetes_full.yaml")
    bare = {"paths": full["paths"]}  # a config without the preproc_ablation block gives the same input
    for size in (28, 392):
        for cfg in (full, bare):
            ds = embed.Images(ids, cfg, spec, size)
            for k, i in enumerate(ids):
                img = MAIN_RESIZE[MAIN[name]["resize"]](Image.open(tmp_path / "img" / f"{i}.jpg").convert("RGB"), size)
                assert torch.equal(ds[k], TF.normalize(TF.to_tensor(img), MAIN[name]["mean"], MAIN[name]["std"]))
        cfg = {**full, "fm": {**full["fm"], "image_size": size}}
        assert embed.input_size(cfg, name) == size
        # embed_dir of origin/main, verbatim: the folder the existing caches are in
        root = cfg["paths"].get("embed_cache") or Path(cfg["paths"]["run_dir"]) / "embeddings"
        main_dir = Path(root) / (f"{name}_{cfg['fm']['image_size']}px_{embed.precision(cfg)}_v{embed.PREPROC_VERSION}_"
                                 f"{embed.source_id(cfg)[:12]}")
        assert embed.embed_dir(cfg, name) == main_dir


def test_the_rule_calls_a_variant_better_only_in_the_whole_diabetes_cohort_with_a_ci_above_zero():
    m = lambda a: {"auroc_folds": [a], "auroc_mean": a, "auroc_sd": 0.01, "auprc_mean": 0.8, "auprc_sd": 0.02}  # noqa: E731
    p = lambda lo, hi: {"delta": (lo + hi) / 2, "ci95": [lo, hi], "n_skipped": 0, "flagged": False}  # noqa: E731
    order = ["dinov2_b_518", "dinov2_b_graham", "dinov2_b_clahe", "dinov2_b_retina", "dinov2_b"]  # as main() runs them
    ci = {"dinov2_b_518": (0.001, 0.009), "dinov2_b_graham": (0.0, 0.01), "dinov2_b_clahe": (-0.002, 0.012),
          "dinov2_b_retina": (-0.02, -0.001)}
    raw = {"n_folds": 5, "models": {b: m(0.95 + k / 1000) for k, b in enumerate(order)},
           "pairs": {f"{a} - {b}": p(*(ci[a] if b == "dinov2_b" else (-0.01, 0.01)))
                     for i, a in enumerate(order) for b in order[i + 1:]},
           "selected": "dinov2_b", "tied_with_best": ["dinov2_b"], "selection_rule": "stage 3's, not used here"}
    res = preproc_ablation.summarise(raw, {"cohort": "diabetes", "subset_patients": None})
    assert list(res["variants"]) == list(VARIANTS) and res["reference"] == "crop392" and res["rule_applies"]
    assert [v["backbone"] for v in res["variants"].values()] == list(VARIANTS.values())
    assert len(res["deltas"]) == 10 and all(f"{v} - crop392" in res["deltas"] for v in list(VARIANTS)[1:])
    better = {v: m.get("better_than_reference") for v, m in res["variants"].items()}
    # entirely above 0 only: a lower limit of exactly 0, a CI that includes 0 and a CI below 0 are not "better"
    assert better == {"crop392": None, "retina392": False, "clahe392": False, "graham392": False, "crop518": True}
    assert "better_than_reference" not in res["variants"]["crop392"]
    assert not {"selected", "tied_with_best", "selection_rule", "decision_rule"} & set(res)  # nothing is selected
    assert res["reporting_rule"] == preproc_ablation.RULE and res["notes"] == preproc_ablation.NOTES

    b = {"image_size": 392, "n_reused": 0, "n_extracted": 50, "extract_seconds": 1.0, "peak_gpu_mb": None, "device": "cpu"}
    header = {"cohort": "diabetes", "target": "DR_ICDR >= 2", "counts": {}, "n_bootstrap": 2000, "parameters": P,
              "backbones": dict.fromkeys(VARIANTS.values(), b), "stage3_auroc_mean": None,
              "reference_reproduces_stage3": None, "holdout_lock_existed": True, "checks": {}}
    md = preproc_ablation.results_md({"header": header, **res})
    said = {line.split(" | ")[0].strip("| "): line.split(" | ")[-1].strip(" |") for line in md.splitlines()
            if line.startswith(("| crop", "| retina", "| clahe", "| graham")) and "±" in line}
    assert said == {"crop392": "reference", "retina392": "no", "clahe392": "no", "graham392": "no", "crop518": "yes"}
    assert "`holdout_lock.json` in this folder when this report was written: present" in md
    for cfg in ({"cohort": "all", "subset_patients": None}, {"cohort": "diabetes", "subset_patients": 600}):
        res = preproc_ablation.summarise(raw, cfg)  # the all-patients run and a pilot call nothing better
        assert not res["rule_applies"]
        assert [m.get("better_than_reference") for m in res["variants"].values()] == [None] * 5
        md = preproc_ablation.results_md({"header": {**header, "holdout_lock_existed": False}, **res})
        assert md.count("n/a (rule: whole diabetes cohort only)") == 4 and "| yes |" not in md and "| no |" not in md
        assert "written: absent." in md
    for text in (md, json.dumps(res)):  # what every report must say
        assert "The final holdout was already run (2026-11-22) with crop392" in text
        assert "sensitivity analysis based on cross-validation on the development data only" in text
        assert "would be a post-hoc analysis: it needs a separate decision of the owner" in text
        assert "must not be reported as a test-split result" in text
    assert preproc_ablation.RULE in md and "lies entirely above 0" in preproc_ablation.RULE
    assert cv_result  # the stage-3 style result of test_preproc has the same shape as `raw`


def test_the_cli_has_no_option_that_reaches_the_test_split():
    for flag in ("--stage", "--holdout", "--test", "--resume-after-failure"):
        with pytest.raises(SystemExit) as e:
            preproc_ablation.main(["--config", "c.yaml", "--preset", "p.yaml", flag, "holdout"])
        assert e.value.code == 2  # argparse: unknown argument
    src = (ROOT / "src" / "brset_fusion" / "preproc_ablation.py").read_text(encoding="utf-8")
    assert "_with_split(cfg, DEV)" in src and src.count("_with_split(") == 1  # development rows, the only load
    assert "import holdout" not in src and "from .holdout" not in src and "selection.json" not in src
    held = (ROOT / "src" / "brset_fusion" / "holdout.py").read_text(encoding="utf-8")
    assert "preproc_ablation" not in held  # the holdout reads nothing this command writes


def test_ablation_end_to_end_same_folds_as_stage3_no_test_patient_other_reports_untouched(tmp_path, mock, monkeypatch, capsys):
    cache = tmp_path / "embed_cache"
    args, run = synth_run(tmp_path, suffix="ab", subset_patients=None, paths={"embed_cache": str(cache)},
                          fm={"export": True}, eval={"n_bootstrap": 40, "min_cell": 20})
    rep = tmp_path / "reports" / "diabetes_icdr2_ab"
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
    assert len(set(dirs.values())) == 5
    for d in dirs.values():
        d.mkdir(parents=True)
    for i in test_ids:
        (tmp_path / "img" / f"{i}.jpg").write_bytes(b"not an image")
        for d in dirs.values():
            np.save(d / f"{i}.npy", np.full(768, np.nan, np.float32))

    probe.main(args)    # stage 3: fm_cv.json and fm_selection.json, DINOv2-B (crop) embeddings in the cache
    preproc.main(args)  # the earlier preprocessing check: preproc_cv.* and preproc_selection.json
    for f in ("stage4_cv.json", "stage4_cv.md", "stage4_selection.json", "k3_cv.json", "k3_cv.md", "cnn_cv.json",
              "cnn_cv.md", *holdout.OWN):  # stand-ins for the other reports of a finished run
        (rep / f).write_text(f"SENTINEL {f}")
    write_lock(rep, "completed")  # the holdout of this folder is done
    completed = r"the final holdout of this run was completed on .*The test split is evaluated once; nothing was read"
    with pytest.raises(SystemExit, match=completed):
        holdout.main(args)

    def state(folder):
        return {f.relative_to(folder).as_posix(): (f.read_bytes(), f.stat().st_mtime_ns)
                for f in folder.rglob("*") if f.is_file()}

    before, crop_cache, run_before = state(rep), state(dirs["crop392"]), state(run)
    assert {"fm_cv.json", "fm_cv.md", "fm_selection.json", "preproc_cv.json", "preproc_cv.md", "preproc_selection.json",
            "stage4_cv.json", "stage4_selection.json", "k3_cv.json", "cnn_cv.json", "final_holdout.json",
            "final_holdout.md", "roc.png", "calibration.png", "holdout_lock.json"} <= set(before)
    rows = probe._with_split(cfg, probe.DEV)
    dev_ids = set(rows["image_id"])
    n_loads, n_images = len(mock["loads"]), mock["images"]
    assert mock["loads"] == [*STAGE3, "dinov2_b_squash", "dinov2_b_pad"] and not dev_ids & test_ids and len(test_ids) > 40

    loaded, opened, cv_calls, real_load, real_open, real_cv = [], [], [], np.load, Image.open, probe.cv
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (loaded.append(Path(f)), real_load(f, *a, **k))[1])
    monkeypatch.setattr(Image, "open", lambda f, *a, **k: (opened.append(Path(f).stem), real_open(f, *a, **k))[1])
    monkeypatch.setattr(probe, "cv", lambda df, emb, c: (cv_calls.append((df, list(emb), c)), real_cv(df, emb, c))[1])
    capsys.readouterr()
    preproc_ablation.main(args)
    out = capsys.readouterr().out
    assert "preproc_ablation.json / .md written to" in out and out.isascii()  # cp1252 consoles

    # crop392 comes from the stage-3 cache; the four new inputs go through the backbone, development images only
    assert mock["loads"][n_loads:] == ["dinov2_b_518", "dinov2_b_graham", "dinov2_b_clahe", "dinov2_b_retina"]
    assert mock["images"] - n_images == 4 * len(dev_ids)
    assert sorted(opened) == sorted(4 * list(dev_ids))  # no image of a test patient was opened
    assert {f.parent for f in loaded} == {dirs["crop392"]} and sorted(f.stem for f in loaded) == sorted(dev_ids)
    for d in dirs.values():  # one folder per variant; the test patients' files were neither read nor rewritten
        assert {f.stem for f in d.glob("*.npy")} == dev_ids | test_ids
        assert all(np.isnan(real_load(d / f"{i}.npy")).all() for i in test_ids)
    assert state(dirs["crop392"]) == crop_cache  # the existing cache: same files, same bytes, not rewritten
    one = sorted(dev_ids)[0]
    E = [real_load(d / f"{one}.npy") for d in dirs.values()]
    assert not any(np.array_equal(E[a], E[b]) for a in range(5) for b in range(a))  # five different inputs

    # every other report and every holdout file is as it was; two new files, aggregates only; nothing a holdout reads
    after = state(rep)
    assert set(after) - set(before) == {"preproc_ablation.json", "preproc_ablation.md"}
    assert {f: after[f] for f in before} == before
    assert state(run) == run_before and {f.suffix for f in cache.rglob("*") if f.is_file()} == {".npy"}
    text = "".join((rep / f).read_text(encoding="utf-8") for f in ("preproc_ablation.json", "preproc_ablation.md"))
    assert not any(i in text for i in [*lab["image_id"], *lab["patient_id"]]) and str(tmp_path) not in text
    assert "TEST_READ_SENTINEL" not in text and tmp_path.name not in text
    res = json.loads((rep / "preproc_ablation.json").read_text())
    h = res["header"]
    assert list(h["counts"]) == list(probe.DEV) and h["checks"]["splits_checked"] == list(probe.DEV)
    counts = list(_counts_in(res))
    assert len(counts) == 9 and all(c == "suppressed" or (isinstance(c, int) and c >= 20) for c in counts)
    assert h["parameters"] == P and h["holdout_lock_existed"] is True
    assert len(h["git_commit"]) == 40 or h["git_commit"] == "unknown"
    assert {b: m["image_size"] for b, m in h["backbones"].items()} == {**dict.fromkeys(VARIANTS.values(), 28),
                                                                      "dinov2_b_518": 518}
    assert h["backbones"]["dinov2_b"]["n_extracted"] == 0 and h["backbones"]["dinov2_b"]["n_reused"] == len(dev_ids)
    assert all(h["backbones"][b]["n_extracted"] == len(dev_ids) and h["backbones"][b]["n_reused"] == 0 for b in NEW)

    # same folds and probe as stage 3: probe.cv itself, on the development rows; crop392 is stage 3's DINOv2-B row
    assert len(cv_calls) == 1 and cv_calls[0][1] == [*reversed(NEW), "dinov2_b"]
    pd.testing.assert_frame_equal(cv_calls[0][0], rows)
    assert cv_calls[0][2]["fm"] == cfg["fm"] and cv_calls[0][2]["split"] == cfg["split"]
    fm_cv = json.loads(before["fm_cv.json"][0])
    assert res["n_folds"] == fm_cv["n_folds"] == cfg["fm"]["n_folds"]
    ref = res["variants"]["crop392"]
    assert {k: ref[k] for k in fm_cv["models"]["dinov2_b"]} == fm_cv["models"]["dinov2_b"]  # every fold AUROC, AUPRC
    assert h["stage3_auroc_mean"] == ref["auroc_mean"] and h["reference_reproduces_stage3"] is True
    assert list(res["variants"]) == list(VARIANTS) and len(res["deltas"]) == 10
    assert all(len(v["auroc_folds"]) == 3 and 0.5 < v["auroc_mean"] <= 1 and 0 < v["auprc_mean"] <= 1
               for v in res["variants"].values())
    for v in list(VARIANTS)[1:]:  # the delta is the difference of the two rows; "better" follows the rule from its CI
        p = res["deltas"][f"{v} - crop392"]
        assert p["delta"] == pytest.approx(res["variants"][v]["auroc_mean"] - ref["auroc_mean"])
        assert p["ci95"][0] <= p["delta"] <= p["ci95"][1]
        assert res["variants"][v]["better_than_reference"] is (p["ci95"][0] > 0)
    assert res["rule_applies"] is True and res["reporting_rule"] == preproc_ablation.RULE
    md = (rep / "preproc_ablation.md").read_text(encoding="utf-8")
    assert all(n in md for n in preproc_ablation.NOTES) and preproc_ablation.RULE in md and "(reproduced)" in md
    assert "| test |" not in md and "The test split is not read" in md and "ΔAUROC vs crop392 [95% CI]" in md
    assert all(f"| {v} | " in md for v in VARIANTS) and "| dinov2_b_518 | 518 |" in md

    # the holdout is as closed as before, with or without the flag, and still changes nothing
    for argv in (args, [*args, "--resume-after-failure"]):
        with pytest.raises(SystemExit, match=completed) as e:
            holdout.main(argv)
        assert e.value.code not in (None, 0)
    assert state(rep) == after and (rep / "holdout_lock.json").read_bytes() == before["holdout_lock.json"][0]

    # a second run reuses every embedding and rewrites only its own two files
    n_loads = len(mock["loads"])
    preproc_ablation.main(args)
    again = state(rep)
    assert len(mock["loads"]) == n_loads and {f: again[f] for f in before} == before and set(again) == set(after)
    res2 = json.loads((rep / "preproc_ablation.json").read_text())
    assert res2["variants"] == res["variants"] and res2["deltas"] == res["deltas"]


def test_example_figure_shows_the_five_inputs_of_one_drawn_photo_and_reads_no_file(monkeypatch):
    monkeypatch.setattr(Image, "open", lambda *a, **k: pytest.fail("the example figure must not read an image file"))
    panels = diagrams.preproc_inputs()
    assert list(panels) == ["photo", *VARIANTS]
    assert {k: a.shape for k, a in panels.items()} == {"photo": (600, 800, 3), **dict.fromkeys(VARIANTS, (392, 392, 3)),
                                                      "crop518": (518, 518, 3)}
    assert all(a.dtype == np.uint8 for a in panels.values())
    lit = {k: float((a.sum(2) > 3 * 40).mean()) for k, a in panels.items()}
    assert lit["crop392"] > 0.95 and lit["retina392"] < 0.9  # the centre crop cuts the sides; the retina crop pads
    assert panels["retina392"][196, 2].sum() > 3 * 40 and panels["retina392"][196, -3].sum() > 3 * 40  # whole width kept
    assert (panels["graham392"][0, 0] == 128).all() and not np.array_equal(panels["clahe392"], panels["retina392"])
    # graham392: the retina is shown up to where the photo cuts it (not grey; 60% of the input is retina), and
    # those first rows carry no bright band (with a plain blur their mean distance from grey is 92)
    rows = np.flatnonzero((panels["retina392"].sum(2) > 3 * 40).any(1))
    g = np.abs(panels["graham392"].astype(int) - 128).max(2)
    assert rows[0] > 20 and (g[rows[0] + 4:rows[0] + 16] > 0).mean() > 0.5 and g[rows[0] + 4:rows[0] + 16].mean() < 25
    assert 0.5 < (g > 0).mean() < 0.7
