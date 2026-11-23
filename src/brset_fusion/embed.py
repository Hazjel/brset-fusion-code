"""Frozen foundation-model embeddings (DINOv2-S/14, DINOv2-B/14, RETFound-Green), cached per image for reuse.

All three load through timm. The DINOv2 weights are timm's port of Meta's release; on a 518 px grid they give the
same CLS output as torch.hub facebookresearch/dinov2 (checked once, max abs diff 0), and at 392 px they differ only
by the position-embedding interpolation. RETFound-Green follows its README (github.com/justinengelmann/RETFound_Green,
weights v0.1, non-commercial research licence): 392 px squash resize, mean/std 0.5, average of the patch tokens.
dinov2_b_squash and dinov2_b_pad are dinov2_b with another way of making the photo square (RESIZE), for the
preprocessing check in preproc.py. dinov2_b_retina, dinov2_b_clahe, dinov2_b_graham (FUNDUS) and dinov2_b_518 are the
inputs of the preprocessing ablation in preproc_ablation.py (CV only, after the holdout)."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import IMAGENET_MEAN, IMAGENET_STD
from .train import device_of

# Part of the cache key. Raise it whenever Images.__getitem__ changes (resize, crop, normalisation) or a backbone's
# pooling or weights change, so embeddings made the old way are never reused. A new way of resizing gets a new
# backbone entry instead (the name is part of the cache folder), so the existing caches stay valid.
PREPROC_VERSION = 1
RFG_URL = "https://github.com/justinengelmann/RETFound_Green/releases/download/v0.1/retfoundgreen_statedict.pth"
# How a photo (BRSET: wider than tall) becomes the s x s model input.
RESIZE = {
    "crop": lambda img, s: TF.center_crop(TF.resize(img, s), s),  # short side -> s, centre square: side edges are cut
    "squash": lambda img, s: TF.resize(img, [s, s]),  # whole photo, aspect ratio not kept
    # whole photo centred on a black square of its long side (center_crop pads with 0), aspect ratio kept
    "pad": lambda img, s: TF.resize(TF.center_crop(img, max(img.size)), [s, s]),
}
# params_m: parameter count in millions; the selection rule prefers the lighter of two tied backbones.
BACKBONES = {
    "dinov2_s": {"timm": "vit_small_patch14_dinov2.lvd142m", "dim": 384, "params_m": 22,
                 "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "resize": "crop"},
    "retfound_green": {"timm": "vit_small_patch14_reg4_dinov2", "url": RFG_URL, "dim": 384, "params_m": 22,
                       "mean": (0.5,) * 3, "std": (0.5,) * 3, "resize": "squash"},
    "dinov2_b": {"timm": "vit_base_patch14_dinov2.lvd142m", "dim": 768, "params_m": 86,
                 "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "resize": "crop"},
}
for _how in ("squash", "pad"):  # same weights and pooling as dinov2_b; own cache folder through the name
    BACKBONES[f"dinov2_b_{_how}"] = {**BACKBONES["dinov2_b"], "resize": _how}


def _field(a, t):
    """Retina field of an RGB array: pixels above t (0..255) in the red channel or in the mean of the three channels."""
    return (a[..., 0] > t) | (a[..., 0].astype(np.uint16) + a[..., 1] + a[..., 2] > 3 * t)  # mean > t, in integers


def retina(img, s, p):
    """Crop to the bounding box of the retina field, then pad to a square and resize: the black margins go, the
    retina fills the input and none of it is cut. Retina field: _field with p["retina_threshold"]. A photo with no
    such pixel is left whole."""
    lit = _field(np.asarray(img), p["retina_threshold"])
    ys, xs = np.flatnonzero(lit.any(1)), np.flatnonzero(lit.any(0))
    if len(ys):
        img = img.crop((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))
    return RESIZE["pad"](img, s)


def clahe(img, s, p):
    """retina, then CLAHE (OpenCV) on the L channel of LAB; the colour channels a and b are kept."""
    import cv2  # only these two inputs need OpenCV

    lab = cv2.cvtColor(np.asarray(retina(img, s, p)), cv2.COLOR_RGB2LAB)
    eq = cv2.createCLAHE(clipLimit=p["clahe_clip_limit"], tileGridSize=(p["clahe_tile"],) * 2)
    lab[..., 0] = eq.apply(np.ascontiguousarray(lab[..., 0]))
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def graham(img, s, p):
    """retina, then Ben Graham's local-average subtraction (Kaggle Diabetic Retinopathy Detection 2015 report):
    4 * img - 4 * blur + 128, rounded and cut to 0..255, with a Gaussian blur of sigma = s / p["graham_sigma_div"].
    As in his code, everything outside a centred circle of p["graham_mask_radius"] times the half side is set to
    grey (128).

    The blur is taken inside the retina field only: blur = GaussianBlur(img * m) / GaussianBlur(m), with m = 1 in
    the field and 0 in the background. A plain blur averages retina with the black background (the corners, and
    the padding where the photo cuts the retina) and leaves a bright band inside the retina that the circle does
    not cover; the normalised blur is the local average of retina pixels, so no band appears and nothing of the
    retina has to be masked for it. The background is grey as well.
    Background: the pixels outside the retina field (_field, the threshold of the retina crop) that are connected
    to the border of the input; a dark spot inside the retina is not background. m is shrunk by GRAHAM_RIM pixels:
    the outermost pixels of the resized field are mixtures of retina and black, and they would pull the local
    average down."""
    import cv2

    a = np.asarray(retina(img, s, p))
    sigma = s / p["graham_sigma_div"]
    dark = cv2.connectedComponents((~_field(a, p["retina_threshold"])).astype(np.uint8))[1]  # 0: the retina field
    rim = np.unique(np.concatenate([dark[0], dark[-1], dark[:, 0], dark[:, -1]]))
    m = (~np.isin(dark, rim[rim > 0])).astype(np.float32)
    k = round(s * GRAHAM_RIM)
    if k:
        m = cv2.erode(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    a = a.astype(np.float32)
    blur = cv2.GaussianBlur(a * m[..., None], (0, 0), sigma) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-6)[..., None]
    out = np.clip(np.rint(4 * a - 4 * blur + 128), 0, 255)
    keep = (np.hypot(*(np.mgrid[:s, :s] - (s - 1) / 2)) <= p["graham_mask_radius"] * s / 2) & (m > 0)
    return Image.fromarray(np.where(keep[..., None], out, 128).astype(np.uint8))


GRAHAM_RIM = 1 / 128  # share of the input side by which graham shrinks the retina field: 3 px at 392
# Part of the cache folder name of the FUNDUS inputs. Raise it when one of them changes (2: graham's blur is
# normalised inside the retina field), so embeddings made the old way are never reused.
FUNDUS_VERSION = 2
# Fundus-specific inputs of the preprocessing ablation. Unlike RESIZE they take parameters: p is the
# `preproc_ablation` block of the config (fixed before the run, not tuned).
FUNDUS = {"retina": retina, "clahe": clahe, "graham": graham}
for _how in FUNDUS:
    BACKBONES[f"dinov2_b_{_how}"] = {**BACKBONES["dinov2_b"], "resize": _how}
# crop at DINOv2's native 518 px (37 x 37 patches): this entry fixes its own input size instead of fm.image_size
BACKBONES["dinov2_b_518"] = {**BACKBONES["dinov2_b"], "image_size": 518}


def input_size(cfg, name: str) -> int:
    """fm.image_size, unless the backbone entry fixes its own (dinov2_b_518)."""
    return BACKBONES[name].get("image_size", cfg["fm"]["image_size"])


def square_input(img, spec: dict, size: int, params=None):
    """The size x size RGB image a backbone entry gets, before normalisation. params: the `preproc_ablation` block,
    needed by the FUNDUS inputs only."""
    how = spec["resize"]
    return FUNDUS[how](img, size, params) if how in FUNDUS else RESIZE[how](img, size)


def load_backbone(name: str, image_size: int, pretrained: bool = True) -> torch.nn.Module:
    """Eval-mode backbone returning one vector per image: CLS token (DINOv2) or mean patch token (RETFound-Green)."""
    import timm

    b = BACKBONES[name]
    if "url" in b:
        m = timm.create_model(b["timm"], img_size=image_size, num_classes=0)
        if pretrained:
            m.load_state_dict(torch.hub.load_state_dict_from_url(b["url"], map_location="cpu"))
        m.global_pool = "avg"  # as in the README; set after loading so the final `norm` keeps its weights
    else:
        m = timm.create_model(b["timm"], pretrained=pretrained, img_size=image_size, num_classes=0)
    return m.eval()


class Images(Dataset):
    """Square model input, made the way the backbone's `resize` says (RESIZE, FUNDUS)."""

    def __init__(self, image_ids, cfg, spec: dict, size: int):
        p = cfg["paths"]
        self.ids, self.dir, self.ext = list(image_ids), Path(p["image_dir"]), p["image_ext"]
        self.spec, self.size, self.params = spec, size, cfg.get("preproc_ablation")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(self.dir / f"{self.ids[i]}{self.ext}").convert("RGB")
        img = square_input(img, self.spec, self.size, self.params)
        return TF.normalize(TF.to_tensor(img), self.spec["mean"], self.spec["std"])


def precision(cfg) -> str:
    """fp16 under autocast on CUDA, fp32 on CPU. Part of the cache key and of the selection fingerprint."""
    return "fp16" if device_of(cfg).type == "cuda" else "fp32"


def source_id(cfg) -> str:
    """Identifies the image files. image_id alone does not: another folder or extension holds other pixels."""
    p = cfg["paths"]
    return hashlib.sha256(f"{Path(p['image_dir']).resolve()}|{p['image_ext']}".encode()).hexdigest()


def embed_dir(cfg, name: str) -> Path:
    """One folder per backbone + input size + precision + preprocessing version + image source (folder and
    extension), holding one <image_id>.npy per image. In paths.embed_cache when set (shared by pilot and full
    runs), otherwise in run_dir/embeddings (this run only). The FUNDUS inputs add a hash of their parameters and of
    FUNDUS_VERSION, so
    embeddings made with other parameters are never reused; the folder names of the other entries are unchanged."""
    root = cfg["paths"].get("embed_cache") or Path(cfg["paths"]["run_dir"]) / "embeddings"
    # ponytail: one hash of the whole block, so changing a CLAHE parameter also re-extracts retina and graham
    tag = ("_p" + hashlib.sha256(json.dumps([cfg["preproc_ablation"], FUNDUS_VERSION], sort_keys=True).encode()).hexdigest()[:8]
           if BACKBONES[name]["resize"] in FUNDUS else "")
    return Path(root) / (f"{name}_{input_size(cfg, name)}px_{precision(cfg)}_v{PREPROC_VERSION}_"
                         f"{source_id(cfg)[:12]}{tag}")


def check_ids(ids):
    """An image_id becomes a file name in the cache folder. Anything but a plain name (path separators, `..`, a
    drive letter, empty) is refused, so no per-image file can land outside the cache, e.g. in a reports folder."""
    n = sum(not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", i) or ".." in i for i in ids)
    if n:
        raise SystemExit(f"{n} image_id value(s) are not a plain file name (letters, digits, '_', '-', '.'; no "
                         "path separators or '..'): they cannot be used as embedding cache file names")


def read_row(d: Path, image_id: str) -> np.ndarray:
    """The only place cached embeddings are read: one image at a time, so ids that were not asked for stay unread."""
    check_ids([image_id])
    # ponytail: one small file per image (about 7 ms per read measured on Windows); a memory-mapped matrix with an
    # id index would be faster if full-cohort reads get slow
    return np.load(d / f"{image_id}.npy")


def check_embeddings(E: np.ndarray, n: int, dim: int, name: str):
    if E.shape != (n, dim):
        raise SystemExit(f"{name}: embedding shape {E.shape}, expected ({n}, {dim})")
    if not np.isfinite(E).all():
        raise SystemExit(f"{name}: {int((~np.isfinite(E)).any(1).sum())} embedding(s) contain NaN/inf")
    if n > 1 and np.ptp(E, axis=0).max() == 0:
        raise SystemExit(f"{name}: all embeddings are identical (broken input or preprocessing)")


def extract(name: str, image_ids, cfg) -> tuple[np.ndarray, dict]:
    """Embeddings for image_ids (row order kept). Ids with a file in the cache folder are read from it; only the
    missing ones are extracted and saved. Files of other ids are neither read nor rewritten."""
    fm, ids = cfg["fm"], [str(i) for i in image_ids]
    spec, size = BACKBONES[name], input_size(cfg, name)
    device = device_of(cfg)
    cuda = device.type == "cuda"
    check_ids(ids)  # before any file is listed, read or created
    d = embed_dir(cfg, name)
    have = {f.name[:-4] for f in os.scandir(d) if f.name.endswith(".npy")} if d.is_dir() else set()  # names only
    new = [i for i in dict.fromkeys(ids) if i not in have]
    secs, peak, fresh = 0.0, None, {}
    if new:
        model = load_backbone(name, size).to(device)
        dl = DataLoader(Images(new, cfg, spec, size), batch_size=fm["batch_size"], num_workers=fm["num_workers"],
                        pin_memory=cuda)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0, out = time.perf_counter(), []
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
            for k, x in enumerate(dl):
                out.append(model(x.to(device, non_blocking=True)).float().cpu())
                if k % 20 == 0:
                    print(f"  [{name}] batch {k + 1}/{len(dl)}", flush=True)
        if cuda:
            torch.cuda.synchronize()
            peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        secs = round(time.perf_counter() - t0, 1)
        E_new = torch.cat(out).numpy().astype(np.float32)
        check_embeddings(E_new, len(new), spec["dim"], name)  # nothing broken enters the cache
        # ponytail: saved after the whole backbone pass, so an interrupted extraction starts over; save per batch
        # if that hurts
        d.mkdir(parents=True, exist_ok=True)
        for i, row in zip(new, E_new):  # per-image: run dir / embed cache only
            tmp = d / f"{i}.tmp"
            with open(tmp, "wb") as fh:
                np.save(fh, row)
            os.replace(tmp, d / f"{i}.npy")
        fresh = dict(zip(new, E_new))
        del model
        if cuda:
            torch.cuda.empty_cache()
    E = np.stack([fresh[i] if i in fresh else read_row(d, i) for i in ids])
    check_embeddings(E, len(ids), spec["dim"], name)
    meta = {"backbone": name, "timm_model": spec["timm"], "dim": spec["dim"], "image_size": size,
            "params_m": spec["params_m"], "device": str(device), "fp16": cuda, "batch_size": fm["batch_size"],
            "n_images": len(ids), "n_reused": len(ids) - len(new), "n_extracted": len(new),
            "extract_seconds": secs, "peak_gpu_mb": peak}  # time and memory of this run's extraction only
    print(f"{name}: {len(ids)} embeddings, {meta['n_reused']} reused from {d}, {len(new)} extracted in {secs} s, "
          f"peak GPU {peak} MB")
    return E, meta
