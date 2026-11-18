"""Frozen foundation-model embeddings (DINOv2-S/14, DINOv2-B/14, RETFound-Green), cached per image for reuse.

All three load through timm. The DINOv2 weights are timm's port of Meta's release; on a 518 px grid they give the
same CLS output as torch.hub facebookresearch/dinov2 (checked once, max abs diff 0), and at 392 px they differ only
by the position-embedding interpolation. RETFound-Green follows its README (github.com/justinengelmann/RETFound_Green,
weights v0.1, non-commercial research licence): 392 px squash resize, mean/std 0.5, average of the patch tokens."""
import os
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
# pooling or weights change, so embeddings made the old way are never reused.
PREPROC_VERSION = 1
RFG_URL = "https://github.com/justinengelmann/RETFound_Green/releases/download/v0.1/retfoundgreen_statedict.pth"
# params_m: parameter count in millions; the selection rule prefers the lighter of two tied backbones.
BACKBONES = {
    "dinov2_s": {"timm": "vit_small_patch14_dinov2.lvd142m", "dim": 384, "params_m": 22,
                 "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "squash": False},
    "retfound_green": {"timm": "vit_small_patch14_reg4_dinov2", "url": RFG_URL, "dim": 384, "params_m": 22,
                       "mean": (0.5,) * 3, "std": (0.5,) * 3, "squash": True},
    "dinov2_b": {"timm": "vit_base_patch14_dinov2.lvd142m", "dim": 768, "params_m": 86,
                 "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "squash": False},
}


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
    """Square model input: squash resize (RETFound-Green README) or short-side resize + centre crop (DINOv2)."""

    def __init__(self, image_ids, cfg, spec: dict, size: int):
        p = cfg["paths"]
        self.ids, self.dir, self.ext = list(image_ids), Path(p["image_dir"]), p["image_ext"]
        self.spec, self.size = spec, size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(self.dir / f"{self.ids[i]}{self.ext}").convert("RGB")
        s = self.size
        img = TF.resize(img, [s, s]) if self.spec["squash"] else TF.center_crop(TF.resize(img, s), s)
        return TF.normalize(TF.to_tensor(img), self.spec["mean"], self.spec["std"])


def cache_file(cfg, name: str, fp16: bool) -> Path:
    """One file per backbone + input size + precision + preprocessing version; its rows are keyed by image_id.
    In paths.embed_cache when set (shared by pilot and full runs), otherwise in run_dir/embeddings (this run only)."""
    root = cfg["paths"].get("embed_cache") or Path(cfg["paths"]["run_dir"]) / "embeddings"
    return Path(root) / f"{name}_{cfg['fm']['image_size']}px_{'fp16' if fp16 else 'fp32'}_v{PREPROC_VERSION}.npz"


def check_embeddings(E: np.ndarray, n: int, dim: int, name: str):
    if E.shape != (n, dim):
        raise SystemExit(f"{name}: embedding shape {E.shape}, expected ({n}, {dim})")
    if not np.isfinite(E).all():
        raise SystemExit(f"{name}: {int((~np.isfinite(E)).any(1).sum())} embedding(s) contain NaN/inf")
    if n > 1 and np.ptp(E, axis=0).max() == 0:
        raise SystemExit(f"{name}: all embeddings are identical (broken input or preprocessing)")


def extract(name: str, image_ids, cfg) -> tuple[np.ndarray, dict]:
    """Embeddings for image_ids (row order kept). Ids already in the cache file are reused; only the missing ones
    are extracted and appended to it."""
    fm, ids = cfg["fm"], [str(i) for i in image_ids]
    spec, size = BACKBONES[name], fm["image_size"]
    device = device_of(cfg)
    cuda = device.type == "cuda"
    f, src = cache_file(cfg, name, cuda), str(Path(cfg["paths"]["image_dir"]).resolve())
    cached, E_all = [], np.empty((0, spec["dim"]), np.float32)
    if f.exists():
        with np.load(f) as z:
            if str(z["image_dir"]) != src:  # image_id alone does not identify an image across datasets
                raise SystemExit(f"{f} holds embeddings of images from {z['image_dir']}, not {src}: "
                                 "set paths.embed_cache to another folder")
            cached, E_all = z["ids"].tolist(), z["E"]
    row = {i: k for k, i in enumerate(cached)}
    new = [i for i in dict.fromkeys(ids) if i not in row]
    secs, peak = 0.0, None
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
        row.update({i: len(cached) + k for k, i in enumerate(new)})
        cached, E_all = cached + new, np.concatenate([E_all, E_new])
        # ponytail: saved once per backbone, so an interrupted extraction starts over; save in chunks if that hurts
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, E=E_all, ids=np.array(cached), image_dir=np.array(src))  # per-image: run dir / embed cache only
        os.replace(tmp, f)
        del model
        if cuda:
            torch.cuda.empty_cache()
    E = E_all[[row[i] for i in ids]]
    check_embeddings(E, len(ids), spec["dim"], name)
    meta = {"backbone": name, "timm_model": spec["timm"], "dim": spec["dim"], "image_size": size,
            "params_m": spec["params_m"], "device": str(device), "fp16": cuda, "batch_size": fm["batch_size"],
            "n_images": len(ids), "n_reused": len(ids) - len(new), "n_extracted": len(new),
            "extract_seconds": secs, "peak_gpu_mb": peak}  # time and memory of this run's extraction only
    print(f"{name}: {len(ids)} embeddings, {meta['n_reused']} reused from {f}, {len(new)} extracted in {secs} s, "
          f"peak GPU {peak} MB")
    return E, meta
