"""Frozen foundation-model embeddings (DINOv2-S/14, DINOv2-B/14, RETFound-Green), saved to run_dir for reuse.

All three load through timm. The DINOv2 weights are timm's port of Meta's release; on a 518 px grid they give the
same CLS output as torch.hub facebookresearch/dinov2 (checked once, max abs diff 0), and at 392 px they differ only
by the position-embedding interpolation. RETFound-Green follows its README (github.com/justinengelmann/RETFound_Green,
weights v0.1, non-commercial research licence): 392 px squash resize, mean/std 0.5, average of the patch tokens."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import IMAGENET_MEAN, IMAGENET_STD
from .train import device_of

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


def paths(run_dir, name) -> tuple[Path, Path, Path]:
    d = Path(run_dir) / "embeddings"
    return d / f"{name}.npy", d / f"{name}.ids.txt", d / f"{name}.json"


def check_embeddings(E: np.ndarray, n: int, dim: int, name: str):
    if E.shape != (n, dim):
        raise SystemExit(f"{name}: embedding shape {E.shape}, expected ({n}, {dim})")
    if not np.isfinite(E).all():
        raise SystemExit(f"{name}: {int((~np.isfinite(E)).any(1).sum())} embedding(s) contain NaN/inf")
    if n > 1 and np.ptp(E, axis=0).max() == 0:
        raise SystemExit(f"{name}: all embeddings are identical (broken input or preprocessing)")


def extract(name: str, image_ids, cfg) -> tuple[np.ndarray, dict]:
    """Embeddings for image_ids (row order kept), cached in run_dir/embeddings; recomputed when ids or size change."""
    fm, ids = cfg["fm"], list(image_ids)
    spec, size = BACKBONES[name], fm["image_size"]
    f_npy, f_ids, f_meta = paths(cfg["paths"]["run_dir"], name)
    if f_npy.exists() and f_ids.exists() and f_meta.exists():
        meta = json.loads(f_meta.read_text())
        if f_ids.read_text().split() == ids and meta["image_size"] == size:
            E = np.load(f_npy)
            check_embeddings(E, len(ids), spec["dim"], name)
            print(f"{name}: reusing {f_npy}")
            return E, meta
    device = device_of(cfg)
    model = load_backbone(name, size).to(device)
    dl = DataLoader(Images(ids, cfg, spec, size), batch_size=fm["batch_size"], num_workers=fm["num_workers"],
                    pin_memory=device.type == "cuda")
    cuda = device.type == "cuda"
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
    E = torch.cat(out).numpy().astype(np.float32)
    check_embeddings(E, len(ids), spec["dim"], name)
    meta = {"backbone": name, "timm_model": spec["timm"], "dim": spec["dim"], "image_size": size,
            "params_m": spec["params_m"], "device": str(device), "fp16": cuda, "batch_size": fm["batch_size"],
            "n_images": len(ids), "extract_seconds": round(time.perf_counter() - t0, 1),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None}
    f_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(f_npy, E)  # per-image: run dir only
    f_ids.write_text("".join(f"{i}\n" for i in ids))
    f_meta.write_text(json.dumps(meta, indent=2))
    print(f"{name}: {E.shape} in {meta['extract_seconds']} s, peak GPU {meta['peak_gpu_mb']} MB")
    del model
    if cuda:
        torch.cuda.empty_cache()
    return E, meta
