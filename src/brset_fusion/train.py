import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import FundusDataset
from .models import FusionModel, ImageModel


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_of(cfg) -> torch.device:
    d = cfg["train"]["device"]
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d)


def build(kind: str, n_meta: int, pretrained: bool) -> nn.Module:
    return ImageModel(pretrained) if kind == "image" else FusionModel(n_meta, pretrained)


def _loader(df, X, cfg, train, device, seed):
    t = cfg["train"]
    ds = FundusDataset(df["image_id"], X, df["y"].to_numpy(), cfg, train)
    return DataLoader(ds, batch_size=t["batch_size"], shuffle=train, num_workers=t["num_workers"],
                      pin_memory=device.type == "cuda", persistent_workers=t["num_workers"] > 0,
                      generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def predict(model, loader, device, amp) -> np.ndarray:
    model.eval()
    out = []
    for img, meta, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out.append(model(img.to(device), meta.to(device)).float().cpu())
    return torch.cat(out).numpy()


def fit(model, dl_fit, dl_val, y_fit, y_val, cfg, ckpt, tag, val="val_a", lr=None) -> tuple[float, int]:
    """Class-weighted BCE + AdamW on dl_fit, early stopping on the AUROC of dl_val. The best weights end up in
    `model` and `ckpt`. Returns that AUROC and the number of epochs run. lr: train.lr unless given."""
    t, device = cfg["train"], device_of(cfg)
    amp = t["amp"] and device.type == "cuda"
    pos_weight = torch.tensor((y_fit == 0).sum() / max((y_fit == 1).sum(), 1), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"] if lr is None else lr, weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, bad = -np.inf, 0
    for epoch in range(t["epochs"]):
        model.train()
        for img, meta, yb in dl_fit:
            img, meta, yb = img.to(device), meta.to(device), yb.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(model(img, meta), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        auc = roc_auc_score(y_val, predict(model, dl_val, device, amp)) if len(set(y_val)) == 2 else np.nan
        print(f"  [{tag}] epoch {epoch + 1}: {val} AUROC {auc:.4f}", flush=True)
        score = -1.0 if np.isnan(auc) else auc
        if score > best:
            best, bad = score, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= t["patience"]:
                break
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return float(best), epoch + 1


def train_net(kind, df, X, cfg, seed, ckpt) -> dict:
    """Train on split=='train', early-stop on val_a AUROC, return logits for val_a, val_b and test rows."""
    t, device = cfg["train"], device_of(cfg)
    amp = t["amp"] and device.type == "cuda"
    set_seed(seed)
    model = build(kind, X.shape[1], t["pretrained"]).to(device)
    m = {s: (df["split"] == s).to_numpy() for s in ("train", "val_a", "val_b", "test")}
    dl = {s: _loader(df[m[s]], X[m[s]], cfg, s == "train", device, seed) for s in m}
    y = df["y"].to_numpy()
    fit(model, dl["train"], dl["val_a"], y[m["train"]], y[m["val_a"]], cfg, ckpt, f"{kind} seed {seed}")
    return {s: predict(model, dl[s], device, amp) for s in ("val_a", "val_b", "test")}
