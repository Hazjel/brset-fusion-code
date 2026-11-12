import torch
import torch.nn as nn
import torchvision.models as tvm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EMBED = 1280  # EfficientNet-B0 pooled features


def _backbone(pretrained: bool) -> nn.Module:
    m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier = nn.Identity()
    return m


class ImageModel(nn.Module):
    """(2) image-only."""

    def __init__(self, pretrained: bool):
        super().__init__()
        self.backbone = _backbone(pretrained)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(EMBED, 1))

    def forward(self, x, meta=None):
        return self.head(self.backbone(x)).squeeze(1)


class FusionModel(nn.Module):
    """(4) intermediate fusion: image embedding concatenated with a metadata MLP, trained end to end."""

    def __init__(self, n_meta: int, pretrained: bool, hidden: int = 32):
        super().__init__()
        self.backbone = _backbone(pretrained)
        self.meta = nn.Sequential(nn.Linear(n_meta, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(EMBED + hidden, 256), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x, meta):
        return self.head(torch.cat([self.backbone(x), self.meta(meta)], 1)).squeeze(1)


def logistic():
    """(1) metadata LR and (3) late-fusion LR."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
