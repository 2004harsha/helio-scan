"""Classifiers that return logits and the class activation maps behind them."""

from __future__ import annotations

import torch
from torch import nn

# name: (timm id, input size). All use global average pooling, so the class activation
# map is the exact evidence behind each logit rather than an after-the-fact approximation.
PRETRAINED = {
    "convnext": ("convnext_tiny.fb_in22k_ft_in1k", 224),
    "resnet18": ("resnet18.a1_in1k", 224),
}
SCRATCH_SIZE = 192


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout),
        )
        self.skip = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class CamClassifier(nn.Module):
    """backbone -> norm -> dropout -> 1x1 conv = class maps -> average = logits."""

    def __init__(self, backbone: nn.Module, channels: int, classes: int, dropout: float = 0.3):
        super().__init__()
        self.backbone = backbone
        self.norm = nn.GroupNorm(1, channels)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Conv2d(channels, classes, 1)

    def forward(self, x):
        # timm models expose forward_features: the spatial map before any pooling.
        features = getattr(self.backbone, "forward_features", self.backbone)(x)
        cam = self.head(self.drop(self.norm(features)))
        return cam.mean((2, 3)), cam


def build(name: str, classes: int) -> tuple[nn.Module, int]:
    """Return (model, input size). `scratch` needs no download; the others fetch weights via timm."""
    if name == "scratch":
        widths = [32, 64, 128, 256]
        layers: list[nn.Module] = [nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True)]
        for cin, cout in zip([32, *widths], widths):
            layers.append(Block(cin, cout, 2))
        return CamClassifier(nn.Sequential(*layers), widths[-1], classes), SCRATCH_SIZE

    try:
        import timm
    except ImportError as e:
        raise SystemExit(f"'{name}' needs timm: pip install -r requirements-train.txt") from e
    timm_id, size = PRETRAINED[name]
    backbone = timm.create_model(timm_id, pretrained=True, num_classes=0, global_pool="")
    return CamClassifier(backbone, backbone.num_features, classes), size
