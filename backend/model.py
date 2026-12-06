"""Vision models, transforms and the labelled-folder dataset.

Two backbones:
  * "resnet18" – ImageNet-pretrained ResNet-18 (transfer learning, best for small data)
  * "scratch"  – a compact residual CNN trained from random init

Both share a dynamic classification head sized to however many classes exist.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

from config import ALLOWED_EXT, IMG_SIZE, MEAN, STD


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip = (
            nn.Identity()
            if stride == 1 and cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class ScratchBackbone(nn.Module):
    """~1.2M-parameter residual CNN. Outputs a pooled 256-d feature vector."""

    out_features = 256

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True)
        )
        self.stages = nn.Sequential(
            ResidualBlock(32, 64, 2),
            ResidualBlock(64, 64),
            ResidualBlock(64, 128, 2),
            ResidualBlock(128, 128),
            ResidualBlock(128, 256, 2),
            ResidualBlock(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return torch.flatten(self.pool(self.stages(self.stem(x))), 1)


def _resnet18_backbone(pretrained: bool) -> tuple[nn.Module, int]:
    weights = None
    if pretrained:
        try:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
        except AttributeError:  # very old torchvision
            weights = None
    try:
        net = models.resnet18(weights=weights)
    except Exception as exc:  # offline / download failure → random init
        print(f"[model] could not load pretrained weights ({exc}); using random init")
        net = models.resnet18(weights=None)
    feat = net.fc.in_features
    net.fc = nn.Identity()
    return net, feat


class VisionNet(nn.Module):
    """Backbone + dynamic head. `num_classes` is set from the dataset at train time."""

    def __init__(self, num_classes: int, backbone: str = "resnet18", pretrained: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "resnet18":
            self.backbone, feat = _resnet18_backbone(pretrained)
        elif backbone == "scratch":
            self.backbone, feat = ScratchBackbone(), ScratchBackbone.out_features
        else:
            raise ValueError(f"unknown backbone '{backbone}'")
        self.head = self._make_head(feat, num_classes, dropout)
        self.feat_dim = feat

    @staticmethod
    def _make_head(feat: int, n: int, dropout: float) -> nn.Module:
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, n))

    def reset_head(self, num_classes: int, dropout: float = 0.3) -> None:
        """Swap in a fresh head when the user adds/removes classes."""
        self.head = self._make_head(self.feat_dim, num_classes, dropout)

    def forward(self, x):
        return self.head(self.backbone(x))

    def param_groups(self, lr: float, backbone_lr_mult: float = 0.1):
        """Lower LR on a pretrained backbone, full LR on the new head."""
        mult = backbone_lr_mult if self.backbone_name == "resnet18" else 1.0
        return [
            {"params": self.backbone.parameters(), "lr": lr * mult},
            {"params": self.head.parameters(), "lr": lr},
        ]


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def train_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def load_image(path: Path) -> Image.Image:
    """Load RGB image and crop to the optional bounding box stored next to it."""
    img = Image.open(path).convert("RGB")
    box_file = path.with_suffix(".json")
    if box_file.exists():
        try:
            b = json.loads(box_file.read_text())["bbox"]  # normalised [x, y, w, h] in 0..1
            W, H = img.size
            x0, y0 = int(b[0] * W), int(b[1] * H)
            x1, y1 = int((b[0] + b[2]) * W), int((b[1] + b[3]) * H)
            if x1 - x0 > 8 and y1 - y0 > 8:
                img = img.crop((x0, y0, x1, y1))
        except (KeyError, ValueError, TypeError, IndexError):
            pass
    return img


class FolderDataset(Dataset):
    """data/samples/<class_name>/<image>[.json bbox]"""

    def __init__(self, root: Path, samples: list[tuple[Path, int]] | None = None,
                 transform=None):
        self.root = Path(root)
        self.classes = sorted(
            d.name for d in self.root.iterdir()
            if d.is_dir() and any(f.suffix.lower() in ALLOWED_EXT for f in d.iterdir())
        )
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = samples if samples is not None else [
            (f, self.class_to_idx[c])
            for c in self.classes
            for f in sorted((self.root / c).iterdir())
            if f.suffix.lower() in ALLOWED_EXT
        ]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = load_image(path)
        return (self.transform(img) if self.transform else img), label
