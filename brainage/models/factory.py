from __future__ import annotations

import torch.nn as nn

from .resnet3d import ResNet3D
from .sfcn import SFCN
from .soft_labels import AgeBins


def build_model(cfg, bins: AgeBins | None = None, name: str | None = None) -> nn.Module:
    m = cfg["model"]
    bins = bins or AgeBins.from_config(cfg)
    name = name or m.get("name", "sfcn")
    if name == "sfcn":
        return SFCN(bins.n, channels=m["channels"], dropout=m.get("dropout", 0.5))
    if name == "resnet3d":
        width = max(8, int(m["channels"][0]))
        return ResNet3D(bins.n, channels=(width, 2 * width, 4 * width, 8 * width), dropout=m.get("dropout", 0.5))
    raise ValueError(f"unknown model {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
