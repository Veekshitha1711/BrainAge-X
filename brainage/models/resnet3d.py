"""A compact 3D ResNet baseline (ResNet-10 style) with the same age-bin output head as SFCN."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock3d(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv3d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm3d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.short is None else self.short(x)), inplace=True)


class ResNet3D(nn.Module):
    def __init__(self, n_bins: int, channels=(16, 32, 64, 128), dropout: float = 0.5):
        super().__init__()
        c0 = channels[0]
        self.stem = nn.Sequential(nn.Conv3d(1, c0, 5, stride=1, padding=2, bias=False), nn.BatchNorm3d(c0),
                                  nn.ReLU(inplace=True), nn.MaxPool3d(2))
        layers, cin = [], c0
        for i, c in enumerate(channels):
            layers.append(BasicBlock3d(cin, c, stride=1 if i == 0 else 2))
            cin = c
        self.features = nn.ModuleList([self.stem, *layers])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, n_bins)

    def forward(self, x, return_features: int | None = None):
        feats = None
        for i, blk in enumerate(self.features):
            x = blk(x)
            if return_features is not None and i + 1 == return_features:
                feats = x
        x = F.adaptive_avg_pool3d(x, 1).flatten(1)
        logp = F.log_softmax(self.fc(self.dropout(x)), dim=1)
        return (logp, feats) if return_features is not None else logp

    def feature_block(self, idx: int) -> nn.Module:
        return self.features[idx - 1]
