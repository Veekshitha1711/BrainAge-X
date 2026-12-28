"""Simple Fully Convolutional Network (SFCN) for brain-age prediction.

Peng H., Gong W., Beckmann C. F., Vedaldi A., Smith S. M. "Accurate brain age prediction with
lightweight deep neural networks." Medical Image Analysis 68 (2021) 101871.

Five blocks of [3x3x3 conv -> BatchNorm -> max-pool -> ReLU] (32-64-128-256-256 channels in
the full model), a 1x1x1 conv block, global average pooling, dropout, and a 1x1x1 conv that
outputs log-probabilities over one-year age bins. About 3 M parameters at full width.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin: int, cout: int, pool: bool = True, kernel: int = 3) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv3d(cin, cout, kernel, padding=kernel // 2), nn.BatchNorm3d(cout)]
    if pool:
        layers.append(nn.MaxPool3d(2, stride=2))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class SFCN(nn.Module):
    def __init__(self, n_bins: int, channels=(32, 64, 128, 256, 256, 64), dropout: float = 0.5):
        super().__init__()
        ch = list(channels)
        blocks = []
        cin = 1
        for i, c in enumerate(ch):
            last = i == len(ch) - 1
            blocks.append(conv_block(cin, c, pool=not last, kernel=1 if last else 3))
            cin = c
        self.features = nn.ModuleList(blocks)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Conv3d(cin, n_bins, kernel_size=1)

    def forward(self, x: torch.Tensor, return_features: int | None = None):
        feats = None
        for i, blk in enumerate(self.features):
            x = blk(x)
            if return_features is not None and i + 1 == return_features:
                feats = x
        x = F.adaptive_avg_pool3d(x, 1)
        x = self.dropout(x)
        x = self.classifier(x).flatten(1)
        logp = F.log_softmax(x, dim=1)
        return (logp, feats) if return_features is not None else logp

    def feature_block(self, idx: int) -> nn.Module:
        """1-based index of a conv block (for Grad-CAM hooks)."""
        return self.features[idx - 1]
