"""Saliency for brain-age CNNs (Sec. 8.5): 3D Grad-CAM and occlusion sensitivity.

Both target the *predicted age* (the expectation over age bins), so maps answer "which
regions pushed this brain's predicted age up?". Values are summarised over atlas regions.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..atlas import REGIONS
from ..models.soft_labels import AgeBins


def grad_cam(model, x: torch.Tensor, bins: AgeBins, block: int) -> np.ndarray:
    """Signed 3D Grad-CAM for the predicted age. ``x``: (1, 1, D, H, W). Returns (D, H, W)."""
    model.eval()
    x = x.clone().requires_grad_(False)
    logp, feats = model(x, return_features=block)
    feats.retain_grad()
    age = bins.expectation(logp.exp())
    model.zero_grad(set_to_none=True)
    age.sum().backward()
    grads = feats.grad                                  # (1, C, d, h, w)
    weights = grads.mean(dim=(2, 3, 4), keepdim=True)   # channel importance
    cam = (weights * feats).sum(dim=1, keepdim=True).detach()
    cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)[0, 0]
    return cam.cpu().numpy()


@torch.no_grad()
def occlusion(model, x: torch.Tensor, bins: AgeBins, patch: int, stride: int, batch: int = 32) -> np.ndarray:
    """Occlusion sensitivity: drop in predicted age when a cube is replaced by the mean (0)
    intensity. Positive values = the region made the brain look OLDER."""
    model.eval()
    base = bins.expectation(model(x).exp()).item()
    D, H, W = x.shape[2:]
    starts = [list(range(0, max(n - patch, 0) + 1, stride)) for n in (D, H, W)]
    for s, n in zip(starts, (D, H, W)):  # make sure the far edge is covered
        if s[-1] + patch < n:
            s.append(n - patch)
    coords = [(i, j, k) for i in starts[0] for j in starts[1] for k in starts[2]]
    acc = torch.zeros((D, H, W))
    cnt = torch.zeros((D, H, W))
    for b0 in range(0, len(coords), batch):
        chunk = coords[b0:b0 + batch]
        xb = x.repeat(len(chunk), 1, 1, 1, 1)
        for n, (i, j, k) in enumerate(chunk):
            xb[n, :, i:i + patch, j:j + patch, k:k + patch] = 0.0
        ages = bins.expectation(model(xb).exp()).cpu()
        for n, (i, j, k) in enumerate(chunk):
            acc[i:i + patch, j:j + patch, k:k + patch] += base - ages[n].item()
            cnt[i:i + patch, j:j + patch, k:k + patch] += 1
    return (acc / cnt.clamp_min(1)).numpy()


def region_summary(saliency: np.ndarray, atlas: np.ndarray, positive_only: bool = True) -> dict[str, dict]:
    """Mean saliency per atlas region and each region's share of the total positive saliency."""
    s = np.clip(saliency, 0, None) if positive_only else saliency
    out = {}
    total = sum(float(s[atlas == lab].sum()) for lab in REGIONS) + 1e-12
    for lab, name in REGIONS.items():
        m = atlas == lab
        if not m.any():
            continue
        out[name] = {"mean": float(s[m].mean()), "share": float(s[m].sum() / total)}
    return out


def normalise_map(m: np.ndarray, mask: np.ndarray, pct: float = 99.0) -> np.ndarray:
    """Scale a saliency map to [-1, 1] by a robust maximum inside the brain mask."""
    v = np.abs(m[mask])
    scale = np.percentile(v, pct) if v.size else 1.0
    out = np.clip(m / (scale + 1e-12), -1, 1)
    out[~mask] = 0
    return out.astype(np.float32)
