"""Age bins and soft (Gaussian) labels, as in Peng et al. (2021)."""
from __future__ import annotations

import numpy as np
import torch


class AgeBins:
    def __init__(self, lo: float, hi: float, step: float = 1.0, sigma: float = 1.0):
        self.lo, self.hi, self.step, self.sigma = lo, hi, step, sigma
        self.centres = np.arange(lo, hi, step) + step / 2.0
        self.n = len(self.centres)

    @classmethod
    def from_config(cls, cfg) -> "AgeBins":
        m = cfg["model"]
        lo, hi = m["bin_range"]
        return cls(float(lo), float(hi), float(m.get("bin_step", 1.0)), float(m.get("soft_label_sigma", 1.0)))

    def soft_labels(self, ages: torch.Tensor) -> torch.Tensor:
        """Gaussian centred on the true age, discretised over the bins (rows sum to 1)."""
        c = torch.as_tensor(self.centres, dtype=torch.float32, device=ages.device)
        d = torch.exp(-0.5 * ((ages[:, None].float() - c[None, :]) / self.sigma) ** 2)
        return d / d.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def expectation(self, probs: torch.Tensor) -> torch.Tensor:
        """Predicted age = probability-weighted average of bin centres."""
        c = torch.as_tensor(self.centres, dtype=probs.dtype, device=probs.device)
        return probs @ c

    def spread(self, probs: torch.Tensor) -> torch.Tensor:
        """SD of the predicted age distribution (a per-pass aleatoric uncertainty)."""
        c = torch.as_tensor(self.centres, dtype=probs.dtype, device=probs.device)
        mu = probs @ c
        return torch.sqrt((probs * (c[None, :] - mu[:, None]) ** 2).sum(1).clamp_min(0))
