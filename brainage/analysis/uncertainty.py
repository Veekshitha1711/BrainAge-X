"""Prediction uncertainty from Monte Carlo dropout and deep ensembles (Sec. 8.6).

For an ensemble of M networks, each sampled T times with dropout on:
  * epistemic (model) variance  = variance of all M*T predictions
      - split into: between-member variance (deep ensemble) and mean within-member
        variance (MC dropout)
  * aleatoric (data) variance   = mean variance of each pass's predicted age distribution
  * total SD                    = sqrt(epistemic + aleatoric)
Scans whose SD exceeds a high percentile of the healthy validation SDs are flagged.
"""
from __future__ import annotations

import numpy as np


def combine(mc: np.ndarray, spread: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """``mc``: (M, N, T) MC-dropout ages per ensemble member; ``spread``: (M, N) per-member SDs
    of the predicted bin distribution. Returns per-subject mean and SD components."""
    mc = np.asarray(mc, float)
    M, N, T = mc.shape
    member_mean = mc.mean(axis=2)                 # (M, N)
    within = mc.var(axis=2).mean(axis=0)          # MC-dropout component
    between = member_mean.var(axis=0) if M > 1 else np.zeros(N)
    epistemic = mc.transpose(1, 0, 2).reshape(N, M * T).var(axis=1)
    aleatoric = (np.asarray(spread, float) ** 2).mean(axis=0) if spread is not None else np.zeros(N)
    return {
        "mean": member_mean.mean(axis=0),
        "sd_mc_dropout": np.sqrt(within),
        "sd_ensemble": np.sqrt(between),
        "sd_epistemic": np.sqrt(epistemic),
        "sd_aleatoric": np.sqrt(aleatoric),
        "sd_total": np.sqrt(epistemic + aleatoric),
    }


def flag_threshold(sd_total_healthy: np.ndarray, percentile: float = 95.0) -> float:
    return float(np.percentile(np.asarray(sd_total_healthy, float), percentile))


def interval(mean: float, sd: float, z: float = 1.96) -> tuple[float, float]:
    return float(mean - z * sd), float(mean + z * sd)
