"""Age-bias (regression-to-the-mean) correction (project document Sec. 8.3).

On healthy validation data fit   predicted = alpha * age + beta,
then correct every prediction    corrected = (predicted - beta) / alpha
and                              gap       = corrected - chronological age.

References: Smith et al. 2019 (NeuroImage); de Lange & Cole 2020 (NeuroImage: Clinical).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class BiasCorrection:
    alpha: float
    beta: float
    n: int = 0

    @classmethod
    def fit(cls, age: np.ndarray, pred: np.ndarray) -> "BiasCorrection":
        age, pred = np.asarray(age, float), np.asarray(pred, float)
        res = stats.linregress(age, pred)
        return cls(alpha=float(res.slope), beta=float(res.intercept), n=len(age))

    def correct(self, pred):
        return (np.asarray(pred, float) - self.beta) / self.alpha

    def correct_sd(self, sd):
        """An SD on the raw prediction scale maps to SD / alpha on the corrected scale."""
        return np.asarray(sd, float) / abs(self.alpha)

    def gap(self, pred, age):
        return self.correct(pred) - np.asarray(age, float)

    def to_dict(self) -> dict:
        return asdict(self)


def gap_age_slope(age, gap) -> dict:
    """Slope (and correlation) of the brain-age gap against age: ~0 after a good correction."""
    res = stats.linregress(np.asarray(age, float), np.asarray(gap, float))
    return {"slope": float(res.slope), "r": float(res.rvalue), "p": float(res.pvalue)}
