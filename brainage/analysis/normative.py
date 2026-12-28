"""Normative comparison of a brain-age gap against healthy people of the same age (Sec. 8.4).

The healthy reference gaps are modelled as Normal(mu(age), sd(age)) with mu and log(sd)
linear in age (a simple heteroscedastic normative model). A patient's gap gives a z-score and
a centile; an empirical centile within the patient's decade band is reported too when enough
reference subjects exist.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats


@dataclass
class NormativeModel:
    mu_coef: list[float]                 # mu(age) = a + b * age
    logsd_coef: list[float]              # log sd(age) = c + d * age
    ref_age: list[float] = field(default_factory=list)
    ref_gap: list[float] = field(default_factory=list)

    @classmethod
    def fit(cls, age, gap) -> "NormativeModel":
        age, gap = np.asarray(age, float), np.asarray(gap, float)
        b, a = np.polyfit(age, gap, 1)
        resid = gap - (a + b * age)
        # E|resid| = sd * sqrt(2/pi) for a normal variable
        sd_proxy = np.abs(resid) * np.sqrt(np.pi / 2) + 1e-3
        d, c = np.polyfit(age, np.log(sd_proxy), 1)
        # re-centre the log-sd fit so that the overall z-scores have unit variance
        z = resid / np.exp(c + d * age)
        c += np.log(np.std(z) + 1e-9)
        return cls([float(a), float(b)], [float(c), float(d)], age.round(2).tolist(), gap.round(3).tolist())

    def mu(self, age):
        return self.mu_coef[0] + self.mu_coef[1] * np.asarray(age, float)

    def sd(self, age):
        return np.exp(self.logsd_coef[0] + self.logsd_coef[1] * np.asarray(age, float))

    def zscore(self, gap, age):
        return (np.asarray(gap, float) - self.mu(age)) / self.sd(age)

    def centile(self, gap, age):
        return 100.0 * stats.norm.cdf(self.zscore(gap, age))

    def band(self, age: float) -> tuple[int, int]:
        lo = int(np.floor((age - 5) / 10.0) * 10 + 5)
        return lo, lo + 10

    def empirical_centile(self, gap: float, age: float, min_n: int = 15):
        lo, hi = self.band(age)
        ra, rg = np.asarray(self.ref_age), np.asarray(self.ref_gap)
        sel = (ra >= lo) & (ra < hi)
        if sel.sum() < min_n:
            return None, int(sel.sum()), (lo, hi)
        return float(100.0 * np.mean(rg[sel] < gap)), int(sel.sum()), (lo, hi)

    def describe(self, gap: float, age: float) -> dict:
        z = float(self.zscore(gap, age))
        c = float(self.centile(gap, age))
        emp, n_band, (lo, hi) = self.empirical_centile(gap, age)
        if c >= 99.9:
            text = f"higher than 99.9% of healthy people aged {lo}-{hi}"
        elif c >= 50:
            text = f"higher than {c:.0f}% of healthy people aged {lo}-{hi}"
        else:
            text = f"lower than {100 - c:.0f}% of healthy people aged {lo}-{hi}"
        if z >= 3:
            level = "flag"           # top ~0.1%
        elif z >= 2:
            level = "elevated"       # top ~2.5%
        elif z >= 1:
            level = "upper-normal"
        elif z > -2:
            level = "normal"
        else:
            level = "younger-looking"
        return {"z": z, "centile": c, "empirical_centile": emp, "band": [lo, hi], "n_band": n_band,
                "text": text, "level": level}

    def centile_curves(self, ages, centiles=(2.5, 25, 50, 75, 97.5)) -> dict:
        """Brain-age gap centile curves over age (for the dashboard centile chart)."""
        ages = np.asarray(ages, float)
        return {str(c): (self.mu(ages) + stats.norm.ppf(c / 100) * self.sd(ages)).tolist() for c in centiles}

    def to_dict(self) -> dict:
        return asdict(self)
