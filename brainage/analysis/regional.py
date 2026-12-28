"""Region-wise brain age (Sec. 8.5) and the classical volumetric baseline (Sec. 8.2).

For each atlas region we extract simple morphometric features from the preprocessed scan
(tissue fractions from a 3-class intensity segmentation, plus intensity statistics) and fit
one regressor per region on healthy training subjects. Each region then has its own predicted
age, bias correction and normative model, so we can say WHICH regions look older - not only
where the CNN looked. A single gradient-boosting model on all regional features is the
"XGBoost on regional volumes" baseline (XGBoost if installed, else scikit-learn).

When SynthSeg segmentations are available, their volumes can replace these features.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from ..atlas import REGIONS
from .bias_correction import BiasCorrection
from .normative import NormativeModel

FEATURES = ["csf_frac", "gm_frac", "wm_frac", "mean", "sd", "p10"]


def tissue_thresholds(vol: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    from skimage.filters import threshold_multiotsu

    vals = vol[mask]
    t = threshold_multiotsu(vals, classes=3)
    return float(t[0]), float(t[1])


def regional_features(vol: np.ndarray, atlas: np.ndarray) -> dict[str, np.ndarray]:
    """Return {region: feature vector} for one preprocessed (z-scored) volume."""
    mask = atlas > 0
    t_csf, t_wm = tissue_thresholds(vol, mask & (vol != 0))
    feats = {}
    for lab, name in REGIONS.items():
        m = atlas == lab
        v = vol[m]
        if v.size == 0:
            feats[name] = np.zeros(len(FEATURES))
            continue
        feats[name] = np.array([
            np.mean(v < t_csf), np.mean((v >= t_csf) & (v < t_wm)), np.mean(v >= t_wm),
            v.mean(), v.std(), np.percentile(v, 10),
        ])
    return feats


def stack_features(feature_dicts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.stack([f[name] for f in feature_dicts]) for name in REGIONS.values()}


def _gbr(seed: int = 0):
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, random_state=seed)
    except Exception:
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=4, random_state=seed)


@dataclass
class RegionalBrainAge:
    models: dict = field(default_factory=dict)
    corrections: dict = field(default_factory=dict)
    normative: dict = field(default_factory=dict)
    baseline: object = None
    baseline_correction: BiasCorrection | None = None

    def fit(self, F_train: dict[str, np.ndarray], age_train: np.ndarray,
            F_val: dict[str, np.ndarray], age_val: np.ndarray) -> "RegionalBrainAge":
        for name in REGIONS.values():
            mdl = make_pipeline(StandardScaler(), PolynomialFeatures(2), RidgeCV(alphas=np.logspace(-2, 3, 12)))
            mdl.fit(F_train[name], age_train)
            self.models[name] = mdl
            pv = mdl.predict(F_val[name])
            bc = BiasCorrection.fit(age_val, pv)
            self.corrections[name] = bc
            self.normative[name] = NormativeModel.fit(age_val, self._gap(bc, pv, age_val))
        Xtr = np.concatenate([F_train[n] for n in REGIONS.values()], axis=1)
        Xva = np.concatenate([F_val[n] for n in REGIONS.values()], axis=1)
        self.baseline = _gbr().fit(Xtr, age_train)
        self.baseline_correction = BiasCorrection.fit(age_val, self.baseline.predict(Xva))
        return self

    @staticmethod
    def _gap(bc: BiasCorrection, raw, age):
        """Regional gap = deviation from the healthy fit line, raw - (alpha * age + beta).
        Regional predictors are weak (small alpha), so the (raw - beta) / alpha correction used for the
        whole-brain model would hugely amplify their noise; this variant (de Lange & Cole 2020) does not."""
        return np.asarray(raw, float) - (bc.alpha * np.asarray(age, float) + bc.beta)

    def predict_baseline(self, F: dict[str, np.ndarray]) -> np.ndarray:
        X = np.concatenate([F[n] for n in REGIONS.values()], axis=1)
        return self.baseline.predict(X)

    def predict(self, F: dict[str, np.ndarray], age: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        """Per region: raw and corrected regional brain age, gap and normative z."""
        out = {}
        for name in REGIONS.values():
            raw = self.models[name].predict(F[name])
            bc = self.corrections[name]
            gap = self._gap(bc, raw, age)
            out[name] = {"raw": raw, "corrected": np.asarray(age, float) + gap, "gap": gap,
                         "z": self.normative[name].zscore(gap, age)}
        return out
