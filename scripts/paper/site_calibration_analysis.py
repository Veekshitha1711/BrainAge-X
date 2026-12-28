"""Local recalibration vs ComBat-style adjustment at OASIS-1, and the calibration sample-size curve.

Usage: python scripts/paper/site_calibration_analysis.py outputs/full/site_calibration.json
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / "outputs/full/predictions.csv")
A, B = 0.851228503129922, 7.652403512368657
ref = d[(d.dataset == "IXI") & (d.split == "val")]
oas = d[d.dataset == "OASIS1"]
cn = oas[oas.diagnosis == "CN"].reset_index(drop=True)
pat = oas[oas.diagnosis.isin(["MCI", "AD"])]


def lin(cal, x_pred, x_age):  # refit alpha, beta on local controls
    a, b = np.polyfit(cal.age, cal.pred_raw, 1)
    return (x_pred - b) / a - x_age


def combat(cal, x_pred, x_age):
    """Single-feature ComBat-style location/scale: common age slope, site-specific intercept and residual SD,
    target site mapped onto the reference (IXI validation) site, then the original IXI correction."""
    age = np.r_[ref.age, cal.age]; y = np.r_[ref.pred_raw, cal.pred_raw]
    s = np.r_[np.zeros(len(ref)), np.ones(len(cal))]
    X = np.c_[np.ones_like(age), age, s]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    sd_r, sd_t = res[s == 0].std(ddof=1), res[s == 1].std(ddof=1)
    fit_t = coef[0] + coef[1] * x_age + coef[2]
    harm = (x_pred - fit_t) / sd_t * sd_r + coef[0] + coef[1] * x_age
    return (harm - B) / A - x_age


def none(cal, x_pred, x_age):
    return (x_pred - B) / A - x_age


def evaluate(method, n_cal, rng):
    idx = rng.permutation(len(cn))
    cal, ev = cn.iloc[idx[:n_cal]], cn.iloc[idx[n_cal:]]
    g_ev = method(cal, ev.pred_raw.values, ev.age.values)
    g_p = method(cal, pat.pred_raw.values, pat.age.values)
    out = {"mae": np.abs(g_ev).mean(), "r_age": np.corrcoef(g_ev, ev.age)[0, 1]}
    old = ev.age.values >= 55
    for grp in ("AD", "MCI"):
        m = (pat.diagnosis.values == grp) & (pat.age.values >= 55)
        y = np.r_[np.zeros(old.sum()), np.ones(m.sum())]
        out[f"auc_{grp}"] = roc_auc_score(y, np.r_[g_ev[old], g_p[m]])
    return out


def summarize(rows):
    df = pd.DataFrame(rows)
    return {k: [round(df[k].median(), 3), round(df[k].quantile(.025), 3), round(df[k].quantile(.975), 3)] for k in df}


R = {}
half = len(cn) // 2
for name, f in (("none", none), ("combat", combat), ("linear", lin)):
    rng = np.random.default_rng(0)
    R[name] = summarize([evaluate(f, half, rng) for _ in range(200)])
curve = {}
for n in (10, 20, 30, 50, 75, 100, 157):
    curve[n] = {}
    for name, f in (("combat", combat), ("linear", lin)):
        rng = np.random.default_rng(1)
        curve[n][name] = summarize([evaluate(f, n, rng) for _ in range(200)])
json.dump({"half": R, "curve": curve}, open(sys.argv[1], "w"), indent=1)
print(json.dumps(R, indent=1))
for n, v in curve.items():
    print(n, {m: (v[m]["mae"][0], v[m]["auc_AD"][0], v[m]["auc_MCI"][0]) for m in v})
