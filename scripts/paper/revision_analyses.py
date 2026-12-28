"""Revision analyses for the manuscript (run locally on outputs/full/predictions.csv).

1. 1:1 age- and sex-matched case-control comparison (nearest neighbour on age within sex, caliper 2 y,
   without replacement), with paired statistics, and its stability over 200 random matching orders.
2. Coverage of the 95% prediction intervals in- and out-of-distribution.
3. Local recalibration with nested uncertainty: for each of 200 random calibration draws, the evaluation
   controls and patients are also bootstrap-resampled, so the reported range reflects both calibration-set
   variation and subject-level sampling.

Usage: python scripts/paper/revision_analyses.py outputs/full/revision_analyses.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / "outputs/full/predictions.csv")
cal =json.load(open(ROOT / "outputs/full/calibration.json"))["bias"]
A, B = cal["alpha"], cal["beta"]
oas = d[d.dataset == "OASIS1"]
cn = oas[oas.diagnosis == "CN"]
R = {}


def q(x):
    x = np.asarray(x)
    return [round(float(np.median(x)), 3), round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]


# ---------------- 1. matching
def match(group, seed, col="gap"):
    P = oas[oas.diagnosis == group].sample(frac=1, random_state=seed)
    pool = cn[cn.age >= 50]
    pp, cc, ages = [], [], []
    for _, p in P.iterrows():
        c = pool[pool.sex == p.sex]
        if not len(c):
            continue
        j = (c.age - p.age).abs().idxmin()
        if abs(c.loc[j].age - p.age) <= 2:
            pp.append(p[col]); cc.append(c.loc[j][col]); ages.append((p.age, c.loc[j].age)); pool = pool.drop(j)
    return np.array(pp), np.array(cc), np.array(ages)


R["matching"] = {}
for g in ("MCI", "AD"):
    out = {}
    for col in ("gap", "resnet_gap"):
        pp, cc, ages = match(g, 0, col)
        diff = pp - cc
        rng = np.random.default_rng(1)
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        y = np.r_[np.ones(len(pp)), np.zeros(len(cc))]
        auc = roc_auc_score(y, np.r_[pp, cc])
        bauc = []
        for _ in range(2000):
            i = rng.integers(0, len(pp), len(pp))
            bauc.append(roc_auc_score(y, np.r_[pp[i], cc[i]]))
        stab = [match(g, s, col) for s in range(200)]
        out[col] = {"n_pairs": int(len(pp)), "n_patients": int((oas.diagnosis == g).sum()),
                    "age_patients": round(float(ages[:, 0].mean()), 1), "age_controls": round(float(ages[:, 1].mean()), 1),
                    "mean_diff": round(float(diff.mean()), 2), "diff_ci": [round(float(x), 2) for x in np.percentile(boot, [2.5, 97.5])],
                    "cohens_dz": round(float(diff.mean() / diff.std(ddof=1)), 2),
                    "paired_t_p": float(stats.ttest_rel(pp, cc).pvalue), "wilcoxon_p": float(stats.wilcoxon(diff).pvalue),
                    "auc": round(float(auc), 3), "auc_ci": [round(float(x), 3) for x in np.percentile(bauc, [2.5, 97.5])],
                    "stability_200_matchings": {"mean_diff": q([(a - b).mean() for a, b, _ in stab]),
                                                "auc": q([roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]) for a, b, _ in stab])}}
    R["matching"][g] = out

# ---------------- 2. coverage
R["coverage95"] = {}
for name, s in (("ixi_test", d[(d.dataset == "IXI") & (d.split == "test")]), ("oasis_cn", cn),
                ("oasis_cn_under40", cn[cn.age < 40]), ("oasis_cn_55plus", cn[cn.age >= 55]),
                ("oasis_patients", oas[oas.diagnosis != "CN"])):
    inside = (s.brain_age - s.age).abs() <= 1.96 * s.sd_corrected
    R["coverage95"][name] = {"n": int(len(s)), "coverage": round(float(inside.mean()), 3),
                             "mean_halfwidth_y": round(float((1.96 * s.sd_corrected).mean()), 2)}
# ---------------- 3. nested recalibration
pat = oas[oas.diagnosis.isin(["MCI", "AD"])]


def recal(n_cal, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(cn)); cal_, ev = cn.iloc[idx[:n_cal]], cn.iloc[idx[n_cal:]]
    ev = ev.iloc[rng.integers(0, len(ev), len(ev))]                      # subject-level bootstrap
    pt = pat.iloc[rng.integers(0, len(pat), len(pat))]
    a, b = np.polyfit(cal_.age, cal_.pred_raw, 1)
    ge = (ev.pred_raw - b) / a - ev.age
    gp = (pt.pred_raw - b) / a - pt.age
    o = {"mae": float(ge.abs().mean())}
    old = ev.age.values >= 55
    for g in ("AD", "MCI"):
        m = (pt.diagnosis.values == g) & (pt.age.values >= 55)
        o[f"auc_{g}"] = roc_auc_score(np.r_[np.zeros(old.sum()), np.ones(m.sum())], np.r_[ge.values[old], gp.values[m]])
    return o


R["recalibration_nested"] = {}
for n in (10, 20, 50, 157):
    rows = pd.DataFrame([recal(n, s) for s in range(200)])
    R["recalibration_nested"][n] = {k: q(rows[k]) for k in rows}

Path(sys.argv[1]).write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
