"""Evaluation metrics and clinical-validation statistics (project document Sec. 9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


def regression_metrics(age, pred) -> dict:
    age, pred = np.asarray(age, float), np.asarray(pred, float)
    err = pred - age
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((age - age.mean()) ** 2)
    return {
        "n": int(len(age)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "pearson_r": float(stats.pearsonr(age, pred)[0]) if len(age) > 2 else float("nan"),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "mean_error": float(err.mean()),
    }


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")


def group_comparison(df: pd.DataFrame, value: str = "gap", group: str = "diagnosis",
                     reference: str = "CN", order=("CN", "MCI", "AD")) -> dict:
    """Group means, one-way ANOVA, Welch t-tests and Cohen's d vs the reference group, AUCs,
    and an age/sex-adjusted OLS model (gap ~ diagnosis + age + sex)."""
    groups = [g for g in order if g in set(df[group])]
    out: dict = {"groups": {}, "pairwise": {}}
    for g in groups:
        v = df.loc[df[group] == g, value].to_numpy(float)
        out["groups"][g] = {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                            "sem": float(stats.sem(v)) if len(v) > 1 else 0.0,
                            "mean_age": float(df.loc[df[group] == g, "age"].mean())}
    samples = [df.loc[df[group] == g, value].to_numpy(float) for g in groups]
    if len(samples) >= 2 and all(len(s) > 1 for s in samples):
        f, p = stats.f_oneway(*samples)
        out["anova"] = {"F": float(f), "p": float(p)}
    ref = df.loc[df[group] == reference, value].to_numpy(float)
    for g in groups:
        if g == reference:
            continue
        v = df.loc[df[group] == g, value].to_numpy(float)
        t, p = stats.ttest_ind(v, ref, equal_var=False)
        y = np.r_[np.zeros(len(ref)), np.ones(len(v))]
        s = np.r_[ref, v]
        fpr, tpr, _ = roc_curve(y, s)
        out["pairwise"][f"{g}_vs_{reference}"] = {
            "t": float(t), "p": float(p), "cohens_d": cohens_d(v, ref),
            "auc": float(roc_auc_score(y, s)), "roc": {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()},
        }
    try:
        import statsmodels.formula.api as smf

        d = df[df[group].isin(groups)].copy()
        d["dx"] = pd.Categorical(d[group], categories=groups)
        model = smf.ols(f"{value} ~ C(dx, Treatment('{reference}')) + age + C(sex)", data=d).fit()
        out["adjusted_ols"] = {
            k: {"coef": float(model.params[k]), "p": float(model.pvalues[k])} for k in model.params.index
        }
    except Exception as exc:  # pragma: no cover - statsmodels optional
        out["adjusted_ols_error"] = str(exc)
    return out


def correlation(x, y, method: str = "spearman") -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    fn = stats.spearmanr if method == "spearman" else stats.pearsonr
    r, p = fn(x[ok], y[ok])
    return {"method": method, "r": float(r), "p": float(p), "n": int(ok.sum())}
