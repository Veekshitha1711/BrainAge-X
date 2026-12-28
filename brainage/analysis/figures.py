"""Evaluation figures (PNG, for the report) and the dashboard's performance payload (JSON).

Colours follow a validated categorical palette: groups CN / MCI / AD use slots 1-3, which
are colour-blind-safe as a set; signed maps use a blue <-> red diverging pair with a grey
midpoint. Text stays in neutral ink, never in series colours.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..atlas import REGION_DISPLAY, REGIONS  # noqa: E402

GROUP_COLORS = {"CN": "#2a78d6", "MCI": "#eb6834", "AD": "#1baf7a"}
GROUP_NAMES = {"CN": "Healthy (CN)", "MCI": "MCI", "AD": "Alzheimer's (AD)"}
SPLIT_COLOR = "#2a78d6"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "semibold", "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.labelcolor": INK2,
    })


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_all(df: pd.DataFrame, M: dict, out: Path, fig_dir: Path) -> None:
    _style()
    test = df[df.split == "test"]
    held = df[df.split == "heldout"]

    # 1. predicted vs chronological age (healthy test + held-out groups)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    lim = [10, 100]
    ax = axes[0]
    ax.plot(lim, lim, color=AXIS, lw=1, zorder=1)
    ax.scatter(test.age, test.brain_age, s=14, color=SPLIT_COLOR, alpha=0.75, edgecolor=SURFACE, lw=0.5, zorder=2)
    m = M["healthy_test"]["corrected"]
    ax.set_title(f"Healthy test set (n={m['n']})")
    ax.text(0.03, 0.95, f"MAE {m['mae']:.2f} y   r {m['pearson_r']:.3f}   R² {m['r2']:.3f}",
            transform=ax.transAxes, va="top", color=INK2)
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Predicted brain age, bias-corrected (years)")
    ax = axes[1]
    ax.plot(lim, lim, color=AXIS, lw=1, zorder=1)
    for g in ("CN", "MCI", "AD"):
        s = held[held.diagnosis == g]
        ax.scatter(s.age, s.brain_age, s=14, color=GROUP_COLORS[g], alpha=0.8, edgecolor=SURFACE, lw=0.5,
                   label=f"{GROUP_NAMES[g]} (n={len(s)})", zorder=2)
    ax.set_title(f"Held-out site: {M['unseen_site']['dataset']}")
    ax.set_xlabel("Chronological age (years)")
    ax.legend(loc="lower right")
    for a in axes:
        a.set_xlim(lim)
        a.set_ylim(lim)
    _save(fig, fig_dir / "predicted_vs_actual.png")

    # 2. bias correction: gap vs age before and after
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    bc = M["bias_correction"]
    for ax, col, title, key in ((axes[0], "gap_uncorrected", "Before correction", "test_slope_before"),
                                (axes[1], "gap", "After correction", "test_slope_after")):
        ax.axhline(0, color=AXIS, lw=1)
        ax.scatter(test.age, test[col], s=14, color=SPLIT_COLOR, alpha=0.75, edgecolor=SURFACE, lw=0.5)
        b, a = np.polyfit(test.age, test[col], 1)
        xs = np.array([test.age.min(), test.age.max()])
        ax.plot(xs, a + b * xs, color=INK, lw=2)
        ax.set_title(f"{title}: slope {bc[key]['slope']:+.3f} per year")
        ax.set_xlabel("Chronological age (years)")
    axes[0].set_ylabel("Brain-age gap (years)")
    fig.suptitle(f"Age-bias correction  (fit on healthy validation: α = {bc['alpha']:.3f}, β = {bc['beta']:.2f})",
                 color=INK, fontsize=11)
    _save(fig, fig_dir / "bias_correction.png")

    # 3. gap distribution per group
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    groups = [g for g in ("CN", "MCI", "AD") if g in set(held.diagnosis)]
    data = [held.loc[(held.diagnosis == g) & (held.age >= 55), "gap"].to_numpy() for g in groups]
    parts = ax.violinplot(data, showextrema=False, widths=0.75)
    for body, g in zip(parts["bodies"], groups):
        body.set_facecolor(GROUP_COLORS[g])
        body.set_edgecolor(SURFACE)
        body.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, (d, g) in enumerate(zip(data, groups), start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=10, color=GROUP_COLORS[g], edgecolor=SURFACE, lw=0.4)
        ax.plot([i - 0.25, i + 0.25], [d.mean()] * 2, color=INK, lw=2)
        ax.text(i + 0.28, d.mean(), f"{d.mean():+.1f}", va="center", color=INK, fontsize=9)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(range(1, len(groups) + 1), [f"{GROUP_NAMES[g]}\nn={len(d)}" for g, d in zip(groups, data)])
    an = M["clinical_older_than_55"].get("anova", {})
    ax.set_title(f"Brain-age gap by group, age ≥ 55  (ANOVA p = {an.get('p', float('nan')):.1e})")
    ax.set_ylabel("Brain-age gap (years)")
    ax.grid(axis="x", visible=False)
    _save(fig, fig_dir / "gap_by_group.png")

    # 4. ROC curves
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
    for key, g in (("AD_vs_CN", "AD"), ("MCI_vs_CN", "MCI")):
        pw = M["clinical_older_than_55"]["pairwise"].get(key)
        if pw:
            ax.plot(pw["roc"]["fpr"], pw["roc"]["tpr"], color=GROUP_COLORS[g], lw=2,
                    label=f"{GROUP_NAMES[g]} vs CN  AUC {pw['auc']:.2f}")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title("Brain-age gap as a screening marker (age ≥ 55)")
    ax.legend(loc="lower right")
    _save(fig, fig_dir / "roc.png")

    # 5. regional brain-age z by group
    rg = M["regional_by_group"]
    names = list(REGIONS.values())
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(names))
    h = 0.26
    for k, g in enumerate([g for g in ("CN", "MCI", "AD") if g in rg]):
        vals = [rg[g][n] for n in names]
        ax.barh(y + (k - 1) * h, vals, height=h - 0.03, color=GROUP_COLORS[g], label=GROUP_NAMES[g])
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, [REGION_DISPLAY[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("Mean regional brain-age gap (z vs healthy peers)")
    ax.set_title("Region-wise brain age by group (held-out site, age ≥ 55)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.grid(axis="y", visible=False)
    _save(fig, fig_dir / "regional_by_group.png")

    # 6. uncertainty: SD vs error and quality shift
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.scatter(test.sd_corrected, (test.brain_age - test.age).abs(), s=14, color=SPLIT_COLOR, alpha=0.75,
               edgecolor=SURFACE, lw=0.5)
    c = M["uncertainty"]["sd_vs_abs_error_test"]
    ax.set_title(f"Uncertainty vs absolute error (Spearman ρ {c['r']:.2f})")
    ax.set_xlabel("Predicted SD (years)")
    ax.set_ylabel("|Brain age − chronological age| (years)")
    ax = axes[1]
    q = M["uncertainty"]["quality_shift"]
    labels = ["Clean scans", "Degraded scans"]
    ax.bar(labels, [q["clean_mean_sd"], q["degraded_mean_sd"]], color=[SPLIT_COLOR, "#eb6834"], width=0.5)
    for i, (sd, fl, mae) in enumerate(((q["clean_mean_sd"], q["clean_flagged"], q["clean_mae"]),
                                      (q["degraded_mean_sd"], q["degraded_flagged"], q["degraded_mae"]))):
        ax.text(i, sd, f"SD {sd:.1f} y\nMAE {mae:.1f} y\nflagged {100 * fl:.0f}%", ha="center", va="bottom",
                color=INK, fontsize=9)
    ax.set_ylabel("Mean predicted SD (years)")
    ax.set_title("Simulated image-quality shift (healthy test set)")
    ax.set_ylim(0, max(q["degraded_mean_sd"], q["clean_mean_sd"]) * 1.6)
    ax.grid(axis="x", visible=False)
    _save(fig, fig_dir / "uncertainty.png")

    # 7. cognition
    held55 = held[held.age >= 55]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for g in ("CN", "MCI", "AD"):
        s = held55[held55.diagnosis == g]
        ax.scatter(s.mmse, s.gap, s=14, color=GROUP_COLORS[g], edgecolor=SURFACE, lw=0.5, label=GROUP_NAMES[g])
    c = M["cognition"]["gap_vs_mmse"]
    ax.set_title(f"Brain-age gap vs MMSE (Spearman ρ {c['r']:.2f})")
    ax.set_xlabel("MMSE score")
    ax.set_ylabel("Brain-age gap (years)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    _save(fig, fig_dir / "gap_vs_mmse.png")

    # 8. training curves
    hist = sorted((out / "models").glob("*.history.csv"))
    if hist:
        fig, ax = plt.subplots(figsize=(6, 4))
        palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
        for k, hp in enumerate(hist[:6]):
            h = pd.read_csv(hp)
            name = hp.name.replace(".history.csv", "")
            ax.plot(h.epoch, h.val_mae, color=palette[k], lw=2, label=f"{name} (val)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation MAE (years, uncorrected)")
        ax.set_title("Training curves")
        ax.legend()
        _save(fig, fig_dir / "training_curves.png")


def performance_payload(df: pd.DataFrame, M: dict, norm, out: Path) -> dict:
    """Compact data for the dashboard's model-performance page (Plotly)."""
    cols = ["subject_id", "dataset", "split", "diagnosis", "age", "brain_age", "gap", "gap_uncorrected",
            "sd_corrected", "mmse"]
    sub = df[df.split.isin(["test", "heldout"])][cols].round(2)
    ages = np.arange(18, 96)
    hist = {}
    for hp in sorted((out / "models").glob("*.history.csv")):
        h = pd.read_csv(hp)
        hist[hp.name.replace(".history.csv", "")] = {"epoch": h.epoch.tolist(), "val_mae": h.val_mae.tolist(),
                                                      "train_mae": h.train_mae.tolist()}
    return {
        "summary": M["summary"],
        "metrics": {k: M[k] for k in ("healthy_test", "unseen_site", "per_dataset_mae", "bias_correction",
                                      "baselines", "uncertainty", "cognition", "regional_by_group",
                                      "group_saliency_share", "splits", "ensemble_members", "n_params_per_member")},
        "clinical": {k: v for k, v in M["clinical_older_than_55"].items()},
        "points": sub.to_dict(orient="list"),
        "centiles": {"age": ages.tolist(), **norm.centile_curves(ages)},
        "history": hist,
        "regions": {k: REGION_DISPLAY[k] for k in REGIONS.values()},
        "synthetic": bool("true_bio_offset" in df),
    }
