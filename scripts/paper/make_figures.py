"""Manuscript figures in IEEE print style (serif, 8 pt at print size, 300 dpi, no in-figure titles).

Usage: python scripts/paper/make_figures.py <out_dir> <path/to/brainage_data.zip>
Needs outputs/full (from fit_and_evaluate.py), outputs/full/site_calibration.json
(site_calibration_analysis.py) and outputs/full/saliency/<subject>.npz (saliency maps of the two
example subjects, written by scripts/paper/saliency_maps.py).
"""
import sys, json, zipfile, gzip
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ROOT / "outputs/full/predictions.csv")
M = json.load(open(ROOT / "outputs/full/metrics.json"))
H = json.load(open(ROOT / "outputs/full/site_calibration.json"))

COL1, COL2 = 3.5, 7.16
C = {"CN": "#2a78d6", "MCI": "#eb6834", "AD": "#1baf7a", "IXI": "#555555"}
NAME = {"CN": "CN", "MCI": "MCI proxy", "AD": "AD"}
INK, GRID = "#111111", "#dddddd"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300, "lines.linewidth": 1.0,
})


def label(ax, s, x=-0.16, y=1.02):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


test = d[(d.dataset == "IXI") & (d.split == "test")]
oas = d[d.dataset == "OASIS1"]
old = oas[oas.age >= 55]

# ---------------- Fig. 1: pipeline
fig, ax = plt.subplots(figsize=(COL2, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 33); ax.axis("off")
rows = [
    (26.5, "Preprocessing (identical for every scan)", [
        ("Raw T1 scan", "NIfTI or Analyze\nreoriented to RAS"), ("Skull stripping", "SynthStrip"),
        ("Bias-field correction", "N4 (ANTs)"), ("Affine to MNI152", "12 dof, 2 mm grid, z-score\nQC: volume, NCC, Dice")]),
    (14.0, "Prediction and calibration", [
        ("SFCN ensemble", "5 × 2.96 M parameters\nsoft labels, 82 age bins"),
        ("Uncertainty", "MC dropout (20 passes)\nensemble + aleatoric"),
        ("Bias correction", "α, β from healthy controls\nrefitted at each new site"),
        ("Normative model", "gap z-score and centile\nflag if SD > 95th pct.")]),
]
bw, bh, gap = 21.5, 8.2, 3.2
for y, title, boxes in rows:
    ax.text(99, y + bh / 2 + 0.7, title, fontsize=7.5, style="italic", color="#444", ha="right")
    for k, (h, s) in enumerate(boxes):
        x = 1 + k * (bw + gap)
        hi = h == "Bias correction"
        ax.add_patch(FancyBboxPatch((x, y - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="#e8f0fb" if hi else "white", ec=C["CN"] if hi else "#777", lw=1.1 if hi else 0.6))
        ax.text(x + bw / 2, y + 1.9, h, ha="center", va="center", fontsize=7.5, fontweight="bold")
        ax.text(x + bw / 2, y - 1.4, s, ha="center", va="center", fontsize=6.5, color="#333", linespacing=1.15)
        if k < 3:
            ax.annotate("", (x + bw + gap - 0.3, y), (x + bw + 0.3, y), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#555"))
x_last = 1 + 3 * (bw + gap) + bw / 2
ax.plot([x_last, x_last, 1 + bw / 2], [26.5 - bh / 2, 20.4, 20.4], color="#555", lw=0.6)
ax.annotate("", (1 + bw / 2, 14 + bh / 2 + 0.1), (1 + bw / 2, 20.5), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#555"))
ax.add_patch(FancyBboxPatch((1, 0.6), 4 * bw + 3 * gap, 4.6, boxstyle="round,pad=0,rounding_size=0.8", fc="#f3f3f3", ec="#777", lw=0.6))
ax.text(50, 3.9, "Per-scan report", ha="center", fontsize=7.5, fontweight="bold")
ax.text(50, 1.9, "brain age with 95% interval, gap, centile, regional z-scores for nine regions, Grad-CAM and occlusion maps, reliability flag",
        ha="center", fontsize=6.5, color="#333")
ax.plot([x_last, x_last, 50], [14 - bh / 2, 7.4, 7.4], color="#555", lw=0.6)
ax.annotate("", (50, 5.3), (50, 7.5), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#555"))
save(fig, "fig01_pipeline.png")

# ---------------- Fig. 2: example scans, 3 views (rows) x 4 subjects (columns)
ZIP = zipfile.ZipFile(sys.argv[2]); names = set(ZIP.namelist())


def load(path):
    rel = path.split("data/real/", 1)[-1]
    rel = rel if rel in names else (rel + ".gz" if rel + ".gz" in names else rel[:-3])
    raw = ZIP.read(rel)
    if rel.endswith(".gz"):
        raw = gzip.decompress(raw)
    return np.asarray(nib.Nifti1Image.from_bytes(raw).dataobj, dtype=np.float32)


subs = [("IXI303", "Young healthy (IXI)"), ("IXI229", "Older healthy (IXI)"),
        ("OAS1_0259_MR1", "Healthy, OASIS-1"), ("OAS1_0308_MR1", "AD (CDR 2), OASIS-1")]
fig, ax = plt.subplots(3, 4, figsize=(COL2, 4.6), gridspec_kw={"hspace": 0.04, "wspace": 0.03})
for c, (sid, lab) in enumerate(subs):
    s = d[d.subject_id == sid].iloc[0]; v = load(s.path)
    for r, im in enumerate([v[:, :, 38].T, v[:, 52, :].T, v[44, :, :].T]):
        a = ax[r, c]; a.imshow(im, origin="lower", cmap="gray", vmin=-2.5, vmax=2.5, aspect="equal"); a.axis("off")
    ax[0, c].set_title(f"{lab}\nage {s.age:.0f} y, brain age {s.brain_age:.0f} y", fontsize=7.5, pad=3)
for r, t in enumerate(["Axial", "Coronal", "Sagittal"]):
    ax[r, 0].text(-0.06, 0.5, t, transform=ax[r, 0].transAxes, rotation=90, ha="right", va="center", fontsize=7.5)
save(fig, "fig02_scans.png")

# ---------------- Fig. 3: bias correction
bc = M["bias_correction"]
fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.3), sharey=True)
for k, (a, col, key, t) in enumerate(((axes[0], "gap_uncorrected", "test_slope_before", "Before correction"),
                                       (axes[1], "gap", "test_slope_after", "After correction"))):
    a.axhline(0, color="#999", lw=0.6)
    a.scatter(test.age, test[col], s=7, color=C["CN"], alpha=0.75, lw=0)
    b, i = np.polyfit(test.age, test[col], 1); xs = np.array([20, 80]); a.plot(xs, i + b * xs, color=INK, lw=1.1)
    a.set_title(f"{t}: slope {bc[key]['slope']:+.2f} per year", fontsize=7.5, pad=3)
    a.set_xlabel("Chronological age (years)"); label(a, "ab"[k], x=-0.12 if k == 0 else -0.05, y=1.06)
axes[0].set_ylabel("Brain-age gap (years)")
save(fig, "fig03_bias.png")

# ---------------- Fig. 4: predicted vs actual
fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.9), sharey=True)
lim = [10, 100]
for a in axes:
    a.plot(lim, lim, color="#999", lw=0.6); a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel("Chronological age (years)")
m = M["healthy_test"]["corrected"]
axes[0].scatter(test.age, test.brain_age, s=7, color=C["IXI"], alpha=0.8, lw=0)
axes[0].text(0.04, 0.95, f"IXI test, n = {m['n']}\nMAE {m['mae']:.2f} y, r = {m['pearson_r']:.3f}", transform=axes[0].transAxes, va="top", fontsize=7)
for g in ("CN", "MCI", "AD"):
    s = oas[oas.diagnosis == g]
    axes[1].scatter(s.age, s.brain_age, s=7, color=C[g], alpha=0.8, lw=0, label=f"{NAME[g]} (n = {len(s)})")
axes[1].text(0.04, 0.95, "OASIS-1 (unseen cohort)", transform=axes[1].transAxes, va="top", fontsize=7)
axes[1].legend(loc="lower right", handletextpad=0.2, markerscale=1.5)
axes[0].set_ylabel("Bias-corrected brain age (years)")
label(axes[0], "a", x=-0.14); label(axes[1], "b", x=-0.05)
save(fig, "fig04_pred.png")

# ---------------- Fig. 5: gap by age band
bands = [(18, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 100)]
fig, a = plt.subplots(figsize=(COL1, 2.3))
a.axhline(0, color="#999", lw=0.6)
for off, (df, col, lab) in ((-0.13, (test, C["IXI"], "IXI test (training site)")),
                            (0.13, (oas[oas.diagnosis == "CN"], C["CN"], "OASIS-1 CN (unseen cohort)"))):
    xs, med, lo, hi = [], [], [], []
    for k, (l, h) in enumerate(bands):
        g = df[(df.age >= l) & (df.age < h)].gap
        if len(g) >= 3:
            xs.append(k + off); med.append(g.median()); lo.append(g.quantile(.25)); hi.append(g.quantile(.75))
    med, lo, hi = map(np.array, (med, lo, hi))
    a.errorbar(xs, med, yerr=[med - lo, hi - med], fmt="o", ms=3.5, color=col, lw=0.9, capsize=0, label=lab)
a.set_xticks(range(len(bands)), ["18–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80+"])
a.set_xlabel("Age band (years)"); a.set_ylabel("Brain-age gap (years)"); a.legend(loc="lower left")
a.grid(axis="x", visible=False)
save(fig, "fig05_bands.png")

# ---------------- Fig. 6: violin + ROC
fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
a = axes[0]; rng = np.random.default_rng(0)
data = [old[old.diagnosis == g].gap.to_numpy() for g in ("CN", "MCI", "AD")]
parts = a.violinplot(data, showextrema=False, widths=0.75)
for body, g in zip(parts["bodies"], ("CN", "MCI", "AD")):
    body.set_facecolor(C[g]); body.set_alpha(0.25); body.set_edgecolor("none")
for i, (v, g) in enumerate(zip(data, ("CN", "MCI", "AD")), 1):
    a.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=5, color=C[g], lw=0)
    a.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=1.3)
a.set_xticks([1, 2, 3], [f"{NAME[g]}\nn = {len(v)}" for g, v in zip(("CN", "MCI", "AD"), data)])
a.set_ylabel("Brain-age gap (years)"); a.grid(axis="x", visible=False); label(a, "a", x=-0.14)
a = axes[1]; a.plot([0, 1], [0, 1], color="#999", lw=0.6)
for key, g in (("MCI_vs_CN", "MCI"), ("AD_vs_CN", "AD")):
    pw = M["clinical_older_than_55"]["pairwise"][key]
    a.plot(pw["roc"]["fpr"], pw["roc"]["tpr"], color=C[g], lw=1.2, label=f"{NAME[g]} vs CN, AUC {pw['auc']:.2f}")
a.set_xlabel("False-positive rate"); a.set_ylabel("True-positive rate"); a.legend(loc="lower right")
a.set_aspect("equal"); label(a, "b", x=-0.2)
save(fig, "fig06_groups.png")

# ---------------- Fig. 7: gap vs MMSE
fig, a = plt.subplots(figsize=(COL1, 2.4))
for g in ("CN", "MCI", "AD"):
    s = old[old.diagnosis == g]
    a.scatter(s.mmse + rng.uniform(-0.18, 0.18, len(s)), s.gap, s=7, color=C[g], lw=0, alpha=0.85, label=NAME[g])
a.set_xlabel("MMSE score"); a.set_ylabel("Brain-age gap (years)"); a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2)
save(fig, "fig07_mmse.png")

# ---------------- Fig. 8: regional z, dot plot
rg = M["regional_by_group"]
order = ["hippocampus", "ventricles", "deep_grey_matter", "temporal", "frontal", "parietal", "occipital", "cerebellum", "brainstem_other"]
disp = {"hippocampus": "Hippocampus / MTL", "ventricles": "Lateral ventricles", "deep_grey_matter": "Deep gray matter",
        "temporal": "Temporal lobe", "frontal": "Frontal lobe", "parietal": "Parietal lobe", "occipital": "Occipital lobe",
        "cerebellum": "Cerebellum", "brainstem_other": "Brainstem / other"}
fig, a = plt.subplots(figsize=(COL1, 2.7))
y = np.arange(len(order))[::-1]
a.axhspan(y[1] - 0.5, y[0] + 0.5, color="#f4f4f4", zorder=0)
for k in range(len(order)):
    vals = [rg[g][order[k]] for g in ("CN", "MCI", "AD")]
    a.plot([min(vals), max(vals)], [y[k]] * 2, color="#bbb", lw=0.8, zorder=1)
for g, mk in (("CN", "o"), ("MCI", "s"), ("AD", "D")):
    a.scatter([rg[g][r] for r in order], y, s=16, marker=mk, color=C[g], label=NAME[g], zorder=2, lw=0)
a.axvline(0, color="#999", lw=0.6)
a.set_yticks(y, [disp[r] for r in order]); a.set_xlabel("Mean regional brain-age z-score")
a.legend(loc="lower right", handletextpad=0.1); a.grid(axis="y", visible=False)
save(fig, "fig08_regional.png")

# ---------------- Fig. 9: saliency
fig, ax = plt.subplots(2, 4, figsize=(COL2, 3.85), gridspec_kw={"hspace": 0.18, "wspace": 0.03})
subs9 = [("OAS1_0259_MR1", "CN (CDR 0, MMSE 29): age 78 y, brain age 60 y"),
         ("OAS1_0308_MR1", "AD (CDR 2, MMSE 15): age 78 y, brain age 69 y")]
for r, (sid, lab) in enumerate(subs9):
    z = np.load(ROOT / f"outputs/full/saliency/{sid}.npz"); v = z["vol"]
    views = [lambda q: q[:, :, 38].T, lambda q: q[:, 52, :].T]
    for c in range(4):
        sl = views[c % 2]; a = ax[r, c]
        a.imshow(sl(v), origin="lower", cmap="gray", vmin=-2.5, vmax=2.5)
        if c < 2:
            g = np.abs(sl(z["gradcam"])); h1 = a.imshow(g, origin="lower", cmap="inferno", alpha=0.65, vmin=0, vmax=1)
        else:
            o = sl(z["occlusion"]); h2 = a.imshow(np.ma.masked_where(np.abs(o) < 0.15, o), origin="lower", cmap="RdBu_r", alpha=0.75, vmin=-1, vmax=1)
        a.axis("off")
        if r == 0:
            a.set_title(["Grad-CAM, axial", "Grad-CAM, coronal", "Occlusion, axial", "Occlusion, coronal"][c], fontsize=7.5, pad=2)
    ax[r, 0].text(0, 1.0 + (0.17 if r == 0 else 0.03), f"({'ab'[r]}) {lab}", transform=ax[r, 0].transAxes, fontsize=7.5, fontweight="bold", va="bottom")
c1 = fig.add_axes([0.14, 0.04, 0.33, 0.018]); cb = fig.colorbar(h1, cax=c1, orientation="horizontal")
cb.set_label("Grad-CAM magnitude (relative)", fontsize=7); cb.ax.tick_params(labelsize=6)
c2 = fig.add_axes([0.55, 0.04, 0.33, 0.018]); cb = fig.colorbar(h2, cax=c2, orientation="horizontal")
cb.set_label("Occlusion effect (blue younger, red older)", fontsize=7); cb.ax.tick_params(labelsize=6)
save(fig, "fig09_saliency.png")

# ---------------- Fig. 10: uncertainty
U = M["uncertainty"]; q = U["quality_shift"]
fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
a = axes[0]
a.scatter(test.sd_corrected, (test.brain_age - test.age).abs(), s=7, color=C["IXI"], lw=0, alpha=0.8)
a.set_xlabel("Predicted SD (years)"); a.set_ylabel("Absolute error (years)")
a.text(0.04, 0.95, f"IXI test, Spearman ρ = {U['sd_vs_abs_error_test']['r']:.2f}", transform=a.transAxes, va="top", fontsize=7)
label(a, "a", x=-0.12)
a = axes[1]
grp = ["Train", "Validation", "Test", "OASIS-1", "Degraded\ntest"]
vals = [U["flagged_fraction"]["train"], U["flagged_fraction"]["val"], U["flagged_fraction"]["test"],
        U["flagged_fraction"]["heldout"], q["degraded_flagged"]]
bars = a.bar(grp, [100 * v for v in vals], color=["#9aa9bb"] * 3 + [C["CN"], C["MCI"]], width=0.62)
for b_, v in zip(bars, vals):
    a.text(b_.get_x() + b_.get_width() / 2, 100 * v + 2, f"{100 * v:.0f}%", ha="center", fontsize=6.5)
a.set_ylabel("Scans flagged low-confidence (%)"); a.set_ylim(0, 112); a.grid(axis="x", visible=False)
a.tick_params(axis="x", labelsize=6.5); label(a, "b", x=-0.2)
save(fig, "fig10_uncertainty.png")

# ---------------- Fig. 11 (new): local calibration
fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.35), gridspec_kw={"width_ratios": [1.2, 1]})
a = axes[0]; ns = sorted(int(n) for n in H["curve"])
for meth, col, lab in (("linear", C["CN"], "Linear recalibration (median, 95% range)"),):
    med = [H["curve"][str(n)][meth]["mae"][0] for n in ns]; lo = [H["curve"][str(n)][meth]["mae"][1] for n in ns]
    hi = [H["curve"][str(n)][meth]["mae"][2] for n in ns]
    a.plot(ns, med, "o-", ms=3, color=col, label=lab); a.fill_between(ns, lo, hi, color=col, alpha=0.15, lw=0)
a.axhline(H["half"]["none"]["mae"][0], color="#777", ls="--", lw=0.8)
a.text(9.5, H["half"]["none"]["mae"][0] + 0.4, "no local calibration", ha="left", fontsize=6.5, color="#555")
a.axhline(M["healthy_test"]["corrected"]["mae"], color="#777", ls=":", lw=0.8)
a.text(9.5, M["healthy_test"]["corrected"]["mae"] - 1.0, "within-site (IXI test)", ha="left", fontsize=6.5, color="#555")
a.set_xscale("log"); a.set_xticks(ns, [str(n) for n in ns]); a.minorticks_off()
a.set_ylim(3, 18); a.set_xlabel("Local control scans used for calibration"); a.set_ylabel("CN MAE at OASIS-1 (years)")
a.legend(loc="upper right"); label(a, "a", x=-0.13)
a = axes[1]; meths = [("none", "None"), ("combat", "ComBat-\nstyle L/S"), ("linear", "Linear\nrecalib.")]
w = 0.36
for j, (grpk, g) in enumerate((("auc_MCI", "MCI"), ("auc_AD", "AD"))):
    med = np.array([H["half"][m][grpk][0] for m, _ in meths]); lo = np.array([H["half"][m][grpk][1] for m, _ in meths])
    hi = np.array([H["half"][m][grpk][2] for m, _ in meths])
    xs = np.arange(3) + (j - 0.5) * w
    a.bar(xs, med - 0.5, bottom=0.5, width=w - 0.04, color=C[g], label=f"{NAME[g]} vs CN")
    a.errorbar(xs, med, yerr=[med - lo, hi - med], fmt="none", ecolor=INK, lw=0.7)
a.set_xticks(range(3), [l for _, l in meths]); a.set_ylim(0.5, 0.82); a.set_ylabel("AUC, age ≥ 55")
a.legend(loc="upper left"); a.grid(axis="x", visible=False); label(a, "b", x=-0.22)
save(fig, "fig11_calibration.png")

# ---------------- Fig. 12 (appendix): training curves
fig, a = plt.subplots(figsize=(COL1, 2.3))
pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
for k in range(5):
    h = pd.read_csv(ROOT / f"outputs/full/models/sfcn_m{k}.history.csv"); a.plot(h.epoch, h.val_mae, color=pal[k], lw=0.8, label=f"SFCN {k + 1}")
h = pd.read_csv(ROOT / "outputs/full/models/resnet3d_m0.history.csv"); a.plot(h.epoch, h.val_mae, color=INK, lw=1.0, ls="--", label="3D ResNet")
a.axvline(25, color="#999", lw=0.5, ls=":"); a.axvline(50, color="#999", lw=0.5, ls=":")
a.set_xlabel("Epoch"); a.set_ylabel("Validation MAE (years)"); a.legend(ncol=2, loc="upper right", columnspacing=0.8)
save(fig, "fig12_training.png")
print("done", sorted(p.name for p in OUT.glob("*.png")))
