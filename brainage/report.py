"""Patient report artefacts: slice images with saliency overlay, centile chart, regional chart,
and a downloadable PDF (fpdf2)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .analysis.figures import GROUP_COLORS, INK, INK2, MUTED, SURFACE, _style  # noqa: E402

# diverging blue <-> grey <-> red for signed saliency ("made the brain look younger / older")
DIVERGING = LinearSegmentedColormap.from_list("bax", ["#2a78d6", "#f0efec", "#e34948"])


def render_slices(vol: np.ndarray, overlay: np.ndarray | None, path: Path, title: str = "") -> Path:
    """Axial / coronal / sagittal views through the overlay's peak (or the volume centre)."""
    _style()
    if overlay is not None and np.abs(overlay).max() > 0:
        pk = np.unravel_index(np.argmax(overlay), overlay.shape)
    else:
        pk = tuple(s // 2 for s in vol.shape)
    views = [("Axial", vol[:, :, pk[2]], None if overlay is None else overlay[:, :, pk[2]]),
             ("Coronal", vol[:, pk[1], :], None if overlay is None else overlay[:, pk[1], :]),
             ("Sagittal", vol[pk[0], :, :], None if overlay is None else overlay[pk[0], :, :])]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), facecolor="#111111")
    lo, hi = np.percentile(vol[vol != 0], [1, 99]) if np.any(vol != 0) else (0, 1)
    for ax, (name, sl, ov) in zip(axes, views):
        ax.imshow(sl.T, origin="lower", cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
        if ov is not None:
            ov_m = np.ma.masked_where(np.abs(ov) < 0.15, ov)
            ax.imshow(ov_m.T, origin="lower", cmap=DIVERGING, vmin=-1, vmax=1, alpha=0.65, interpolation="bilinear")
        ax.set_title(name, color="#f0efec", fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, color="#f0efec", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="#111111")
    plt.close(fig)
    return path


def centile_chart(age: float, gap: float, sd: float, curves: dict, path: Path) -> Path:
    _style()
    ages = np.asarray(curves["age"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.fill_between(ages, curves["2.5"], curves["97.5"], color="#cde2fb", label="Healthy 2.5-97.5th centile")
    ax.fill_between(ages, curves["25"], curves["75"], color="#86b6ef", label="Healthy 25-75th centile")
    ax.plot(ages, curves["50"], color="#1c5cab", lw=2, label="Healthy median")
    ax.errorbar([age], [gap], yerr=[[1.96 * sd], [1.96 * sd]], fmt="o", ms=9, color=INK, mfc="#e34948",
                mec=SURFACE, mew=2, capsize=4, label="This patient (95% interval)", zorder=5)
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Brain-age gap (years)")
    ax.set_title("Brain-age gap vs healthy reference population")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def regional_chart(regions: list[dict], path: Path) -> Path:
    _style()
    regs = [r for r in regions if "z" in r]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    names = [r["name"] for r in regs]
    z = [r["z"] for r in regs]
    colors = ["#e34948" if v >= 2 else "#86b6ef" if v < 2 else MUTED for v in z]
    ax.barh(range(len(regs)), z, color=colors, height=0.65)
    ax.axvline(0, color="#c3c2b7", lw=1)
    ax.axvline(2, color=MUTED, lw=1, ls="--")
    ax.text(2.05, len(regs) - 0.6, "z = 2", color=INK2, fontsize=8)
    ax.set_yticks(range(len(regs)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Regional brain-age gap (z vs healthy peers)")
    ax.set_title("Region-wise brain age")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _signed(x: float) -> str:
    v = int(round(x))
    return "0" if v == 0 else f"{v:+d}"


def _font_path() -> str:
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")


def build_pdf(report: dict, images: dict[str, Path], path: Path, patient_label: str = "Uploaded scan") -> Path:
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=14)
    pdf.add_font("DejaVu", "", _font_path())
    bold = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
    pdf.add_font("DejaVu", "B", bold)
    pdf.add_page()
    W = pdf.w - 2 * pdf.l_margin

    pdf.set_font("DejaVu", "B", 16)
    pdf.cell(W, 9, "BrainAge-X  ·  Brain-age report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(W, 5, f"{patient_label}   ·   generated {datetime.now():%Y-%m-%d %H:%M}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    s = report["summary"]
    pdf.set_font("DejaVu", "B", 12)
    pdf.multi_cell(W, 6, s["headline"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 10)
    pdf.multi_cell(W, 5.5, s["verdict"], new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    u = report["uncertainty"]
    n = report["normative"]
    rows = [
        ("Chronological age", f"{report['chronological_age']:.0f} years" + (f"  ({report['sex']})" if report.get("sex") else "")),
        ("Raw model prediction", f"{report['raw_predicted_age']:.1f} years"),
        ("Brain age (bias-corrected)", f"{report['brain_age']:.1f} ± {report['brain_age_sd']:.1f} years  "
                                       f"(95% interval {report['brain_age_interval95'][0]:.0f}-{report['brain_age_interval95'][1]:.0f})"),
        ("Brain-age gap", f"{report['brain_age_gap']:+.1f} years  (95% interval {_signed(report['gap_interval95'][0])} to "
                          f"{_signed(report['gap_interval95'][1])})"),
        ("Compared with healthy peers", f"z = {n['z']:+.2f}, centile {n['centile']:.1f}: {n['text']}"),
        ("Bias correction", f"α = {report['bias_correction']['alpha']:.3f}, β = {report['bias_correction']['beta']:.2f}"),
        ("Uncertainty", f"SD {u['sd_total']:.1f} y (MC dropout {u['sd_mc_dropout']:.1f}, ensemble {u['sd_ensemble']:.1f}, "
                        f"aleatoric {u['sd_aleatoric']:.1f})" + ("  LOW CONFIDENCE" if u["low_confidence"] else "")),
    ]
    qc = report.get("qc", {}).get("qc")
    if qc:
        rows.append(("Image QC", f"brain {qc['brain_volume_ml']:.0f} ml, registration NCC {qc['registration_ncc']:.2f}, "
                                 f"{'passed' if qc['passed'] else 'CHECK'}"))
    pdf.set_font("DejaVu", "", 9)
    for k, v in rows:
        pdf.set_font("DejaVu", "B", 9)
        pdf.cell(55, 6, k)
        pdf.set_font("DejaVu", "", 9)
        pdf.multi_cell(W - 55, 6, v, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    if "slices" in images:
        pdf.set_font("DejaVu", "B", 10)
        pdf.cell(W, 6, "Saliency (occlusion): red = regions that made the brain look older", new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(images["slices"]), w=W)
    y = pdf.get_y() + 2
    if "centile" in images and "regional" in images:
        if y > pdf.h - 80:
            pdf.add_page()
            y = pdf.get_y()
        pdf.image(str(images["centile"]), x=pdf.l_margin, y=y, w=W / 2 - 2)
        pdf.image(str(images["regional"]), x=pdf.l_margin + W / 2 + 2, y=y, w=W / 2 - 2)
        pdf.set_y(y + (W / 2 - 2) * 3.6 / 6 + 3)

    regs = [r for r in report.get("regions", []) if "z" in r]
    if regs:
        if pdf.get_y() > pdf.h - 70:
            pdf.add_page()
        pdf.set_font("DejaVu", "B", 10)
        pdf.cell(W, 7, "Regional analysis", new_x="LMARGIN", new_y="NEXT")
        cols = [("Region", 62), ("Regional brain age", 34), ("Gap (y)", 22), ("z", 18), ("Saliency share", 30)]
        pdf.set_font("DejaVu", "B", 8.5)
        pdf.set_fill_color(240, 239, 236)
        for name, w in cols:
            pdf.cell(w, 6, name, border=0, fill=True)
        pdf.ln()
        pdf.set_font("DejaVu", "", 8.5)
        for r in regs:
            pdf.set_text_color(180, 40, 40) if r["z"] >= 2 else pdf.set_text_color(0, 0, 0)
            vals = [r["name"], f"{r['brain_age']:.1f}", f"{r['gap']:+.1f}", f"{r['z']:+.2f}",
                    f"{100 * r.get('saliency_share', 0):.0f}%"]
            for (name, w), v in zip(cols, vals):
                pdf.cell(w, 5.5, v)
            pdf.ln()
        pdf.set_text_color(0, 0, 0)

    if s["notes"]:
        pdf.ln(2)
        pdf.set_font("DejaVu", "B", 10)
        pdf.cell(W, 6, "Notes", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", "", 9)
        for note in s["notes"]:
            pdf.multi_cell(W, 5, f"•  {note}", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    pdf.set_font("DejaVu", "", 8)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(W, 4.2, report["disclaimer"] + f"  Model: {report['model']['members']} x {report['model']['name'].upper()} "
                   f"ensemble with {report['model']['mc_samples']} MC-dropout passes each.", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))
    return path


def write_report_bundle(report: dict, vol: np.ndarray, maps: dict, curves: dict, out_dir: Path,
                        label: str = "Uploaded scan") -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = {
        "slices": render_slices(vol, maps.get("occlusion"), out_dir / "slices.png"),
        "centile": centile_chart(report["chronological_age"], report["brain_age_gap"], report["brain_age_sd"],
                                 curves, out_dir / "centile.png"),
        "regional": regional_chart(report["regions"], out_dir / "regional.png"),
    }
    imgs["pdf"] = build_pdf(report, imgs, out_dir / "report.pdf", label)
    return imgs


_ = GROUP_COLORS  # re-exported for convenience
