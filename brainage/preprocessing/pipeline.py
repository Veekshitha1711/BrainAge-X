"""End-to-end preprocessing of one T1-weighted scan onto the working grid."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import nibabel as nib
import numpy as np

from ..grid import Grid
from . import steps

STEP_NAMES = [
    "Loading scan",
    "Reorienting to RAS",
    "Skull stripping",
    "Bias-field correction",
    "Affine registration to template",
    "Resampling & intensity normalisation",
    "Quality control",
]

ProgressFn = Callable[[str, float], None]


@dataclass
class Template:
    t1: np.ndarray
    mask: np.ndarray
    affine: np.ndarray


def build_mni_template(grid: Grid) -> Template:
    """MNI152 template and brain mask (bundled with nilearn) resampled to ``grid``."""
    from nilearn.datasets import load_mni152_brain_mask, load_mni152_template
    from nilearn.image import resample_img

    t1 = resample_img(load_mni152_template(resolution=1), target_affine=grid.affine, target_shape=grid.shape,
                      interpolation="continuous", force_resample=True, copy_header=True)
    mask = resample_img(load_mni152_brain_mask(resolution=1), target_affine=grid.affine, target_shape=grid.shape,
                        interpolation="nearest", force_resample=True, copy_header=True)
    m = np.asarray(mask.dataobj) > 0.5
    return Template(np.asarray(t1.dataobj, dtype=np.float32) * m, m, grid.affine)


def load_template(cfg) -> Template:
    pre = cfg["preprocessing"]
    src = pre.get("template", "mni152")
    if src == "mni152":
        return build_mni_template(Grid(2.0))
    t1 = nib.load(str(cfg.resolve(pre["template"])))
    mask = nib.load(str(cfg.resolve(pre["template_mask"])))
    return Template(np.asarray(t1.dataobj, dtype=np.float32), np.asarray(mask.dataobj) > 0, t1.affine)


def preprocess_scan(input_path: str | Path, out_dir: str | Path, cfg, template: Template | None = None,
                    progress: ProgressFn | None = None) -> dict:
    """Run the full pipeline. Writes ``t1_preproc.nii.gz``, ``brain_mask.nii.gz``, ``qc.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "work"
    work.mkdir(exist_ok=True)
    pre = cfg["preprocessing"]
    grid = Grid(float(cfg["data"]["voxel_mm"]))
    template = template or load_template(cfg)
    report: dict = {"steps": {}, "tools": {}}

    last = [time.time(), None]

    def tick(i: int):
        now = time.time()
        if last[1] is not None:  # seconds spent in the previous step
            report["steps"][STEP_NAMES[last[1]]] = round(now - last[0], 1)
        last[0], last[1] = now, i
        if progress:
            progress(STEP_NAMES[i], i / len(STEP_NAMES))

    t0 = time.time()
    tick(0)
    img = steps.load_input(input_path, work)
    report["input"] = {"shape": list(img.shape[:3]), "voxel_mm": [float(z) for z in img.header.get_zooms()[:3]]}

    tick(1)
    img = steps.reorient(img)
    data, aff = np.asarray(img.dataobj, dtype=np.float32), img.affine

    tick(2)
    mask, tool = steps.skull_strip(img, work, pre.get("skull_strip", ["synthstrip", "hdbet", "fallback"]))
    report["tools"]["skull_strip"] = tool

    tick(3)
    corrected, tool = steps.bias_correct(img, mask, pre.get("bias_correction", ["ants_n4", "fallback"]))
    report["tools"]["bias_correction"] = tool
    stripped = corrected * mask

    tick(4)
    tmpl_to_mov, ncc, tool = steps.register(stripped, mask, aff, template.t1, template.mask, template.affine,
                                           pre.get("registration", ["ants", "fallback"]))
    report["tools"]["registration"] = tool
    report["registration_matrix"] = tmpl_to_mov.tolist()

    tick(5)
    vol = steps.resample_to_grid(stripped, aff, tmpl_to_mov, grid.shape, grid.affine, order=1)
    m = steps.resample_to_grid(mask.astype(np.float32), aff, tmpl_to_mov, grid.shape, grid.affine,
                               order=1, antialias=False) > 0.5
    vol = steps.zscore_in_mask(vol, m)
    report["tools"]["normalisation"] = "z-score within brain mask"

    tick(6)
    voxel_ml = abs(np.linalg.det(aff[:3, :3])) / 1000.0
    brain_ml = float(mask.sum() * voxel_ml)
    # NCC between the result and the template on the output grid
    tm = steps.resample_to_grid(template.t1, template.affine, np.eye(4), grid.shape, grid.affine)
    tmm = steps.resample_to_grid(template.mask.astype(np.float32), template.affine, np.eye(4), grid.shape,
                                 grid.affine, antialias=False) > 0.5
    both = tmm | m
    final_ncc = float(np.corrcoef(vol[both], tm[both])[0, 1])
    dice = float(2 * (m & tmm).sum() / (m.sum() + tmm.sum() + 1e-6))
    flags = []
    lo, hi = pre.get("qc_brain_volume_ml", [800, 2300])
    if not lo <= brain_ml <= hi:
        flags.append(f"Brain volume {brain_ml:.0f} ml outside the expected range {lo}-{hi} ml")
    if final_ncc < pre.get("qc_min_ncc", 0.5):
        flags.append(f"Low similarity to template after registration (NCC {final_ncc:.2f})")
    if dice < pre.get("qc_min_dice", 0.8):
        flags.append(f"Brain mask overlaps template mask poorly (Dice {dice:.2f})")
    report["qc"] = {"brain_volume_ml": round(brain_ml, 1), "registration_ncc": round(final_ncc, 3),
                    "mask_dice_vs_template": round(dice, 3), "optimiser_ncc": round(ncc, 3), "flags": flags,
                    "passed": not flags}
    report["steps"][STEP_NAMES[last[1]]] = round(time.time() - last[0], 1)
    report["seconds"] = round(time.time() - t0, 1)

    nib.save(nib.Nifti1Image(vol, grid.affine), str(out_dir / "t1_preproc.nii.gz"))
    nib.save(nib.Nifti1Image(m.astype(np.uint8), grid.affine), str(out_dir / "brain_mask.nii.gz"))
    with open(out_dir / "qc.json", "w") as fh:
        json.dump(report, fh, indent=2)
    if progress:
        progress("Preprocessing complete", 1.0)
    return report
