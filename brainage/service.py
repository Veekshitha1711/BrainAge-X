"""Single-scan analysis: raw MRI -> preprocessing -> brain age -> report bundle."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import nibabel as nib
import numpy as np

from .grid import Grid
from .inference import BrainAgeX
from .preprocessing.pipeline import STEP_NAMES, Template, load_template, preprocess_scan
from .report import write_report_bundle

ANALYSIS_STEPS = STEP_NAMES + ["Brain-age prediction (ensemble + MC dropout)", "Explainability (Grad-CAM, occlusion)",
                               "Region-wise brain age & report"]


class Analyzer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.engine = BrainAgeX(cfg)
        self.template: Template = load_template(cfg)
        self.grid = Grid(float(cfg["data"]["voxel_mm"]))

    def run(self, input_path: str | Path, age: float, sex: str | None, job_dir: str | Path,
            progress: Callable[[str, float], None] | None = None, preprocessed: bool = False,
            label: str = "Uploaded scan") -> dict:
        job_dir = Path(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        n_pre = len(STEP_NAMES)
        total = len(ANALYSIS_STEPS)

        def pre_progress(step: str, frac: float):
            if progress:
                progress(step, frac * n_pre / total)

        if preprocessed:
            img = nib.load(str(input_path))
            vol = np.asarray(img.dataobj, dtype=np.float32)
            mask = vol != 0
            nib.save(nib.Nifti1Image(vol, self.grid.affine), str(job_dir / "t1_preproc.nii.gz"))
            qc = {"qc": {"flags": [], "passed": True, "note": "already preprocessed"}}
        else:
            qc = preprocess_scan(input_path, job_dir, self.cfg, self.template, pre_progress)
            vol = np.asarray(nib.load(str(job_dir / "t1_preproc.nii.gz")).dataobj, dtype=np.float32)
            mask = np.asarray(nib.load(str(job_dir / "brain_mask.nii.gz")).dataobj) > 0

        if progress:
            progress(ANALYSIS_STEPS[n_pre], n_pre / total)
        # predict first (cheap), then explain
        if progress:
            progress(ANALYSIS_STEPS[n_pre + 1], (n_pre + 1) / total)
        report, maps = self.engine.analyze(vol, mask, float(age), sex, qc=qc, do_explain=True)
        if progress:
            progress(ANALYSIS_STEPS[n_pre + 2], (n_pre + 2) / total)
        for name, m in maps.items():
            nib.save(nib.Nifti1Image(m.astype(np.float32), self.grid.affine), str(job_dir / f"{name}.nii.gz"))
        curves = self.engine.normative.centile_curves(np.arange(18, 96))
        curves["age"] = list(range(18, 96))
        report["centile_curves"] = curves
        write_report_bundle(report, vol, maps, curves, job_dir, label)
        with open(job_dir / "report.json", "w") as fh:
            json.dump(report, fh, indent=2, default=float)
        if progress:
            progress("Done", 1.0)
        return report
