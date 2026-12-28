"""Generate the synthetic phantom cohort used by the CPU demo.

Writes, under data/synthetic/:
  template/   template T1 + brain mask (2 mm) and atlas at 2 mm and at the working resolution
  preproc/    preprocessed (template-space, z-scored) volumes for every subject. By default each
              subject is rendered as a RAW scanner-space scan (skull, random head pose, strong
              bias field) and run through the real preprocessing pipeline, so training data and
              uploaded scans are processed identically (--direct skips this; faster, but the
              model then sees a different domain than uploads).
  raw_demo/   a few RAW scanner-space scans (skull, rotation, strong bias field) to try the
              full preprocessing pipeline / dashboard upload on
  manifest.csv

Usage:  python scripts/make_synthetic_data.py --config configs/demo_cpu.yaml [--workers 7]
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainage.atlas import make_atlas, save_atlas  # noqa: E402
from brainage.config import load_config  # noqa: E402
from brainage.data.synthetic import (  # noqa: E402
    SYNTH_DATASETS, SiteProfile, SubjectSpec, apply_site, make_sites, render_phantom, sample_subjects)
from brainage.grid import Grid  # noqa: E402
from brainage.preprocessing.steps import _rotation, zscore_in_mask  # noqa: E402

HI = Grid(2.0)


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return a
    s = [n // f for n in a.shape]
    return a[: s[0] * f, : s[1] * f, : s[2] * f].reshape(s[0], f, s[1], f, s[2], f).mean(axis=(1, 3, 5))


def render_preprocessed(spec: SubjectSpec, site: SiteProfile, voxel_mm: float):
    X, Y, Z = HI.world_coords()
    ph = render_phantom(spec, X, Y, Z)
    rng = np.random.default_rng(spec.seed + 1)
    img = apply_site(ph["image"], site, HI.voxel_mm, X, Y, Z, rng)
    f = int(round(voxel_mm / HI.voxel_mm))
    img = block_mean(img, f)
    mask = block_mean(ph["brain"].astype(np.float32), f) > 0.5
    return zscore_in_mask(img, mask), mask


_CFG = None
_TEMPLATE = None


def _init_worker(cfg_path=None):
    global _CFG, _TEMPLATE
    import torch
    torch.set_num_threads(1)
    if cfg_path:
        from brainage.preprocessing.pipeline import load_template
        _CFG = load_config(cfg_path)
        _TEMPLATE = load_template(_CFG)


def _work(args):
    """Default mode: render a RAW scanner-space scan and run the real preprocessing pipeline on it,
    so training data and uploaded scans go through exactly the same processing."""
    spec, site, voxel_mm, out_path, via_pipeline = args
    grid = Grid(voxel_mm)
    if not via_pipeline:
        vol, _ = render_preprocessed(spec, site, voxel_mm)
        nib.save(nib.Nifti1Image(vol.astype(np.float32), grid.affine), str(out_path))
        return str(out_path), {}
    import shutil
    import tempfile

    from brainage.preprocessing.pipeline import preprocess_scan

    work = Path(tempfile.mkdtemp(prefix="bax_"))
    try:
        raw = work / "raw.nii.gz"
        make_raw_scan(spec, site, raw, np.random.default_rng(spec.seed + 7), voxel=2.0, shape=(96, 112, 96))
        rep = preprocess_scan(raw, work / "pp", _CFG, _TEMPLATE)
        shutil.move(str(work / "pp" / "t1_preproc.nii.gz"), str(out_path))
        return str(out_path), rep["qc"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def make_raw_scan(spec: SubjectSpec, site: SiteProfile, out_path: Path, rng: np.random.Generator,
                  voxel: float = 1.5, shape=(128, 150, 128)):
    """A scanner-space scan: skull + scalp, random head pose, strong bias field, int16 units."""
    angles = np.deg2rad(rng.uniform(-8, 8, size=3))
    shift = rng.uniform(-10, 10, size=3)
    R = _rotation(angles)
    aff = np.eye(4)
    aff[:3, :3] *= voxel
    aff[:3, 3] = -0.5 * voxel * np.array(shape) + np.array([0.0, -15.0, 10.0])
    idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), axis=-1).reshape(-1, 3)
    scanner = idx @ aff[:3, :3].T + aff[:3, 3]
    tmpl = (scanner - shift) @ R  # inverse rigid: R^T (x - t)
    X, Y, Z = (tmpl[:, i].reshape(shape).astype(np.float32) for i in range(3))
    ph = render_phantom(spec, X, Y, Z, with_skull=True)
    img = apply_site(ph["image"], site, voxel, X, Y, Z, rng, bias_scale=7.0)
    img = np.clip(img * 900, 0, 32000).astype(np.int16)
    nib.save(nib.Nifti1Image(img, aff), str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo_cpu.yaml")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply dataset sizes (e.g. 0.2 for a quick run)")
    ap.add_argument("--direct", action="store_true",
                    help="render directly in template space (fast) instead of raw scan + preprocessing pipeline")
    args = ap.parse_args()
    cfg = load_config(args.config)
    voxel = float(cfg["data"]["voxel_mm"])
    root = cfg.resolve(cfg["data"]["root"])
    (root / "template").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # ---- template (age 50, healthy, noise-free) and atlas
    tspec = SubjectSpec("template", 50.0, "F", seed=12345)
    neutral = SiteProfile("template", noise=0.0, bias=0.0, blur_mm=1.0)
    t2, m2 = render_preprocessed(tspec, neutral, 2.0)
    nib.save(nib.Nifti1Image(t2, HI.affine), str(root / "template" / "template_t1_2mm.nii.gz"))
    nib.save(nib.Nifti1Image(m2.astype(np.uint8), HI.affine), str(root / "template" / "template_mask_2mm.nii.gz"))
    save_atlas(root / "template" / "atlas_2mm.nii.gz", HI, make_atlas(HI, m2))
    g = Grid(voxel)
    tv, mv = render_preprocessed(tspec, neutral, voxel)
    save_atlas(cfg.resolve(cfg["data"]["atlas"]), g, make_atlas(g, mv))
    print("template + atlas written")

    # ---- cohort
    jobs, rows = [], []
    sites_by_ds = {}
    for ds, (n, age_range, n_sites, clinical) in SYNTH_DATASETS.items():
        n = max(10, int(round(n * args.scale)))
        sites = make_sites(ds, n_sites, rng)
        sites_by_ds[ds] = sites
        out_dir = root / "preproc" / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        for spec in sample_subjects(ds, n, age_range, clinical, rng):
            site = sites[int(rng.integers(len(sites)))]
            path = out_dir / f"{spec.subject_id}.nii.gz"
            jobs.append((spec, site, voxel, path, not args.direct))
            d = spec.to_dict()
            rows.append({
                "subject_id": spec.subject_id, "dataset": ds, "site": site.name, "age": spec.age,
                "sex": spec.sex, "diagnosis": spec.diagnosis, "mmse": d["mmse"], "cdr": d["cdr"],
                "path": str(path.relative_to(cfg.resolve("."))).replace("\\", "/"),
                "true_bio_offset": round(spec.bio_offset, 2), "true_severity": round(spec.severity, 3),
            })
    mode = "direct template-space rendering" if args.direct else "raw scan -> preprocessing pipeline"
    print(f"rendering {len(jobs)} subjects ({mode}) with {args.workers} workers ...")
    with Pool(args.workers, initializer=_init_worker, initargs=(None if args.direct else cfg["_config_path"],)) as pool:
        for i, (_, qc) in enumerate(pool.imap(_work, jobs, chunksize=2)):
            rows[i]["qc_passed"] = qc.get("passed", True)
            rows[i]["qc_flags"] = "; ".join(qc.get("flags", []))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(root / "manifest.csv", index=False)
    print(f"QC flagged: {int((~df.qc_passed).sum())} / {len(df)}")
    print("manifest:", root / "manifest.csv")

    # ---- raw demo scans for the preprocessing pipeline / dashboard (unseen OASIS-like site)
    raw_dir = root / "raw_demo"
    raw_dir.mkdir(exist_ok=True)
    site = sites_by_ds["SYN-OASIS"][0]
    noisy = SiteProfile("unfamiliar-scanner", contrast=0.75, gamma=1.35, noise=0.09, blur_mm=2.4, bias=0.06, seed=99)
    demos = [
        ("demo_01_age34_CN", 34.0, "M", "CN", 0.0, site),
        ("demo_02_age60_CN", 60.0, "F", "CN", 0.0, site),
        ("demo_03_age60_AD", 60.0, "F", "AD", 0.6, site),
        ("demo_04_age72_MCI", 72.0, "M", "MCI", 0.5, site),
        ("demo_05_age78_AD", 78.0, "F", "AD", 0.9, site),
        ("demo_06_age45_CN_lowquality", 45.0, "M", "CN", 0.0, noisy),
    ]
    meta = []
    for k, (name, age, sex, dx, sev, s) in enumerate(demos):
        spec = SubjectSpec(name, age, sex, dx, sev, seed=777 + k)
        make_raw_scan(spec, s, raw_dir / f"{name}.nii.gz", np.random.default_rng(k))
        meta.append({"file": f"{name}.nii.gz", "age": age, "sex": sex, "diagnosis": dx, "severity": sev,
                     "site": s.name})
    with open(raw_dir / "demo_subjects.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print("raw demo scans:", raw_dir)


if __name__ == "__main__":
    main()
