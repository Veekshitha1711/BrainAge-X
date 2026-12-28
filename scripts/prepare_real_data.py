"""Preprocess the real public datasets onto the working grid and build data/real/manifest.csv.

Datasets (project document Sec. 6). Download them yourself under their data-use agreements:
  IXI      https://brain-development.org/ixi-dataset/   (IXI-T1.tar + IXI.xls)
  OASIS-1  https://sites.wustl.edu/oasisbrains/          (disc folders + oasis_cross-sectional.csv)
  OpenBHB  https://baobab.unige.ch/openbhb (or IEEE DataPort) - quasi-raw .npy + participants.tsv
  Cam-CAN  https://camcan-archive.mrc-cbu.cam.ac.uk/      (BIDS: sub-*/anat/*T1w.nii.gz + participants.tsv)

Examples:
  python scripts/prepare_real_data.py --config configs/full_gpu.yaml atlas
  python scripts/prepare_real_data.py --config configs/full_gpu.yaml ixi --t1-dir D:/IXI-T1 --demographics D:/IXI.xls
  python scripts/prepare_real_data.py --config configs/full_gpu.yaml oasis1 --root D:/OASIS1 --csv D:/oasis_cross-sectional.csv
  python scripts/prepare_real_data.py --config configs/full_gpu.yaml openbhb --root D:/openBHB
  python scripts/prepare_real_data.py --config configs/full_gpu.yaml bids --root D:/camcan --name CamCAN

Each command appends its subjects to the manifest (re-running a dataset replaces its rows).
OASIS-1 diagnosis from CDR: 0 -> CN, 0.5 -> MCI (very mild dementia, used as an MCI proxy), >= 1 -> AD.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainage.atlas import make_atlas, save_atlas  # noqa: E402
from brainage.config import load_config  # noqa: E402
from brainage.grid import Grid  # noqa: E402
from brainage.preprocessing import steps  # noqa: E402
from brainage.preprocessing.pipeline import load_template, preprocess_scan  # noqa: E402

_CFG = None
_TEMPLATE = None


def _init(cfg_path):
    global _CFG, _TEMPLATE
    _CFG = load_config(cfg_path)
    _TEMPLATE = load_template(_CFG)
    if os.environ.get("BRAINAGE_ALLOW_FALLBACK_STRIP") != "1":
        # the built-in skull stripper is only good enough for the synthetic phantoms: on real heads it leaves
        # scalp, eyes and neck in place, so real data must use SynthStrip / HD-BET (or fail loudly)
        pre = _CFG["preprocessing"]
        pre["skull_strip"] = [m for m in pre.get("skull_strip", []) if m != "fallback"]


def _usable(qc: dict) -> bool:
    """A saved result can be reused only if it was made with a proper skull stripper."""
    tool = qc.get("tools", {}).get("skull_strip", "")
    return bool(tool) and not tool.startswith("built-in")


def _prep(job):
    src, out_dir, dest = job
    qc_file = Path(str(dest).replace(".nii.gz", ".qc.json"))
    if Path(dest).exists() and qc_file.exists():  # finished in an earlier (disconnected) session
        qc = json.loads(qc_file.read_text())
        if _usable(qc):
            return str(dest), qc
    try:
        rep = preprocess_scan(src, out_dir, _CFG, _TEMPLATE)
        qc = {"tools": rep["tools"], **rep["qc"]}
        shutil.copyfile(Path(out_dir, "t1_preproc.nii.gz"), dest)
        qc_file.write_text(json.dumps(qc, default=float))
        shutil.rmtree(out_dir, ignore_errors=True)  # intermediate files are not needed
        return str(dest), qc
    except Exception as exc:
        return None, {"error": str(exc), "passed": False, "flags": [str(exc)]}


def run_jobs(cfg, rows: list[dict], dataset: str, workers: int) -> pd.DataFrame:
    root = cfg.resolve(cfg["data"]["root"])
    out = root / "preproc" / dataset
    out.mkdir(parents=True, exist_ok=True)
    # scratch space for intermediate files: keep it on local disk (BRAINAGE_WORK) when root is a network drive
    work = Path(os.environ.get("BRAINAGE_WORK", root / "work"))
    jobs = [(r.pop("src"), work / dataset / r["subject_id"], out / f"{r['subject_id']}.nii.gz") for r in rows]
    with Pool(workers, initializer=_init, initargs=(cfg["_config_path"],)) as pool:
        results = []
        for i, res in enumerate(pool.imap(_prep, jobs, chunksize=1), 1):
            results.append(res)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {dataset}: {i}/{len(jobs)} scans done", flush=True)
    keep, errors = [], {}
    for r, (dest, qc) in zip(rows, results):
        if dest is None:
            errors.setdefault(qc["error"], []).append(r["subject_id"])
            continue
        r.update(path=str(Path(dest).relative_to(cfg.resolve("."))).replace("\\", "/"), qc_passed=qc["passed"],
                 qc_flags="; ".join(qc["flags"]))
        keep.append(r)
    for err, ids in errors.items():  # one line per distinct error, not one per scan
        print(f"  FAILED {len(ids)} scans (e.g. {', '.join(ids[:3])}): {err}")
    print(f"{dataset}: {len(keep)}/{len(rows)} preprocessed, {sum(not r['qc_passed'] for r in keep)} with QC flags")
    if keep:
        (out / "COMPLETE").write_text(str(len(keep)))
    return pd.DataFrame(keep)


def update_manifest(cfg, df: pd.DataFrame, dataset: str):
    if df.empty:  # never wipe the manifest because a run failed
        print(f"manifest not changed: no {dataset} scans were preprocessed")
        return
    path = cfg.resolve(cfg["data"]["manifest"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[old.dataset != dataset], df], ignore_index=True)
    df.to_csv(path, index=False)
    print("manifest:", path, f"({len(df)} rows)")


def cmd_atlas(cfg, args):
    grid = Grid(float(cfg["data"]["voxel_mm"]))
    tm = load_template(cfg)
    mask = steps.resample_to_grid(tm.mask.astype(np.float32), tm.affine, np.eye(4), grid.shape, grid.affine,
                                  antialias=False) > 0.5
    path = cfg.resolve(cfg["data"]["atlas"])
    path.parent.mkdir(parents=True, exist_ok=True)
    save_atlas(path, grid, make_atlas(grid, mask))
    print("atlas:", path)


def cmd_ixi(cfg, args):
    demo = pd.read_excel(args.demographics)
    demo = demo.dropna(subset=["AGE"]).drop_duplicates("IXI_ID").set_index("IXI_ID")
    rows = []
    for f in sorted(Path(args.t1_dir).glob("IXI*-T1.nii.gz")):
        m = re.match(r"IXI(\d+)-(\w+)-\d+-T1", f.name)
        if not m or int(m.group(1)) not in demo.index:
            continue
        d = demo.loc[int(m.group(1))]
        if d["AGE"] < 18:
            continue
        rows.append({"subject_id": f"IXI{int(m.group(1)):03d}", "dataset": "IXI", "site": f"IXI-{m.group(2)}",
                     "age": round(float(d["AGE"]), 1), "sex": "M" if int(d["SEX_ID (1=m, 2=f)"]) == 1 else "F",
                     "diagnosis": "CN", "mmse": np.nan, "cdr": np.nan, "src": str(f)})
    update_manifest(cfg, run_jobs(cfg, rows, "IXI", args.workers), "IXI")


def oasis_raw_to_nifti(hdr: Path, dest: Path) -> Path:
    """OASIS-1 RAW mpr images are Analyze 7.5 without usable orientation. Stored axes (Marcus et al. 2007;
    brainder.org OASIS-to-NIfTI recipe, sform 0 0 -1.25 / 1 0 0 / 0 1 0): axis 0 = posterior->anterior (1 mm),
    axis 1 = inferior->superior (1 mm), axis 2 = sagittal, 1.25 mm. The left-right sign is not certain, which
    is harmless here because training uses random left-right flips."""
    if dest.exists():
        return dest
    data = np.squeeze(np.asarray(nib.load(str(hdr)).dataobj, dtype=np.float32))
    aff = np.array([[0, 0, -1.25, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1]])
    aff[:3, 3] = -aff[:3, :3] @ ((np.array(data.shape) - 1) / 2)  # volume centre at the origin
    dest.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, aff), str(dest))
    return dest


def cmd_oasis1(cfg, args):
    src = Path(args.csv)
    meta = pd.read_excel(src) if src.suffix.lower() in (".xls", ".xlsx") else pd.read_csv(src)
    meta = meta.set_index("ID")
    rows = []
    for sid, d in meta.iterrows():
        if not str(sid).endswith("_MR1") or pd.isna(d["Age"]) or d["Age"] < 18:
            continue
        hdr = sorted(Path(args.root).glob(f"**/{sid}/RAW/{sid}_mpr-1_anon.hdr"))
        if not hdr:
            continue
        cdr = d.get("CDR")
        dx = "CN" if pd.isna(cdr) or cdr == 0 else "MCI" if cdr == 0.5 else "AD"
        conv = Path(os.environ.get("BRAINAGE_WORK", cfg.resolve(cfg["data"]["root"]) / "work")) / "oasis_nifti"
        src = oasis_raw_to_nifti(hdr[0], conv / f"{sid}.nii.gz")
        rows.append({"subject_id": sid, "dataset": "OASIS1", "site": "OASIS1", "age": float(d["Age"]),
                     "sex": d["M/F"], "diagnosis": dx, "mmse": d.get("MMSE"), "cdr": cdr, "src": str(src)})
    print(f"OASIS1: {len(rows)} subjects with a scan found under {args.root}")
    if not rows:
        raise SystemExit("No OASIS-1 scans found: expected <root>/**/OAS1_xxxx_MR1/RAW/OAS1_xxxx_MR1_mpr-1_anon.hdr")
    update_manifest(cfg, run_jobs(cfg, rows, "OASIS1", args.workers), "OASIS1")


def cmd_bids(cfg, args):
    part = pd.read_csv(Path(args.root) / "participants.tsv", sep="\t")
    age_col = next(c for c in part.columns if c.lower() in ("age", "age_at_scan"))
    sex_col = next((c for c in part.columns if c.lower() in ("sex", "gender", "sex_text")), None)
    rows = []
    for _, d in part.iterrows():
        pid = str(d["participant_id"])
        pid = pid if pid.startswith("sub-") else f"sub-{pid}"
        t1 = sorted((Path(args.root) / pid).glob("**/anat/*T1w.nii*"))
        if not t1 or pd.isna(d[age_col]) or float(d[age_col]) < 18:
            continue
        sex = str(d[sex_col])[0].upper() if sex_col else ""
        rows.append({"subject_id": f"{args.name}-{pid}", "dataset": args.name, "site": args.name,
                     "age": float(d[age_col]), "sex": sex, "diagnosis": "CN", "mmse": np.nan, "cdr": np.nan,
                     "src": str(t1[0])})
    update_manifest(cfg, run_jobs(cfg, rows, args.name, args.workers), args.name)


def cmd_openbhb(cfg, args):
    """OpenBHB quasi-raw data are already skull-stripped, bias-corrected and affinely registered to
    MNI152 at 1.5 mm (182 x 218 x 182). They only need resampling to the working grid + z-scoring."""
    root = Path(args.root)
    part = pd.read_csv(root / "participants.tsv", sep="\t")
    grid = Grid(float(cfg["data"]["voxel_mm"]))
    aff = np.diag([1.5, 1.5, 1.5, 1.0])
    aff[:3, 3] = args.origin
    out = cfg.resolve(cfg["data"]["root"]) / "preproc" / "OpenBHB"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, d in part.iterrows():
        pid = str(d["participant_id"])
        f = next(iter(sorted(root.glob(f"**/sub-{pid}*quasiraw*.npy"))), None)
        if f is None or float(d["age"]) < 18:
            continue
        v = np.squeeze(np.load(f)).astype(np.float32)
        m = v > 0
        vol = steps.resample_to_grid(v, aff, np.eye(4), grid.shape, grid.affine)
        mk = steps.resample_to_grid(m.astype(np.float32), aff, np.eye(4), grid.shape, grid.affine, antialias=False) > 0.5
        dest = out / f"OpenBHB-{pid}.nii.gz"
        nib.save(nib.Nifti1Image(steps.zscore_in_mask(vol, mk), grid.affine), str(dest))
        rows.append({"subject_id": f"OpenBHB-{pid}", "dataset": "OpenBHB", "site": f"OpenBHB-{d.get('site', 'na')}",
                     "age": float(d["age"]), "sex": str(d.get("sex", ""))[:1].upper(), "diagnosis": "CN",
                     "mmse": np.nan, "cdr": np.nan,
                     "path": str(dest.relative_to(cfg.resolve("."))).replace("\\", "/"), "qc_passed": True})
    update_manifest(cfg, pd.DataFrame(rows), "OpenBHB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full_gpu.yaml")
    ap.add_argument("--workers", type=int, default=4)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("atlas")
    p = sub.add_parser("ixi")
    p.add_argument("--t1-dir", required=True)
    p.add_argument("--demographics", required=True)
    p = sub.add_parser("oasis1")
    p.add_argument("--root", required=True)
    p.add_argument("--csv", required=True)
    p = sub.add_parser("bids")
    p.add_argument("--root", required=True)
    p.add_argument("--name", required=True)
    p = sub.add_parser("openbhb")
    p.add_argument("--root", required=True)
    p.add_argument("--origin", type=float, nargs=3, default=[-90.0, -126.0, -72.0],
                   help="world coordinate of voxel (0,0,0) of the quasi-raw grid")
    args = ap.parse_args()
    cfg = load_config(args.config)
    {"atlas": cmd_atlas, "ixi": cmd_ixi, "oasis1": cmd_oasis1, "bids": cmd_bids, "openbhb": cmd_openbhb}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
