"""Compute and save saliency maps for the two OASIS example subjects (slow on CPU)."""
import sys, zipfile, gzip
from pathlib import Path
import numpy as np, nibabel as nib
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
OUT = Path(sys.argv[1]); ZIP = zipfile.ZipFile(sys.argv[2]); names = set(ZIP.namelist())
from brainage.config import load_config
from brainage.inference import BrainAgeX
eng = BrainAgeX(load_config(str(ROOT / "configs/full_gpu.yaml")))
for sid in ["OAS1_0259_MR1", "OAS1_0308_MR1"]:
    rel = next(n for n in names if f"/{sid}." in n and n.endswith((".nii", ".nii.gz")))
    raw = ZIP.read(rel); raw = gzip.decompress(raw) if rel.endswith(".gz") else raw
    v = np.asarray(nib.Nifti1Image.from_bytes(raw).dataobj, dtype=np.float32)
    e = eng.explain(v, v != 0)
    for k in ("gradcam", "occlusion"):
        a = e[k]; print(sid, k, a.shape, float(np.nanmin(a)), float(np.nanmax(a)), int(np.isnan(a).sum()), flush=True)
    np.savez_compressed(OUT / f"{sid}.npz", vol=v, gradcam=e["gradcam"], occlusion=e["occlusion"])
print("saved", flush=True)
