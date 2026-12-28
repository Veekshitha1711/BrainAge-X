"""BrainAge-X web dashboard (FastAPI).

Run:   python -m uvicorn app.server:app --port 8000      (then open http://localhost:8000)
Config: set BRAINAGE_CONFIG (default configs/demo_cpu.yaml).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainage.config import load_config  # noqa: E402
from brainage.service import ANALYSIS_STEPS, Analyzer  # noqa: E402

CFG = load_config(os.environ.get("BRAINAGE_CONFIG", "configs/demo_cpu.yaml"))
RUN_DIR = CFG.resolve(CFG["outputs"]["dir"])
JOBS_DIR = ROOT / "app" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
DEMO_DIR = CFG.resolve(CFG["data"]["root"]) / "raw_demo"
MAX_UPLOAD = 512 * 1024 * 1024
ALLOWED = (".nii", ".nii.gz", ".zip")

app = FastAPI(title="BrainAge-X", version="0.1.0")
_executor = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_analyzer: Analyzer | None = None
_analyzer_error: str | None = None


def analyzer() -> Analyzer:
    global _analyzer, _analyzer_error
    if _analyzer is None:
        try:
            _analyzer = Analyzer(CFG)
            _analyzer_error = None
        except Exception as exc:
            _analyzer_error = str(exc)
            raise HTTPException(503, f"Model not ready: {exc}") from exc
    return _analyzer


def _job_dir(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        raise HTTPException(404, "unknown job")
    return JOBS_DIR / job_id


def _run_job(job_id: str, path: Path, age: float, sex: str | None, label: str):
    job = _jobs[job_id]

    def progress(step: str, frac: float):
        with _lock:
            job["step"] = step
            job["progress"] = round(frac, 3)
            if step in ANALYSIS_STEPS and step not in job["done_steps"]:
                idx = ANALYSIS_STEPS.index(step)
                job["done_steps"] = ANALYSIS_STEPS[:idx]

    try:
        report = analyzer().run(path, age, sex, _job_dir(job_id), progress=progress, label=label)
        with _lock:
            job.update(status="done", progress=1.0, step="Done", done_steps=list(ANALYSIS_STEPS), report=report)
    except Exception as exc:
        traceback.print_exc()
        with _lock:
            job.update(status="error", error=str(exc))


def _submit(path: Path, age: float, sex: str | None, label: str) -> dict:
    if not 18 <= age <= 100:
        raise HTTPException(400, "Age must be between 18 and 100 years (adult scans only)")
    analyzer()  # fail fast if the model is not trained/calibrated
    job_id = path.parent.name
    _jobs[job_id] = {"id": job_id, "status": "running", "step": "Queued", "progress": 0.0, "done_steps": [],
                     "steps": ANALYSIS_STEPS, "label": label, "age": age, "sex": sex}
    _executor.submit(_run_job, job_id, path, age, sex, label)
    return {"job_id": job_id}


@app.get("/api/status")
def status():
    ready = True
    try:
        analyzer()
    except HTTPException:
        ready = False
    return {"ready": ready, "error": _analyzer_error, "config": CFG["_config_path"],
            "voxel_mm": CFG["data"]["voxel_mm"], "synthetic": "synthetic" in str(CFG["data"]["root"])}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), age: float = Form(...), sex: str | None = Form(None)):
    name = (file.filename or "scan.nii.gz").lower()
    if not name.endswith(ALLOWED):
        raise HTTPException(400, "Upload a NIfTI (.nii / .nii.gz) file or a .zip of DICOM files")
    job_id = uuid.uuid4().hex[:12]
    d = JOBS_DIR / job_id
    d.mkdir(parents=True)
    suffix = ".nii.gz" if name.endswith(".nii.gz") else Path(name).suffix
    dest = d / f"input{suffix}"
    size = 0
    with open(dest, "wb") as fh:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                fh.close()
                shutil.rmtree(d, ignore_errors=True)
                raise HTTPException(413, "File too large")
            fh.write(chunk)
    return _submit(dest, float(age), sex if sex in ("F", "M") else None, Path(file.filename or "scan").name)


@app.get("/api/demo-scans")
def demo_scans():
    meta = DEMO_DIR / "demo_subjects.json"
    if not meta.exists():
        return []
    with open(meta) as fh:
        return json.load(fh)


@app.post("/api/demo/{name}")
def analyze_demo(name: str):
    items = {d["file"]: d for d in demo_scans()}
    if name not in items:
        raise HTTPException(404, "unknown demo scan")
    job_id = uuid.uuid4().hex[:12]
    d = JOBS_DIR / job_id
    d.mkdir(parents=True)
    dest = d / "input.nii.gz"
    shutil.copy(DEMO_DIR / name, dest)
    return _submit(dest, float(items[name]["age"]), items[name]["sex"], name.replace(".nii.gz", ""))


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    _job_dir(job_id)
    if job_id not in _jobs:
        rep = JOBS_DIR / job_id / "report.json"
        if rep.exists():
            with open(rep) as fh:
                return {"id": job_id, "status": "done", "progress": 1.0, "report": json.load(fh),
                        "steps": ANALYSIS_STEPS, "done_steps": ANALYSIS_STEPS}
        raise HTTPException(404, "unknown job")
    return JSONResponse(json.loads(json.dumps(_jobs[job_id], default=float)))


FILES = {"t1": "t1_preproc.nii.gz", "occlusion": "occlusion.nii.gz", "gradcam": "gradcam.nii.gz",
         "pdf": "report.pdf", "slices": "slices.png", "centile": "centile.png", "regional": "regional.png"}


@app.get("/api/jobs/{job_id}/file/{kind}")
def job_file(job_id: str, kind: str):
    if kind not in FILES:
        raise HTTPException(404, "unknown file")
    p = _job_dir(job_id) / FILES[kind]
    if not p.exists():
        raise HTTPException(404, "not ready")
    media = {"pdf": "application/pdf", "slices": "image/png", "centile": "image/png", "regional": "image/png"}
    fname = f"brainage_report_{job_id}.pdf" if kind == "pdf" else FILES[kind]
    return FileResponse(p, media_type=media.get(kind, "application/octet-stream"), filename=fname)


@app.get("/api/performance")
def performance():
    p = RUN_DIR / "performance.json"
    if not p.exists():
        raise HTTPException(404, "Run scripts/fit_and_evaluate.py first")
    return FileResponse(p, media_type="application/json")


@app.get("/api/figures/{name}")
def figure(name: str):
    if not re.fullmatch(r"[a-z_]+\.png", name):
        raise HTTPException(404)
    p = RUN_DIR / "figures" / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png")


app.mount("/", StaticFiles(directory=str(ROOT / "app" / "static"), html=True), name="static")
