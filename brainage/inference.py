"""BrainAge-X inference: ensemble prediction, bias correction, normative comparison,
uncertainty, explainability and region-wise brain age for one subject or a batch."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from .analysis import explain as ex
from .analysis.bias_correction import BiasCorrection
from .analysis.normative import NormativeModel
from .analysis.regional import regional_features, stack_features
from .analysis.uncertainty import combine, interval
from .atlas import REGION_DISPLAY, load_atlas
from .models.soft_labels import AgeBins
from .training.engine import device, load_member, mc_dropout

DISCLAIMER = ("Research and decision-support prototype. The brain-age gap is a risk marker for screening "
              "and referral, not a diagnosis. Interpret together with clinical assessment.")


class BrainAgeX:
    def __init__(self, cfg, model_name: str | None = None, require_calibration: bool = True):
        self.cfg = cfg
        self.out_dir = cfg.resolve(cfg["outputs"]["dir"])
        self.bins = AgeBins.from_config(cfg)
        self.dev = device()
        name = model_name or cfg["model"]["name"]
        paths = sorted((self.out_dir / "models").glob(f"{name}_m*.pt"))
        if not paths:
            raise FileNotFoundError(f"No trained '{name}' models in {self.out_dir / 'models'}; run scripts/train.py")
        self.members = [load_member(p, cfg, self.dev) for p in paths]
        self.member_paths = [str(p) for p in paths]
        self.atlas = load_atlas(cfg.resolve(cfg["data"]["atlas"]))
        self.calibration = None
        self.regional = None
        cal_path = self.out_dir / "calibration.json"
        if cal_path.exists():
            with open(cal_path) as fh:
                self.calibration = json.load(fh)
            self.bias = BiasCorrection(**self.calibration["bias"])
            self.normative = NormativeModel(**self.calibration["normative"])
            reg_path = self.out_dir / "regional.pkl"
            if reg_path.exists():
                with open(reg_path, "rb") as fh:
                    self.regional = pickle.load(fh)
        elif require_calibration:
            raise FileNotFoundError(f"{cal_path} not found; run scripts/fit_and_evaluate.py")

    # ------------------------------------------------------------------ batch prediction
    @torch.no_grad()
    def predict_batch(self, vols: np.ndarray, mc_samples: int | None = None, batch: int = 32) -> dict:
        """vols: (N, D, H, W). Returns per-member deterministic preds/spreads, MC samples and combined stats."""
        T = int(mc_samples if mc_samples is not None else self.cfg["uncertainty"]["mc_samples"])
        det, spread, mc = [], [], []
        for model in self.members:
            d_m, s_m, mc_m = [], [], []
            for i in range(0, len(vols), batch):
                x = torch.from_numpy(np.ascontiguousarray(vols[i:i + batch], dtype=np.float32))[:, None].to(self.dev)
                p = model(x).exp()
                d_m.append(self.bins.expectation(p).cpu().numpy())
                s_m.append(self.bins.spread(p).cpu().numpy())
                if T:
                    mc_m.append(mc_dropout(model, x, self.bins, T).cpu().numpy())
            det.append(np.concatenate(d_m))
            spread.append(np.concatenate(s_m))
            if T:
                mc.append(np.concatenate(mc_m))
        det, spread = np.stack(det), np.stack(spread)
        out = {"member_pred": det, "member_spread": spread}
        if T:
            mc = np.stack(mc)
            out["mc"] = mc
            out.update(combine(mc, spread))
        else:
            out.update(combine(det[:, :, None], spread))
        return out

    # ------------------------------------------------------------------ single subject
    def explain(self, vol: np.ndarray, mask: np.ndarray) -> dict:
        e = self.cfg["explain"]
        vox = float(self.cfg["data"]["voxel_mm"])
        patch = max(2, int(round(e["occlusion_patch_mm"] / vox)))
        stride = max(1, int(round(e["occlusion_stride_mm"] / vox)))
        x = torch.from_numpy(vol.astype(np.float32))[None, None].to(self.dev)
        cams, occs = [], []
        for model in self.members:
            with torch.enable_grad():
                cams.append(ex.grad_cam(model, x, self.bins, int(e["gradcam_block"])))
        occs.append(ex.occlusion(self.members[0], x, self.bins, patch, stride))
        cam = np.mean(cams, axis=0)
        occ = np.mean(occs, axis=0)
        return {
            "gradcam": ex.normalise_map(cam, mask),
            "occlusion": ex.normalise_map(occ, mask),
            "gradcam_regions": ex.region_summary(cam * mask, self.atlas),
            "occlusion_regions": ex.region_summary(occ * mask, self.atlas),
        }

    def analyze(self, vol: np.ndarray, mask: np.ndarray, age: float, sex: str | None = None,
                qc: dict | None = None, do_explain: bool = True) -> tuple[dict, dict]:
        """Full single-subject analysis. Returns (report dict, maps dict of 3D arrays)."""
        if self.calibration is None:
            raise RuntimeError("Model is not calibrated")
        res = self.predict_batch(vol[None])
        k = float(self.calibration["uncertainty"].get("sd_scale", 1.0))  # sigma-scaling from validation
        for key in ("sd_total", "sd_mc_dropout", "sd_ensemble", "sd_aleatoric"):
            res[key] = res[key] * k
        raw = float(res["mean"][0])
        sd_raw = float(res["sd_total"][0])
        corrected = float(self.bias.correct(raw))
        sd = float(self.bias.correct_sd(sd_raw))
        gap = corrected - age
        norm = self.normative.describe(gap, age)
        thr = float(self.calibration["uncertainty"]["flag_sd"])
        lo, hi = interval(corrected, sd)
        report = {
            "chronological_age": round(float(age), 1),
            "sex": sex,
            "raw_predicted_age": round(raw, 2),
            "brain_age": round(corrected, 2),
            "brain_age_sd": round(sd, 2),
            "brain_age_interval95": [round(lo, 1), round(hi, 1)],
            "brain_age_gap": round(gap, 2),
            "gap_interval95": [round(lo - age, 1), round(hi - age, 1)],
            "bias_correction": self.bias.to_dict(),
            "normative": norm,
            "uncertainty": {
                "sd_total": round(sd, 2),
                "sd_mc_dropout": round(float(self.bias.correct_sd(res["sd_mc_dropout"][0])), 2),
                "sd_ensemble": round(float(self.bias.correct_sd(res["sd_ensemble"][0])), 2),
                "sd_aleatoric": round(float(self.bias.correct_sd(res["sd_aleatoric"][0])), 2),
                "flag_threshold": round(float(self.bias.correct_sd(thr)), 2),
                "low_confidence": bool(sd_raw > thr),
                "member_predictions": [round(float(self.bias.correct(p)), 2) for p in res["member_pred"][:, 0]],
            },
            "qc": qc or {},
            "model": {"name": self.cfg["model"]["name"], "members": len(self.members),
                      "mc_samples": int(self.cfg["uncertainty"]["mc_samples"]),
                      "test_mae": self.calibration.get("summary", {}).get("test_mae")},
            "disclaimer": DISCLAIMER,
        }
        maps: dict = {}
        regions = []
        reg_pred = None
        if self.regional is not None:
            F = stack_features([regional_features(vol, self.atlas)])
            reg_pred = self.regional.predict(F, np.array([age]))
        if do_explain:
            e = self.explain(vol, mask)
            maps["gradcam"], maps["occlusion"] = e["gradcam"], e["occlusion"]
        for name, disp in REGION_DISPLAY.items():
            row = {"region": name, "name": disp}
            if reg_pred is not None:
                r = reg_pred[name]
                row.update({"brain_age": round(float(r["corrected"][0]), 1), "gap": round(float(r["gap"][0]), 1),
                            "z": round(float(r["z"][0]), 2)})
            if do_explain:
                row["saliency_share"] = round(e["occlusion_regions"].get(name, {}).get("share", 0.0), 3)
                row["gradcam_share"] = round(e["gradcam_regions"].get(name, {}).get("share", 0.0), 3)
            regions.append(row)
        if reg_pred is not None:
            regions.sort(key=lambda r: -r.get("z", 0))
        report["regions"] = regions
        report["summary"] = summarise(report)
        return report, maps


def summarise(r: dict) -> dict:
    gap = r["brain_age_gap"]
    norm = r["normative"]
    headline = (f"This brain looks {abs(gap):.0f} year{'s' if abs(round(gap)) != 1 else ''} "
                f"{'older' if gap >= 0 else 'younger'} than expected for age {r['chronological_age']:.0f}")
    qc_flags = r.get("qc", {}).get("qc", {}).get("flags", [])
    if qc_flags:
        r["uncertainty"]["low_confidence"] = True
        verdict = "Result not reliable: the scan failed quality control. Check the image and re-acquire or re-process."
    elif norm["level"] == "flag":
        verdict = "Accelerated ageing: flagged for follow-up"
    elif norm["level"] == "elevated":
        verdict = "Elevated brain-age gap: consider follow-up"
    elif norm["level"] == "upper-normal":
        verdict = "Upper end of the normal range for age"
    elif norm["level"] == "younger-looking":
        verdict = "Healthy (younger-looking) ageing"
    else:
        verdict = "Within the normal range for age"
    notes = []
    regs = [x for x in r.get("regions", []) if "z" in x]
    oldest = [x for x in regs if x["z"] >= 2.0][:3]
    if oldest:
        names = ", ".join(x["name"] for x in oldest)
        notes.append(f"Regions looking oldest relative to healthy peers: {names}.")
        if "hippocampus" in {x["region"] for x in oldest[:2]}:
            notes.append("Medial-temporal (hippocampal) predominance: a pattern typical of early Alzheimer's "
                         "disease. This is not a diagnosis.")
    if r["uncertainty"]["low_confidence"]:
        notes.append("Prediction uncertainty is unusually high (poor image quality or unfamiliar scanner): "
                     "interpret with caution.")
    for f in r.get("qc", {}).get("qc", {}).get("flags", []):
        notes.append(f"QC: {f}")
    return {"headline": headline, "verdict": verdict, "notes": notes}
