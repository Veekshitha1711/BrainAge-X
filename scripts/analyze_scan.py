"""Analyse one scan from the command line (same pipeline as the dashboard).

  python scripts/analyze_scan.py data/synthetic/raw_demo/demo_03_age60_AD.nii.gz --age 60 --sex F
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainage.config import load_config  # noqa: E402
from brainage.service import Analyzer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", help="T1 NIfTI (.nii/.nii.gz), DICOM folder or .zip of DICOMs")
    ap.add_argument("--age", type=float, required=True)
    ap.add_argument("--sex", default=None, choices=["F", "M", None])
    ap.add_argument("--config", default="configs/demo_cpu.yaml")
    ap.add_argument("--out", default=None, help="output folder (default outputs/<run>/cases/<scan name>)")
    ap.add_argument("--preprocessed", action="store_true", help="input is already on the working grid")
    args = ap.parse_args()
    cfg = load_config(args.config)
    name = Path(args.scan).name.replace(".nii.gz", "").replace(".nii", "")
    out = Path(args.out) if args.out else cfg.resolve(cfg["outputs"]["dir"]) / "cases" / name
    analyzer = Analyzer(cfg)
    rep = analyzer.run(args.scan, args.age, args.sex, out, preprocessed=args.preprocessed, label=name,
                       progress=lambda s, f: print(f"[{100 * f:5.1f}%] {s}", flush=True))
    s = rep["summary"]
    print()
    print(s["headline"])
    print(s["verdict"])
    print(f"Brain age {rep['brain_age']:.1f} ± {rep['brain_age_sd']:.1f} y | gap {rep['brain_age_gap']:+.1f} y | "
          f"z {rep['normative']['z']:+.2f} ({rep['normative']['text']})")
    for n in s["notes"]:
        print(" -", n)
    print("report:", out / "report.pdf")


if __name__ == "__main__":
    main()
