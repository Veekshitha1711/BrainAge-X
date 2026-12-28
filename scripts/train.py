"""Train the brain-age deep ensemble (and optionally the 3D ResNet baseline).

Usage:
  python scripts/train.py --config configs/demo_cpu.yaml                 # SFCN ensemble
  python scripts/train.py --config configs/demo_cpu.yaml --model resnet3d --members 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainage.config import load_config  # noqa: E402
from brainage.data.manifest import load_manifest  # noqa: E402
from brainage.training.engine import train_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo_cpu.yaml")
    ap.add_argument("--model", default=None, help="sfcn | resnet3d (default: config model.name)")
    ap.add_argument("--members", type=int, default=None, help="ensemble size (default: config)")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    name = args.model or cfg["model"]["name"]
    members = args.members or int(cfg["training"]["ensemble_size"])
    df = load_manifest(cfg)
    print(df.groupby("split").size().to_string())
    out_dir = cfg.resolve(cfg["outputs"]["dir"]) / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir.parent / "splits.csv", index=False)
    for k in range(members):
        done = out_dir / f"{name}_m{k}.done"
        if done.exists():  # finished in an earlier (e.g. disconnected Colab) session
            print(f"member {k}: already trained, skipping")
            continue
        best = train_one(cfg, df, seed=1000 + k, out_path=out_dir / f"{name}_m{k}.pt", model_name=name)
        done.write_text(f"{best['val_mae']:.3f} {best['epoch']}\n")
        print(f"member {k}: best val MAE {best['val_mae']:.2f} at epoch {best['epoch']}")


if __name__ == "__main__":
    main()
