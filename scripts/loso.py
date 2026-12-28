"""Leave-one-hospital-out (LOSO) evaluation within IXI.

For each IXI hospital: train an SFCN ensemble on healthy subjects from the other two hospitals
(age-stratified train / val / test split), fit the linear age-bias correction on their validation
split, and evaluate on (a) the within-site test split and (b) every subject of the held-out
hospital. This isolates a change of scanner / hospital from the population and protocol
differences that come with a different study (OASIS-1).

Usage (GPU):
  python scripts/loso.py --config configs/full_gpu.yaml --members 3
  python scripts/loso.py --config configs/full_gpu.yaml --summarize-only
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainage.config import load_config  # noqa: E402
from brainage.data.dataset import load_volume  # noqa: E402
from brainage.data.manifest import assign_splits  # noqa: E402
from brainage.inference import BrainAgeX  # noqa: E402
from brainage.training.engine import train_one  # noqa: E402

SITES = ["IXI-Guys", "IXI-HH", "IXI-IOP"]
HELD = "LOSO_HELD"


def metrics(age, pred):
    age, pred = np.asarray(age, float), np.asarray(pred, float)
    err = pred - age
    slope = np.polyfit(age, pred, 1)[0] if len(age) > 2 else float("nan")
    rng = np.random.default_rng(0)
    boot = [np.abs(err[rng.integers(0, len(err), len(err))]).mean() for _ in range(2000)]
    return {"n": int(len(age)), "mae": float(np.abs(err).mean()),
            "mae_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "mean_signed_error": float(err.mean()), "r": float(np.corrcoef(age, pred)[0, 1]),
            "slope_pred_on_age": float(slope), "gap_age_r": float(np.corrcoef(age, err)[0, 1])}


def predict(engine, df, chunk=64):
    out = []
    for s in range(0, len(df), chunk):
        sub = df.iloc[s:s + chunk]
        vols = np.stack([load_volume(p) for p in sub["path"]])
        res = engine.predict_batch(vols)
        out.append(pd.DataFrame({"pred_raw": res["mean"], "sd_total": res["sd_total"]}, index=sub.index))
        print(f"    predicted {min(s + chunk, len(df))}/{len(df)}", flush=True)
    return pd.concat(out)


def run_fold(base_cfg, manifest, site, members, out_root):
    cfg = copy.deepcopy(base_cfg)
    fold_dir = out_root / site
    cfg["outputs"]["dir"] = str(fold_dir)
    cfg["data"]["heldout_dataset"] = HELD
    df = manifest[manifest.dataset == "IXI"].copy()
    df.loc[df.site == site, "dataset"] = HELD
    df = assign_splits(df, cfg)
    print(f"\n=== held-out hospital {site}:", df.groupby("split").size().to_dict(), flush=True)
    (fold_dir / "models").mkdir(parents=True, exist_ok=True)
    for k in range(members):
        done = fold_dir / "models" / f"sfcn_m{k}.done"
        if done.exists():
            print(f"  member {k}: already trained, skipping")
            continue
        best = train_one(cfg, df, seed=2000 + k, out_path=fold_dir / "models" / f"sfcn_m{k}.pt", model_name="sfcn")
        done.write_text(f"{best['val_mae']:.3f} {best['epoch']}\n")
        print(f"  member {k}: best val MAE {best['val_mae']:.2f} at epoch {best['epoch']}", flush=True)

    engine = BrainAgeX(cfg, model_name="sfcn", require_calibration=False)
    ev = df[df.split.isin(["val", "test", "heldout"])]
    df = df.join(predict(engine, ev))
    val = df[df.split == "val"]
    alpha, beta = np.polyfit(val.age, val.pred_raw, 1)          # pred = alpha * age + beta
    df["brain_age"] = (df.pred_raw - beta) / alpha
    df["gap"] = df.brain_age - df.age
    df["fold_heldout_site"] = site
    flag = float(np.percentile(val.sd_total, 95))
    res = {"heldout_site": site, "alpha": float(alpha), "beta": float(beta), "members": members,
           "n_train": int((df.split == "train").sum()),
           "within_site_test": metrics(df[df.split == "test"].age, df[df.split == "test"].brain_age),
           "heldout_hospital": metrics(df[df.split == "heldout"].age, df[df.split == "heldout"].brain_age),
           "flagged_fraction": {s: float((g.sd_total > flag).mean()) for s, g in df[df.split != "train"].groupby("split")}}
    df[df.split != "train"][["subject_id", "site", "age", "sex", "split", "pred_raw", "sd_total", "brain_age", "gap",
                             "fold_heldout_site"]].to_csv(fold_dir / "predictions.csv", index=False)
    (fold_dir / "loso_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full_gpu.yaml")
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--sites", nargs="*", default=SITES)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_root = cfg.resolve(cfg["outputs"]["dir"]).parent / "loso"
    out_root.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        manifest = pd.read_csv(cfg.resolve(cfg["data"]["manifest"]))
        for site in args.sites:
            run_fold(cfg, manifest, site, args.members, out_root)
    rows = []
    for site in SITES:
        p = out_root / site / "loso_metrics.json"
        if p.exists():
            r = json.loads(p.read_text())
            rows.append({"heldout_site": site, "n_train": r["n_train"],
                         "test_mae": r["within_site_test"]["mae"], "test_n": r["within_site_test"]["n"],
                         "heldout_mae": r["heldout_hospital"]["mae"], "heldout_n": r["heldout_hospital"]["n"],
                         "heldout_mse": r["heldout_hospital"]["mean_signed_error"],
                         "heldout_r": r["heldout_hospital"]["r"], "heldout_slope": r["heldout_hospital"]["slope_pred_on_age"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_root / "loso_summary.csv", index=False)
    print("\n", summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
