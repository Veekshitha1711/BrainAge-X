"""Calibrate the trained ensemble on healthy validation data and run the evaluation plan.

Calibration (fit on the healthy VALIDATION split only):
  * age-bias correction (alpha, beta)
  * normative model of healthy brain-age gaps (z-score / centile)
  * uncertainty flag threshold (95th percentile of healthy SDs)
  * region-wise brain-age models and the volumetric gradient-boosting baseline

Evaluation (project document Sec. 9):
  healthy test set MAE / r / R2; unseen-site (held-out dataset) MAE; healthy vs MCI vs AD
  (means, ANOVA, t-tests, Cohen's d, adjusted OLS); AUC; correlation with MMSE / CDR;
  regional check; bias-correction slope before vs after; uncertainty vs image quality;
  baselines (3D ResNet, gradient boosting on regional features); group saliency.

Writes to outputs/<run>/: calibration.json, regional.pkl, predictions.csv, metrics.json,
performance.json (dashboard), figures/*.png
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainage.analysis import figures  # noqa: E402
from brainage.analysis.bias_correction import BiasCorrection, gap_age_slope  # noqa: E402
from brainage.analysis.evaluation import correlation, group_comparison, regression_metrics  # noqa: E402
from brainage.analysis.normative import NormativeModel  # noqa: E402
from brainage.analysis.regional import RegionalBrainAge, regional_features, stack_features  # noqa: E402
from brainage.analysis.uncertainty import flag_threshold  # noqa: E402
from brainage.atlas import REGIONS  # noqa: E402
from brainage.config import load_config  # noqa: E402
from brainage.data.dataset import load_volume  # noqa: E402
from brainage.data.manifest import load_manifest  # noqa: E402
from brainage.inference import BrainAgeX  # noqa: E402


def degrade(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate a poor-quality scan / unfamiliar scanner: blur, contrast change, heavy noise."""
    m = v != 0
    out = ndimage.gaussian_filter(v, 1.0)
    out = 0.7 * out + rng.normal(0, 0.6, v.shape)
    out[~m] = 0
    vals = out[m]
    out[m] = (vals - vals.mean()) / vals.std()
    return out.astype(np.float32)


def run_model(engine: BrainAgeX, df: pd.DataFrame, atlas, chunk: int = 96, mc: int | None = None,
              features: bool = True, transform=None):
    rows, feats = [], []
    for s in range(0, len(df), chunk):
        sub = df.iloc[s:s + chunk]
        vols = np.stack([load_volume(p) for p in sub["path"]])
        if transform is not None:
            vols = np.stack([transform(v) for v in vols])
        res = engine.predict_batch(vols, mc_samples=mc)
        for i in range(len(sub)):
            r = {"pred_raw": res["mean"][i], "sd_total": res["sd_total"][i], "sd_mc_dropout": res["sd_mc_dropout"][i],
                 "sd_ensemble": res["sd_ensemble"][i], "sd_aleatoric": res["sd_aleatoric"][i]}
            for k, p in enumerate(res["member_pred"][:, i]):
                r[f"member{k}"] = p
            rows.append(r)
        if features:
            feats.extend(regional_features(v, atlas) for v in vols)
        print(f"  predicted {min(s + chunk, len(df))}/{len(df)}", flush=True)
    return pd.DataFrame(rows, index=df.index), feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo_cpu.yaml")
    ap.add_argument("--saliency-n", type=int, default=15, help="subjects per group for group saliency")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg.resolve(cfg["outputs"]["dir"])
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg)

    engine = BrainAgeX(cfg, require_calibration=False)
    print(f"ensemble: {len(engine.members)} x {cfg['model']['name']}; predicting {len(df)} subjects")
    pr, feats = run_model(engine, df, engine.atlas)
    df = df.join(pr)
    F_all = stack_features(feats)

    val = df.split == "val"
    test = df.split == "test"
    held = df.split == "heldout"
    held_cn = held & (df.diagnosis == "CN")
    train = df.split == "train"

    # ---------------- calibration on healthy validation data
    bias = BiasCorrection.fit(df.loc[val, "age"], df.loc[val, "pred_raw"])
    df["brain_age"] = bias.correct(df["pred_raw"])
    df["gap"] = df["brain_age"] - df["age"]
    df["gap_uncorrected"] = df["pred_raw"] - df["age"]
    # sigma-scaling (Levi et al. 2019): the raw SD (MC dropout + ensemble + bin spread) is not calibrated;
    # one factor fitted on healthy validation makes |error| / SD have unit RMS
    sd_c = bias.correct_sd(df["sd_total"])
    sd_scale = float(np.sqrt(np.mean((df.loc[val, "gap"] / sd_c[val]) ** 2)))
    for col in ("sd_total", "sd_mc_dropout", "sd_ensemble", "sd_aleatoric"):
        df[col] = df[col] * sd_scale
    df["sd_corrected"] = bias.correct_sd(df["sd_total"])
    norm = NormativeModel.fit(df.loc[val, "age"], df.loc[val, "gap"])
    df["gap_z"] = norm.zscore(df["gap"], df["age"])
    df["gap_centile"] = norm.centile(df["gap"], df["age"])
    pct = float(cfg["uncertainty"]["flag_percentile"])
    flag_sd = flag_threshold(df.loc[val, "sd_total"], pct)
    df["low_confidence"] = df["sd_total"] > flag_sd

    # ---------------- region-wise brain age + volumetric baseline
    tr_idx, va_idx = np.flatnonzero(train.to_numpy()), np.flatnonzero(val.to_numpy())
    sel = lambda F, idx: {k: v[idx] for k, v in F.items()}  # noqa: E731
    regional = RegionalBrainAge().fit(sel(F_all, tr_idx), df.loc[train, "age"].to_numpy(),
                                      sel(F_all, va_idx), df.loc[val, "age"].to_numpy())
    reg = regional.predict(F_all, df["age"].to_numpy())
    for name in REGIONS.values():
        df[f"reg_{name}_gap"] = reg[name]["gap"]
        df[f"reg_{name}_z"] = reg[name]["z"]
    df["gbr_raw"] = regional.predict_baseline(F_all)
    df["gbr_brain_age"] = regional.baseline_correction.correct(df["gbr_raw"])
    df["gbr_gap"] = df["gbr_brain_age"] - df["age"]

    # ---------------- 3D ResNet baseline (if trained)
    resnet_metrics = None
    if sorted((out / "models").glob("resnet3d_m*.pt")):
        rn = BrainAgeX(cfg, model_name="resnet3d", require_calibration=False)
        rp, _ = run_model(rn, df, engine.atlas, mc=0, features=False)
        df["resnet_raw"] = rp["pred_raw"]
        rb = BiasCorrection.fit(df.loc[val, "age"], df.loc[val, "resnet_raw"])
        df["resnet_brain_age"] = rb.correct(df["resnet_raw"])
        df["resnet_gap"] = df["resnet_brain_age"] - df["age"]
        resnet_metrics = {
            "test_raw": regression_metrics(df.loc[test, "age"], df.loc[test, "resnet_raw"]),
            "test_corrected": regression_metrics(df.loc[test, "age"], df.loc[test, "resnet_brain_age"]),
            "heldout_cn_corrected": regression_metrics(df.loc[held_cn, "age"], df.loc[held_cn, "resnet_brain_age"]),
            "n_params": int(sum(p.numel() for p in rn.members[0].parameters())),
        }

    # ---------------- evaluation
    M: dict = {"config": cfg["_config_path"], "n_subjects": int(len(df)),
               "splits": df.groupby("split").size().to_dict(),
               "ensemble_members": len(engine.members),
               "n_params_per_member": int(sum(p.numel() for p in engine.members[0].parameters()))}
    M["healthy_test"] = {
        "raw": regression_metrics(df.loc[test, "age"], df.loc[test, "pred_raw"]),
        "corrected": regression_metrics(df.loc[test, "age"], df.loc[test, "brain_age"]),
        "members_raw": [regression_metrics(df.loc[test, "age"], df.loc[test, f"member{k}"])["mae"]
                        for k in range(len(engine.members))],
    }
    M["unseen_site"] = {
        "dataset": cfg["data"]["heldout_dataset"],
        "raw": regression_metrics(df.loc[held_cn, "age"], df.loc[held_cn, "pred_raw"]),
        "corrected": regression_metrics(df.loc[held_cn, "age"], df.loc[held_cn, "brain_age"]),
    }
    M["per_dataset_mae"] = {
        ds: regression_metrics(g["age"], g["brain_age"])["mae"]
        for ds, g in df[(test | held_cn)].groupby("dataset")
    }
    M["bias_correction"] = {
        **bias.to_dict(),
        "test_slope_before": gap_age_slope(df.loc[test, "age"], df.loc[test, "gap_uncorrected"]),
        "test_slope_after": gap_age_slope(df.loc[test, "age"], df.loc[test, "gap"]),
    }
    clin = df[held].copy()
    M["clinical"] = group_comparison(clin, "gap")
    M["clinical_older_than_55"] = group_comparison(clin[clin.age >= 55], "gap")
    M["cognition"] = {"gap_vs_mmse": correlation(clin["gap"], clin["mmse"]),
                      "gap_vs_cdr": correlation(clin["gap"], clin["cdr"])}
    M["regional_by_group"] = {
        g: {name: float(sub[f"reg_{name}_z"].mean()) for name in REGIONS.values()}
        for g, sub in clin[clin.age >= 55].groupby("diagnosis")
    }
    M["baselines"] = {
        "sfcn_ensemble": {"test_mae": M["healthy_test"]["corrected"]["mae"],
                          "heldout_cn_mae": M["unseen_site"]["corrected"]["mae"],
                          "auc_ad": M["clinical"]["pairwise"].get("AD_vs_CN", {}).get("auc")},
        "gradient_boosting_regional": {
            "test_mae": regression_metrics(df.loc[test, "age"], df.loc[test, "gbr_brain_age"])["mae"],
            "heldout_cn_mae": regression_metrics(df.loc[held_cn, "age"], df.loc[held_cn, "gbr_brain_age"])["mae"],
            "auc_ad": group_comparison(clin.assign(g2=clin["gbr_gap"]), "g2")["pairwise"].get("AD_vs_CN", {}).get("auc"),
        },
    }
    if resnet_metrics:
        M["baselines"]["resnet3d"] = {
            "test_mae": resnet_metrics["test_corrected"]["mae"],
            "heldout_cn_mae": resnet_metrics["heldout_cn_corrected"]["mae"],
            "auc_ad": group_comparison(clin.assign(g2=df.loc[held, "resnet_gap"]), "g2")["pairwise"]
            .get("AD_vs_CN", {}).get("auc"),
            "n_params": resnet_metrics["n_params"],
        }
    if "true_bio_offset" in df:  # synthetic ground truth only
        cn_test = df[test]
        M["synthetic_ground_truth"] = {
            "gap_vs_true_bio_offset_test": correlation(cn_test["gap"], cn_test["true_bio_offset"], "pearson"),
            "note": "Phantoms carry a known individual brain-age offset; real data do not.",
        }

    # uncertainty: error correlation, flagging and a simulated quality shift
    t_df = df[test]
    rng = np.random.default_rng(0)
    deg, _ = run_model(engine, t_df, engine.atlas, features=False, transform=lambda v: degrade(v, rng))
    deg_age = bias.correct(deg["pred_raw"])
    deg["sd_total"] = deg["sd_total"] * sd_scale
    M["uncertainty"] = {
        "flag_sd_raw": flag_sd, "flag_percentile": pct, "sd_scale": sd_scale,
        "sd_vs_abs_error_test": correlation(t_df["sd_total"], (t_df["brain_age"] - t_df["age"]).abs()),
        "flagged_fraction": {s: float(g["low_confidence"].mean()) for s, g in df.groupby("split")},
        "coverage95_test": float(np.mean(np.abs(t_df["brain_age"] - t_df["age"]) <= 1.96 * t_df["sd_corrected"])),
        "quality_shift": {
            "clean_mae": float(np.mean(np.abs(t_df["brain_age"] - t_df["age"]))),
            "degraded_mae": float(np.mean(np.abs(deg_age - t_df["age"]))),
            "clean_mean_sd": float(t_df["sd_corrected"].mean()),
            "degraded_mean_sd": float(bias.correct_sd(deg["sd_total"]).mean()),
            "clean_flagged": float(t_df["low_confidence"].mean()),
            "degraded_flagged": float((deg["sd_total"] > flag_sd).mean()),
        },
    }

    # group-level saliency (occlusion) for CN vs AD in the held-out clinical cohort
    sal = {}
    for g in ("CN", "AD"):
        sub = clin[(clin.diagnosis == g) & (clin.age >= 60)].head(args.saliency_n)
        shares = []
        for p in sub["path"]:
            v = load_volume(p)
            e = engine.explain(v, v != 0)
            shares.append({k: d["share"] for k, d in e["occlusion_regions"].items()})
        sal[g] = pd.DataFrame(shares).mean().to_dict() if shares else {}
        print(f"  saliency {g}: {len(shares)} subjects")
    M["group_saliency_share"] = sal

    M["summary"] = {
        "test_mae": M["healthy_test"]["corrected"]["mae"],
        "test_r": M["healthy_test"]["corrected"]["pearson_r"],
        "heldout_cn_mae": M["unseen_site"]["corrected"]["mae"],
        # AUCs within the age-matched clinical range (>= 55 y): over all ages the healthy group is decades younger than
        # the patients, so any age-dependent residual bias on the unseen site would dominate the comparison
        "auc_ad_vs_cn": M["clinical_older_than_55"]["pairwise"].get("AD_vs_CN", {}).get("auc"),
        "auc_mci_vs_cn": M["clinical_older_than_55"]["pairwise"].get("MCI_vs_CN", {}).get("auc"),
        "auc_ad_vs_cn_all_ages": M["clinical"]["pairwise"].get("AD_vs_CN", {}).get("auc"),
        "target_mae_met": M["healthy_test"]["corrected"]["mae"] <= 4.0,
    }

    # ---------------- save
    calib = {"model": cfg["model"]["name"], "members": engine.member_paths, "bias": bias.to_dict(),
             "normative": norm.to_dict(),
             "uncertainty": {"flag_sd": flag_sd, "percentile": pct, "sd_scale": sd_scale},
             "summary": M["summary"]}
    with open(out / "calibration.json", "w") as fh:
        json.dump(calib, fh)
    with open(out / "regional.pkl", "wb") as fh:
        pickle.dump(regional, fh)
    df.to_csv(out / "predictions.csv", index=False)
    with open(out / "metrics.json", "w") as fh:
        json.dump(M, fh, indent=2, default=float)
    perf = figures.performance_payload(df, M, norm, out)
    with open(out / "performance.json", "w") as fh:
        json.dump(perf, fh, default=float)
    figures.make_all(df, M, out, fig_dir)
    s = M["summary"]
    print(json.dumps(s, indent=2, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
