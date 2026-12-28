"""Subject manifests and subject-level train/val/test splits."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ["subject_id", "dataset", "site", "age", "sex", "diagnosis", "path"]


def load_manifest(cfg) -> pd.DataFrame:
    df = pd.read_csv(cfg.resolve(cfg["data"]["manifest"]))
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")
    return assign_splits(df, cfg)


def assign_splits(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Split by SUBJECT (never by scan), stratified by age; the held-out dataset is 'heldout'.

    Healthy (CN) subjects of the training datasets are divided into train / val / test.
    Non-CN subjects of the training datasets (if any) are excluded from training and put in
    'clinical'. The whole held-out dataset (unseen scanner) gets split 'heldout'.
    """
    d = cfg["data"]
    df = df.copy()
    df["split"] = ""
    held = df["dataset"] == d["heldout_dataset"]
    df.loc[held, "split"] = "heldout"
    df.loc[~held & (df["diagnosis"] != "CN"), "split"] = "clinical"

    pool = df[~held & (df["diagnosis"] == "CN")]
    subjects = pool.groupby("subject_id")["age"].first().sort_values()
    rng = np.random.default_rng(d.get("split_seed", 42))
    # stratify: walk through age-sorted subjects in blocks, assigning within each block
    n_val, n_test = d.get("val_frac", 0.15), d.get("test_frac", 0.15)
    assign = {}
    ids = subjects.index.to_numpy()
    block = 20
    for start in range(0, len(ids), block):
        chunk = ids[start:start + block].copy()
        rng.shuffle(chunk)
        k_val = int(round(len(chunk) * n_val))
        k_test = int(round(len(chunk) * n_test))
        for i, sid in enumerate(chunk):
            assign[sid] = "val" if i < k_val else "test" if i < k_val + k_test else "train"
    mask = df["subject_id"].isin(assign)
    df.loc[mask, "split"] = df.loc[mask, "subject_id"].map(assign)
    return df
