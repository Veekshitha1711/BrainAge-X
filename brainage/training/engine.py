"""Training (soft labels + KL divergence) and prediction utilities."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.dataset import VolumeDataset, augment_batch
from ..models.factory import build_model, count_parameters
from ..models.soft_labels import AgeBins


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(model, t):
    if t.get("optimizer", "sgd") == "adam":
        return torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 0.0))
    return torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t.get("momentum", 0.9),
                           weight_decay=t.get("weight_decay", 1e-3))


@torch.no_grad()
def predict(model, loader: DataLoader, bins: AgeBins, mc_samples: int = 0) -> dict[str, np.ndarray]:
    """Deterministic prediction (eval mode). With ``mc_samples`` > 0 also returns MC-dropout passes."""
    dev = next(model.parameters()).device
    model.eval()
    means, spreads, mcs = [], [], []
    for x, _ in loader:
        x = x.to(dev)
        p = model(x).exp()
        means.append(bins.expectation(p).cpu())
        spreads.append(bins.spread(p).cpu())
        if mc_samples:
            mcs.append(mc_dropout(model, x, bins, mc_samples).cpu())
    out = {"pred": torch.cat(means).numpy(), "spread": torch.cat(spreads).numpy()}
    if mc_samples:
        out["mc"] = torch.cat(mcs).numpy()  # (N, T)
    return out


@torch.no_grad()
def mc_dropout(model, x: torch.Tensor, bins: AgeBins, T: int) -> torch.Tensor:
    """T stochastic forward passes with dropout on and BatchNorm frozen. Returns (B, T) ages."""
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
    # the dropout sits after global pooling, so run the convolutional trunk once and sample the head
    if hasattr(model, "classifier"):
        h = x
        for blk in model.features:
            h = blk(h)
        h = F.adaptive_avg_pool3d(h, 1)
        outs = []
        for _ in range(T):
            logits = model.classifier(model.dropout(h)).flatten(1)
            outs.append(bins.expectation(F.softmax(logits, 1)))
    else:
        outs = [bins.expectation(model(x).exp()) for _ in range(T)]
    model.eval()
    return torch.stack(outs, 1)


def train_one(cfg, df: pd.DataFrame, seed: int, out_path: Path, model_name: str | None = None,
              log=print) -> dict:
    """Train one network (one deep-ensemble member). Keeps the checkpoint with the best val MAE."""
    t = cfg["training"]
    set_seed(seed)
    dev = device()
    if dev.type == "cpu":
        torch.set_num_threads(int(t.get("num_threads", 4)))
        torch.set_flush_denormal(True)  # denormal floats slow CPU convolutions a lot
    bins = AgeBins.from_config(cfg)
    model = build_model(cfg, bins, name=model_name).to(dev)
    n_params = count_parameters(model)
    train_ds = VolumeDataset(df[df.split == "train"])
    val_ds = VolumeDataset(df[df.split == "val"])
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, generator=g, drop_last=True,
                          num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False)
    opt = make_optimizer(model, t)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=t.get("lr_step", 20), gamma=t.get("lr_gamma", 0.3))
    use_amp = bool(t.get("amp", False)) and dev.type == "cuda"
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))
    aug = t.get("augment", {})
    aug_g = torch.Generator().manual_seed(seed + 1)

    best = {"val_mae": float("inf"), "epoch": -1}
    hist_path = out_path.with_suffix(".history.csv")
    with open(hist_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "train_kl", "train_mae", "val_mae", "lr", "seconds"])
    log(f"[{out_path.stem}] {model.__class__.__name__}: {n_params:,} parameters, "
        f"{len(train_ds)} train / {len(val_ds)} val, device={dev}")
    for epoch in range(t["epochs"]):
        model.train()
        t0 = time.time()
        tot_loss = tot_mae = n = 0
        for x, age in train_dl:
            x = augment_batch(x, aug.get("shift_vox", 2), aug.get("flip", True), aug.get("intensity", 0.1),
                              generator=aug_g).to(dev)
            age = age.to(dev)
            target = bins.soft_labels(age)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                logp = model(x)
                loss = F.kl_div(logp.float(), target, reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                pred = bins.expectation(logp.float().exp())
                tot_mae += (pred - age).abs().sum().item()
            tot_loss += loss.item() * len(age)
            n += len(age)
        sched.step()
        val = predict(model, val_dl, bins)
        val_mae = float(np.mean(np.abs(val["pred"] - val_ds.df["age"].to_numpy())))
        secs = time.time() - t0
        with open(hist_path, "a", newline="") as fh:
            csv.writer(fh).writerow([epoch + 1, round(tot_loss / n, 4), round(tot_mae / n, 3), round(val_mae, 3),
                                     opt.param_groups[0]["lr"], round(secs, 1)])
        if val_mae < best["val_mae"]:
            best = {"val_mae": val_mae, "epoch": epoch + 1}
            torch.save({"state_dict": model.state_dict(), "model_name": model_name or cfg["model"]["name"],
                        "seed": seed, "config": cfg.to_dict(), "n_params": n_params, **best}, out_path)
        log(f"[{out_path.stem}] epoch {epoch + 1:3d}  KL {tot_loss / n:.3f}  train MAE {tot_mae / n:5.2f}  "
            f"val MAE {val_mae:5.2f}  ({secs:.0f}s)")
    with open(out_path.with_suffix(".json"), "w") as fh:
        json.dump({**best, "seed": seed, "n_params": n_params}, fh, indent=2)
    return best


def load_member(path: Path, cfg, map_location=None):
    ck = torch.load(path, map_location=map_location or device())
    bins = AgeBins.from_config(cfg)
    model = build_model(cfg, bins, name=ck.get("model_name"))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model.to(map_location or device())
