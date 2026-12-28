"""PyTorch datasets and GPU/CPU-side augmentation for preprocessed volumes."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import PROJECT_ROOT


def load_volume(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if p.suffix == ".npy":
        return np.load(p).astype(np.float32)
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)


class VolumeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache: bool = True):
        self.df = df.reset_index(drop=True)
        self.cache = {} if cache else None

    def __len__(self) -> int:
        return len(self.df)

    def volume(self, i: int) -> np.ndarray:
        if self.cache is not None and i in self.cache:
            return self.cache[i]
        v = load_volume(self.df.loc[i, "path"])
        if self.cache is not None:
            self.cache[i] = v
        return v

    def __getitem__(self, i: int):
        v = torch.from_numpy(self.volume(i))[None]
        return v, torch.tensor(float(self.df.loc[i, "age"]), dtype=torch.float32)


def augment_batch(x: torch.Tensor, shift_vox: int = 2, flip: bool = True, intensity: float = 0.1,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Small random shifts, left-right flips and intensity changes (inside the brain mask)."""
    out = torch.empty_like(x)
    b = x.shape[0]
    g = generator
    for i in range(b):
        v = x[i]
        if shift_vox > 0:
            s = torch.randint(-shift_vox, shift_vox + 1, (3,), generator=g).tolist()
            v = torch.roll(v, shifts=s, dims=(1, 2, 3))
            # zero the wrapped-around slabs
            for d, k in enumerate(s):
                if k > 0:
                    v.narrow(d + 1, 0, k).zero_()
                elif k < 0:
                    v.narrow(d + 1, v.shape[d + 1] + k, -k).zero_()
        if flip and torch.rand(1, generator=g).item() < 0.5:
            v = torch.flip(v, dims=(1,))  # axis 0 of the volume is left-right (RAS x)
        if intensity > 0:
            mask = v != 0
            scale = 1.0 + intensity * torch.randn(1, generator=g).item()
            shift = intensity * torch.randn(1, generator=g).item()
            v = torch.where(mask, v * scale + shift, v)
        out[i] = v
    return out
