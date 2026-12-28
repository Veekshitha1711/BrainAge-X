"""The fixed working grid that every preprocessed scan is resampled onto.

All preprocessed volumes live in template (MNI152) world coordinates. The working grid
covers x in [-80, 80), y in [-114, 78), z in [-72, 88) mm, which contains the whole adult
brain including the cerebellum. At 2 mm this is 80 x 96 x 80 voxels (the SFCN input size
used by Peng et al. at 2 mm); at 4 mm it is 40 x 48 x 40 (used for CPU-only demos).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID_ORIGIN_MM = np.array([-80.0, -114.0, -72.0])
GRID_EXTENT_MM = np.array([160.0, 192.0, 160.0])


@dataclass(frozen=True)
class Grid:
    voxel_mm: float

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(round(e / self.voxel_mm)) for e in GRID_EXTENT_MM)  # type: ignore[return-value]

    @property
    def affine(self) -> np.ndarray:
        aff = np.eye(4)
        aff[:3, :3] *= self.voxel_mm
        # voxel centres: origin + (i + 0.5) * voxel
        aff[:3, 3] = GRID_ORIGIN_MM + 0.5 * self.voxel_mm
        return aff

    def world_coords(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World (mm) coordinates of every voxel centre, each of shape ``self.shape``."""
        axes = [GRID_ORIGIN_MM[d] + (np.arange(n) + 0.5) * self.voxel_mm for d, n in enumerate(self.shape)]
        return np.meshgrid(*axes, indexing="ij")


def grid_from_config(cfg) -> Grid:
    return Grid(float(cfg["data"]["voxel_mm"]))
