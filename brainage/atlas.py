"""A coarse lobar / subcortical atlas defined in MNI152 world coordinates.

It is deliberately simple (rule-based on MNI mm coordinates) so that it works offline and
identically for real MNI-registered scans and for the synthetic phantoms. When SynthSeg or a
proper atlas (e.g. Harvard-Oxford) is available, ``load_atlas`` can load it instead, as long
as it uses the same label table or a compatible one is passed in ``REGIONS``.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from .grid import Grid

# label -> region name (0 = background)
REGIONS: dict[int, str] = {
    1: "frontal",
    2: "parietal",
    3: "temporal",
    4: "occipital",
    5: "hippocampus",
    6: "ventricles",
    7: "deep_grey_matter",
    8: "cerebellum",
    9: "brainstem_other",
}
REGION_LABELS = {v: k for k, v in REGIONS.items()}

# Pretty names for the dashboard / report
REGION_DISPLAY = {
    "frontal": "Frontal lobe",
    "parietal": "Parietal lobe",
    "temporal": "Temporal lobe",
    "occipital": "Occipital lobe",
    "hippocampus": "Hippocampus / medial temporal",
    "ventricles": "Lateral ventricles",
    "deep_grey_matter": "Deep grey matter",
    "cerebellum": "Cerebellum",
    "brainstem_other": "Brainstem / other",
}

# Structure geometry in MNI mm (shared with the synthetic phantom generator)
HIPPO_CENTRES = [(-27.0, -22.0, -13.0), (27.0, -22.0, -13.0)]
HIPPO_AXES = (8.0, 18.0, 8.0)
VENT_CENTRES = [(-12.0, -6.0, 14.0), (12.0, -6.0, 14.0)]
VENT_AXES = (10.0, 28.0, 13.0)
DEEPGM_CENTRES = [(-17.0, -10.0, 2.0), (17.0, -10.0, 2.0)]
DEEPGM_AXES = (11.0, 15.0, 9.0)


def _in_ellipsoids(X, Y, Z, centres, axes) -> np.ndarray:
    out = np.zeros(X.shape, dtype=bool)
    for c in centres:
        r = ((X - c[0]) / axes[0]) ** 2 + ((Y - c[1]) / axes[1]) ** 2 + ((Z - c[2]) / axes[2]) ** 2
        out |= r <= 1.0
    return out


def label_coordinates(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    """Assign region labels to world coordinates inside ``brain_mask``."""
    labels = np.zeros(X.shape, dtype=np.int16)
    ax = np.abs(X)
    cerebellum = (Z < -18) & (Y < -42)
    temporal = (Z < 5) & (Y > -70) & (Y < 30) & (ax > 25)
    occipital = Y < -70
    parietal = (Y < -25) & (Z >= 5)
    frontal = np.ones_like(brain_mask)

    # lowest precedence first; later assignments overwrite
    labels[brain_mask & frontal] = REGION_LABELS["frontal"]
    labels[brain_mask & (Z < 5) & (ax <= 25) & (Y < 10)] = REGION_LABELS["brainstem_other"]
    labels[brain_mask & parietal] = REGION_LABELS["parietal"]
    labels[brain_mask & temporal] = REGION_LABELS["temporal"]
    labels[brain_mask & occipital] = REGION_LABELS["occipital"]
    labels[brain_mask & cerebellum] = REGION_LABELS["cerebellum"]
    labels[brain_mask & _in_ellipsoids(X, Y, Z, DEEPGM_CENTRES, DEEPGM_AXES)] = REGION_LABELS["deep_grey_matter"]
    labels[brain_mask & _in_ellipsoids(X, Y, Z, HIPPO_CENTRES, HIPPO_AXES)] = REGION_LABELS["hippocampus"]
    labels[brain_mask & _in_ellipsoids(X, Y, Z, VENT_CENTRES, VENT_AXES)] = REGION_LABELS["ventricles"]
    return labels


def make_atlas(grid: Grid, brain_mask: np.ndarray) -> np.ndarray:
    X, Y, Z = grid.world_coords()
    return label_coordinates(X, Y, Z, brain_mask.astype(bool))


def save_atlas(path: Path, grid: Grid, labels: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(labels.astype(np.int16), grid.affine), str(path))


def load_atlas(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).dataobj).astype(np.int16)
