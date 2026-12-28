"""Synthetic T1-weighted brain phantoms with realistic ageing and Alzheimer's-like effects.

PURPOSE. The real datasets (IXI, OpenBHB, Cam-CAN, OASIS) must be downloaded or applied for.
The phantoms let the entire BrainAge-X pipeline (preprocessing, training, bias correction,
uncertainty, explainability, clinical statistics, dashboard) run end-to-end on a CPU before
the real data arrive. Results on phantoms demonstrate that the software works; they are NOT
scientific results and must never be reported as such.

The phantom encodes the age effects listed in the project document (Sec. 2.2):
  * grey-matter (cortical) thinning
  * global atrophy -> widening outer CSF space
  * ventricular enlargement (accelerating after ~60)
  * sulcal widening
  * hippocampal shrinkage with an enlarging temporal horn (much faster in AD)
plus individual variability (a subject-specific "true" brain-age offset, anatomical shape
noise) and site/scanner effects (contrast, blur, noise, residual bias field).

Every structure is defined analytically in MNI world coordinates, so a phantom can be
evaluated on any voxel grid: directly on the preprocessed working grid (as OpenBHB ships
preprocessed data) or on a "raw scanner" grid with skull, rotation and a strong bias field
(to exercise the preprocessing pipeline).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..atlas import (
    DEEPGM_AXES,
    DEEPGM_CENTRES,
    HIPPO_CENTRES,
    REGION_LABELS,
    VENT_CENTRES,
    label_coordinates,
)

ICV_CENTRE = np.array([0.0, -18.0, 8.0])
ICV_AXES = np.array([70.0, 90.0, 74.0])

DISEASE_EFFECTS = {
    # extra "effective years" of ageing: (global, temporal, hippocampus)
    "CN": (0.0, 0.0, 0.0),
    "MCI": (3.0, 6.0, 10.0),
    "AD": (7.0, 12.0, 20.0),
}


@dataclass
class SiteProfile:
    name: str
    contrast: float = 1.0       # scales GM/WM contrast
    gamma: float = 1.0          # intensity non-linearity
    noise: float = 0.03         # noise SD relative to WM
    blur_mm: float = 1.0        # effective resolution blur (Gaussian sigma, mm)
    bias: float = 0.04          # residual bias-field amplitude after correction
    seed: int = 0


@dataclass
class SubjectSpec:
    subject_id: str
    age: float
    sex: str
    diagnosis: str = "CN"
    severity: float = 0.0           # 0..1 disease severity within diagnosis
    bio_offset: float = 0.0         # true individual brain-age offset (years)
    vent_factor: float = 1.0
    hippo_factor: float = 1.0
    size_factor: float = 1.0
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def effective_ages(self) -> dict[str, float]:
        g, t, h = DISEASE_EFFECTS[self.diagnosis]
        sev = 0.5 + self.severity if self.diagnosis != "CN" else 1.0
        base = self.age + self.bio_offset + g * sev
        return {
            "global": base,
            "temporal": base + t * sev,
            "hippocampus": base + h * sev,
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        d.update(self.extra)
        return d


def ageing(e: float | np.ndarray) -> np.ndarray:
    """Normalised, accelerating ageing curve: ~0 at 20 y, ~1 at 90 y."""
    a = np.clip((np.asarray(e, dtype=np.float64) - 20.0) / 70.0, -0.15, 1.35)
    return 0.55 * a + 0.45 * np.sign(a) * a ** 2


class SmoothField:
    """Random smooth field built from Fourier components; can be evaluated anywhere."""

    def __init__(self, rng: np.random.Generator, wavelength_mm: float, n: int = 20):
        k = rng.normal(size=(n, 3))
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        freq = 2 * np.pi / (wavelength_mm * rng.uniform(0.7, 1.4, size=(n, 1)))
        self.k = k * freq
        self.phase = rng.uniform(0, 2 * np.pi, size=n)
        self.amp = rng.normal(size=n) * np.sqrt(2.0 / n)

    def __call__(self, X, Y, Z) -> np.ndarray:
        import torch

        shape = np.shape(X)
        pts = torch.from_numpy(np.stack([np.ravel(X), np.ravel(Y), np.ravel(Z)], 1).astype(np.float32))
        k = torch.from_numpy(self.k.T.astype(np.float32))
        ph = torch.from_numpy(self.phase.astype(np.float32))
        amp = torch.from_numpy(self.amp.astype(np.float32))
        out = torch.empty(pts.shape[0])
        step = 1 << 18
        for s in range(0, pts.shape[0], step):
            out[s:s + step] = torch.cos(pts[s:s + step] @ k + ph) @ amp
        return out.numpy().reshape(shape)


def _ellipsoid_r2(X, Y, Z, c, axes):
    return ((X - c[0]) / axes[0]) ** 2 + ((Y - c[1]) / axes[1]) ** 2 + ((Z - c[2]) / axes[2]) ** 2


def render_phantom(spec: SubjectSpec, X, Y, Z, with_skull: bool = False) -> dict[str, np.ndarray]:
    """Render tissue intensities (noise-free, before site effects) at world coords X, Y, Z.

    Returns a dict with ``image`` (float32), ``brain`` (bool brain mask incl. ventricles and
    sulcal CSF), ``icv`` (bool intracranial mask).
    """
    rng = np.random.default_rng(spec.seed)
    eff = spec.effective_ages()
    g_glob = float(ageing(eff["global"]))
    g_temp = float(ageing(eff["temporal"]))
    g_hipp = float(ageing(eff["hippocampus"]))

    shape_noise = SmoothField(rng, wavelength_mm=60.0)
    gyri = SmoothField(rng, wavelength_mm=14.0, n=28)
    folia = SmoothField(rng, wavelength_mm=7.0, n=20)

    X, Y, Z = (np.asarray(a, dtype=np.float32) for a in (X, Y, Z))
    Xs, Ys, Zs = X / spec.size_factor, Y / spec.size_factor, Z / spec.size_factor
    s_noise = shape_noise(Xs, Ys, Zs)
    r = np.sqrt(_ellipsoid_r2(Xs, Ys, Zs, ICV_CENTRE, ICV_AXES)).astype(np.float32)
    r = r * (1.0 + 0.025 * s_noise)
    icv = r < 1.0

    # template-space region labels drive regional ageing rates
    labels = label_coordinates(X, Y, Z, icv)
    g_map = np.full(X.shape, g_glob, dtype=np.float32)
    g_map[labels == REGION_LABELS["temporal"]] = g_temp
    g_map[labels == REGION_LABELS["hippocampus"]] = g_hipp

    WM = 0.95 - 0.07 * g_glob
    GM = 0.55
    CSF = 0.12
    img = np.zeros(X.shape, dtype=np.float32)

    # outer CSF shell (atrophy) and cortical ribbon (thinning)
    shell = 0.025 + 0.055 * g_map
    thick = (6.0 - 2.2 * g_map) / 80.0
    g_field = np.zeros(X.shape, dtype=np.float32)
    g_field[icv] = gyri(Xs[icv], Ys[icv], Zs[icv])
    fold = 0.10 * np.clip(g_field, 0, None)
    brain_r = 1.0 - shell
    img[icv] = CSF
    tissue = r < brain_r
    img[tissue] = WM
    cortex = tissue & (r > brain_r - thick - fold)
    img[cortex] = GM
    # sulci: CSF along gyral boundaries, wider with age
    sulc_w = 0.06 + 0.30 * g_map
    sulci = cortex & (np.abs(g_field) < sulc_w) & (r > brain_r - thick - 0.07)
    img[sulci] = CSF

    # interhemispheric fissure widens with age
    fissure = icv & (np.abs(Xs) < 0.4 + 2.2 * g_glob) & (Zs > 22)
    img[fissure] = CSF

    # cerebellum: grey matter with a white-matter core and folia
    cereb_region = tissue & (labels == REGION_LABELS["cerebellum"])
    cereb = cereb_region & (_ellipsoid_r2(Xs, Ys, Zs, (0.0, -66.0, -40.0), (48.0, 23.0, 21.0)) < 1)
    img[cereb_region & ~cereb] = CSF   # cisterns / tentorial gap around the cerebellum
    img[cereb] = 0.66
    core = cereb & (_ellipsoid_r2(Xs, Ys, Zs, (0.0, -58.0, -32.0), (24.0, 12.0, 10.0)) < 1)
    img[core] = WM
    fol_mask = cereb & ~core
    fol_vals = folia(Xs[fol_mask], Ys[fol_mask], Zs[fol_mask])
    fol_idx = np.flatnonzero(fol_mask)[np.abs(fol_vals) < 0.05 + 0.25 * g_glob]
    img.ravel()[fol_idx] = CSF

    # deep grey matter (thalamus / basal ganglia), mild shrinkage
    for c in DEEPGM_CENTRES:
        ax = np.array(DEEPGM_AXES) * 0.9 * (1.0 - 0.10 * g_glob)
        img[(_ellipsoid_r2(Xs, Ys, Zs, c, ax) < 1) & tissue] = 0.72

    # periventricular white-matter lesions (T1-hypointense), more with age
    n_lesions = rng.poisson(0.5 + 9.0 * max(g_glob, 0) ** 2)
    for _ in range(n_lesions):
        side = rng.choice([-1, 1])
        c = (side * rng.uniform(14, 30), rng.uniform(-30, 20), rng.uniform(8, 32))
        rad = rng.uniform(2.0, 4.5)
        img[(_ellipsoid_r2(Xs, Ys, Zs, c, (rad, rad, rad)) < 1) & tissue & (img > 0.8)] = 0.48

    # lateral ventricles: grow with age (accelerating), shape noise
    vf = spec.vent_factor * (0.55 + 0.75 * max(g_glob, -0.1) ** 1.4 + 0.15)
    for c in VENT_CENTRES:
        ax = np.array([6.0, 22.0, 8.0]) * np.array([vf ** 0.9, vf ** 0.5, vf ** 0.8])
        rv = _ellipsoid_r2(Xs, Ys, Zs, c, ax) * (1.0 + 0.15 * s_noise)
        img[(rv < 1) & icv] = CSF

    # hippocampus shrinking inside an enlarging temporal horn
    for c in HIPPO_CENTRES:
        hf = spec.hippo_factor * (1.0 - 0.32 * g_hipp)
        h_ax = np.array([5.5, 15.0, 5.5]) * np.array([hf, hf ** 0.5, hf])
        horn_ax = np.array([6.5, 16.0, 6.5]) + 3.5 * max(g_hipp, 0)
        img[(_ellipsoid_r2(Xs, Ys, Zs, c, horn_ax) < 1) & icv] = CSF
        img[(_ellipsoid_r2(Xs, Ys, Zs, c, h_ax) < 1) & icv] = 0.60

    brain = icv & (r < brain_r + 0.01)
    out = {"image": img, "brain": brain, "icv": icv}

    if with_skull:
        skull = (r >= 1.0) & (r < 1.08)  # dark cortical bone
        scalp = (r >= 1.08) & (r < 1.17)
        img[skull] = 0.04
        img[scalp] = 0.75 + 0.1 * s_noise[scalp]
    return out


def apply_site(image: np.ndarray, site: SiteProfile, voxel_mm: float, X, Y, Z,
               rng: np.random.Generator, bias_scale: float = 1.0) -> np.ndarray:
    """Apply scanner effects: contrast, blur, multiplicative bias field, gamma and noise."""
    from scipy.ndimage import gaussian_filter

    img = image.astype(np.float32).copy()
    mean = 0.7
    img = mean + (img - mean) * site.contrast
    img = np.clip(img, 0, None)
    img = gaussian_filter(img, sigma=site.blur_mm / voxel_mm)
    site_rng = np.random.default_rng(site.seed)
    bias_field = SmoothField(site_rng, wavelength_mm=220.0, n=6)(X, Y, Z)
    subj_bias = SmoothField(rng, wavelength_mm=260.0, n=4)(X, Y, Z)
    img = img * np.exp(bias_scale * site.bias * (bias_field + 0.5 * subj_bias))
    img = np.clip(img, 0, None) ** site.gamma
    noise_a = rng.normal(scale=site.noise, size=img.shape).astype(np.float32)
    noise_b = rng.normal(scale=site.noise, size=img.shape).astype(np.float32)
    img = np.sqrt((img + noise_a) ** 2 + noise_b ** 2)  # Rician magnitude noise
    return img.astype(np.float32)


# --------------------------------------------------------------------------- populations

SYNTH_DATASETS = {
    # name: (n_subjects, age_range, sites, clinical)
    "SYN-IXI": (300, (20, 86), 3, False),
    "SYN-CamCAN": (260, (18, 88), 1, False),
    "SYN-OpenBHB": (480, (18, 88), 6, False),
    "SYN-OASIS": (320, (18, 95), 1, True),   # held-out site, healthy + MCI + AD
}


def make_sites(dataset: str, n_sites: int, rng: np.random.Generator) -> list[SiteProfile]:
    sites = []
    for i in range(n_sites):
        sites.append(SiteProfile(
            name=f"{dataset}-site{i + 1}",
            contrast=float(rng.uniform(0.85, 1.15)),
            gamma=float(rng.uniform(0.85, 1.15)),
            noise=float(rng.uniform(0.015, 0.045)),
            blur_mm=float(rng.uniform(0.8, 1.6)),
            bias=float(rng.uniform(0.02, 0.06)),
            seed=int(rng.integers(1 << 30)),
        ))
    return sites


def sample_subjects(dataset: str, n: int, age_range: tuple[float, float], clinical: bool,
                    rng: np.random.Generator) -> list[SubjectSpec]:
    subjects = []
    for i in range(n):
        if clinical and i >= int(0.25 * n):
            # older clinical cohort, OASIS-like mix of CN / MCI / AD
            age = float(rng.uniform(55, age_range[1]))
            dx = rng.choice(["CN", "MCI", "AD"], p=[0.45, 0.28, 0.27])
        else:
            age = float(rng.uniform(*age_range))
            dx = "CN"
        sev = float(rng.uniform(0, 1)) if dx != "CN" else 0.0
        if dx == "CN":
            mmse = float(np.clip(rng.normal(29.0, 1.0), 25, 30))
        elif dx == "MCI":
            mmse = float(np.clip(rng.normal(27.0 - 2.0 * sev, 1.5), 20, 30))
        else:
            mmse = float(np.clip(rng.normal(24.0 - 9.0 * sev, 2.5), 5, 29))
        cdr = {"CN": 0.0, "MCI": 0.5, "AD": 1.0 if sev < 0.6 else 2.0}[str(dx)]
        subjects.append(SubjectSpec(
            subject_id=f"{dataset}-{i:04d}",
            age=round(age, 1),
            sex=str(rng.choice(["F", "M"])),
            diagnosis=str(dx),
            severity=sev,
            bio_offset=float(rng.normal(0.0, 2.5)),
            vent_factor=float(np.exp(rng.normal(0.0, 0.12))),
            hippo_factor=float(rng.normal(1.0, 0.05)),
            size_factor=float(rng.normal(1.0, 0.015)),
            seed=int(rng.integers(1 << 30)),
            extra={"mmse": round(mmse, 1), "cdr": cdr},
        ))
    return subjects
