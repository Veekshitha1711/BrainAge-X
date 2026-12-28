"""Individual MRI preprocessing steps (project document Sec. 8.1).

Each step prefers the established external tool named in the document and falls back to a
built-in implementation when that tool is not installed, so the pipeline always runs:

  step                    preferred tool              built-in fallback
  ----------------------  --------------------------  ---------------------------------------
  format conversion       dcm2niix                    (none: NIfTI input required)
  skull stripping         SynthStrip / HD-BET         Otsu + erosion + deepest component
  bias-field correction   N4 (ANTsPy)                 iterative polynomial log-field fit
  registration (affine)   ANTsPy (Affine)             moments init + Powell NCC optimisation
  intensity normalisation z-score within brain mask   -
  resampling / cropping   fixed working grid          -

Registration is affine only (12 dof with ANTs, 9 dof in the fallback): it changes position,
orientation and global size, never local shape, so atrophy is preserved.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, optimize

log = logging.getLogger(__name__)


def have_ants() -> bool:
    try:
        import ants  # noqa: F401
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ format conversion

def load_input(path: str | Path, work_dir: Path) -> nib.Nifti1Image:
    """Load a NIfTI file, or convert a DICOM directory / .zip of DICOMs with dcm2niix."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".nii", ".nii.gz", ".hdr", ".img", ".mgz")):  # NIfTI, Analyze 7.5 (OASIS-1), FreeSurfer
        img = nib.load(str(path))
        data = np.squeeze(np.asarray(img.dataobj, dtype=np.float32))  # Analyze volumes are often (X, Y, Z, 1)
        hdr = img.header if isinstance(img, nib.Nifti1Image) else None
        return nib.Nifti1Image(data, img.affine, hdr)

    dicom_dir = path
    if name.endswith(".zip"):
        import zipfile
        dicom_dir = work_dir / "dicom"
        dicom_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as zf:
            for member in zf.namelist():
                target = (dicom_dir / member).resolve()
                if not str(target).startswith(str(dicom_dir.resolve())):
                    raise ValueError("Unsafe path in zip archive")
            zf.extractall(dicom_dir)
    exe = shutil.which("dcm2niix")
    if exe is None:
        raise RuntimeError("DICOM input needs dcm2niix on PATH (https://github.com/rordenlab/dcm2niix); "
                           "or upload a NIfTI (.nii/.nii.gz) file instead.")
    out = work_dir / "nifti"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([exe, "-z", "y", "-f", "scan", "-o", str(out), str(dicom_dir)], check=True,
                   capture_output=True)
    niftis = sorted(out.glob("*.nii.gz"), key=lambda p: p.stat().st_size, reverse=True)
    if not niftis:
        raise RuntimeError("dcm2niix produced no NIfTI output")
    img = nib.load(str(niftis[0]))
    return nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine, img.header)


def reorient(img: nib.Nifti1Image) -> nib.Nifti1Image:
    img = nib.as_closest_canonical(img)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    data = np.nan_to_num(data)
    data[data < 0] = 0
    return nib.Nifti1Image(data, img.affine)


# ------------------------------------------------------------------ skull stripping

def _ball(radius_vox: np.ndarray) -> np.ndarray:
    r = np.maximum(np.round(radius_vox).astype(int), 1)
    zz, yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    return (zz / r[0]) ** 2 + (yy / r[1]) ** 2 + (xx / r[2]) ** 2 <= 1.0


def skull_strip_fallback(data: np.ndarray, zooms: np.ndarray) -> np.ndarray:
    from skimage.filters import threshold_otsu

    sm = ndimage.gaussian_filter(data, sigma=1.0 / zooms)
    thr = threshold_otsu(sm[sm > np.percentile(sm, 2)])
    fg = sm > thr * 0.85
    ero = ndimage.binary_erosion(fg, structure=_ball(3.5 / zooms))
    lab, n = ndimage.label(ero)
    if n == 0:
        raise RuntimeError("Skull stripping failed: no foreground")
    dist = ndimage.distance_transform_edt(ero, sampling=zooms)
    seed = np.unravel_index(np.argmax(dist), dist.shape)
    brain = lab == lab[seed]
    brain = ndimage.binary_dilation(brain, structure=_ball(3.5 / zooms)) & (sm > thr * 0.3)
    brain = ndimage.binary_closing(brain, structure=_ball(4.0 / zooms))
    brain = ndimage.binary_fill_holes(brain)
    lab, n = ndimage.label(brain)
    if n > 1:
        sizes = ndimage.sum(brain, lab, range(1, n + 1))
        brain = lab == (int(np.argmax(sizes)) + 1)
    return brain


def skull_strip(img: nib.Nifti1Image, work_dir: Path, methods: list[str]) -> tuple[np.ndarray, str]:
    data = np.asarray(img.dataobj, dtype=np.float32)
    zooms = np.array(img.header.get_zooms()[:3], dtype=float)
    for m in methods:
        try:
            if m == "synthstrip" and shutil.which("mri_synthstrip"):
                src, msk = work_dir / "ss_in.nii.gz", work_dir / "ss_mask.nii.gz"
                nib.save(img, str(src))
                cmd = ["mri_synthstrip", "-i", str(src), "-m", str(msk)]
                if os.environ.get("SYNTHSTRIP_GPU") == "1":
                    cmd.append("-g")
                if os.environ.get("SYNTHSTRIP_THREADS"):
                    cmd += ["-t", os.environ["SYNTHSTRIP_THREADS"]]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    raise RuntimeError((r.stderr or r.stdout).strip()[-500:])
                return np.asarray(nib.load(str(msk)).dataobj) > 0, "SynthStrip"
            if m == "hdbet" and shutil.which("hd-bet"):
                src = work_dir / "hd_in.nii.gz"
                nib.save(img, str(src))
                out = work_dir / "hd_out.nii.gz"
                subprocess.run(["hd-bet", "-i", str(src), "-o", str(out), "-device", "cpu", "-mode", "fast",
                                "-tta", "0"], check=True, capture_output=True)
                return np.asarray(nib.load(str(work_dir / "hd_out_mask.nii.gz")).dataobj) > 0, "HD-BET"
            if m == "fallback":
                return skull_strip_fallback(data, zooms), "built-in (Otsu + morphology)"
        except Exception as exc:  # try the next method
            log.warning("skull stripping with %s failed: %s", m, exc)
    raise RuntimeError("All skull-stripping methods failed")


# ------------------------------------------------------------------ bias-field correction

def _poly_basis(coords: np.ndarray, order: int) -> np.ndarray:
    x, y, z = coords.T
    cols = []
    for i in range(order + 1):
        for j in range(order + 1 - i):
            for k in range(order + 1 - i - j):
                cols.append((x ** i) * (y ** j) * (z ** k))
    return np.stack(cols, axis=1)


def bias_correct_fallback(data: np.ndarray, mask: np.ndarray, order: int = 3, iters: int = 4) -> np.ndarray:
    idx = np.argwhere(mask)
    centre, scale = idx.mean(0), np.abs(idx - idx.mean(0)).max(0) + 1e-6
    rng = np.random.default_rng(0)
    sub = idx[rng.choice(len(idx), size=min(60000, len(idx)), replace=False)]
    basis = _poly_basis((sub - centre) / scale, order)
    vals = data[tuple(sub.T)].astype(np.float64)
    log_field = np.zeros(len(sub))
    coef = None
    for _ in range(iters):
        corrected = vals / np.exp(log_field)
        # fit on the brightest tissue class (white matter), which should be homogeneous
        sel = corrected > np.percentile(corrected, 55)
        sel &= vals > 0
        y = np.log(vals[sel])
        coef, *_ = np.linalg.lstsq(basis[sel], y - y.mean(), rcond=None)
        log_field = basis @ coef
    # evaluate the polynomial over the full volume term by term (memory-light)
    x = ((np.arange(data.shape[0]) - centre[0]) / scale[0])[:, None, None]
    y = ((np.arange(data.shape[1]) - centre[1]) / scale[1])[None, :, None]
    z = ((np.arange(data.shape[2]) - centre[2]) / scale[2])[None, None, :]
    full = np.zeros(data.shape, dtype=np.float32)
    t = 0
    for i in range(order + 1):
        for j in range(order + 1 - i):
            for k in range(order + 1 - i - j):
                full += np.float32(coef[t]) * ((x ** i) * (y ** j) * (z ** k)).astype(np.float32)
                t += 1
    full -= full[mask].mean()
    # the polynomial can explode far outside the brain; those voxels are masked out anyway
    np.clip(full, -4.0, 4.0, out=full)
    return (data / np.exp(full)).astype(np.float32)


def _to_ants(data: np.ndarray, affine: np.ndarray):
    """numpy + RAS affine -> ANTsImage (ITK/LPS physical space), built in memory so it works on every
    ANTsPy version (ants.from_nibabel was removed in ANTsPy 0.5)."""
    import ants
    lps = np.diag([-1.0, -1.0, 1.0]) @ np.asarray(affine, float)[:3]
    spacing = np.sqrt((lps[:, :3] ** 2).sum(0))
    direction = lps[:, :3] / spacing
    return ants.from_numpy(np.ascontiguousarray(data, dtype=np.float32), origin=tuple(lps[:, 3]),
                           spacing=tuple(spacing), direction=direction)


def bias_correct(img: nib.Nifti1Image, mask: np.ndarray, methods: list[str]) -> tuple[np.ndarray, str]:
    data = np.asarray(img.dataobj, dtype=np.float32)
    for m in methods:
        try:
            if m == "ants_n4" and have_ants():
                import ants
                a = _to_ants(data, img.affine)
                am = _to_ants(mask.astype(np.float32), img.affine)
                out = ants.n4_bias_field_correction(a, mask=am)
                return out.numpy().astype(np.float32), "N4 (ANTsPy)"
            if m == "fallback":
                return bias_correct_fallback(data, mask), "built-in (polynomial log-field)"
        except Exception as exc:
            log.warning("bias correction with %s failed: %s", m, exc)
    raise RuntimeError("All bias-correction methods failed")


# ------------------------------------------------------------------ registration

def _rotation(angles: np.ndarray) -> np.ndarray:
    ax, ay, az = angles
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def zscore_in_mask(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = data[mask]
    out = np.zeros_like(data, dtype=np.float32)
    out[mask] = (vals - vals.mean()) / (vals.std() + 1e-6)
    return out


def _world_coords(shape, affine) -> np.ndarray:
    idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), axis=-1).reshape(-1, 3)
    return idx @ affine[:3, :3].T + affine[:3, 3]


def sample_image(data: np.ndarray, affine: np.ndarray, world_pts: np.ndarray, order: int = 1) -> np.ndarray:
    inv = np.linalg.inv(affine)
    vox = world_pts @ inv[:3, :3].T + inv[:3, 3]
    return ndimage.map_coordinates(data, vox.T, order=order, mode="constant", cval=0.0)


def register_fallback(moving: np.ndarray, moving_mask: np.ndarray, moving_aff: np.ndarray,
                      tmpl: np.ndarray, tmpl_mask: np.ndarray, tmpl_aff: np.ndarray) -> tuple[np.ndarray, float]:
    """Return a 4x4 matrix mapping TEMPLATE world -> MOVING world, and the final NCC."""

    def floor_background(v, m):
        # put the darkest in-brain tissue at the background level (0); otherwise a z-scored
        # image has CSF darker than the background and NCC is biased towards shrinking
        lo = np.percentile(v[m], 1)
        return np.clip(v - lo, 0, None) * m

    tmpl = floor_background(tmpl, tmpl_mask)
    moving = floor_background(moving, moving_mask)
    # downsample the template to ~4 mm for speed
    step = max(1, int(round(4.0 / abs(tmpl_aff[0, 0]))))
    t_small = tmpl[::step, ::step, ::step]
    tm_small = tmpl_mask[::step, ::step, ::step]
    aff_small = tmpl_aff.copy()
    aff_small[:3, :3] = tmpl_aff[:3, :3] * step
    pts = _world_coords(t_small.shape, aff_small)
    roi = ndimage.binary_dilation(tm_small, iterations=2).reshape(-1)
    pts_roi, t_vals = pts[roi][::2], t_small.reshape(-1)[roi][::2]
    t_vals = (t_vals - t_vals.mean()) / (t_vals.std() + 1e-6)

    zooms = np.sqrt((moving_aff[:3, :3] ** 2).sum(0))
    mov = ndimage.gaussian_filter(moving / (moving[moving_mask].mean() + 1e-6), sigma=1.2 / zooms)

    # moments initialisation: centroids and isotropic scale from mask volumes
    def centroid(mask, aff):
        idx = np.argwhere(mask)
        return idx.mean(0) @ aff[:3, :3].T + aff[:3, 3], mask.sum() * abs(np.linalg.det(aff[:3, :3]))

    c_m, v_m = centroid(moving_mask, moving_aff)
    c_t, v_t = centroid(tmpl_mask, tmpl_aff)
    s0 = (v_m / v_t) ** (1 / 3)

    def matrix(p):
        lin = _rotation(p[0:3]) @ np.diag(s0 * np.exp(p[6:9]))
        m = np.eye(4)
        m[:3, :3] = lin
        m[:3, 3] = c_m + p[3:6] - lin @ c_t
        return m

    def cost(p):
        m = matrix(p)
        world = pts_roi @ m[:3, :3].T + m[:3, 3]
        v = sample_image(mov, moving_aff, world)
        v = (v - v.mean()) / (v.std() + 1e-6)
        return -float(np.mean(v * t_vals))

    p = np.zeros(9)
    best = None
    for start in ([0, 0, 0], [0.12, 0, 0], [-0.12, 0, 0]):  # extra pitch starts only if needed
        p0 = np.zeros(9)
        p0[0:3] = start
        res = optimize.minimize(cost, p0, method="Powell",
                                options={"maxiter": 4000, "xtol": 1e-3, "ftol": 1e-5})
        if best is None or res.fun < best.fun:
            best = res
        if -best.fun > 0.8:
            break
    p = best.x
    return matrix(p), -float(best.fun)


def register(stripped: np.ndarray, mask: np.ndarray, aff: np.ndarray, tmpl: np.ndarray, tmpl_mask: np.ndarray,
             tmpl_aff: np.ndarray, methods: list[str]) -> tuple[np.ndarray, float, str]:
    for m in methods:
        try:
            if m == "ants" and have_ants():
                import ants
                fixed = _to_ants(tmpl, tmpl_aff)
                moving = _to_ants(stripped, aff)
                reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="Affine")
                tx = ants.read_transform(reg["fwdtransforms"][0])
                # ANTs maps fixed(LPS) -> moving(LPS); convert to RAS 4x4
                mat = np.eye(4)
                mat[:3, :3] = np.array(tx.parameters[:9]).reshape(3, 3)
                centre = np.array(tx.fixed_parameters)
                trans = np.array(tx.parameters[9:])
                mat[:3, 3] = trans + centre - mat[:3, :3] @ centre
                flip = np.diag([-1, -1, 1, 1])
                mat = flip @ mat @ flip
                warped = reg["warpedmovout"].numpy()
                ncc = float(np.corrcoef(warped[tmpl_mask > 0], tmpl[tmpl_mask > 0])[0, 1])
                return mat, ncc, "ANTsPy affine (12 dof)"
            if m == "fallback":
                mat, ncc = register_fallback(stripped, mask, aff, tmpl, tmpl_mask, tmpl_aff)
                return mat, ncc, "built-in affine (9 dof, NCC + Powell)"
        except Exception as exc:
            log.warning("registration with %s failed: %s", m, exc)
    raise RuntimeError("All registration methods failed")


def resample_to_grid(data: np.ndarray, aff: np.ndarray, tmpl_to_moving: np.ndarray, grid_shape, grid_aff,
                     order: int = 1, antialias: bool = True) -> np.ndarray:
    """Resample ``data`` (moving space) onto the template working grid."""
    if antialias:
        zooms = np.sqrt((aff[:3, :3] ** 2).sum(0))
        target = abs(grid_aff[0, 0]) * np.cbrt(abs(np.linalg.det(tmpl_to_moving[:3, :3])))
        sigma = np.clip(0.42 * (target / zooms - 1.0), 0, None)
        if np.any(sigma > 0):
            data = ndimage.gaussian_filter(data, sigma=sigma)
    pts = _world_coords(grid_shape, grid_aff)
    world = pts @ tmpl_to_moving[:3, :3].T + tmpl_to_moving[:3, 3]
    return sample_image(data, aff, world, order=order).reshape(grid_shape).astype(np.float32)


def mkdtemp(prefix: str = "brainage_") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))
