import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainage.analysis.bias_correction import BiasCorrection, gap_age_slope  # noqa: E402
from brainage.analysis.evaluation import group_comparison, regression_metrics  # noqa: E402
from brainage.analysis.normative import NormativeModel  # noqa: E402
from brainage.analysis.uncertainty import combine  # noqa: E402
from brainage.atlas import REGIONS, make_atlas  # noqa: E402
from brainage.data.dataset import augment_batch  # noqa: E402
from brainage.data.synthetic import SubjectSpec, render_phantom  # noqa: E402
from brainage.grid import Grid  # noqa: E402
from brainage.models.factory import count_parameters  # noqa: E402
from brainage.models.resnet3d import ResNet3D  # noqa: E402
from brainage.models.sfcn import SFCN  # noqa: E402
from brainage.models.soft_labels import AgeBins  # noqa: E402
from brainage.preprocessing import steps  # noqa: E402


def test_worked_example_from_project_document():
    # Sec. 8.7: age 60, raw prediction 71, alpha 0.85, beta 9 -> 72.9 y, gap +12.9 y
    bc = BiasCorrection(alpha=0.85, beta=9.0)
    assert bc.correct(71.0) == pytest.approx(72.94, abs=0.01)
    assert bc.gap(71.0, 60.0) == pytest.approx(12.94, abs=0.01)


def test_bias_correction_removes_age_dependence():
    rng = np.random.default_rng(0)
    age = rng.uniform(20, 85, 400)
    pred = 0.7 * age + 15 + rng.normal(0, 3, 400)  # regression to the mean
    bc = BiasCorrection.fit(age, pred)
    assert bc.alpha == pytest.approx(0.7, abs=0.05)
    before = gap_age_slope(age, pred - age)["slope"]
    after = gap_age_slope(age, bc.gap(pred, age))["slope"]
    assert before < -0.2 and abs(after) < 0.05


def test_soft_labels_and_expectation():
    bins = AgeBins(14, 96, 1.0, 1.0)
    ages = torch.tensor([20.0, 55.5, 88.0])
    sl = bins.soft_labels(ages)
    assert torch.allclose(sl.sum(1), torch.ones(3))
    assert torch.allclose(bins.expectation(sl), ages, atol=0.05)
    assert torch.all(bins.spread(sl) > 0.8)


def test_sfcn_shapes_and_size():
    bins = AgeBins(14, 96)
    small = SFCN(bins.n, channels=(8, 16, 32, 64, 64, 32))
    x = torch.randn(2, 1, 40, 48, 40)
    logp, feats = small(x, return_features=3)
    assert logp.shape == (2, bins.n)
    assert torch.allclose(logp.exp().sum(1), torch.ones(2), atol=1e-5)
    assert feats.shape[1] == 32
    full = SFCN(bins.n)  # full-width SFCN of Peng et al. is ~3M parameters
    assert 2.5e6 < count_parameters(full) < 3.5e6
    rn = ResNet3D(bins.n, channels=(8, 16, 32, 64))
    assert rn(x).shape == (2, bins.n)


def test_grid_shapes():
    assert Grid(2.0).shape == (80, 96, 80)
    assert Grid(4.0).shape == (40, 48, 40)


def test_atlas_covers_all_regions():
    g = Grid(4.0)
    X, Y, Z = g.world_coords()
    ph = render_phantom(SubjectSpec("t", 50, "F", seed=1), X, Y, Z)
    atlas = make_atlas(g, ph["brain"])
    present = set(np.unique(atlas)) - {0}
    assert present == set(REGIONS)


def test_phantom_ageing_effects():
    g = Grid(4.0)
    X, Y, Z = g.world_coords()
    young = render_phantom(SubjectSpec("y", 25, "F", seed=3), X, Y, Z)
    old = render_phantom(SubjectSpec("o", 85, "F", seed=3), X, Y, Z)
    csf = lambda p: np.mean(p["image"][p["icv"]] < 0.3)  # noqa: E731
    assert csf(old) > csf(young) * 1.3


def test_normative_model():
    rng = np.random.default_rng(1)
    age = rng.uniform(20, 85, 500)
    gap = rng.normal(0, 3, 500)
    nm = NormativeModel.fit(age, gap)
    assert abs(nm.mu(50)) < 0.6
    assert nm.sd(50) == pytest.approx(3, abs=0.6)
    assert nm.centile(10, 60) > 99
    d = nm.describe(12.9, 60)
    assert d["level"] == "flag" and "99.9%" in d["text"]


def test_uncertainty_combine():
    rng = np.random.default_rng(2)
    mc = rng.normal(60, 1, size=(3, 5, 20)) + 3.0 * np.arange(3)[:, None, None]  # members at 60, 63, 66
    out = combine(mc, np.full((3, 5), 1.5))
    assert out["mean"].shape == (5,)
    assert np.allclose(out["mean"], 63, atol=0.5)
    assert np.all(out["sd_total"] >= out["sd_epistemic"])
    assert np.allclose(out["sd_ensemble"], np.sqrt(6), atol=0.5)
    assert np.allclose(out["sd_aleatoric"], 1.5)


def test_augment_keeps_shape_and_background():
    x = torch.zeros(4, 1, 20, 24, 20)
    x[:, :, 5:15, 6:18, 5:15] = torch.randn(4, 1, 10, 12, 10)
    y = augment_batch(x, shift_vox=2, flip=True, intensity=0.1, generator=torch.Generator().manual_seed(0))
    assert y.shape == x.shape
    assert (y[:, :, 0] == 0).all()


def test_registration_fallback_recovers_rotation():
    g = Grid(4.0)
    X, Y, Z = g.world_coords()
    ph = render_phantom(SubjectSpec("r", 50, "F", seed=5), X, Y, Z)
    tmpl, tmask = ph["image"] * ph["brain"], ph["brain"]
    # moving image = template rotated by 6 degrees and shifted by 8 mm
    R = steps._rotation(np.deg2rad([6.0, 0.0, 0.0]))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [8.0, 0.0, 0.0]
    mov = steps.resample_to_grid(tmpl, g.affine, T, g.shape, g.affine, antialias=False)
    mmask = steps.resample_to_grid(tmask.astype(np.float32), g.affine, T, g.shape, g.affine, antialias=False) > 0.5
    mat, ncc = steps.register_fallback(mov, mmask, g.affine, tmpl, tmask, g.affine)
    assert ncc > 0.8
    # mov(x) = tmpl(T x), so the template->moving map is inverse(T): compare where brain points land
    pts = np.argwhere(tmask)[::50] * 4.0 + g.affine[:3, 3]
    got = pts @ mat[:3, :3].T + mat[:3, 3]
    want = pts @ np.linalg.inv(T)[:3, :3].T + np.linalg.inv(T)[:3, 3]
    assert np.abs(got - want).max() < 4.0  # within one 4 mm voxel


def test_evaluation_statistics():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "diagnosis": ["CN"] * 60 + ["AD"] * 40,
        "gap": np.r_[rng.normal(0, 3, 60), rng.normal(6, 3, 40)],
        "age": rng.uniform(60, 85, 100),
        "sex": rng.choice(["F", "M"], 100),
    })
    res = group_comparison(df, "gap")
    assert res["pairwise"]["AD_vs_CN"]["auc"] > 0.85
    assert res["anova"]["p"] < 1e-6
    m = regression_metrics([20, 40, 60], [22, 38, 61])
    assert m["mae"] == pytest.approx(5 / 3)
