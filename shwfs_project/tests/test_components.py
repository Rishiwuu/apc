"""
Unit and integration tests for individual AO pipeline modules:
  - TurbulenceGenerator (turbulence.py)
  - SHWFSSimulator (shwfs_sim.py)
  - ZernikeDecomposer, ModalReconstructor, ZonalReconstructor (reconstruction.py)
  - DeformableMirror, ClosedLoopController (deformable_mirror.py)
  - SeeingEstimator (seeing_estimation.py)
  - WavefrontPredictor, BlendWeightController, PersistencePredictor (predictor.py)
"""

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import _hcipy_compat          # noqa: F401
import hcipy as hp

from turbulence import TurbulenceGenerator
from shwfs_sim import SHWFSSimulator
from reconstruction import ZonalReconstructor, ModalReconstructor, ZernikeDecomposer
from deformable_mirror import DeformableMirror, ClosedLoopController
from seeing_estimation import SeeingEstimator, NOLL_COEFFICIENTS
from predictor import (
    HAS_TORCH,
    PersistencePredictor,
    WavefrontPredictor,
    BlendWeightController,
)


D  = 0.0012         # dx = D / GS = 9.375 um < lambda * FN (10 um)
GS = 128
N  = 8
FN = 20
WL = 500e-9
FLUX = 5e10


@pytest.fixture(scope="module")
def wfs_setup():
    pg = hp.make_pupil_grid(GS, D)
    wfs = SHWFSSimulator(
        pg, pupil_diameter=D, num_lenslets=N, f_number=FN,
        wavelength=WL, flux_scale=FLUX, seed=7,
    )
    sa_idx = wfs.estimator.estimation_subapertures
    mla_x = np.asarray(wfs.mla_grid.x).ravel()[sa_idx]
    mla_y = np.asarray(wfs.mla_grid.y).ravel()[sa_idx]
    d_lens = D / N
    interior = np.sqrt(mla_x ** 2 + mla_y ** 2) < (D / 2.0 - d_lens * 0.7)
    return dict(pg=pg, wfs=wfs, mla_x=mla_x, mla_y=mla_y, interior=interior)


# ---------------------------------------------------------------------------
# TurbulenceGenerator
# ---------------------------------------------------------------------------

def test_turbulence_generator_masking_and_frozen_flow():
    gen = TurbulenceGenerator(
        pupil_diameter=D, grid_size=GS, r0=D * 0.15, wind_speed=0.5, seed=42
    )
    s0 = gen.get_phase_screen(t=0.0)
    s1 = gen.get_phase_screen(t=0.005)
    assert s0.shape == (GS, GS)

    mask = np.asarray(gen.aperture).reshape(GS, GS) > 0.5
    assert np.all(np.isfinite(s0[mask]))
    assert np.all(np.isnan(s0[~mask]))
    assert not np.allclose(s0[mask], s1[mask])
    assert np.isclose(gen.expected_tau0(), 0.314 * (D * 0.15) / 0.5)


# ---------------------------------------------------------------------------
# SHWFSSimulator
# ---------------------------------------------------------------------------

def test_shwfs_flat_wavefront_zero_slopes(wfs_setup):
    wfs = wfs_setup['wfs']
    interior = wfs_setup['interior']
    _, slopes = wfs.simulate_frame(np.zeros((GS, GS)), noisy=False)
    assert slopes.shape == (2, wfs.n_subapertures)
    assert np.max(np.abs(slopes[:, interior])) < 1e-10


@pytest.mark.parametrize("f_number, method", [(20, "tcog"), (30, "tcog"), (20, "hcipy")])
def test_shwfs_calibrated_slope_scale(f_number, method):
    """Calibrated slopes must match geometric optics (scale ~ 1.0) across configs."""
    pg = hp.make_pupil_grid(GS, D)
    wfs = SHWFSSimulator(
        pg, pupil_diameter=D, num_lenslets=N, f_number=f_number,
        wavelength=WL, flux_scale=FLUX, centroid_method=method, seed=7,
    )
    sa_idx = wfs.estimator.estimation_subapertures
    mla_x = np.asarray(wfs.mla_grid.x).ravel()[sa_idx]
    mla_y = np.asarray(wfs.mla_grid.y).ravel()[sa_idx]
    interior = np.sqrt(mla_x ** 2 + mla_y ** 2) < (D / 2.0 - (D / N) * 0.7)

    # Tip Z2: phi = 4x/D -> dphi/dx = 4/D
    tip = np.asarray(hp.zernike(1, 1, D=D)(pg)).reshape(GS, GS)
    _, slopes = wfs.simulate_frame(tip, noisy=False)
    exp_dx = wfs.f_lenslet * (WL / (2.0 * np.pi)) * (4.0 / D)
    ratio = np.mean(slopes[0, interior]) / exp_dx
    assert 0.94 <= ratio <= 1.06, f"Bad slope scale {ratio:.4f} for FN={f_number}, {method}"
    assert np.max(np.abs(slopes[1, interior])) < 0.02 * exp_dx


def test_shwfs_nyquist_aliasing_warning():
    """Undersampled pupil grids (dx >= lambda * F#) must emit a warning."""
    pg_aliased = hp.make_pupil_grid(64, 0.01)  # dx = 156 um >> 10 um
    with pytest.warns(UserWarning, match="Nyquist"):
        SHWFSSimulator(
            pg_aliased, pupil_diameter=0.01, num_lenslets=8, f_number=20,
            wavelength=WL, calibrate_gain=False,
        )


# ---------------------------------------------------------------------------
# Reconstructors & ZernikeDecomposer
# ---------------------------------------------------------------------------

def test_zernike_decomposer_roundtrip(wfs_setup):
    pg = wfs_setup['pg']
    zd = ZernikeDecomposer(pg, D, num_modes=15)
    target_coeffs = np.zeros(15)
    target_coeffs[3] = 1.5   # Defocus
    target_coeffs[6] = -0.7  # Vertical coma

    phase = zd.reconstruct(target_coeffs)
    recovered = zd.decompose(phase)
    assert np.allclose(recovered, target_coeffs, atol=1e-6)


def test_modal_reconstructor_isolation_and_unit_scale(wfs_setup):
    pg = wfs_setup['pg']
    wfs = wfs_setup['wfs']
    interior = wfs_setup['interior']
    recon = ModalReconstructor(
        wfs_setup['mla_x'][interior], wfs_setup['mla_y'][interior], D,
        num_modes=12, f_lenslet=wfs.f_lenslet, wavelength=WL,
    )

    amp = 1.2
    defocus = amp * np.asarray(hp.zernike(2, 0, D=D)(pg)).reshape(GS, GS)
    _, slopes = wfs.simulate_frame(defocus, noisy=False)
    coeffs = recon.reconstruct(slopes[:, interior])

    assert np.isclose(coeffs[3], amp, rtol=0.08)
    leakage = np.max(np.abs(np.delete(coeffs, 3)))
    assert abs(coeffs[3]) / leakage > 10.0


def test_zonal_reconstructor_analytic_slopes():
    """ZonalReconstructor recovers defocus from analytical slopes (R^2 > 0.98)."""
    num_l = 12
    recon = ZonalReconstructor(num_l, D, f_lenslet=0.005, wavelength=WL)
    M = num_l + 1
    coords = np.linspace(-D / 2.0, D / 2.0, M)
    nx, ny = np.meshgrid(coords, coords)

    # Analytic defocus-like phase: phi = c * (x^2 + y^2) / (D/2)^2
    c = 2.0
    r_half = D / 2.0
    phi_nodes = c * (nx ** 2 + ny ** 2) / (r_half ** 2)

    # Subaperture centres on N x N grid
    d_l = D / num_l
    sc = np.linspace(-D / 2.0 + d_l / 2.0, D / 2.0 - d_l / 2.0, num_l)
    sx_grid, sy_grid = np.meshgrid(sc, sc)
    sx_true = (2.0 * c / r_half ** 2) * sx_grid.ravel()[recon.active_subs]
    sy_true = (2.0 * c / r_half ** 2) * sy_grid.ravel()[recon.active_subs]
    disp = np.array([sx_true, sy_true]) * (recon.f_lenslet * WL / (2.0 * np.pi))

    phi_rec = recon.reconstruct(disp)
    valid = np.isfinite(phi_rec)
    gt = phi_nodes.ravel()[valid] - phi_nodes.ravel()[valid].mean()
    rec = phi_rec[valid] - phi_rec[valid].mean()

    r2 = np.corrcoef(gt, rec)[0, 1] ** 2
    assert r2 > 0.99
    assert np.std(rec - gt) < 0.1 * np.std(gt)


# ---------------------------------------------------------------------------
# DeformableMirror & ClosedLoopController
# ---------------------------------------------------------------------------

def test_deformable_mirror_masked_fitting(wfs_setup):
    pg = wfs_setup['pg']
    ap = np.asarray(wfs_setup['wfs'].aperture) > 0.5
    dm = DeformableMirror(
        N + 1, D, coupling=0.10,
        pupil_grid_x=np.asarray(pg.x), pupil_grid_y=np.asarray(pg.y),
        aperture_mask=ap,
    )
    zd = ZernikeDecomposer(pg, D, num_modes=12)
    target = np.zeros(12)
    target[3] = 1.0
    phase_nan = zd.reconstruct(target)

    cmds = dm.fit_wavefront(phase_nan)
    assert np.max(np.abs(cmds)) < 5.0
    fitted = dm.apply(cmds)
    res = (phase_nan.ravel()[ap] - fitted[ap])
    res -= res.mean()
    assert np.std(res) < 0.05


def test_closed_loop_controller_uses_wfs_and_converges(wfs_setup):
    """ClosedLoopController in deformable_mirror.py converges using WFS slopes."""
    pg = wfs_setup['pg']
    wfs = wfs_setup['wfs']
    interior = wfs_setup['interior']
    ap = np.asarray(wfs.aperture) > 0.5

    recon = ModalReconstructor(
        wfs_setup['mla_x'][interior], wfs_setup['mla_y'][interior], D,
        num_modes=12, f_lenslet=wfs.f_lenslet, wavelength=WL,
    )
    zd = ZernikeDecomposer(pg, D, num_modes=12)
    dm = DeformableMirror(
        N + 1, D, coupling=0.10,
        pupil_grid_x=np.asarray(pg.x), pupil_grid_y=np.asarray(pg.y),
        aperture_mask=ap,
    )
    ctrl = ClosedLoopController(
        wfs=wfs, reconstructor=recon, dm=dm, decomposer=zd,
        gain=0.5, interior_mask=interior,
    )

    defocus = np.asarray(hp.zernike(2, 0, D=D)(pg)).reshape(GS, GS)
    rms_hist = []
    for _ in range(15):
        _, metrics = ctrl.step(defocus, noisy=False)
        rms_hist.append(metrics['residual_rms'])

    assert rms_hist[-1] < 0.15 * rms_hist[0]


# ---------------------------------------------------------------------------
# SeeingEstimator
# ---------------------------------------------------------------------------

def test_seeing_estimator_r0_and_tau0():
    rng = np.random.default_rng(0)
    dt = 0.002
    n_frames = 300
    n_modes = 15

    # Synthetic Noll-variance series for two r0 values
    r0_small, r0_large = 0.001, 0.002
    est = SeeingEstimator(D, dt, fit_modes=(4, 15))

    def synth(r0_val):
        scales = np.sqrt(NOLL_COEFFICIENTS[:n_modes] * (D / r0_val) ** (5.0 / 3.0))
        return rng.normal(0.0, scales, size=(n_frames, n_modes))

    r0_est_small, _ = est.estimate_r0(synth(r0_small))
    r0_est_large, _ = est.estimate_r0(synth(r0_large))
    assert np.isclose(r0_est_small, r0_small, rtol=0.15)
    assert np.isclose(r0_est_large, r0_large, rtol=0.15)
    assert r0_est_small < r0_est_large

    # Synthetic exponentially-correlated tip/tilt AR(1) series for tau0
    tau_target = 0.010
    rho = np.exp(-dt / tau_target)
    series = np.zeros((400, n_modes))
    for i in range(1, 400):
        series[i, 1:3] = rho * series[i - 1, 1:3] + np.sqrt(1 - rho ** 2) * rng.normal(size=2)
    tau0_est, _ = est.estimate_tau0(series)
    assert 0.004 < tau0_est < 0.025


# ---------------------------------------------------------------------------
# Predictor & BlendWeightController
# ---------------------------------------------------------------------------

def test_persistence_predictor():
    pp = PersistencePredictor()
    c1 = np.array([1.0, 2.0, 3.0])
    c2 = np.array([4.0, 5.0, 6.0])
    assert np.allclose(pp.predict_next(c1), c1)
    assert np.allclose(pp.predict_next(c2), c1)
    pp.reset_state()
    assert np.allclose(pp.predict_next(c2), c2)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_neural_predictor_and_blend_controller():
    import torch

    pred = WavefrontPredictor(n_modes=12)
    pred.reset_state()
    c = np.ones(12, dtype=np.float32)
    out = pred.predict_next(c)
    assert out.shape == (12,)
    assert np.all(np.isfinite(out))

    seq = torch.randn(2, 5, 12)
    batch_out, _ = pred(seq)
    assert batch_out.shape == (2, 12)

    blend = BlendWeightController()
    alpha = blend.compute_alpha(0.005, 0.1, 0.5, 20.0, 100.0)
    assert 0.0 <= alpha <= 1.0
