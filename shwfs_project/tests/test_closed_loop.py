"""
Regression tests for the closed-loop Adaptive Optics controller.

Uses a small, Nyquist-sampled grid (GS=256, D=0.002 m, f/#=20) so the
microlens OPD gradient stays within the Nyquist limit (dx < lambda * f/#).

Convergence criteria:
  Static single-mode input, 15 iterations (gain=0.5):
  - Iteration 0 reconstructed mode coefficient is within 10% of the
    injected amplitude (accurate WFS gain calibration).
  - Measured coefficient must be < 5 % of the injected amplitude by
    iteration 7 (half-way point) and < 1 % by iteration 14.
  - Residual RMS must never exceed the open-loop value at any iteration
    (strictly no transient divergence or overshoot).
  - Final residual WFE reduction must be >= 85 % for noise-free static
    low-order modes and >= 70 % under detector noise.

Run:
    python -m pytest tests/ -v
"""

import os
import sys

# Ensure project root on sys.path so all modules can be imported directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import _hcipy_compat          # noqa: F401 - must come first to patch hcipy.Grid.__hash__
import hcipy as hp

from turbulence import TurbulenceGenerator
from shwfs_sim import SHWFSSimulator
from reconstruction import ModalReconstructor, ZernikeDecomposer
from deformable_mirror import DeformableMirror
from closed_loop import ModalClosedLoopController


# ---------------------------------------------------------------------------
# Shared configuration & fixtures
# ---------------------------------------------------------------------------

GS    = 256         # grid points per side
D     = 0.002       # pupil diameter [m] — dx = 7.81 um < lambda * FN = 10 um
N     = 16          # lenslets per side
FN    = 20          # f-number
WL    = 500e-9      # wavelength [m]
FLUX  = 2.5e10      # area-matched to D=0.01/flux=1e9 -> SNR ~ 17 per subaperture
NZ    = 15          # Zernike modes to reconstruct
NA    = 17          # DM actuators per side (N+1)
GAIN  = 0.5         # integrator gain
AMPL  = 1.0         # injected mode amplitude [rad RMS]
ITERS = 15          # loop iterations


@pytest.fixture(scope="module")
def ao_components():
    """Build shared optical/numerical components (stateless across tests)."""
    gen = TurbulenceGenerator(
        pupil_diameter=D, grid_size=GS,
        r0=D * 0.20, wind_speed=0.5, seed=42,
    )
    wfs = SHWFSSimulator(
        gen.pupil_grid, pupil_diameter=D,
        num_lenslets=N, f_number=FN,
        wavelength=WL, flux_scale=FLUX, seed=7,
    )

    sa_idx = wfs.estimator.estimation_subapertures
    mla_x  = np.asarray(wfs.mla_grid.x).ravel()[sa_idx]
    mla_y  = np.asarray(wfs.mla_grid.y).ravel()[sa_idx]
    d_lens = D / N
    r_sa   = np.sqrt(mla_x ** 2 + mla_y ** 2)
    interior = r_sa < (D / 2.0 - d_lens * 0.7)

    recon = ModalReconstructor(
        mla_x[interior], mla_y[interior], D,
        num_modes=NZ,
        f_lenslet=wfs.f_lenslet, wavelength=WL,
    )
    zd = ZernikeDecomposer(gen.pupil_grid, D, num_modes=NZ)

    pupil_x = np.asarray(gen.pupil_grid.x)
    pupil_y = np.asarray(gen.pupil_grid.y)
    aperture_mask = np.asarray(wfs.aperture) > 0.5

    dm = DeformableMirror(
        NA, D, coupling=0.10,
        pupil_grid_x=pupil_x, pupil_grid_y=pupil_y,
        aperture_mask=aperture_mask,
    )

    return dict(
        gen=gen, wfs=wfs, recon=recon, zd=zd, dm=dm,
        interior=interior, aperture_mask=aperture_mask,
        pupil_grid=gen.pupil_grid,
    )


def _make_zernike_phase(pupil_grid, n, m, amplitude, gs):
    """Return a GS x GS phase array for a single Noll/Zernike mode."""
    mode_func  = hp.zernike(n, m, D=D)
    mode_field = amplitude * np.asarray(mode_func(pupil_grid))
    return mode_field.reshape(gs, gs)


def _run_loop(components, phase_2d, iters=ITERS, noisy=False):
    """Run a fresh ModalClosedLoopController for `iters` steps."""
    c = components
    ctrl = ModalClosedLoopController(
        wfs=c['wfs'], reconstructor=c['recon'], decomposer=c['zd'],
        dm=c['dm'], gain=GAIN, interior_mask=c['interior'],
    )
    ctrl.reset()
    return [ctrl.step(phase_2d, noisy=noisy) for _ in range(iters)]


# ---------------------------------------------------------------------------
# Strict no-divergence & convergence tests across Zernike modes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "noll_j, n, m, name",
    [
        (2, 1,  1, "Tip"),
        (3, 1, -1, "Tilt"),
        (4, 2,  0, "Defocus"),
        (5, 2, -2, "Oblique astigmatism"),
        (7, 3, -1, "Vertical coma"),
    ],
)
def test_static_mode_convergence(ao_components, noll_j, n, m, name):
    """
    Verify strict no-divergence, accurate open-loop coefficient recovery,
    <5% residual mode by iteration 7, <1% by iteration 14, and >=85% WFE reduction.
    """
    phase_2d = _make_zernike_phase(
        ao_components['pupil_grid'], n=n, m=m, amplitude=AMPL, gs=GS
    )
    records = _run_loop(ao_components, phase_2d, iters=ITERS, noisy=False)

    mode_idx = noll_j - 1
    open_rms = records[0]['residual_rms']
    rms_vals = [r['residual_rms'] for r in records]

    # 1. Strict no-divergence: RMS must never exceed open-loop at any step
    for i, rms in enumerate(rms_vals):
        assert rms <= open_rms + 1e-6, (
            f"{name} transient overshoot at iter {i}: "
            f"RMS={rms:.4f} > open-loop={open_rms:.4f} rad"
        )

    # 2. Iteration 0 reconstruction accuracy (no uncalibrated gain bias)
    c0 = records[0]['coeffs'][mode_idx]
    assert 0.90 * AMPL <= c0 <= 1.10 * AMPL, (
        f"{name} initial reconstructed coeff={c0:.4f}, expected ~{AMPL:.4f}"
    )

    # 3. Leakage into non-target modes at iter 0 must be small (< 10%)
    other_coeffs = np.delete(np.abs(records[0]['coeffs']), mode_idx)
    assert other_coeffs.max() < 0.10 * AMPL, (
        f"{name} modal cross-talk too high: max_other={other_coeffs.max():.4f}"
    )

    # 4. Convergence criteria: < 5% by iter 7, < 1% by iter 14
    c7 = abs(records[7]['coeffs'][mode_idx])
    c14 = abs(records[-1]['coeffs'][mode_idx])
    assert c7 < 0.05 * AMPL, (
        f"{name} did not converge to <5% by iter 7: coeff={c7:.4f}"
    )
    assert c14 < 0.01 * AMPL, (
        f"{name} did not converge to <1% by iter 14: coeff={c14:.4f}"
    )

    # 5. Overall WFE reduction >= 85% and high final Strehl
    reduction = 1.0 - rms_vals[-1] / open_rms
    assert reduction >= 0.85, (
        f"{name} WFE reduction {reduction*100:.1f}% < 85% "
        f"(open={open_rms:.4f}, final={rms_vals[-1]:.4f})"
    )
    assert records[-1]['strehl'] > 0.95


# ---------------------------------------------------------------------------
# Controller state reset
# ---------------------------------------------------------------------------

def test_reset_clears_dm_and_reproduces_trajectory(ao_components):
    """reset() must zero all DM commands and yield identical replays."""
    phase_2d = _make_zernike_phase(
        ao_components['pupil_grid'], n=2, m=0, amplitude=AMPL, gs=GS
    )
    c = ao_components
    ctrl = ModalClosedLoopController(
        wfs=c['wfs'], reconstructor=c['recon'], decomposer=c['zd'],
        dm=c['dm'], gain=GAIN, interior_mask=c['interior'],
    )

    first_run = [ctrl.step(phase_2d, noisy=False)['residual_rms'] for _ in range(5)]
    assert np.any(ctrl.dm_commands != 0.0)

    ctrl.reset()
    assert np.allclose(ctrl.dm_commands, 0.0)

    second_run = [ctrl.step(phase_2d, noisy=False)['residual_rms'] for _ in range(5)]
    assert np.allclose(first_run, second_run)


# ---------------------------------------------------------------------------
# Noisy closed-loop convergence
# ---------------------------------------------------------------------------

def test_noisy_loop_converges(ao_components):
    """
    With photon + read noise enabled, the loop must remain bounded below
    open-loop RMS and achieve >= 70% WFE reduction.
    """
    c = ao_components
    wfs_noisy = SHWFSSimulator(
        c['pupil_grid'], pupil_diameter=D,
        num_lenslets=N, f_number=FN,
        wavelength=WL, flux_scale=FLUX, seed=123,
    )
    ctrl = ModalClosedLoopController(
        wfs=wfs_noisy, reconstructor=c['recon'], decomposer=c['zd'],
        dm=c['dm'], gain=GAIN, interior_mask=c['interior'],
    )

    phase_2d = _make_zernike_phase(
        c['pupil_grid'], n=2, m=0, amplitude=AMPL, gs=GS
    )
    records = [ctrl.step(phase_2d, noisy=True) for _ in range(ITERS)]

    open_rms = records[0]['residual_rms']
    rms_vals = [r['residual_rms'] for r in records]

    for i, rms in enumerate(rms_vals):
        assert rms <= open_rms + 0.05, (
            f"Noisy overshoot at iter {i}: RMS={rms:.4f} vs open={open_rms:.4f}"
        )

    reduction = 1.0 - rms_vals[-1] / open_rms
    assert reduction >= 0.70, (
        f"Noisy WFE reduction too low: {reduction*100:.1f}% "
        f"(open={open_rms:.4f}, final={rms_vals[-1]:.4f})"
    )
    assert records[-1]['strehl'] > 0.85


# ---------------------------------------------------------------------------
# Dynamic Kolmogorov turbulence closed-loop correction
# ---------------------------------------------------------------------------

def test_turbulence_closed_loop(ao_components):
    """
    Running ModalClosedLoopController on a frozen-flow turbulence time series
    must substantially reduce mean WFE and improve mean Strehl vs open loop.
    """
    c = ao_components
    gen = TurbulenceGenerator(
        pupil_diameter=D, grid_size=GS,
        r0=D * 0.25, wind_speed=0.5, seed=99,
    )
    dt = gen.expected_tau0() / 5.0
    screens, _ = gen.generate_time_series(n_frames=15, dt=dt)

    ctrl = ModalClosedLoopController(
        wfs=c['wfs'], reconstructor=c['recon'], decomposer=c['zd'],
        dm=c['dm'], gain=GAIN, interior_mask=c['interior'],
    )

    ap = c['aperture_mask']
    open_rms = []
    open_strehl = []
    closed_rms = []
    closed_strehl = []

    for screen in screens:
        phase_ap = np.nan_to_num(screen.ravel(), nan=0.0)[ap]
        phase_ap = phase_ap - phase_ap.mean()
        rms_o = float(np.std(phase_ap))
        open_rms.append(rms_o)
        open_strehl.append(np.exp(-rms_o ** 2) if rms_o < 2.0 else 0.0)

        tel = ctrl.step(screen, noisy=True)
        closed_rms.append(tel['residual_rms'])
        closed_strehl.append(tel['strehl'])

    # Evaluate settled closed-loop performance (frames 5..14)
    assert np.mean(closed_rms[5:]) < 0.5 * np.mean(open_rms[5:]), (
        f"Closed-loop turbulence WFE did not drop enough: "
        f"closed={np.mean(closed_rms[5:]):.4f} vs open={np.mean(open_rms[5:]):.4f}"
    )
    assert np.mean(closed_strehl[5:]) > np.mean(open_strehl[5:]) + 0.10, (
        f"Closed-loop Strehl did not improve enough: "
        f"closed={np.mean(closed_strehl[5:]):.4f} vs open={np.mean(open_strehl[5:]):.4f}"
    )
