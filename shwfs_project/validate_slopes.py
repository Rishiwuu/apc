"""
Day 2 — Slope Validation

The single most important validation script in the project.  Proves that
the SH-WFS slopes (after TCoG centroiding) track the true phase gradient
cleanly.

Tests
-----
1. Inject known Zernike modes (tip, tilt, defocus, astigmatism, coma) one
   at a time -> propagate through SH-WFS -> compare measured slopes to the
   analytically expected centroid displacement.
2. Repeat for a realistic Kolmogorov turbulence screen.
3. Repeat test 2 with detector noise to quantify degradation.
4. Report per-subaperture SNR distribution.

Outputs
-------
outputs/day2_slope_validation.png  -- multi-panel validation figure.
Console summary with R² per mode.
"""

import os
import sys
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hcipy as hp

sys.path.insert(0, ".")
from turbulence import TurbulenceGenerator
from shwfs_sim import SHWFSSimulator


# --- Configuration --------------------------------------------------------
PUPIL_DIAMETER = 0.01        # 1 cm lab beam
GRID_SIZE      = 1024
NUM_LENSLETS   = 16
F_NUMBER       = 20
WAVELENGTH     = 500e-9
FLUX_SCALE     = 1e9         # High flux for clean validation
AMPLITUDE      = 2.0         # Zernike mode amplitude (radians RMS)

# Noll-ordered Zernike modes to test, with (n, m) and human-readable name.
ZERNIKE_MODES = {
    2: ((1,  1), "Tip"),
    3: ((1, -1), "Tilt"),
    4: ((2,  0), "Defocus"),
    5: ((2, -2), "Oblique astig."),
    6: ((2,  2), "Vertical astig."),
    7: ((3, -1), "Vertical coma"),
    8: ((3,  1), "Horizontal coma"),
}


# --- Setup ----------------------------------------------------------------
print("=" * 65)
print("DAY 2 — SLOPE VALIDATION")
print("=" * 65)

print("\nInitialising turbulence generator + SH-WFS ...")
t0 = time.perf_counter()

gen = TurbulenceGenerator(
    pupil_diameter=PUPIL_DIAMETER, grid_size=GRID_SIZE,
    r0=0.0015, wind_speed=0.5, seed=42,
)
wfs = SHWFSSimulator(
    gen.pupil_grid, pupil_diameter=PUPIL_DIAMETER,
    num_lenslets=NUM_LENSLETS, f_number=F_NUMBER,
    wavelength=WAVELENGTH, flux_scale=FLUX_SCALE, seed=7,
)

print(f"  Setup took {time.perf_counter() - t0:.1f} s")
print(f"  Subapertures : {wfs.n_subapertures}")
print(f"  f_lenslet    : {wfs.f_lenslet*1e3:.3f} mm")

# Subaperture centres in the pupil plane.
sa_idx = wfs.estimator.estimation_subapertures
mla_x  = np.asarray(wfs.mla_grid.x).ravel()[sa_idx]
mla_y  = np.asarray(wfs.mla_grid.y).ravel()[sa_idx]

# Interior subaperture mask -- exclude edge lenslets that are partially
# vignetted by the circular pupil.  These produce wildly inaccurate
# centroids because the spot is truncated asymmetrically.
d_lens = PUPIL_DIAMETER / NUM_LENSLETS
r_sa = np.sqrt(mla_x ** 2 + mla_y ** 2)
interior = r_sa < (PUPIL_DIAMETER / 2.0 - d_lens * 0.7)
n_interior = interior.sum()
print(f"  Interior SA  : {n_interior} of {wfs.n_subapertures} "
      f"(edge-filtered)")

# 2-D pupil-plane coordinates (for gradient computation).
pupil_x_2d = np.asarray(gen.pupil_grid.x).reshape(GRID_SIZE, GRID_SIZE)
pupil_y_2d = np.asarray(gen.pupil_grid.y).reshape(GRID_SIZE, GRID_SIZE)
aperture_2d = np.asarray(wfs.aperture).reshape(GRID_SIZE, GRID_SIZE) > 0.5


# --- Helper: expected slopes from known phase -----------------------------

def compute_expected_slopes(phase_2d):
    """
    Compute the expected centroid displacement for each subaperture,
    given a known phase screen, from the phase gradient.

    Expected displacement (focal-plane metres):
        Δx = f_lens × (λ / 2π) × <∂φ/∂x>_subaperture

    where <·> denotes the average over pupil pixels inside the
    subaperture footprint, and ∂φ/∂x is the spatial phase gradient
    in rad / m.
    """
    pixel_scale = PUPIL_DIAMETER / GRID_SIZE
    d_lens = PUPIL_DIAMETER / NUM_LENSLETS
    f_lens = F_NUMBER * d_lens
    half_d = d_lens / 2.0
    conversion = f_lens * WAVELENGTH / (2.0 * np.pi)

    # Numerical gradient on the pupil (set NaN → 0 to avoid propagation,
    # then mask the result to the aperture).
    phase_clean = np.nan_to_num(phase_2d, nan=0.0)
    grad_y, grad_x = np.gradient(phase_clean, pixel_scale)
    grad_x[~aperture_2d] = np.nan
    grad_y[~aperture_2d] = np.nan

    n = wfs.n_subapertures
    exp_dx = np.zeros(n)
    exp_dy = np.zeros(n)

    for i in range(n):
        in_sub = ((np.abs(pupil_x_2d - mla_x[i]) < half_d) &
                  (np.abs(pupil_y_2d - mla_y[i]) < half_d) &
                  aperture_2d)
        if in_sub.sum() == 0:
            continue
        exp_dx[i] = conversion * np.nanmean(grad_x[in_sub])
        exp_dy[i] = conversion * np.nanmean(grad_y[in_sub])

    return exp_dx, exp_dy


def r_squared(x, y):
    """Coefficient of determination (R²) between two arrays."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return 0.0
    return np.corrcoef(x[mask], y[mask])[0, 1] ** 2


# --- Test 1: Individual Zernike modes (noise-free) ------------------------
print("\n--- Test 1: known Zernike modes (noise-free) ---")

results = {}
for j, ((n, m), name) in ZERNIKE_MODES.items():
    t0 = time.perf_counter()

    # Create phase screen for this Zernike mode.
    mode_func = hp.zernike(n, m, D=PUPIL_DIAMETER)
    mode_field = AMPLITUDE * np.asarray(mode_func(gen.pupil_grid))
    mode_2d = mode_field.reshape(GRID_SIZE, GRID_SIZE)
    # Mask outside pupil.
    phase = np.full_like(mode_2d, np.nan)
    phase[aperture_2d] = mode_2d[aperture_2d]

    # Simulate.
    _, slopes = wfs.simulate_frame(phase, noisy=False)

    # Expected slopes.
    exp_dx, exp_dy = compute_expected_slopes(phase)

    # Correlation (interior subapertures only).
    r2_all = r_squared(
        np.concatenate([slopes[0][interior], slopes[1][interior]]),
        np.concatenate([exp_dx[interior], exp_dy[interior]]),
    )
    r2_x = r_squared(slopes[0][interior], exp_dx[interior])
    r2_y = r_squared(slopes[1][interior], exp_dy[interior])

    # Empirical scale factor (slope of linear fit).
    m_all = np.concatenate([slopes[0][interior], slopes[1][interior]])
    e_all = np.concatenate([exp_dx[interior], exp_dy[interior]])
    scale = np.dot(m_all, e_all) / np.dot(e_all, e_all) if np.dot(e_all, e_all) > 0 else 0

    dt = time.perf_counter() - t0
    status = "PASS" if r2_all > 0.90 else "FAIL"
    print(f"  [{status:4s}] Z{j:2d} ({name:18s}): "
          f"R2(all)={r2_all:.4f}  scale={scale:.3f}  [{dt:.1f} s]")

    results[j] = dict(
        name=name, r2_x=r2_x, r2_y=r2_y, r2_all=r2_all, scale=scale,
        meas_x=slopes[0].copy(), meas_y=slopes[1].copy(),
        exp_x=exp_dx, exp_y=exp_dy,
    )


# --- Test 2: Kolmogorov turbulence screen (noise-free) --------------------
print("\n--- Test 2: turbulence screen (noise-free) ---")
t0 = time.perf_counter()
turb_phase = gen.get_phase_screen(t=0.0)
_, turb_slopes = wfs.simulate_frame(turb_phase, noisy=False)
turb_exp_dx, turb_exp_dy = compute_expected_slopes(turb_phase)
turb_r2 = r_squared(
    np.concatenate([turb_slopes[0][interior], turb_slopes[1][interior]]),
    np.concatenate([turb_exp_dx[interior], turb_exp_dy[interior]]),
)
print(f"  R2(all) = {turb_r2:.4f}  [{time.perf_counter() - t0:.1f} s]")


# --- Test 3: Turbulence + detector noise ----------------------------------
print("\n--- Test 3: turbulence screen (noisy) ---")
t0 = time.perf_counter()
_, turb_slopes_noisy = wfs.simulate_frame(turb_phase, noisy=True)
noisy_r2 = r_squared(
    np.concatenate([turb_slopes_noisy[0][interior], turb_slopes_noisy[1][interior]]),
    np.concatenate([turb_exp_dx[interior], turb_exp_dy[interior]]),
)
noise_corr = np.corrcoef(
    turb_slopes[:, interior].ravel(),
    turb_slopes_noisy[:, interior].ravel(),
)[0, 1]
print(f"  R2(all) vs expected  = {noisy_r2:.4f}")
print(f"  Clean<->noisy corr   = {noise_corr:.4f}")
snr_int = wfs.last_snr[interior]
print(f"  SNR (interior): min={snr_int.min():.1f}, "
      f"median={np.median(snr_int):.1f}, "
      f"max={snr_int.max():.1f}  "
      f"[{time.perf_counter() - t0:.1f} s]")


# --- Generate validation figure -------------------------------------------
print("\nGenerating validation figure ...")

fig = plt.figure(figsize=(18, 12))
fig.suptitle("Day 2 - Slope Validation (TCoG centroiding)", fontsize=14,
             fontweight="bold", y=0.98)

# Panels 1–4: scatter plots for four key modes.
KEY_MODES = [2, 3, 4, 7]
for pi, j in enumerate(KEY_MODES):
    ax = fig.add_subplot(2, 3, pi + 1)
    r = results[j]
    # Interior subapertures only for scatter.
    all_meas = np.concatenate([r["meas_x"][interior], r["meas_y"][interior]])
    all_exp  = np.concatenate([r["exp_x"][interior],  r["exp_y"][interior]])

    ax.scatter(all_exp, all_meas, s=10, alpha=0.6, c="steelblue",
               edgecolors="none")
    lo = min(all_exp.min(), all_meas.min())
    hi = max(all_exp.max(), all_meas.max())
    margin = (hi - lo) * 0.1 if (hi - lo) > 0 else 1e-7
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            "k--", lw=1, label="y = x")
    # Also plot best-fit line.
    if r.get('scale', 0) > 0:
        ax.plot([lo - margin, hi + margin],
                [r['scale']*(lo - margin), r['scale']*(hi + margin)],
                "r-", lw=1, alpha=0.5, label=f"fit (x{r['scale']:.2f})")
    ax.set_xlim(lo - margin, hi + margin)
    ax.set_ylim(lo - margin, hi + margin)
    ax.set_xlabel("Expected slope (m)", fontsize=9)
    ax.set_ylabel("Measured slope (m)", fontsize=9)
    ax.set_title(f"Z{j} - {r['name']}\nR2 = {r['r2_all']:.4f}", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_aspect("equal")

# Panel 5: turbulence quiver -- interior only.
ax5 = fig.add_subplot(2, 3, 5)
rms_slope = np.sqrt(np.mean(turb_slopes[:, interior] ** 2))
quiver_scale = rms_slope / (0.3 * d_lens) if rms_slope > 0 else 1.0
ax5.quiver(mla_x[interior], mla_y[interior],
           turb_exp_dx[interior], turb_exp_dy[interior],
           angles="xy", scale_units="xy", scale=quiver_scale,
           color="silver", alpha=0.7, label="Expected", width=0.003)
ax5.quiver(mla_x[interior], mla_y[interior],
           turb_slopes[0][interior], turb_slopes[1][interior],
           angles="xy", scale_units="xy", scale=quiver_scale,
           color="crimson", alpha=0.7, label="Measured", width=0.002)
ax5.set_title(f"Turbulence slope field (interior)\nR2 = {turb_r2:.4f}", fontsize=10)
ax5.set_aspect("equal")
ax5.legend(fontsize=8, loc="upper right")
ax5.set_xlabel("Pupil x (m)", fontsize=9)
ax5.set_ylabel("Pupil y (m)", fontsize=9)

# Panel 6: R² summary bar chart for all modes + turbulence.
ax6 = fig.add_subplot(2, 3, 6)
labels = [f"Z{j}\n{results[j]['name']}" for j in ZERNIKE_MODES] + ["Turb."]
r2_vals = [results[j]["r2_all"] for j in ZERNIKE_MODES] + [turb_r2]
colors = ["forestgreen" if v > 0.90 else "tomato" for v in r2_vals]
bars = ax6.bar(range(len(labels)), r2_vals, color=colors, edgecolor="white",
               linewidth=0.5)
ax6.axhline(0.90, color="gray", ls="--", lw=1, label="R² = 0.90 threshold")
ax6.set_xticks(range(len(labels)))
ax6.set_xticklabels(labels, fontsize=7, rotation=0)
ax6.set_ylabel("R2 (measured vs expected)", fontsize=9)
ax6.set_title("Validation summary", fontsize=10)
ax6.set_ylim(0, 1.05)
ax6.legend(fontsize=8)
# Annotate each bar with its value.
for bar, v in zip(bars, r2_vals):
    ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{v:.3f}", ha="center", va="bottom", fontsize=7)

plt.tight_layout(rect=[0, 0, 1, 0.96])
os.makedirs("outputs", exist_ok=True)
out_path = "outputs/day2_slope_validation.png"
plt.savefig(out_path, dpi=150)
print(f"  Saved {out_path}")

# --- Console summary ------------------------------------------------------
all_r2 = [results[j]["r2_all"] for j in ZERNIKE_MODES]
passed = all(r > 0.90 for r in all_r2) and turb_r2 > 0.90
print(f"\n{'=' * 65}")
print(f"RESULT: mean R2 = {np.mean(all_r2):.4f}, "
      f"min R2 = {np.min(all_r2):.4f}, "
      f"turb R2 = {turb_r2:.4f}")
print(f"STATUS: {'ALL PASS' if passed else 'SOME FAIL'}")
print(f"{'=' * 65}")
