"""
Day 3 -- Reconstruction Validation

Validates the end-to-end pipeline:
  known Zernike phase  ->  SH-WFS  ->  modal reconstruct  ->  Zernike decompose

Tests
-----
1. Inject individual Zernike modes -> SH-WFS -> modal reconstruct -> check
   that the correct mode dominates and others are near zero.
2. Inject a turbulence screen -> reconstruct -> compare coefficients to
   direct decomposition of the ground truth.
3. Quantify reconstruction error.

Outputs
-------
outputs/day3_reconstruction_validation.png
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
from reconstruction import ModalReconstructor, ZernikeDecomposer


# --- Configuration --------------------------------------------------------
PUPIL_DIAMETER = 0.01
GRID_SIZE      = 1024
NUM_LENSLETS   = 16
F_NUMBER       = 20
WAVELENGTH     = 500e-9
FLUX_SCALE     = 1e9
NUM_ZERNIKE    = 20
AMPLITUDE      = 2.0

ZERNIKE_TESTS = {
    2: ((1,  1), "Tip"),
    3: ((1, -1), "Tilt"),
    4: ((2,  0), "Defocus"),
    5: ((2, -2), "Oblique astig."),
    7: ((3, -1), "Vertical coma"),
}


# --- Setup ----------------------------------------------------------------
print("=" * 65)
print("DAY 3 -- RECONSTRUCTION VALIDATION")
print("=" * 65)

print("\nInitialising...")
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

# Interior subaperture filter (same as Day 2).
sa_idx = wfs.estimator.estimation_subapertures
mla_x = np.asarray(wfs.mla_grid.x).ravel()[sa_idx]
mla_y = np.asarray(wfs.mla_grid.y).ravel()[sa_idx]
d_lens = PUPIL_DIAMETER / NUM_LENSLETS
r_sa = np.sqrt(mla_x ** 2 + mla_y ** 2)
interior = r_sa < (PUPIL_DIAMETER / 2.0 - d_lens * 0.7)
n_interior = interior.sum()

# Use interior subapertures for the modal reconstructor.
int_x = mla_x[interior]
int_y = mla_y[interior]

recon = ModalReconstructor(
    int_x, int_y, PUPIL_DIAMETER,
    num_modes=NUM_ZERNIKE,
    f_lenslet=wfs.f_lenslet, wavelength=WAVELENGTH,
)
zd = ZernikeDecomposer(gen.pupil_grid, PUPIL_DIAMETER, num_modes=NUM_ZERNIKE)

aperture_2d = np.asarray(wfs.aperture).reshape(GRID_SIZE, GRID_SIZE) > 0.5

print(f"  Setup: {time.perf_counter() - t0:.1f} s")
print(f"  Total SA: {wfs.n_subapertures},  Interior: {n_interior}")
print(f"  Interaction matrix: {recon.interaction_matrix.shape}")
print(f"  Reconstruction matrix: {recon.reconstruction_matrix.shape}")
print(f"  Zernike modes: {NUM_ZERNIKE}")


# --- Test 1: Individual Zernike modes -------------------------------------
print("\n--- Test 1: Zernike mode round-trip ---")

mode_results = {}
for j, ((n, m), name) in ZERNIKE_TESTS.items():
    t0 = time.perf_counter()

    # Ground-truth phase.
    mode_func = hp.zernike(n, m, D=PUPIL_DIAMETER)
    mode_field = AMPLITUDE * np.asarray(mode_func(gen.pupil_grid))
    phase_gt = mode_field.reshape(GRID_SIZE, GRID_SIZE)
    phase_gt[~aperture_2d] = np.nan

    # SH-WFS -> slopes -> modal reconstruct.
    _, slopes = wfs.simulate_frame(phase_gt, noisy=False)

    # Use only interior subapertures.
    interior_slopes = slopes[:, interior]
    coeffs_recon = recon.reconstruct(interior_slopes)

    # Ground-truth Zernike decomposition (direct, on full pupil grid).
    coeffs_gt = zd.decompose(phase_gt)

    # Dominance check: correct mode should be largest.
    target_idx = j - 1  # Noll j -> 0-based
    dominant_recon = abs(coeffs_recon[target_idx])
    others_recon = np.delete(np.abs(coeffs_recon), target_idx)
    leakage = others_recon.max()
    ratio = dominant_recon / leakage if leakage > 0 else float('inf')

    # Correlation between reconstructed and GT coefficients.
    r2 = np.corrcoef(coeffs_recon, coeffs_gt)[0, 1] ** 2

    dt = time.perf_counter() - t0
    status = "PASS" if ratio > 5 and r2 > 0.5 else "FAIL"
    print(f"  [{status:4s}] Z{j:2d} ({name:18s}): "
          f"ratio={ratio:6.1f}  R2={r2:.4f}  "
          f"recon[{j}]={coeffs_recon[target_idx]:+.3f}  "
          f"GT[{j}]={coeffs_gt[target_idx]:+.3f}  [{dt:.1f} s]")

    mode_results[j] = dict(
        name=name, coeffs_recon=coeffs_recon, coeffs_gt=coeffs_gt,
        ratio=ratio, r2=r2, dominant=dominant_recon, leakage=leakage,
    )


# --- Test 2: Turbulence reconstruction -----------------------------------
print("\n--- Test 2: Turbulence reconstruction ---")
t0 = time.perf_counter()

turb_phase = gen.get_phase_screen(t=0.0)
_, turb_slopes = wfs.simulate_frame(turb_phase, noisy=False)
turb_coeffs_recon = recon.reconstruct(turb_slopes[:, interior])
turb_coeffs_gt = zd.decompose(turb_phase)

# Skip piston (j=1) for comparison.
r2_turb = np.corrcoef(turb_coeffs_recon[1:], turb_coeffs_gt[1:])[0, 1] ** 2
print(f"  R2(coeffs, j=2..{NUM_ZERNIKE}) = {r2_turb:.4f}  "
      f"[{time.perf_counter() - t0:.1f} s]")

# Per-mode comparison.
print(f"\n  {'j':>4s}  {'GT':>8s}  {'Recon':>8s}  {'Name':<18s}")
for jj in range(2, min(11, NUM_ZERNIKE + 1)):
    c_gt = turb_coeffs_gt[jj - 1]
    c_re = turb_coeffs_recon[jj - 1]
    print(f"  {jj:4d}  {c_gt:+8.4f}  {c_re:+8.4f}  {zd.mode_name(jj)}")


# --- Generate validation figure -------------------------------------------
print("\nGenerating validation figure...")

fig = plt.figure(figsize=(18, 10))
fig.suptitle("Day 3 - Reconstruction Validation (Modal)", fontsize=14,
             fontweight="bold", y=0.98)

# Panel 1: Defocus (Z4) bar chart — GT vs Recon.
ax1 = fig.add_subplot(2, 3, 1)
if 4 in mode_results:
    r = mode_results[4]
    x = np.arange(1, NUM_ZERNIKE + 1)
    w = 0.35
    ax1.bar(x - w/2, r["coeffs_gt"], w, color="steelblue", alpha=0.7,
            label="GT", edgecolor="white", linewidth=0.5)
    ax1.bar(x + w/2, r["coeffs_recon"], w, color="crimson", alpha=0.7,
            label="Recon", edgecolor="white", linewidth=0.5)
    ax1.set_xlabel("Noll index j")
    ax1.set_ylabel("Coefficient (rad)")
    ax1.set_title(f"Z4 (Defocus)\nR2={r['r2']:.4f}, ratio={r['ratio']:.1f}")
    ax1.legend(fontsize=8)

# Panel 2: Coma (Z7) bar chart.
ax2 = fig.add_subplot(2, 3, 2)
if 7 in mode_results:
    r = mode_results[7]
    ax2.bar(x - w/2, r["coeffs_gt"], w, color="steelblue", alpha=0.7,
            label="GT", edgecolor="white", linewidth=0.5)
    ax2.bar(x + w/2, r["coeffs_recon"], w, color="crimson", alpha=0.7,
            label="Recon", edgecolor="white", linewidth=0.5)
    ax2.set_xlabel("Noll index j")
    ax2.set_ylabel("Coefficient (rad)")
    ax2.set_title(f"Z7 (Coma)\nR2={r['r2']:.4f}, ratio={r['ratio']:.1f}")
    ax2.legend(fontsize=8)

# Panel 3: Dominance ratio summary.
ax3 = fig.add_subplot(2, 3, 3)
labels = [f"Z{j}\n{mode_results[j]['name']}" for j in ZERNIKE_TESTS]
ratios = [mode_results[j]["ratio"] for j in ZERNIKE_TESTS]
bar_colors = ["forestgreen" if r > 5 else "tomato" for r in ratios]
ax3.bar(range(len(labels)), ratios, color=bar_colors, edgecolor="white")
ax3.axhline(5, color="gray", ls="--", lw=1, label="Ratio = 5 threshold")
ax3.set_xticks(range(len(labels)))
ax3.set_xticklabels(labels, fontsize=7)
ax3.set_ylabel("Dominant / max-other ratio")
ax3.set_title("Mode isolation quality")
ax3.legend(fontsize=8)

# Panel 4: Turbulence coefficient scatter (GT vs Recon).
ax4 = fig.add_subplot(2, 3, 4)
ax4.scatter(turb_coeffs_gt[1:], turb_coeffs_recon[1:], s=30,
            c="steelblue", edgecolors="white", linewidth=0.5)
lo = min(turb_coeffs_gt[1:].min(), turb_coeffs_recon[1:].min())
hi = max(turb_coeffs_gt[1:].max(), turb_coeffs_recon[1:].max())
margin = (hi - lo) * 0.1
ax4.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
         "k--", lw=1, label="y = x")
ax4.set_xlabel("GT coefficient (rad)")
ax4.set_ylabel("Reconstructed coefficient (rad)")
ax4.set_title(f"Turbulence coefficients\nR2 = {r2_turb:.4f}")
ax4.legend(fontsize=8)
ax4.set_aspect("equal")

# Panel 5: Turbulence Zernike bar chart comparison.
ax5 = fig.add_subplot(2, 3, 5)
x5 = np.arange(2, NUM_ZERNIKE + 1)
ax5.bar(x5 - w/2, turb_coeffs_gt[1:], w, color="steelblue", alpha=0.7,
        label="GT", edgecolor="white", linewidth=0.5)
ax5.bar(x5 + w/2, turb_coeffs_recon[1:], w, color="crimson", alpha=0.7,
        label="Recon", edgecolor="white", linewidth=0.5)
ax5.set_xlabel("Noll index j")
ax5.set_ylabel("Coefficient (rad)")
ax5.set_title("Turbulence Zernike spectrum")
ax5.legend(fontsize=8)

# Panel 6: R2 summary for all tests.
ax6 = fig.add_subplot(2, 3, 6)
all_labels = [f"Z{j}\n{mode_results[j]['name']}" for j in ZERNIKE_TESTS] + ["Turb."]
all_r2 = [mode_results[j]["r2"] for j in ZERNIKE_TESTS] + [r2_turb]
bar_c = ["forestgreen" if v > 0.5 else "tomato" for v in all_r2]
bars = ax6.bar(range(len(all_labels)), all_r2, color=bar_c,
               edgecolor="white", linewidth=0.5)
ax6.axhline(0.5, color="gray", ls="--", lw=1, label="R2 = 0.50 threshold")
ax6.set_xticks(range(len(all_labels)))
ax6.set_xticklabels(all_labels, fontsize=7)
ax6.set_ylabel("R2 (GT vs Recon)")
ax6.set_title("Reconstruction quality summary")
ax6.set_ylim(0, 1.05)
ax6.legend(fontsize=8)
for bar, v in zip(bars, all_r2):
    ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{v:.3f}", ha="center", va="bottom", fontsize=7)

plt.tight_layout(rect=[0, 0, 1, 0.96])
os.makedirs("outputs", exist_ok=True)
out_path = "outputs/day3_reconstruction_validation.png"
plt.savefig(out_path, dpi=150)
print(f"  Saved {out_path}")

print(f"\n{'=' * 65}")
all_ratios = [mode_results[j]["ratio"] for j in ZERNIKE_TESTS]
mode_r2s = [mode_results[j]["r2"] for j in ZERNIKE_TESTS]
print(f"Mode isolation: min ratio = {min(all_ratios):.1f}")
print(f"Mode R2: min = {min(mode_r2s):.4f}, mean = {np.mean(mode_r2s):.4f}")
print(f"Turbulence R2 = {r2_turb:.4f}")
print(f"{'=' * 65}")
