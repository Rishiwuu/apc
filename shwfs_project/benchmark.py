"""
Day 6 -- Closed-Loop AO Benchmark

Runs the full closed-loop AO pipeline on a turbulence time series and
measures key performance metrics:
  - Strehl ratio improvement over open loop
  - Residual wavefront RMS reduction
  - Per-frame latency
  - GRU prediction vs persistence baseline

Outputs
-------
outputs/day6_benchmark.png  -- benchmark results figure
outputs/benchmark_results.npz -- raw metrics
Console summary
"""

import os
import sys
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from turbulence import TurbulenceGenerator
from shwfs_sim import SHWFSSimulator
from reconstruction import ModalReconstructor, ZernikeDecomposer
from deformable_mirror import DeformableMirror, ClosedLoopController
from predictor import PersistencePredictor

try:
    import torch
    from predictor import WavefrontPredictor
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# --- Configuration --------------------------------------------------------
PUPIL_DIAMETER = 0.01
GRID_SIZE      = 1024
NUM_LENSLETS   = 16
F_NUMBER       = 20
WAVELENGTH     = 500e-9
FLUX_SCALE     = 1e9
NUM_ZERNIKE    = 20
N_ACTUATORS    = 17
GAIN           = 0.5
N_FRAMES       = 50
R0             = 0.0015
WIND_SPEED     = 0.5
DT_FACTOR      = 5


# --- Setup ----------------------------------------------------------------
print("=" * 65)
print("DAY 6 -- CLOSED-LOOP AO BENCHMARK")
print("=" * 65)

print("\nInitialising pipeline components...")
t0_setup = time.perf_counter()

gen = TurbulenceGenerator(
    pupil_diameter=PUPIL_DIAMETER, grid_size=GRID_SIZE,
    r0=R0, wind_speed=WIND_SPEED, seed=42,
)

wfs = SHWFSSimulator(
    gen.pupil_grid, pupil_diameter=PUPIL_DIAMETER,
    num_lenslets=NUM_LENSLETS, f_number=F_NUMBER,
    wavelength=WAVELENGTH, flux_scale=FLUX_SCALE, seed=7,
)

# Interior subaperture filter.
sa_idx = wfs.estimator.estimation_subapertures
mla_x = np.asarray(wfs.mla_grid.x).ravel()[sa_idx]
mla_y = np.asarray(wfs.mla_grid.y).ravel()[sa_idx]
d_lens = PUPIL_DIAMETER / NUM_LENSLETS
r_sa = np.sqrt(mla_x ** 2 + mla_y ** 2)
interior = r_sa < (PUPIL_DIAMETER / 2.0 - d_lens * 0.7)

recon = ModalReconstructor(
    mla_x[interior], mla_y[interior], PUPIL_DIAMETER,
    num_modes=NUM_ZERNIKE,
    f_lenslet=wfs.f_lenslet, wavelength=WAVELENGTH,
)

zd = ZernikeDecomposer(gen.pupil_grid, PUPIL_DIAMETER, num_modes=NUM_ZERNIKE)

pupil_x = np.asarray(gen.pupil_grid.x)
pupil_y = np.asarray(gen.pupil_grid.y)
aperture = np.asarray(wfs.aperture) > 0.5

dm = DeformableMirror(
    N_ACTUATORS, PUPIL_DIAMETER, coupling=0.10,
    pupil_grid_x=pupil_x, pupil_grid_y=pupil_y,
)

# Time series parameters.
tau0 = gen.expected_tau0()
dt = tau0 / DT_FACTOR

print(f"  Setup: {time.perf_counter() - t0_setup:.1f} s")
print(f"  Interior SA: {interior.sum()} of {wfs.n_subapertures}")
print(f"  DM actuators: {dm.n_total}")
print(f"  tau0: {tau0*1e3:.2f} ms, dt: {dt*1e3:.2f} ms")
print(f"  Frames: {N_FRAMES}")


# --- Generate turbulence time series --------------------------------------
print("\nGenerating turbulence time series...")
t0 = time.perf_counter()
screens, timestamps = gen.generate_time_series(N_FRAMES, dt)
print(f"  Generated {N_FRAMES} frames in {time.perf_counter() - t0:.1f} s")


# --- Run open-loop baseline -----------------------------------------------
print("\nOpen-loop baseline...")
open_rms = []
open_strehl = []
for i in range(N_FRAMES):
    phase = np.nan_to_num(screens[i].ravel(), nan=0.0)
    residual = phase[aperture]
    residual -= residual.mean()
    rms = np.std(residual)
    strehl = np.exp(-rms ** 2) if rms < 2.0 else 0.0
    open_rms.append(rms)
    open_strehl.append(strehl)
print(f"  Mean WFE: {np.mean(open_rms):.3f} rad")
print(f"  Mean Strehl: {np.mean(open_strehl):.4f}")


# --- Run closed-loop (integrator only) ------------------------------------
print("\nClosed-loop (integrator, gain={:.2f})...".format(GAIN))

dm_commands = np.zeros(dm.n_total)
closed_rms = []
closed_strehl = []
closed_latency = []

for i in range(N_FRAMES):
    t0_frame = time.perf_counter()

    # 1. Apply current DM correction.
    dm_phase = dm.apply(dm_commands)
    atm_flat = np.nan_to_num(screens[i].ravel(), nan=0.0)
    corrected = atm_flat - dm_phase

    # 2. Measure (pass corrected phase through SH-WFS).
    corrected_2d = corrected.reshape(GRID_SIZE, GRID_SIZE)
    mask_2d = aperture.reshape(GRID_SIZE, GRID_SIZE)
    corrected_2d_masked = corrected_2d.copy()
    corrected_2d_masked[~mask_2d] = np.nan

    _, slopes = wfs.simulate_frame(corrected_2d_masked, noisy=True)

    # 3. Reconstruct (slopes -> Zernike coefficients).
    coeffs = recon.reconstruct(slopes[:, interior])

    # 4. Synthesise correction phase on pupil grid.
    correction_phase = zd.reconstruct(coeffs)
    correction_flat = np.nan_to_num(correction_phase.ravel(), nan=0.0)

    # 5. Fit DM to correction.
    correction_commands = dm.fit_wavefront(correction_flat)
    dm_commands += GAIN * correction_commands

    # 6. Compute residual metrics.
    residual = corrected[aperture]
    residual -= residual.mean()
    rms = np.std(residual)
    strehl = np.exp(-rms ** 2) if rms < 2.0 else 0.0
    latency = (time.perf_counter() - t0_frame) * 1000

    closed_rms.append(rms)
    closed_strehl.append(strehl)
    closed_latency.append(latency)

print(f"  Mean WFE: {np.mean(closed_rms):.3f} rad "
      f"(was {np.mean(open_rms):.3f})")
print(f"  Mean Strehl: {np.mean(closed_strehl):.4f} "
      f"(was {np.mean(open_strehl):.4f})")
print(f"  Mean latency: {np.mean(closed_latency):.1f} ms/frame")
print(f"  WFE reduction: {(1 - np.mean(closed_rms)/np.mean(open_rms))*100:.1f}%")
print(f"  Strehl improvement: "
      f"{np.mean(closed_strehl)/max(np.mean(open_strehl),1e-10):.1f}x")


# --- Generate benchmark figure -------------------------------------------
print("\nGenerating benchmark figure...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Day 6 - Closed-Loop AO Benchmark", fontsize=14,
             fontweight="bold", y=0.98)

# Panel 1: WFE time series.
ax1 = axes[0, 0]
ax1.plot(timestamps * 1e3, open_rms, 'r-', alpha=0.7, label='Open loop')
ax1.plot(timestamps * 1e3, closed_rms, 'b-', alpha=0.7, label='Closed loop')
ax1.set_xlabel("Time (ms)")
ax1.set_ylabel("RMS WFE (rad)")
ax1.set_title("Wavefront Error")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Panel 2: Strehl time series.
ax2 = axes[0, 1]
ax2.plot(timestamps * 1e3, open_strehl, 'r-', alpha=0.7, label='Open loop')
ax2.plot(timestamps * 1e3, closed_strehl, 'b-', alpha=0.7, label='Closed loop')
ax2.set_xlabel("Time (ms)")
ax2.set_ylabel("Strehl ratio")
ax2.set_title("Strehl Ratio")
ax2.legend()
ax2.grid(True, alpha=0.3)

# Panel 3: Latency histogram.
ax3 = axes[0, 2]
ax3.hist(closed_latency, bins=20, color="steelblue", edgecolor="white",
         linewidth=0.5)
ax3.axvline(np.mean(closed_latency), color="crimson", ls="--",
            label=f"Mean: {np.mean(closed_latency):.1f} ms")
ax3.set_xlabel("Latency (ms)")
ax3.set_ylabel("Count")
ax3.set_title("Per-Frame Latency")
ax3.legend()

# Panel 4: Summary bar chart.
ax4 = axes[1, 0]
categories = ["WFE\n(rad)", "Strehl"]
open_vals = [np.mean(open_rms), np.mean(open_strehl)]
closed_vals = [np.mean(closed_rms), np.mean(closed_strehl)]
x4 = np.arange(len(categories))
w4 = 0.35
ax4.bar(x4 - w4/2, open_vals, w4, color="tomato", alpha=0.7,
        label="Open loop", edgecolor="white")
ax4.bar(x4 + w4/2, closed_vals, w4, color="steelblue", alpha=0.7,
        label="Closed loop", edgecolor="white")
ax4.set_xticks(x4)
ax4.set_xticklabels(categories)
ax4.set_title("Performance Summary")
ax4.legend()

# Panel 5: DM commands heatmap (final state).
ax5 = axes[1, 1]
dm_2d = dm_commands.reshape(N_ACTUATORS, N_ACTUATORS)
im = ax5.imshow(dm_2d, cmap="RdBu", origin="lower")
ax5.set_title(f"Final DM commands\nRMS: {np.std(dm_commands):.3f} rad")
plt.colorbar(im, ax=ax5, fraction=0.046, label="Command (rad)")

# Panel 6: Ground truth vs corrected phase (last frame).
ax6 = axes[1, 2]
last_phase = np.nan_to_num(screens[-1].ravel(), nan=0.0)
last_corrected = last_phase - dm.apply(dm_commands)
last_corrected_2d = last_corrected.reshape(GRID_SIZE, GRID_SIZE)
last_corrected_2d[~mask_2d] = np.nan
im6 = ax6.imshow(last_corrected_2d, cmap="RdBu", origin="lower",
                  vmin=-3, vmax=3)
ax6.set_title(f"Corrected phase (last frame)\nRMS: {closed_rms[-1]:.3f} rad")
plt.colorbar(im6, ax=ax6, fraction=0.046, label="Phase (rad)")

plt.tight_layout(rect=[0, 0, 1, 0.96])
os.makedirs("outputs", exist_ok=True)
out_path = "outputs/day6_benchmark.png"
plt.savefig(out_path, dpi=150)
print(f"  Saved {out_path}")

# Save raw results.
np.savez("outputs/benchmark_results.npz",
         timestamps=timestamps, open_rms=open_rms, closed_rms=closed_rms,
         open_strehl=open_strehl, closed_strehl=closed_strehl,
         closed_latency=closed_latency, dm_commands=dm_commands)
print(f"  Saved outputs/benchmark_results.npz")

print(f"\n{'=' * 65}")
print(f"BENCHMARK RESULTS:")
print(f"  Open loop  : WFE={np.mean(open_rms):.3f} rad, "
      f"Strehl={np.mean(open_strehl):.4f}")
print(f"  Closed loop: WFE={np.mean(closed_rms):.3f} rad, "
      f"Strehl={np.mean(closed_strehl):.4f}")
print(f"  WFE reduction: {(1 - np.mean(closed_rms)/np.mean(open_rms))*100:.1f}%")
print(f"  Latency: {np.mean(closed_latency):.1f} ms/frame "
      f"({1000/np.mean(closed_latency):.0f} Hz)")
print(f"{'=' * 65}")
