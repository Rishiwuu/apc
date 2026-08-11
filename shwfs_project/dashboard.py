"""
Day 7 -- Real-Time AO Dashboard

Matplotlib FuncAnimation dashboard showing the AO pipeline in action.
Displays 6 panels updating at ~2 FPS (limited by wave propagation):

  1. Ground-truth turbulence phase
  2. Corrected (residual) phase
  3. SH-WFS detector image
  4. Slope quiver plot
  5. Strehl & WFE time history
  6. Zernike coefficient bar chart (GT vs reconstructed)

Run: python dashboard.py
Press Ctrl+C to stop.

Outputs
-------
outputs/dashboard_recording.gif  (if SAVE_GIF=True)
"""

import sys
import time
import numpy as np

import matplotlib
matplotlib.use("TkAgg")  # Interactive backend
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

sys.path.insert(0, ".")
from turbulence import TurbulenceGenerator
from shwfs_sim import SHWFSSimulator
from reconstruction import ModalReconstructor, ZernikeDecomposer
from deformable_mirror import DeformableMirror


# --- Configuration --------------------------------------------------------
PUPIL_DIAMETER = 0.01
GRID_SIZE      = 512      # Lower res for interactive speed
NUM_LENSLETS   = 12       # Fewer lenslets = faster SH-WFS
F_NUMBER       = 20
WAVELENGTH     = 500e-9
FLUX_SCALE     = 1e9
NUM_ZERNIKE    = 15
N_ACTUATORS    = 13       # N_lenslets + 1
GAIN           = 0.4
R0             = 0.0015
WIND_SPEED     = 0.5
MAX_FRAMES     = 200
SAVE_GIF       = False


# --- Setup ----------------------------------------------------------------
print("Initialising AO pipeline for dashboard...")
t0 = time.perf_counter()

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
mask_2d = aperture.reshape(GRID_SIZE, GRID_SIZE)

dm = DeformableMirror(
    N_ACTUATORS, PUPIL_DIAMETER, coupling=0.10,
    pupil_grid_x=pupil_x, pupil_grid_y=pupil_y,
)

tau0 = gen.expected_tau0()
dt = tau0 / 5.0

dm_commands = np.zeros(dm.n_total)
strehl_history = []
wfe_history = []
frame_idx = [0]

print(f"  Setup: {time.perf_counter() - t0:.1f} s")
print(f"  Grid: {GRID_SIZE}, Lenslets: {NUM_LENSLETS}, "
      f"Interior SA: {interior.sum()}")
print(f"  tau0: {tau0*1e3:.2f} ms, dt: {dt*1e3:.2f} ms")


# --- Figure setup ---------------------------------------------------------
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Adaptive Optics Dashboard", fontsize=14, fontweight="bold")

ax_turb = fig.add_subplot(2, 3, 1)
ax_corr = fig.add_subplot(2, 3, 2)
ax_wfs  = fig.add_subplot(2, 3, 3)
ax_quiv = fig.add_subplot(2, 3, 4)
ax_hist = fig.add_subplot(2, 3, 5)
ax_zern = fig.add_subplot(2, 3, 6)

# Initial images.
phase0 = gen.get_phase_screen(t=0)
im_turb = ax_turb.imshow(phase0, cmap="RdBu", vmin=-5, vmax=5, origin="lower")
ax_turb.set_title("Turbulence Phase")
fig.colorbar(im_turb, ax=ax_turb, fraction=0.046, label="rad")

im_corr = ax_corr.imshow(phase0 * 0, cmap="RdBu", vmin=-5, vmax=5,
                          origin="lower")
ax_corr.set_title("Corrected Phase")
fig.colorbar(im_corr, ax=ax_corr, fraction=0.046, label="rad")

# WFS detector image.
im_wfs_data = np.zeros((GRID_SIZE, GRID_SIZE))
im_wfs = ax_wfs.imshow(im_wfs_data, cmap="hot", origin="lower")
ax_wfs.set_title("SH-WFS Detector")

# Quiver.
quiver = ax_quiv.quiver(mla_x[interior], mla_y[interior],
                        np.zeros(interior.sum()), np.zeros(interior.sum()),
                        angles="xy", scale_units="xy", scale=1.0,
                        color="crimson", width=0.003)
ax_quiv.set_xlim(-PUPIL_DIAMETER / 2, PUPIL_DIAMETER / 2)
ax_quiv.set_ylim(-PUPIL_DIAMETER / 2, PUPIL_DIAMETER / 2)
ax_quiv.set_aspect("equal")
ax_quiv.set_title("Slope Field")

# History plot.
line_strehl, = ax_hist.plot([], [], 'b-', label='Strehl')
line_wfe, = ax_hist.plot([], [], 'r-', label='WFE (rad)')
ax_hist.set_xlim(0, MAX_FRAMES)
ax_hist.set_ylim(0, 1.0)
ax_hist.set_xlabel("Frame")
ax_hist.legend(loc="upper right")
ax_hist.set_title("Performance History")
ax_hist.grid(True, alpha=0.3)

# Zernike bars.
x_zern = np.arange(2, NUM_ZERNIKE + 1)
bars_zern = ax_zern.bar(x_zern, np.zeros(NUM_ZERNIKE - 1),
                         color="steelblue", edgecolor="white", linewidth=0.5)
ax_zern.set_xlabel("Noll j")
ax_zern.set_ylabel("|coefficient| (rad)")
ax_zern.set_title("Zernike Spectrum")
ax_zern.set_ylim(0, 3.0)

plt.tight_layout()


# --- Animation callback ---------------------------------------------------
def update(frame):
    global dm_commands

    t = frame * dt

    # 1. Turbulence phase.
    turb_phase = gen.get_phase_screen(t=t)

    # 2. Apply DM correction.
    dm_phase = dm.apply(dm_commands)
    atm_flat = np.nan_to_num(turb_phase.ravel(), nan=0.0)
    corrected = atm_flat - dm_phase
    corrected_2d = corrected.reshape(GRID_SIZE, GRID_SIZE)
    corrected_2d_masked = corrected_2d.copy()
    corrected_2d_masked[~mask_2d] = np.nan

    # 3. SH-WFS measurement.
    image, slopes = wfs.simulate_frame(corrected_2d_masked, noisy=True)

    # 4. Reconstruct.
    coeffs = recon.reconstruct(slopes[:, interior])

    # 5. Correction.
    correction_phase = zd.reconstruct(coeffs)
    correction_flat = np.nan_to_num(correction_phase.ravel(), nan=0.0)
    correction_commands = dm.fit_wavefront(correction_flat)
    dm_commands += GAIN * correction_commands

    # 6. Metrics.
    residual = corrected[aperture]
    residual -= residual.mean()
    rms = np.std(residual)
    strehl = np.exp(-rms ** 2) if rms < 2.0 else 0.0
    strehl_history.append(strehl)
    wfe_history.append(rms)

    # --- Update plots ---
    im_turb.set_data(turb_phase)
    corrected_2d[~mask_2d] = np.nan
    im_corr.set_data(corrected_2d)

    wfs_img = np.log10(np.asarray(image).reshape(image.shaped.shape) + 1)
    im_wfs.set_data(wfs_img)
    im_wfs.set_clim(0, wfs_img.max())

    int_slopes = slopes[:, interior]
    rms_slope = np.sqrt(np.mean(int_slopes ** 2))
    qscale = rms_slope / (0.3 * d_lens) if rms_slope > 0 else 1.0
    quiver.set_UVC(int_slopes[0] / qscale, int_slopes[1] / qscale)

    n_hist = len(strehl_history)
    line_strehl.set_data(range(n_hist), strehl_history)
    line_wfe.set_data(range(n_hist), wfe_history)
    ax_hist.set_xlim(0, max(n_hist, 10))
    ax_hist.set_ylim(0, max(max(wfe_history + [0.1]), 1.0) * 1.1)

    for bar, c in zip(bars_zern, np.abs(coeffs[1:])):
        bar.set_height(c)
    ax_zern.set_ylim(0, max(np.abs(coeffs[1:]).max() * 1.2, 0.5))

    fig.suptitle(f"AO Dashboard | Frame {frame} | "
                 f"Strehl={strehl:.3f} | WFE={rms:.3f} rad | "
                 f"t={t*1e3:.1f} ms",
                 fontsize=12, fontweight="bold")

    return [im_turb, im_corr, im_wfs, quiver, line_strehl, line_wfe] + list(bars_zern)


# --- Run animation --------------------------------------------------------
print("\nStarting dashboard (close window to stop)...")
anim = FuncAnimation(fig, update, frames=MAX_FRAMES, interval=50, blit=False, repeat=False)

if SAVE_GIF:
    import os
    os.makedirs("outputs", exist_ok=True)
    anim.save("outputs/dashboard_recording.gif", writer="pillow", fps=5)
    print("Saved outputs/dashboard_recording.gif")
else:
    plt.show()
