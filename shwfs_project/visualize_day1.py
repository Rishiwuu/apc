"""
Day 1 proof-of-concept visualization: ground-truth turbulence phase screen
next to the simulated SH-WFS detector image it produces. Saves a PNG.
"""

from hcipy import aperture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from turbulence import TurbulenceGenerator
from shwfs_sim import SHWFSSimulator

gen = TurbulenceGenerator(pupil_diameter=0.01, grid_size=1024, r0=0.0015,
                           wind_speed=0.5, seed=42)
wfs = SHWFSSimulator(gen.pupil_grid, pupil_diameter=0.01, num_lenslets=16,
                      f_number=20, wavelength=gen.wavelength, flux_scale=5e8, seed=7)

phase = gen.get_phase_screen(t=0.0)
image, slopes = wfs.simulate_frame(phase, noisy=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

im0 = axes[0].imshow(phase, cmap="RdBu", origin="lower")
axes[0].set_title(f"Ground-truth phase screen\n(r0={gen.r0}m, wind={gen.wind_speed}m/s)")
plt.colorbar(im0, ax=axes[0], label="radians", fraction=0.046)

det_img = image.shaped
im1 = axes[1].imshow(det_img, cmap="inferno", origin="lower")
axes[1].set_title(f"Simulated SH-WFS detector image\n({wfs.n_subapertures} illuminated subapertures)")
plt.colorbar(im1, ax=axes[1], label="counts", fraction=0.046)

idx = wfs.estimator.estimation_subapertures
mla_x = np.asarray(wfs.mla_grid.x).ravel()[idx]
mla_y = np.asarray(wfs.mla_grid.y).ravel()[idx]
sl = np.asarray(slopes)
axes[2].scatter(mla_x, mla_y, s=8, c="lightgray", label="reference")
axes[2].quiver(mla_x, mla_y, sl[0], sl[1],
               angles="xy", scale_units="xy", scale=1e-5, color="crimson")
axes[2].set_title("Measured spot displacement (slopes)\nrelative to reference grid")
axes[2].set_aspect("equal")
axes[2].legend(loc="upper right", fontsize=8)

import os
os.makedirs("outputs", exist_ok=True)
plt.tight_layout()
plt.savefig("outputs/day1_proof_of_concept.png", dpi=130)
print("Saved outputs/day1_proof_of_concept.png")
print(f"Phase RMS: {np.nanstd(phase):.3f} rad | Slope RMS: {np.std(sl):.4e} m | "
      f"Peak detector counts: {det_img.max():.1f}")