"""Quick diagnostic: check slope magnitudes and directions."""
import numpy as np
import hcipy as hp
import sys
sys.path.insert(0, ".")
from turbulence import TurbulenceGenerator
from shwfs_sim import SHWFSSimulator

D = 0.01
GS = 1024
N = 16
FN = 20
WL = 500e-9

gen = TurbulenceGenerator(pupil_diameter=D, grid_size=GS, r0=0.0015,
                           wind_speed=0.5, seed=42)
wfs = SHWFSSimulator(gen.pupil_grid, pupil_diameter=D, num_lenslets=N,
                      f_number=FN, wavelength=WL, flux_scale=1e9, seed=7)

sa_idx = wfs.estimator.estimation_subapertures
mla_x = np.asarray(wfs.mla_grid.x).ravel()[sa_idx]
mla_y = np.asarray(wfs.mla_grid.y).ravel()[sa_idx]

# Pure tip: Z2 = 2*rho*cos(theta) on unit circle
# On pupil of diameter D: phi(x,y) = amp * 2 * (2x/D) = 4*amp*x/D
# dphi/dx = 4*amp/D  (constant)
# dphi/dy = 0
amp = 2.0
mode = hp.zernike(1, 1, D=D)
phase_1d = amp * np.asarray(mode(gen.pupil_grid))
phase_2d = phase_1d.reshape(GS, GS)
aperture = np.asarray(wfs.aperture).reshape(GS, GS) > 0.5
phase_2d[~aperture] = np.nan

# Simulate
_, slopes = wfs.simulate_frame(phase_2d, noisy=False)

print("=== TIP (Z2) DIAGNOSTIC ===")
print(f"Phase RMS: {np.nanstd(phase_2d):.4f} rad")
print(f"Phase range: {np.nanmin(phase_2d):.4f} to {np.nanmax(phase_2d):.4f}")
print()
print(f"Measured slopes shape: {slopes.shape}")
print(f"Slopes x: min={slopes[0].min():.6e}, max={slopes[0].max():.6e}, "
      f"mean={slopes[0].mean():.6e}, std={slopes[0].std():.6e}")
print(f"Slopes y: min={slopes[1].min():.6e}, max={slopes[1].max():.6e}, "
      f"mean={slopes[1].mean():.6e}, std={slopes[1].std():.6e}")
print()

# Expected from gradient
pixel_scale = D / GS
d_lens = D / N
f_lens = FN * d_lens
phase_clean = np.nan_to_num(phase_2d, nan=0.0)
grad_y, grad_x = np.gradient(phase_clean, pixel_scale)
grad_x[~aperture] = np.nan
grad_y[~aperture] = np.nan

# Expected centroid displacement
conversion = f_lens * WL / (2 * np.pi)
pupil_x = np.asarray(gen.pupil_grid.x).reshape(GS, GS)
pupil_y = np.asarray(gen.pupil_grid.y).reshape(GS, GS)
half_d = d_lens / 2.0

# Check a few central subapertures
print("Sample subapertures (central ones):")
center = D / 2
for i in [140, 141, 142, 143, 144, 145]:
    if i >= len(sa_idx):
        continue
    cx, cy = mla_x[i], mla_y[i]
    in_sub = ((np.abs(pupil_x - cx) < half_d) &
              (np.abs(pupil_y - cy) < half_d) & aperture)
    if in_sub.sum() == 0:
        continue
    avg_gx = np.nanmean(grad_x[in_sub])
    avg_gy = np.nanmean(grad_y[in_sub])
    exp_dx = conversion * avg_gx
    exp_dy = conversion * avg_gy
    print(f"  SA {i:3d}: pos=({cx:.5f},{cy:.5f})  "
          f"avg_grad=({avg_gx:.2f},{avg_gy:.2f}) rad/m  "
          f"expected=({exp_dx:.6e},{exp_dy:.6e})  "
          f"measured=({slopes[0][i]:.6e},{slopes[1][i]:.6e})")

# Analytical expected: for pure tip, dphi/dx = 4*amp/D
analytical_grad_x = 4 * amp / D
print(f"\nAnalytical dphi/dx for pure tip: {analytical_grad_x:.2f} rad/m")
print(f"Numerical mean dphi/dx: {np.nanmean(grad_x):.2f} rad/m")
print(f"Analytical expected Dx: {conversion * analytical_grad_x:.6e} m")
print(f"Measured mean slope x: {slopes[0].mean():.6e} m")
print(f"Ratio (measured/expected): {slopes[0].mean() / (conversion * analytical_grad_x):.4f}")
