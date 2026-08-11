"""
Day 4 -- Seeing Estimation Validation

Validates the SeeingEstimator against ground truth.
Generates turbulence sequences with different r0 and wind speeds,
estimates r0 and tau0 from the Zernike time series, and plots
the estimates vs ground truth.

Outputs
-------
outputs/day4_seeing_validation.png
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
from reconstruction import ZernikeDecomposer
from seeing_estimation import SeeingEstimator


# --- Configuration --------------------------------------------------------
PUPIL_DIAMETER = 0.01
GRID_SIZE      = 512
NUM_ZERNIKE    = 20
N_FRAMES       = 150

TEST_SCENARIOS = [
    {"r0": 0.0010, "v": 0.3},
    {"r0": 0.0015, "v": 0.5},
    {"r0": 0.0020, "v": 0.8},
    {"r0": 0.0030, "v": 1.0},
]


print("=" * 65)
print("DAY 4 -- SEEING ESTIMATION VALIDATION")
print("=" * 65)

t0_total = time.perf_counter()

# Build Zernike decomposer.
gen_base = TurbulenceGenerator(pupil_diameter=PUPIL_DIAMETER, grid_size=GRID_SIZE,
                               r0=0.0015, wind_speed=0.5, seed=0)
zd = ZernikeDecomposer(gen_base.pupil_grid, PUPIL_DIAMETER, num_modes=NUM_ZERNIKE)

results = []

for i, scenario in enumerate(TEST_SCENARIOS):
    r0_true = scenario["r0"]
    v_wind = scenario["v"]
    
    print(f"\nScenario {i+1}: r0={r0_true*1e3:.2f}mm, v={v_wind:.1f}m/s")
    
    gen = TurbulenceGenerator(pupil_diameter=PUPIL_DIAMETER, grid_size=GRID_SIZE,
                               r0=r0_true, wind_speed=v_wind, seed=42+i)
    
    tau0_theory = gen.expected_tau0()
    dt = tau0_theory / 6.0
    
    t0 = time.perf_counter()
    screens, _ = gen.generate_time_series(N_FRAMES, dt)
    print(f"  Generated {N_FRAMES} frames in {time.perf_counter()-t0:.1f}s")
    
    coeffs = np.zeros((N_FRAMES, NUM_ZERNIKE))
    for j in range(N_FRAMES):
        coeffs[j] = zd.decompose(screens[j])
        
    est = SeeingEstimator(PUPIL_DIAMETER, dt, fit_modes=(4, 15))
    r0_est, _ = est.estimate_r0(coeffs)
    tau0_est, _ = est.estimate_tau0(coeffs)
    
    results.append({
        "r0_true": r0_true,
        "v_wind": v_wind,
        "tau0_theory": tau0_theory,
        "r0_est": r0_est,
        "tau0_est": tau0_est
    })
    
    print(f"  r0: true={r0_true*1e3:.2f}mm, est={r0_est*1e3:.2f}mm "
          f"(error: {abs(r0_est-r0_true)/r0_true*100:.1f}%)")
    print(f"  tau0: theory={tau0_theory*1e3:.2f}ms, est={tau0_est*1e3:.2f}ms "
          f"(error: {abs(tau0_est-tau0_theory)/tau0_theory*100:.1f}%)")

print("\nGenerating validation figure...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Day 4 - Seeing Estimation Validation", fontsize=14, fontweight="bold")

# r0 plot
ax1 = axes[0]
r0_trues = [r["r0_true"]*1e3 for r in results]
r0_ests = [r["r0_est"]*1e3 for r in results]

ax1.scatter(r0_trues, r0_ests, s=50, c="steelblue", edgecolor="white", zorder=3)
lo, hi = min(r0_trues), max(r0_trues)
margin = (hi - lo) * 0.1
ax1.plot([lo-margin, hi+margin], [lo-margin, hi+margin], "k--", label="y = x", zorder=2)
ax1.set_xlabel("True r0 (mm)")
ax1.set_ylabel("Estimated r0 (mm)")
ax1.set_title("Fried Parameter (r0)")
ax1.grid(True, alpha=0.3, zorder=1)
ax1.legend()
ax1.set_aspect("equal")

# tau0 plot
ax2 = axes[1]
tau0_theories = [r["tau0_theory"]*1e3 for r in results]
tau0_ests = [r["tau0_est"]*1e3 for r in results]

ax2.scatter(tau0_theories, tau0_ests, s=50, c="crimson", edgecolor="white", zorder=3)
lo, hi = min(tau0_theories), max(tau0_theories)
margin = (hi - lo) * 0.1
ax2.plot([lo-margin, hi+margin], [lo-margin, hi+margin], "k--", label="y = x", zorder=2)
ax2.set_xlabel("Theoretical tau0 (ms)")
ax2.set_ylabel("Estimated tau0 (ms)")
ax2.set_title("Coherence Time (tau0)")
ax2.grid(True, alpha=0.3, zorder=1)
ax2.legend()
ax2.set_aspect("equal")

plt.tight_layout()
os.makedirs("outputs", exist_ok=True)
out_path = "outputs/day4_seeing_validation.png"
plt.savefig(out_path, dpi=150)
print(f"  Saved {out_path}")

print(f"\nTotal time: {time.perf_counter() - t0_total:.1f} s")
print("=================================================================")
