"""Checkpoint 1 closed-loop divergence reproduction and diagnostic test."""
import numpy as np
import hcipy as hp
import sys
import os

sys.path.insert(0, ".")
from turbulence import TurbulenceGenerator
from shwfs_sim import SHWFSSimulator
from reconstruction import ModalReconstructor, ZernikeDecomposer
from deformable_mirror import DeformableMirror

# Parameters matching the prompt instructions
D = 0.01
GS = 256          # Reduced grid size to prevent OOM
N = 16            # num_lenslets
FN = 20
WL = 500e-9
N_ACT = 17        # n_actuators (N+1)
NUM_ZERNIKE = 20
GAIN = 0.5
ITERATIONS = 15

# Seeds
seed_turb = 42
seed_wfs = 7

def main():
    print("=================================================================")
    print("CHECKPOINT 1 -- CLOSED-LOOP REPRODUCTION")
    print(f"Grid size: {GS}x{GS}, Lenslets: {N}, Actuators: {N_ACT}")
    print("=================================================================\n")

    # Initialise components
    # Using TurbulenceGenerator to obtain the pupil grid and wavelength
    gen = TurbulenceGenerator(
        pupil_diameter=D, grid_size=GS,
        r0=0.0015, wind_speed=0.5, seed=seed_turb,
    )

    wfs = SHWFSSimulator(
        gen.pupil_grid, pupil_diameter=D,
        num_lenslets=N, f_number=FN,
        wavelength=WL, flux_scale=1e9, seed=seed_wfs,
    )

    sa_idx = wfs.estimator.estimation_subapertures
    mla_x = np.asarray(wfs.mla_grid.x).ravel()[sa_idx]
    mla_y = np.asarray(wfs.mla_grid.y).ravel()[sa_idx]
    d_lens = D / N
    r_sa = np.sqrt(mla_x ** 2 + mla_y ** 2)
    interior = r_sa < (D / 2.0 - d_lens * 0.7)

    recon = ModalReconstructor(
        mla_x[interior], mla_y[interior], D,
        num_modes=NUM_ZERNIKE,
        f_lenslet=wfs.f_lenslet, wavelength=WL,
    )

    zd = ZernikeDecomposer(gen.pupil_grid, D, num_modes=NUM_ZERNIKE)

    pupil_x = np.asarray(gen.pupil_grid.x)
    pupil_y = np.asarray(gen.pupil_grid.y)
    aperture = np.asarray(wfs.aperture) > 0.5
    aperture_2d = aperture.reshape(GS, GS)

    dm = DeformableMirror(
        N_ACT, D, coupling=0.10,
        pupil_grid_x=pupil_x, pupil_grid_y=pupil_y,
    )

    # Static defocus (Noll j=4, which is n=2, m=0)
    # noll_to_zernike(4) returns (2, 0)
    mode_defocus = hp.zernike(2, 0, D=D)
    phase_1d = 1.0 * np.asarray(mode_defocus(gen.pupil_grid))
    phase_static = phase_1d.reshape(GS, GS)
    
    # Clean masked version for analysis
    phase_static_masked = phase_static.copy()
    phase_static_masked[~aperture_2d] = np.nan

    # Initial commands & loop variables
    dm_commands = np.zeros(dm.n_total)

    print("iteration | input_RMS | measured_coeff | dm_command_RMS | dm_correction_RMS | residual_RMS")
    print("-" * 95)

    for it in range(ITERATIONS):
        # 1. Apply DM
        dm_phase = dm.apply(dm_commands)
        atm_flat = np.nan_to_num(phase_static.ravel(), nan=0.0)
        corrected = atm_flat - dm_phase
        corrected_2d = corrected.reshape(GS, GS)
        corrected_2d_masked = corrected_2d.copy()
        corrected_2d_masked[~aperture_2d] = np.nan

        # Calculate metrics
        input_res = phase_static_masked[aperture_2d]
        input_rms = np.std(input_res - input_res.mean())
        
        dm_cmd_rms = np.std(dm_commands)
        dm_corr_res = dm_phase[aperture]
        dm_corr_rms = np.std(dm_corr_res - dm_corr_res.mean())
        
        residual_res = corrected[aperture]
        residual_rms = np.std(residual_res - residual_res.mean())

        # 2. SH-WFS measurement
        _, slopes = wfs.simulate_frame(corrected_2d_masked, noisy=False)

        # 3. Reconstruct
        coeffs = recon.reconstruct(slopes[:, interior])
        # Noll index 4 is the 4th coefficient (index 3 in 0-based indexing)
        measured_coeff = coeffs[3]

        # print status BEFORE we apply this iteration's update to dm_commands
        print(f"{it:9d} | {input_rms:9.4f} | {measured_coeff:14.4f} | {dm_cmd_rms:14.4f} | {dm_corr_rms:17.4f} | {residual_rms:12.4f}")

        # 4. Synthesise correction
        correction_phase = zd.reconstruct(coeffs)
        correction_flat = np.nan_to_num(correction_phase.ravel(), nan=0.0)

        # 5. Fit DM and integrate
        correction_commands = dm.fit_wavefront(correction_flat)
        dm_commands += GAIN * correction_commands

if __name__ == "__main__":
    main()
