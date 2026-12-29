"""
Closed-Loop Controller for Shack-Hartmann Adaptive Optics.

Consolidates the closed-loop AO controller logic into a single reusable,
physically validated component.
"""

import numpy as np

class ModalClosedLoopController:
    """
    Modal closed-loop Adaptive Optics controller.
    
    Implements:
      residual wavefront -> SH-WFS -> ModalReconstructor -> ZernikeDecomposer
      -> DeformableMirror -> integrator
    """
    
    def __init__(self, wfs, reconstructor, decomposer, dm, gain=0.5, interior_mask=None):
        """
        Parameters
        ----------
        wfs : SHWFSSimulator
            The Shack-Hartmann wavefront sensor simulator.
        reconstructor : ModalReconstructor
            Reconstructor to map slopes to Zernike coefficients.
        decomposer : ZernikeDecomposer
            Decomposer/synthesizer to map Zernike coefficients to phase.
        dm : DeformableMirror
            The deformable mirror model.
        gain : float
            Loop integrator gain.
        interior_mask : array-like of bool or int, optional
            Indices or boolean mask of interior subapertures to use for
            reconstruction. If None, all subapertures are used.
        """
        self.wfs = wfs
        self.recon = reconstructor
        self.zd = decomposer
        self.dm = dm
        self.gain = gain
        self.interior = interior_mask
        
        self.n_actuators = dm.n_total
        self.dm_commands = np.zeros(self.n_actuators)
        
        # Grid shape details
        self.grid_shape = self.wfs.aperture.grid.shape
        self.aperture_mask = np.asarray(self.wfs.aperture) > 0.5
        self.aperture_mask_2d = self.aperture_mask.reshape(self.grid_shape)

        # Pre-warm DM masked fit matrix so frame-0 latency is unaffected
        if hasattr(self.dm, '_get_masked_fit_matrix') and self.dm.influence_matrix is not None:
            self.dm._get_masked_fit_matrix(self.aperture_mask)
        
    def reset(self):
        """Reset the integrator state (DM commands to zero)."""
        self.dm_commands = np.zeros(self.n_actuators)
        
    def step(self, atmospheric_phase, noisy=True):
        """
        Execute one closed-loop step.
        
        Parameters
        ----------
        atmospheric_phase : array-like
            Ground-truth atmospheric phase screen on the pupil grid.
            Can be 1D or 2D.
        noisy : bool
            Whether to add photon and read noise to the WFS detector frame.
            
        Returns
        -------
        dict
            Telemetry dictionary containing:
            - 'image': WFS detector image
            - 'slopes': Measured raw slopes (2, N_sub)
            - 'coeffs': Reconstructed Zernike coefficients
            - 'dm_commands': Updated DM actuator commands
            - 'dm_phase': DM surface phase shape
            - 'residual_phase': Corrected residual phase shape (1D flat)
            - 'residual_rms': Residual wavefront RMS in radians (in-pupil)
            - 'strehl': Estimated Strehl ratio (via Maréchal approximation)
        """
        # 1. Apply current DM correction
        dm_phase = self.dm.apply(self.dm_commands)
        atm_flat = np.nan_to_num(atmospheric_phase.ravel(), nan=0.0)
        corrected = atm_flat - dm_phase
        
        # Reshape to 2D and mask outside circular pupil aperture
        corrected_2d = corrected.reshape(self.grid_shape)
        corrected_2d_masked = corrected_2d.copy()
        corrected_2d_masked[~self.aperture_mask_2d] = np.nan
        
        # 2. Propagate through WFS optics and estimate slopes
        image, slopes = self.wfs.simulate_frame(corrected_2d_masked, noisy=noisy)
        
        # 3. Reconstruct slopes to Zernike coefficients
        if self.interior is not None:
            slopes_in = slopes[:, self.interior]
        else:
            slopes_in = slopes
        coeffs = self.recon.reconstruct(slopes_in)
        
        # 4. Synthesise correction phase on pupil grid
        correction_phase = self.zd.reconstruct(coeffs)

        # 5. Fit DM to correction over illuminated pupil pixels and integrate
        correction_commands = self.dm.fit_wavefront(
            correction_phase.ravel(), mask=self.aperture_mask
        )
        self.dm_commands += self.gain * correction_commands
        
        # 6. Calculate performance metrics (within pupil aperture only)
        residual = corrected[self.aperture_mask]
        # Remove piston mode to isolate optical aberrations
        residual -= residual.mean()
        residual_rms = np.std(residual)
        
        # Maréchal approximation for Strehl ratio (valid for RMS < ~1.5-2 rad)
        strehl = np.exp(-residual_rms ** 2) if residual_rms < 2.0 else 0.0
        
        return {
            'image': image,
            'slopes': slopes,
            'coeffs': coeffs,
            'dm_commands': self.dm_commands.copy(),
            'dm_phase': dm_phase,
            'residual_phase': corrected,
            'residual_rms': residual_rms,
            'strehl': strehl
        }
