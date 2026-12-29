"""
Stage 10/11 -- Deformable Mirror Model + Closed-Loop Controller

Provides:

  DeformableMirror
  ----------------
  Gaussian influence-function model for a continuous-facesheet DM.
  Actuators sit on the Fried-geometry corners, matching the zonal
  reconstructor.  The influence matrix maps actuator commands -> phase
  on the pupil grid.

  ClosedLoopController
  --------------------
  Integrator-based closed-loop AO controller with optional GRU prediction
  and adaptive blend-weight control.  Each iteration:
    1. Measure (SH-WFS -> slopes)
    2. Reconstruct (slopes -> wavefront)
    3. Predict (GRU -> next-frame wavefront, optional)
    4. Blend (MLP computes alpha, blended = alpha*predicted + (1-alpha)*measured)
    5. Command (DM fits correction)
    6. Apply (subtract DM shape from atmospheric phase)
    7. Compute residual metrics (Strehl, RMS, etc.)
"""

import time
import numpy as np
from scipy.interpolate import griddata


class DeformableMirror:
    """
    Gaussian influence-function deformable mirror.

    Parameters
    ----------
    n_actuators : int
        Number of actuators along one edge (Fried geometry: N+1 for N lenslets).
    pupil_diameter : float
        Physical pupil diameter in metres.
    coupling : float
        Inter-actuator coupling coefficient (0.05 -- 0.15 typical).
    pupil_grid_x, pupil_grid_y : np.ndarray
        1-D coordinate arrays of the pupil grid where the DM phase
        will be evaluated (same grid as the phase screens).
    """

    def __init__(self, n_actuators, pupil_diameter, coupling=0.10,
                 pupil_grid_x=None, pupil_grid_y=None,
                 aperture_mask=None, rcond=1e-2):
        self.n_act = n_actuators
        self.pupil_diameter = pupil_diameter
        self.coupling = coupling
        self.aperture_mask = (
            np.asarray(aperture_mask, dtype=bool).ravel()
            if aperture_mask is not None else None
        )
        self.rcond = rcond
        self._fit_cache = {}
        self.pupil_x = None
        self.pupil_y = None

        # Actuator positions: uniform grid spanning the pupil.
        act_coords = np.linspace(
            -pupil_diameter / 2, pupil_diameter / 2, n_actuators
        )
        self.act_x, self.act_y = np.meshgrid(act_coords, act_coords)
        self.act_x = self.act_x.ravel()
        self.act_y = self.act_y.ravel()
        self.n_total = len(self.act_x)

        # Actuator pitch.
        self.pitch = pupil_diameter / (n_actuators - 1) if n_actuators > 1 else pupil_diameter

        # Gaussian width from coupling: IF(pitch) = coupling
        # exp(-ln(coupling) * (pitch/d)^2 / ln(coupling)) = coupling
        # => sigma^2 = -pitch^2 / (2 * ln(coupling))
        if coupling > 0 and coupling < 1:
            self.sigma2 = -self.pitch ** 2 / (2.0 * np.log(coupling))
        else:
            self.sigma2 = self.pitch ** 2

        # Build influence matrix if pupil grid is provided.
        self.influence_matrix = None
        if pupil_grid_x is not None and pupil_grid_y is not None:
            self._build_influence_matrix(
                np.asarray(pupil_grid_x).ravel(),
                np.asarray(pupil_grid_y).ravel(),
            )

    @staticmethod
    def _pinv_tall(matrix, rcond):
        """
        Fast SVD-equivalent pseudo-inverse for tall matrices (m >> n) via
        eigendecomposition of the small n x n Gram matrix M^T M.
        """
        m, n = matrix.shape
        if m <= 4 * n:
            return np.linalg.pinv(matrix, rcond=rcond)
        gram = matrix.T @ matrix
        eigvals, eigvecs = np.linalg.eigh(gram)
        cutoff = (rcond ** 2) * max(float(eigvals.max()), 0.0)
        inv_eigvals = np.where(eigvals > cutoff, 1.0 / np.maximum(eigvals, 1e-30), 0.0)
        return ((eigvecs * inv_eigvals) @ eigvecs.T) @ matrix.T

    def _build_influence_matrix(self, px, py):
        """
        Build the influence matrix M: (n_pixels, n_actuators).
        M[i, j] = Gaussian IF of actuator j evaluated at pixel i.
        """
        self.pupil_x = px
        self.pupil_y = py
        n_pix = len(px)
        M = np.zeros((n_pix, self.n_total))
        for j in range(self.n_total):
            dx = px - self.act_x[j]
            dy = py - self.act_y[j]
            r2 = dx ** 2 + dy ** 2
            M[:, j] = np.exp(-r2 / (2.0 * self.sigma2))
        self.influence_matrix = M
        self._fit_cache.clear()

        # Precompute pseudo-inverse for fitting.
        if self.aperture_mask is not None:
            self.fit_matrix = self._pinv_tall(
                M[self.aperture_mask, :], rcond=self.rcond
            )
        else:
            self.fit_matrix = self._pinv_tall(M, rcond=1e-15)

    def _get_masked_fit_matrix(self, mask):
        """Return a cached pseudo-inverse for the given boolean pixel mask."""
        if self.aperture_mask is not None and np.array_equal(mask, self.aperture_mask):
            return self.fit_matrix
        key = mask.tobytes()
        fit_mat = self._fit_cache.get(key)
        if fit_mat is None:
            fit_mat = self._pinv_tall(
                self.influence_matrix[mask, :], rcond=self.rcond
            )
            self._fit_cache[key] = fit_mat
        return fit_mat

    def apply(self, commands):
        """
        Compute the DM surface from actuator commands.

        Parameters
        ----------
        commands : np.ndarray, shape (n_total,) or (n_act, n_act)

        Returns
        -------
        dm_phase : np.ndarray, shape (n_pixels,)
            DM phase contribution on the pupil grid (radians).
        """
        c = np.asarray(commands).ravel()
        assert len(c) == self.n_total
        return self.influence_matrix @ c

    def fit_wavefront(self, target_phase, mask=None):
        """
        Find actuator commands that best fit a target wavefront.

        Parameters
        ----------
        target_phase : np.ndarray, shape (n_pixels,)
            Target phase on the pupil grid (radians). NaNs are ignored.
        mask : np.ndarray of bool, optional
            Boolean mask of pixels to include in the least-squares fit.
            Defaults to ``self.aperture_mask`` if set.

        Returns
        -------
        commands : np.ndarray, shape (n_total,)
        """
        target = np.asarray(target_phase).ravel()
        active_mask = self.aperture_mask if mask is None else np.asarray(mask, dtype=bool).ravel()

        if active_mask is not None:
            if np.isnan(target[active_mask]).any():
                active_mask = active_mask & np.isfinite(target)
            return self._get_masked_fit_matrix(active_mask) @ target[active_mask]

        if np.isnan(target).any():
            finite_mask = np.isfinite(target)
            return self._get_masked_fit_matrix(finite_mask) @ target[finite_mask]

        return self.fit_matrix @ target


class ClosedLoopController:
    """
    Integrator-based closed-loop AO controller.

    Parameters
    ----------
    wfs : SHWFSSimulator
        Shack-Hartmann wavefront sensor.
    reconstructor : ZonalReconstructor
        Zonal wavefront reconstructor.
    dm : DeformableMirror
        Deformable mirror model.
    decomposer : ZernikeDecomposer
        Zernike decomposer (for metrics).
    gain : float
        Integrator gain (0 < g <= 1).
    predictor : object or None
        Temporal wavefront predictor (must have .predict_next()).
    blend_controller : object or None
        Blend-weight controller (must have .compute_alpha()).
    seeing_estimator : object or None
        Seeing estimator for r0/tau0 (must have .estimate_r0/tau0()).
    """

    def __init__(self, wfs, reconstructor, dm, decomposer=None,
                 gain=0.5, predictor=None, blend_controller=None,
                 seeing_estimator=None, interior_mask=None):
        self.wfs = wfs
        self.recon = reconstructor
        self.dm = dm
        self.decomposer = decomposer
        self.gain = gain
        self.predictor = predictor
        self.blend_ctrl = blend_controller
        self.seeing_est = seeing_estimator
        self.interior = interior_mask

        # Persistent DM command accumulator.
        self.dm_commands = np.zeros(dm.n_total)

        # Metrics history.
        self.history = {
            'residual_rms': [],
            'strehl': [],
            'alpha': [],
            'latency_ms': [],
            'r0_est': [],
            'tau0_est': [],
        }
        # Recent Zernike coefficients for prediction.
        self._coeff_buffer = []
        self._pred_errors = []
        self._last_prediction = None

    def _reconstruct_to_pupil(self, slopes, aperture):
        """
        Reconstruct WFS slopes onto the pupil grid.

        Supports both ModalReconstructor (with decomposer) and
        ZonalReconstructor (interpolated from Fried nodes to pupil pixels).
        """
        slopes_sel = slopes[:, self.interior] if self.interior is not None else slopes

        if hasattr(self.recon, 'interaction_matrix'):
            coeffs = self.recon.reconstruct(slopes_sel)
            if self.decomposer is None:
                raise ValueError("ZernikeDecomposer required when using ModalReconstructor")
            recon_2d = self.decomposer.reconstruct(coeffs)
            return recon_2d.ravel(), coeffs

        # ZonalReconstructor path: map (N+1)x(N+1) Fried corner nodes onto pupil grid.
        recon_nodes = self.recon.reconstruct(slopes_sel)
        valid = np.isfinite(recon_nodes)
        M = self.recon.N + 1
        half_d = self.recon.pupil_diameter / 2.0
        coords_1d = np.linspace(-half_d, half_d, M)
        nx, ny = np.meshgrid(coords_1d, coords_1d)
        pts = np.column_stack([nx.ravel()[valid], ny.ravel()[valid]])
        vals = recon_nodes[valid]

        px = self.dm.pupil_x if self.dm.pupil_x is not None else np.asarray(self.wfs.pupil_grid.x).ravel()
        py = self.dm.pupil_y if self.dm.pupil_y is not None else np.asarray(self.wfs.pupil_grid.y).ravel()
        target_pts = np.column_stack([px[aperture], py[aperture]])

        interp_lin = griddata(pts, vals, target_pts, method='linear')
        missing = np.isnan(interp_lin)
        if np.any(missing):
            interp_nn = griddata(pts, vals, target_pts[missing], method='nearest')
            interp_lin[missing] = interp_nn

        recon_flat = np.full(len(aperture), np.nan)
        recon_flat[aperture] = interp_lin
        return recon_flat, None

    def step(self, atmospheric_phase, noisy=True):
        """
        Execute one closed-loop iteration.

        Parameters
        ----------
        atmospheric_phase : np.ndarray, shape (grid_size, grid_size)
            Current atmospheric phase screen (radians).
        noisy : bool
            Whether to add detector noise.

        Returns
        -------
        residual_phase : np.ndarray, shape (n_pixels,)
            Phase after DM correction (on pupil grid).
        metrics : dict
            Per-frame metrics (residual_rms, strehl, alpha, latency_ms).
        """
        t0 = time.perf_counter()

        # --- 1. Apply current DM correction ---
        dm_phase = self.dm.apply(self.dm_commands)
        atm_arr = np.asarray(atmospheric_phase)
        grid_shape = self.wfs.aperture.grid.shape
        atm_flat = np.nan_to_num(atm_arr.ravel(), nan=0.0)
        aperture = np.asarray(self.wfs.aperture) > 0.5
        corrected_phase = atm_flat - dm_phase

        # Create corrected phase screen for WFS.
        corrected_2d = corrected_phase.reshape(grid_shape).copy()
        mask_2d = aperture.reshape(grid_shape)
        corrected_2d[~mask_2d] = np.nan

        # --- 2. Measure ---
        _, slopes = self.wfs.simulate_frame(corrected_2d, noisy=noisy)

        # --- 3. Reconstruct from WFS slopes ---
        recon_flat, modal_coeffs = self._reconstruct_to_pupil(slopes, aperture)

        # --- 4. Optional: Zernike decomposition + prediction ---
        alpha = 0.0  # Default: no prediction.
        measured_coeffs = modal_coeffs
        predicted_coeffs = None

        if self.decomposer is not None:
            if measured_coeffs is None:
                measured_coeffs = self.decomposer.decompose(recon_flat)
            self._coeff_buffer.append(measured_coeffs.copy())

            if self.predictor is not None:
                predicted_coeffs = self.predictor.predict_next(measured_coeffs)

                # Compute prediction error.
                if len(self._coeff_buffer) >= 2 and self._last_prediction is not None:
                    pred_err = measured_coeffs - self._last_prediction
                    self._pred_errors.append(np.sqrt(np.mean(pred_err ** 2)))

                # Store current prediction for the next step comparison
                self._last_prediction = predicted_coeffs

                if self.blend_ctrl is not None and predicted_coeffs is not None:
                    pred_err_rms = np.std(self._pred_errors[-10:]) if self._pred_errors else 0.1
                    coeff_var = np.var(measured_coeffs)
                    snr_mean = np.mean(self.wfs.last_snr)
                    fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
                    
                    if self.seeing_est is not None and len(self._coeff_buffer) >= 20:
                        tau0_est, _ = self.seeing_est.estimate_tau0(np.array(self._coeff_buffer))
                        r0_est, _ = self.seeing_est.estimate_r0(np.array(self._coeff_buffer))
                    else:
                        tau0_est = 0.005  # placeholder
                        r0_est = 0.0015
                    
                    alpha = self.blend_ctrl.compute_alpha(
                        tau0_est, pred_err_rms, coeff_var, snr_mean, fps
                    )
                else:
                    tau0_est = 0.005
                    r0_est = 0.0015
            else:
                tau0_est = 0.005
                r0_est = 0.0015
        else:
            tau0_est = 0.005
            r0_est = 0.0015

        # --- 5. Blend (if prediction available) ---
        if predicted_coeffs is not None and alpha > 0:
            blended = alpha * predicted_coeffs + (1 - alpha) * measured_coeffs
            # Convert blended Zernike coefficients to phase on pupil grid.
            blended_phase = self.decomposer.reconstruct(blended)
            target_flat = blended_phase.ravel()
        else:
            target_flat = recon_flat

        # --- 6. Update DM commands (integrator) ---
        correction_commands = self.dm.fit_wavefront(target_flat, mask=aperture)
        self.dm_commands += self.gain * correction_commands

        # --- 7. Compute residual metrics ---
        residual = corrected_phase[aperture]
        residual -= residual.mean()
        rms = np.std(residual)
        # Marechal approximation for Strehl.
        strehl = np.exp(-rms ** 2) if rms < 2.0 else 0.0

        latency = (time.perf_counter() - t0) * 1000  # ms

        metrics = {
            'residual_rms': rms,
            'strehl': strehl,
            'alpha': alpha,
            'latency_ms': latency,
            'r0_est': r0_est,
            'tau0_est': tau0_est,
        }
        for k, v in metrics.items():
            self.history[k].append(v)

        return corrected_phase, metrics

    def reset(self):
        """Reset DM commands and history for a fresh run."""
        self.dm_commands = np.zeros(self.dm.n_total)
        for k in self.history:
            self.history[k] = []
        self._coeff_buffer = []
        self._pred_errors = []
        self._last_prediction = None
        if hasattr(self.predictor, 'reset_state'):
            self.predictor.reset_state()


if __name__ == "__main__":
    print("=== Deformable Mirror self-test ===")

    D = 0.01
    N_act = 17  # N+1 for 16 lenslets

    # Dummy pupil grid.
    n_pix = 128
    coords = np.linspace(-D / 2, D / 2, n_pix)
    px, py = np.meshgrid(coords, coords)
    px, py = px.ravel(), py.ravel()

    dm = DeformableMirror(N_act, D, coupling=0.10,
                           pupil_grid_x=px, pupil_grid_y=py)
    print(f"  Actuators: {dm.n_total} ({N_act}x{N_act})")
    print(f"  Pitch: {dm.pitch*1e3:.3f} mm")
    print(f"  Sigma: {np.sqrt(dm.sigma2)*1e3:.3f} mm")
    print(f"  Influence matrix: {dm.influence_matrix.shape}")
    print(f"  Fit matrix: {dm.fit_matrix.shape}")

    # Test: apply unit command to center actuator.
    commands = np.zeros(dm.n_total)
    center = dm.n_total // 2
    commands[center] = 1.0
    phase = dm.apply(commands).reshape(n_pix, n_pix)
    print(f"  Center poke: peak = {phase.max():.4f}, "
          f"neighbour = {phase[n_pix//2, n_pix//2 + n_pix//(N_act-1)]:.4f}")

    # Test: fit a defocus wavefront.
    r2 = (px ** 2 + py ** 2) / (D / 2) ** 2
    target = 2.0 * (2 * r2 - 1)  # defocus-ish
    cmds = dm.fit_wavefront(target)
    fitted = dm.apply(cmds)
    residual = target - fitted
    print(f"  Defocus fit: input RMS={np.std(target):.3f}, "
          f"residual RMS={np.std(residual):.4f}")

    print("\nDone.")
