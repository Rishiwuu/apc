"""
Stage 4 — Zonal Wavefront Reconstruction + Zernike Decomposition

Provides two complementary reconstruction tools:

  ZonalReconstructor
  ------------------
  Fried-geometry least-squares zonal reconstructor.  Builds the slope-to-phase
  geometry matrix A for a square grid of lenslets, precomputes its Moore–Penrose
  pseudo-inverse A†, and reconstructs the wavefront as a single matrix–vector
  multiply: φ = A† · s.

  The Fried model places phase nodes at the *corners* of each lenslet, giving
  an (N+1)×(N+1) grid of unknown phase values for N×N subapertures.  Each
  x-slope constrains the average of two horizontal first-differences, and each
  y-slope constrains the average of two vertical first-differences.

  ZernikeDecomposer
  -----------------
  Projects a reconstructed (or ground-truth) phase map onto the first K
  Noll-ordered Zernike modes.  The decomposition is a least-squares fit on
  the illuminated pupil pixels.  Also provides the inverse (synthesis from
  coefficients).

References
----------
  - R. J. Noll, "Zernike polynomials and atmospheric turbulence," JOSA 66 (1976)
  - D. L. Fried, "Least-square fitting a wave-front distortion estimate …",
    JOSA 67 (1977)
"""

import _hcipy_compat
import numpy as np
import hcipy as hp



# ═══════════════════════════════════════════════════════════════════════
#  Fried Zonal Reconstructor
# ═══════════════════════════════════════════════════════════════════════

class ZonalReconstructor:
    """
    Fried-geometry zonal wavefront reconstructor.

    Parameters
    ----------
    num_lenslets : int
        Number of lenslets across the pupil diameter.
    pupil_diameter : float
        Physical diameter of the pupil (metres).
    subaperture_mask : np.ndarray of bool, shape (num_lenslets, num_lenslets)
        True for illuminated subapertures.  If None, a default circular
        mask is generated.
    f_lenslet : float
        Lenslet focal length in metres (for converting centroid displacement
        to wavefront slope).
    wavelength : float
        Reference wavelength in metres (for displacement → slope conversion).
    """

    def __init__(self, num_lenslets, pupil_diameter, subaperture_mask=None,
                 f_lenslet=None, wavelength=500e-9, centroid_gain=1.0):
        self.N = num_lenslets
        self.pupil_diameter = pupil_diameter
        self.d = pupil_diameter / num_lenslets     # lenslet pitch
        self.wavelength = wavelength
        self.f_lenslet = f_lenslet                  # may be None
        self.centroid_gain = centroid_gain

        # ── Subaperture mask ──────────────────────────────────────────
        if subaperture_mask is not None:
            self.sa_mask = np.asarray(subaperture_mask, dtype=bool)
        else:
            self.sa_mask = self._default_circular_mask()
        assert self.sa_mask.shape == (self.N, self.N)

        # ── Phase-node grid (Fried corners) ───────────────────────────
        # For N×N subapertures, phase nodes sit on an (N+1)×(N+1) grid.
        # Determine which nodes are "active" (adjacent to ≥1 illuminated
        # subaperture).
        M = self.N + 1
        self.node_mask = np.zeros((M, M), dtype=bool)
        for iy in range(self.N):
            for ix in range(self.N):
                if self.sa_mask[iy, ix]:
                    self.node_mask[iy:iy+2, ix:ix+2] = True

        # Flat indices of active nodes.
        self.active_nodes = np.flatnonzero(self.node_mask.ravel())
        self.n_nodes = len(self.active_nodes)

        # Flat indices of active subapertures.
        self.active_subs = np.flatnonzero(self.sa_mask.ravel())
        self.n_subs = len(self.active_subs)

        # ── Build geometry matrix A ───────────────────────────────────
        self._build_geometry_matrix()

        # ── Precompute pseudo-inverse ─────────────────────────────────
        self._compute_pseudo_inverse()

    # ── Internal construction ─────────────────────────────────────────

    def _default_circular_mask(self):
        """Generate a circular subaperture mask for N×N lenslets."""
        iy, ix = np.mgrid[:self.N, :self.N]
        cx = (self.N - 1) / 2.0
        cy = (self.N - 1) / 2.0
        r = np.sqrt((ix - cx) ** 2 + (iy - cy) ** 2)
        return r < (self.N / 2.0 - 0.5)

    def _build_geometry_matrix(self):
        """
        Build the Fried geometry matrix A of shape (2·n_subs, n_nodes).

        For each illuminated subaperture at grid position (iy, ix), the
        x-slope row is:

            s_x = 0.5 * [ (φ[iy, ix+1] - φ[iy, ix])
                         + (φ[iy+1, ix+1] - φ[iy+1, ix]) ] / d

        and the y-slope row is analogous along the y direction.  We store
        slope rows as [x-slopes; y-slopes] (stacked vertically).
        """
        M = self.N + 1
        # Map from (full) node flat-index → column in the (compressed) A.
        node_col = np.full(M * M, -1, dtype=int)
        node_col[self.active_nodes] = np.arange(self.n_nodes)

        A = np.zeros((2 * self.n_subs, self.n_nodes))
        half_inv_d = 0.5 / self.d

        for k, sa_flat in enumerate(self.active_subs):
            iy, ix = divmod(sa_flat, self.N)

            # x-slope row (index k).
            # φ nodes: (iy, ix), (iy, ix+1), (iy+1, ix), (iy+1, ix+1)
            c_bl = node_col[iy       * M + ix]
            c_br = node_col[iy       * M + ix + 1]
            c_tl = node_col[(iy + 1) * M + ix]
            c_tr = node_col[(iy + 1) * M + ix + 1]

            A[k, c_br] += half_inv_d
            A[k, c_bl] -= half_inv_d
            A[k, c_tr] += half_inv_d
            A[k, c_tl] -= half_inv_d

            # y-slope row (index k + n_subs).
            A[self.n_subs + k, c_tl] += half_inv_d
            A[self.n_subs + k, c_bl] -= half_inv_d
            A[self.n_subs + k, c_tr] += half_inv_d
            A[self.n_subs + k, c_br] -= half_inv_d

        self.geometry_matrix = A

    def _compute_pseudo_inverse(self):
        """SVD-based pseudo-inverse, removing the piston (null-space) mode."""
        U, s, Vt = np.linalg.svd(self.geometry_matrix, full_matrices=False)
        # The smallest singular value corresponds to piston — zero it out.
        threshold = s.max() * 1e-10
        s_inv = np.where(s > threshold, 1.0 / s, 0.0)
        self.reconstruction_matrix = (Vt.T * s_inv[np.newaxis, :]) @ U.T

    # ── Public API ────────────────────────────────────────────────────

    def slopes_to_wavefront_slopes(self, centroid_displacements):
        """
        Convert centroid displacements (focal-plane metres) to wavefront
        slopes (radians), if f_lenslet and wavelength are known.

        Parameters
        ----------
        centroid_displacements : np.ndarray, shape (2, n_subs)
            Centroid displacements from the SH-WFS.

        Returns
        -------
        slopes_rad : np.ndarray, shape (2*n_subs,)
            [sx_0 … sx_{n-1}, sy_0 … sy_{n-1}] in rad/m units that the
            geometry matrix expects.
        """
        if self.f_lenslet is None:
            raise ValueError("f_lenslet not set — cannot convert displacements")
        scale = (2 * np.pi) / (self.centroid_gain * self.f_lenslet * self.wavelength)
        sx = centroid_displacements[0] * scale
        sy = centroid_displacements[1] * scale
        return np.concatenate([sx, sy])

    def reconstruct(self, slopes):
        """
        Reconstruct the wavefront from slope measurements.

        Parameters
        ----------
        slopes : np.ndarray
            Either shape (2, n_subs) of centroid displacements (if
            f_lenslet is set, they are auto-converted) or shape
            (2*n_subs,) of wavefront slopes in rad/m.

        Returns
        -------
        phase : np.ndarray, shape ((N+1)*(N+1),)
            Reconstructed phase at Fried corner nodes, in radians.
            Inactive nodes are NaN.
        """
        if slopes.ndim == 2 and slopes.shape[0] == 2:
            s = self.slopes_to_wavefront_slopes(slopes)
        else:
            s = slopes.ravel()

        assert s.shape == (2 * self.n_subs,), \
            f"Expected slopes of length {2*self.n_subs}, got {s.shape}"

        phase_active = self.reconstruction_matrix @ s
        # Remove mean (piston).
        phase_active -= phase_active.mean()

        M = self.N + 1
        phase_full = np.full(M * M, np.nan)
        phase_full[self.active_nodes] = phase_active
        return phase_full

    def reconstruct_2d(self, slopes):
        """Like reconstruct(), but reshaped to ((N+1), (N+1))."""
        return self.reconstruct(slopes).reshape(self.N + 1, self.N + 1)


# ===================================================================
#  Modal (Zernike) Reconstructor
# ===================================================================

class ModalReconstructor:
    """
    Zernike-mode slope-to-coefficient reconstructor.

    Maps SH-WFS slopes (centroid displacements) directly to Zernike
    coefficients by building the interaction matrix B from the analytic
    gradients of Zernike polynomials evaluated at each subaperture centre.

    This approach:
    - Works with any arbitrary set of subaperture positions.
    - Does NOT require mapping subapertures to a regular grid.
    - Naturally handles partially-illuminated edge subapertures (just
      exclude them from the subaperture position list).

    Parameters
    ----------
    subaperture_x, subaperture_y : np.ndarray, shape (n_sub,)
        Physical positions of subaperture centres (metres).
    pupil_diameter : float
        Physical pupil diameter in metres.
    num_modes : int
        Number of Zernike modes to reconstruct (Noll j = 1..num_modes).
    f_lenslet : float
        Lenslet focal length in metres (for centroid-to-slope conversion).
    wavelength : float
        Reference wavelength in metres.
    """

    def __init__(self, subaperture_x, subaperture_y, pupil_diameter,
                 num_modes=20, f_lenslet=None, wavelength=500e-9,
                 centroid_gain=1.0):
        self.n_sub = len(subaperture_x)
        self.pupil_diameter = pupil_diameter
        self.num_modes = num_modes
        self.f_lenslet = f_lenslet
        self.wavelength = wavelength
        self.centroid_gain = centroid_gain
        self.sa_x = np.asarray(subaperture_x)
        self.sa_y = np.asarray(subaperture_y)

        # Build the interaction matrix B: (2*n_sub, num_modes).
        # B maps Zernike coefficients -> expected slopes:
        #   s = B @ c
        # where s = [sx_0..sx_{n-1}, sy_0..sy_{n-1}] and c = [a_1..a_K].
        #
        # Each column j of B contains the x- and y-derivatives of Z_j
        # evaluated at the subaperture centres.
        #
        # We compute the derivatives numerically using a small perturbation
        # on a fine grid centred at each subaperture.
        self._build_interaction_matrix()

        # Reconstruction matrix: R = B^+ (pseudo-inverse of B).
        # c_estimated = R @ s_measured
        self.reconstruction_matrix = np.linalg.pinv(self.interaction_matrix)

    def _build_interaction_matrix(self):
        """
        Build the Zernike-derivative interaction matrix by numerical
        differentiation of Zernike polynomials at subaperture centres.
        """
        D = self.pupil_diameter
        n = self.n_sub
        K = self.num_modes

        # Normalised subaperture positions.
        rho = 2.0 * np.sqrt(self.sa_x ** 2 + self.sa_y ** 2) / D
        theta = np.arctan2(self.sa_y, self.sa_x)

        # Small perturbation for numerical derivatives (in metres).
        eps = D / 10000.0

        B = np.zeros((2 * n, K))

        # Create a minimal grid for evaluating Zernike derivatives via central
        # differences: (x+eps, y), (x-eps, y), (x, y+eps), (x, y-eps).
        # Using symmetric perturbations avoids evaluating at exact r=0 where
        # HCIPy radial recurrence divides by zero.
        all_x = np.concatenate([self.sa_x + eps, self.sa_x - eps, self.sa_x, self.sa_x])
        all_y = np.concatenate([self.sa_y, self.sa_y, self.sa_y + eps, self.sa_y - eps])
        eval_grid = hp.CartesianGrid(hp.UnstructuredCoords([all_x, all_y]))

        for j in range(K):
            noll_j = j + 1  # Noll index (1-based)
            # HCIPy zernike: noll_to_zernike returns (n, m)
            n_rad, m_az = hp.noll_to_zernike(noll_j)
            zfunc = hp.zernike(n_rad, m_az, D=D)
            vals = np.asarray(zfunc(eval_grid))

            z_px = vals[:n]         # Z at (x+eps, y)
            z_mx = vals[n:2*n]      # Z at (x-eps, y)
            z_py = vals[2*n:3*n]    # Z at (x, y+eps)
            z_my = vals[3*n:]       # Z at (x, y-eps)

            dz_dx = (z_px - z_mx) / (2.0 * eps)   # dZ/dx in rad/m
            dz_dy = (z_py - z_my) / (2.0 * eps)   # dZ/dy in rad/m

            B[:n, j] = dz_dx
            B[n:, j] = dz_dy

        self.interaction_matrix = B

    def reconstruct(self, slopes):
        """
        Reconstruct Zernike coefficients from slope measurements.

        Parameters
        ----------
        slopes : np.ndarray, shape (2, n_sub)
            Centroid displacements (focal-plane metres) from the SH-WFS.

        Returns
        -------
        coefficients : np.ndarray, shape (num_modes,)
            Estimated Zernike coefficients (radians).
        """
        if slopes.ndim == 2 and slopes.shape[0] == 2:
            # Convert centroid displacements to wavefront slopes.
            if self.f_lenslet is not None:
                scale = (2 * np.pi) / (self.centroid_gain * self.f_lenslet * self.wavelength)
            else:
                scale = 1.0
            s = np.concatenate([slopes[0] * scale, slopes[1] * scale])
        else:
            s = slopes.ravel()

        return self.reconstruction_matrix @ s


# ===================================================================
#  Zernike Decomposer
# ===================================================================


class ZernikeDecomposer:
    """
    Project a wavefront onto Noll-ordered Zernike modes.

    Parameters
    ----------
    pupil_grid : hcipy.Grid
        The pupil-plane grid on which wavefronts are defined.
    pupil_diameter : float
        Physical pupil diameter in metres.
    num_modes : int
        Number of Zernike modes (starting from Noll j=1 piston).
    """

    def __init__(self, pupil_grid, pupil_diameter, num_modes=20):
        self.pupil_grid = pupil_grid
        self.pupil_diameter = pupil_diameter
        self.num_modes = num_modes

        # Circular aperture mask (flat, boolean).
        aperture = hp.make_circular_aperture(pupil_diameter)(pupil_grid)
        self.mask = np.asarray(aperture) > 0.5
        n_pix = self.mask.sum()

        # Build the Zernike basis matrix Z: (n_pixels_in_aperture, num_modes).
        # Each column is a Zernike mode evaluated on the aperture pixels.
        self.basis = hp.make_zernike_basis(num_modes, pupil_diameter, pupil_grid,
                                           starting_mode=1)
        Z_full = self.basis.transformation_matrix   # (n_grid, num_modes)
        self.Z = np.asarray(Z_full)[self.mask, :]   # (n_pix, num_modes)

        # Precompute the pseudo-inverse for decomposition:
        # coefficients = Z† · φ  (least-squares fit).
        self.Z_pinv = np.linalg.pinv(self.Z)         # (num_modes, n_pix)

        # Grid size (for reshaping convenience).
        grid_size = int(np.sqrt(len(self.mask)))
        self.grid_size = grid_size

    # ── Mode names ────────────────────────────────────────────────────

    NOLL_NAMES = {
        1: "Piston", 2: "Tip", 3: "Tilt", 4: "Defocus",
        5: "Oblique astig.", 6: "Vertical astig.",
        7: "Vertical coma", 8: "Horizontal coma",
        9: "Oblique trefoil", 10: "Vertical trefoil",
        11: "Spherical", 12: "2nd astig. (v)", 13: "2nd astig. (o)",
        14: "Quadrafoil (v)", 15: "Quadrafoil (o)",
        16: "2nd coma (v)", 17: "2nd coma (h)",
        18: "2nd trefoil (v)", 19: "2nd trefoil (o)",
        20: "Pentafoil (v)",
    }

    def mode_name(self, j):
        """Human-readable name for Noll index j."""
        return self.NOLL_NAMES.get(j, f"Z{j}")

    # ── Public API ────────────────────────────────────────────────────

    def decompose(self, phase):
        """
        Decompose a phase map into Zernike coefficients.

        Parameters
        ----------
        phase : np.ndarray
            Either a 2-D array of shape (grid_size, grid_size) or a 1-D
            array on the pupil grid.  NaN outside the aperture is fine.

        Returns
        -------
        coefficients : np.ndarray, shape (num_modes,)
            Zernike coefficients in Noll order (j = 1 … num_modes).
        """
        phi = np.asarray(phase).ravel()
        phi_masked = np.nan_to_num(phi[self.mask], nan=0.0)
        return self.Z_pinv @ phi_masked

    def reconstruct(self, coefficients):
        """
        Synthesise a phase map from Zernike coefficients.

        Parameters
        ----------
        coefficients : np.ndarray, shape (num_modes,)

        Returns
        -------
        phase : np.ndarray, shape (grid_size, grid_size)
            Phase in radians.  NaN outside the aperture.
        """
        phi_masked = self.Z @ np.asarray(coefficients)
        phi = np.full(len(self.mask), np.nan)
        phi[self.mask] = phi_masked
        return phi.reshape(self.grid_size, self.grid_size)


# ═══════════════════════════════════════════════════════════════════════
#  Quick self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import time, sys
    sys.path.insert(0, ".")
    from turbulence import TurbulenceGenerator
    from shwfs_sim import SHWFSSimulator

    # ── Setup ─────────────────────────────────────────────────────────
    D = 0.01
    N = 16
    GS = 1024
    WL = 500e-9

    gen = TurbulenceGenerator(pupil_diameter=D, grid_size=GS, r0=0.0015,
                               wind_speed=0.5, seed=42)

    print("Initialising SH-WFS …")
    t0 = time.perf_counter()
    wfs = SHWFSSimulator(gen.pupil_grid, pupil_diameter=D, num_lenslets=N,
                          f_number=20, wavelength=WL, flux_scale=1e9, seed=7)
    print(f"  SH-WFS ready ({time.perf_counter()-t0:.1f} s)")

    # ── Subaperture mask (from SH-WFS illumination) ──────────────────
    sa_idx = wfs.estimator.estimation_subapertures
    mla_x = np.asarray(wfs.mla_grid.x).ravel()
    mla_y = np.asarray(wfs.mla_grid.y).ravel()
    sa_mask = np.zeros((N, N), dtype=bool)
    half_d = (D / N) / 2.0
    for idx in sa_idx:
        cx, cy = mla_x[idx], mla_y[idx]
        # Map physical coordinate to grid index.
        ix = int(np.round((cx + D/2 - half_d) / (D/N)))
        iy = int(np.round((cy + D/2 - half_d) / (D/N)))
        if 0 <= ix < N and 0 <= iy < N:
            sa_mask[iy, ix] = True

    print(f"  Subaperture mask: {sa_mask.sum()} of {N*N} illuminated")

    # ── Reconstructor ─────────────────────────────────────────────────
    print("Building zonal reconstructor …")
    recon = ZonalReconstructor(N, D, subaperture_mask=sa_mask,
                                f_lenslet=wfs.f_lenslet, wavelength=WL)
    print(f"  Active nodes: {recon.n_nodes}")
    print(f"  Geometry matrix: {recon.geometry_matrix.shape}")
    print(f"  Reconstruction matrix: {recon.reconstruction_matrix.shape}")

    # ── Zernike decomposer ────────────────────────────────────────────
    print("Building Zernike decomposer …")
    zd = ZernikeDecomposer(gen.pupil_grid, D, num_modes=20)
    print(f"  Basis matrix: {zd.Z.shape}")

    # ── Round-trip test: inject Z4 (defocus), reconstruct, decompose ──
    print("\nRound-trip test: inject Z4 (defocus), amplitude = 2.0 rad …")
    mode = hp.zernike(2, 0, D=D)
    phase_gt = 2.0 * np.asarray(mode(gen.pupil_grid)).reshape(GS, GS)
    mask_2d = np.asarray(wfs.aperture).reshape(GS, GS) > 0.5
    phase_gt[~mask_2d] = np.nan

    t0 = time.perf_counter()
    _, slopes = wfs.simulate_frame(phase_gt, noisy=False)
    phase_recon = recon.reconstruct_2d(slopes)
    print(f"  Reconstruct: {time.perf_counter()-t0:.1f} s")

    # Zernike decomposition of ground truth vs reconstructed.
    coeffs_gt = zd.decompose(phase_gt)
    coeffs_recon = zd.decompose(
        zd.reconstruct(zd.decompose(phase_gt))  # round-trip through Zernike
    )
    print(f"  Ground-truth Z4 coefficient : {coeffs_gt[3]:.4f}")
    print(f"  Round-trip Zernike Z4 coeff : {coeffs_recon[3]:.4f}")
    print(f"  Other modes (should be ~0)  : max|aⱼ| = "
          f"{max(abs(coeffs_gt[i]) for i in range(20) if i != 3):.4f}")
    print("\n  Done.")
