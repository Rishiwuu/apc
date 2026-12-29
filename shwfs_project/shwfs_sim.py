"""
Stage 2 — Shack-Hartmann Sensor Simulation

Wraps HCIPy's built-in Shack-Hartmann optics to turn a ground-truth phase
screen (from Stage 1) into:
  - a realistic detector image (lenslet spot pattern)
  - measured slopes (centroid displacement from reference, per subaperture)

Day 2 update: replaced HCIPy's full-subaperture CoG estimator with
thresholded center-of-gravity (TCoG) centroiding to fix the low-SNR noise
issue visible in the Day 1 proof-of-concept.  HCIPy's optics (wave
propagation through the microlens array, Fried-geometry lenslet grid) are
still used — only the centroid extraction step is replaced.
"""

import warnings
import _hcipy_compat
import numpy as np
import hcipy as hp



class SHWFSSimulator:
    """
    Shack-Hartmann Wavefront Sensor simulator.

    Uses HCIPy for wave-optical propagation through the microlens array,
    then applies thresholded center-of-gravity (TCoG) centroiding for
    robust slope extraction even at moderate SNR.

    Parameters
    ----------
    pupil_grid : hcipy.Grid
        Must match the grid used by the TurbulenceGenerator (Stage 1).
    pupil_diameter : float
        Pupil diameter in meters (must match Stage 1).
    num_lenslets : int
        Number of lenslets across the pupil diameter (Fried geometry: the
        DM actuator grid will sit at the corners of this same lenslet grid).
    f_number : float
        f-number of each lenslet (focal_length = f_number * lenslet_diameter).
    wavelength : float
        Wavelength in meters (should match Stage 1's reference wavelength).
    read_noise_e : float
        Detector read noise in electrons (per pixel), added for realism.
    photon_noise : bool
        If True, apply Poisson (shot) noise to the detector image.
    flux_scale : float
        Overall brightness scale — tune so spots have a believable peak
        count for the read_noise level chosen (higher = better SNR).
    centroid_method : str
        'tcog' (thresholded CoG, recommended) or 'hcipy' (original
        full-subaperture estimator, kept for comparison).
    threshold_frac : float
        For TCoG: fraction of per-subaperture peak intensity used as the
        noise threshold (default 0.2 — pixels below 20 % of peak are
        excluded from the CoG computation).
    seed : int or None
        RNG seed for reproducibility.
    """

    def __init__(self, pupil_grid, pupil_diameter=1.0, num_lenslets=16,
                 f_number=20, wavelength=500e-9, read_noise_e=2.0,
                 photon_noise=True, flux_scale=1e8,
                 centroid_method='tcog', threshold_frac=0.2,
                 calibrate_gain=True, seed=None):
        self.pupil_grid = pupil_grid
        self.pupil_diameter = pupil_diameter
        self.num_lenslets = num_lenslets
        self.f_number = f_number
        self.wavelength = wavelength
        self.read_noise_e = read_noise_e
        self.photon_noise = photon_noise
        self.flux_scale = flux_scale
        self.centroid_method = centroid_method
        self.threshold_frac = threshold_frac
        self.calibrate_gain = calibrate_gain
        self.rng = np.random.default_rng(seed)

        # Check microlens array Nyquist sampling: lenslet edge phase step
        # exceeds pi when pixel_scale >= wavelength * f_number.
        pixel_scale = float(pupil_grid.delta[0])
        nyquist_limit = wavelength * f_number
        if pixel_scale >= nyquist_limit:
            warnings.warn(
                f"Pupil grid pixel scale ({pixel_scale*1e6:.2f} um) >= "
                f"microlens Nyquist limit ({nyquist_limit*1e6:.2f} um = "
                f"wavelength * f_number). Microlens phase will alias and "
                f"slopes may invert or diverge.",
                UserWarning,
                stacklevel=2,
            )

        self.aperture = hp.make_circular_aperture(pupil_diameter)(pupil_grid)

        # HCIPy optics — used for wave propagation through the lenslet array.
        self.optics = hp.SquareShackHartmannWavefrontSensorOptics(
            pupil_grid, f_number, num_lenslets, pupil_diameter
        )
        # HCIPy estimator — kept so that estimation_subapertures (the set of
        # illuminated lenslets) is computed correctly.  Also usable as a
        # comparison centroider via centroid_method='hcipy'.
        self.estimator = hp.ShackHartmannWavefrontSensorEstimator(
            self.optics.mla_grid, self.optics.mla_index
        )

        # Number of *illuminated* subapertures.
        self.n_subapertures = len(self.estimator.estimation_subapertures)
        self.mla_grid = self.optics.mla_grid

        # Lenslet geometry (used for unit conversions in downstream stages).
        self.lenslet_pitch = pupil_diameter / num_lenslets
        self.f_lenslet = f_number * self.lenslet_pitch

        # ── Flat-wavefront calibration ────────────────────────────────
        # Propagate a zero-phase wavefront once at setup time to:
        #   1. Capture the focal-plane grid coordinates (for TCoG)
        #   2. Compute the reference centroids (zero-distortion baseline)
        flat_field = np.exp(1j * np.zeros_like(self.aperture)) * self.aperture
        flat_wf = hp.Wavefront(hp.Field(flat_field, pupil_grid), wavelength)
        flat_result = self.optics.forward(flat_wf)
        flat_image = self._detect(flat_result.power, noisy=False)

        # Store focal-plane pixel coordinates for TCoG.
        self._focal_x = np.asarray(flat_image.grid.x)
        self._focal_y = np.asarray(flat_image.grid.y)
        self._mla_index_arr = np.asarray(self.optics.mla_index)

        # Pre-compute per-subaperture pixel masks and coordinates.
        # This avoids repeated boolean comparisons at runtime.
        self._sub_masks = []
        self._sub_fx = []
        self._sub_fy = []
        for sub_idx in self.estimator.estimation_subapertures:
            mask = (self._mla_index_arr == sub_idx)
            self._sub_masks.append(mask)
            self._sub_fx.append(self._focal_x[mask])
            self._sub_fy.append(self._focal_y[mask])

        # Reference centroids — measured on a flat wavefront.
        if centroid_method == 'tcog':
            ref_cx, ref_cy, _ = self._tcog_centroids(flat_image)
            self.reference_centroids = np.array([ref_cx, ref_cy])
        else:
            # HCIPy estimator path (original behaviour).
            self._hcipy_ref = self.estimator.estimate([flat_image])
            ref = np.asarray(self._hcipy_ref)
            self.reference_centroids = (ref.reshape(2, -1) if ref.ndim == 1
                                        else ref)

        # Calibrate effective centroid gain (e.g. TCoG quad-cell gain)
        # using a small linear tilt well inside the linear regime.
        self.centroid_gain = 1.0
        if calibrate_gain:
            self.centroid_gain = self._calibrate_centroid_gain()

        # Per-frame diagnostic: SNR per subaperture (updated by simulate_frame).
        self.last_snr = np.zeros(self.n_subapertures)

    def _measure_raw_centroids(self, image):
        """Extract raw (2, n_subapertures) centroid positions from an image."""
        if self.centroid_method == 'tcog':
            cx, cy, self.last_snr = self._tcog_centroids(image)
            return np.array([cx, cy])
        raw_est = self.estimator.estimate([image])
        raw = np.asarray(raw_est)
        if raw.ndim == 1:
            raw = raw.reshape(2, -1)
        self.last_snr = np.full(self.n_subapertures, np.nan)
        return raw

    def _calibrate_centroid_gain(self):
        """
        Calibrate the ratio of measured centroid displacement to the
        geometric-optics displacement using a small linear x-tilt.
        """
        # Target shift = 5% of diffraction spot width (lambda * f_number)
        target_shift = 0.05 * self.wavelength * self.f_number
        grad_x = (2.0 * np.pi / self.wavelength) * (target_shift / self.f_lenslet)
        cal_phase = grad_x * np.asarray(self.pupil_grid.x)
        cal_field = self.aperture * np.exp(1j * cal_phase)
        cal_wf = hp.Wavefront(hp.Field(cal_field, self.pupil_grid), self.wavelength)
        cal_image = self._detect(self.optics.forward(cal_wf).power, noisy=False)
        raw = self._measure_raw_centroids(cal_image)
        dx = raw[0] - self.reference_centroids[0]

        # Use interior subapertures (not vignetted by pupil edge) when available.
        sa_idx = self.estimator.estimation_subapertures
        mla_x = np.asarray(self.mla_grid.x).ravel()[sa_idx]
        mla_y = np.asarray(self.mla_grid.y).ravel()[sa_idx]
        r_sa = np.sqrt(mla_x ** 2 + mla_y ** 2)
        interior = r_sa < (self.pupil_diameter / 2.0 - self.lenslet_pitch * 0.7)
        samples = dx[interior] if np.any(interior) else dx

        gain = float(np.median(samples) / target_shift)
        if not np.isfinite(gain) or gain <= 0.0:
            return 1.0
        return gain

    # ── Detection ────────────────────────────────────────────────────

    def _detect(self, power_field, noisy=True):
        """Apply flux scaling and optional photon/read noise to a power field."""
        image = np.asarray(power_field) * self.flux_scale
        if noisy and self.photon_noise:
            image = self.rng.poisson(np.clip(image, 0, None)).astype(float)
        if noisy and self.read_noise_e > 0:
            image += self.rng.normal(0, self.read_noise_e, size=image.shape)
            image = np.clip(image, 0, None)
        return hp.Field(image, power_field.grid)

    # ── Thresholded center-of-gravity centroiding ─────────────────────

    def _tcog_centroids(self, image):
        """
        Thresholded center-of-gravity centroiding.

        For each illuminated subaperture:
          1. Extract pixel intensities belonging to the subaperture.
          2. Threshold at ``threshold_frac × local_peak`` to suppress
             read-noise and background contributions.
          3. Compute the weighted center of gravity on above-threshold
             pixels only.

        Returns
        -------
        cx, cy : np.ndarray, shape (n_subapertures,)
            Centroid positions on the focal plane (meters).
        snr : np.ndarray, shape (n_subapertures,)
            Per-subaperture signal-to-noise ratio, computed as
            ``total_signal / sqrt(total_signal + n_pix * read_noise²)``.
        """
        img = np.asarray(image)
        n = self.n_subapertures
        cx = np.zeros(n)
        cy = np.zeros(n)
        snr = np.zeros(n)

        for i in range(n):
            sub_img = img[self._sub_masks[i]]
            sx = self._sub_fx[i]
            sy = self._sub_fy[i]

            peak = sub_img.max()
            if peak <= 0:
                # Dead subaperture — fall back to geometric centre.
                cx[i] = sx.mean()
                cy[i] = sy.mean()
                continue

            thresh = self.threshold_frac * peak
            above = sub_img > thresh
            n_above = above.sum()

            if n_above == 0:
                cx[i] = sx.mean()
                cy[i] = sy.mean()
                continue

            w = sub_img[above]
            total = w.sum()
            cx[i] = np.dot(w, sx[above]) / total
            cy[i] = np.dot(w, sy[above]) / total

            # CCD-equation SNR approximation.
            snr[i] = total / np.sqrt(total + n_above * self.read_noise_e ** 2)

        return cx, cy, snr

    # ── Main interface ────────────────────────────────────────────────

    def simulate_frame(self, phase_screen, noisy=True):
        """
        Propagate a phase screen through the SH-WFS and extract slopes.

        Parameters
        ----------
        phase_screen : np.ndarray, shape (grid_size, grid_size)
            Ground-truth phase in radians, as returned by Stage 1's
            TurbulenceGenerator.get_phase_screen().  NaN outside the pupil
            is fine — it gets zeroed and masked by the aperture.

        Returns
        -------
        image : hcipy.Field
            Simulated detector intensity image.
        slopes : np.ndarray, shape (2, n_subapertures)
            Centroid displacement (dx, dy) per illuminated subaperture,
            relative to the reference (flat-wavefront) centroids.
            ``slopes[0]`` = x-displacements, ``slopes[1]`` = y-displacements.
        """
        phase_flat = np.nan_to_num(phase_screen.ravel(), nan=0.0)
        field = self.aperture * np.exp(1j * phase_flat)
        wf = hp.Wavefront(hp.Field(field, self.pupil_grid), self.wavelength)

        detector_power = self.optics.forward(wf).power
        image = self._detect(detector_power, noisy=noisy)

        raw = self._measure_raw_centroids(image)
        slopes = (raw - self.reference_centroids) / self.centroid_gain
        return image, slopes


if __name__ == "__main__":
    import sys, time
    sys.path.insert(0, ".")
    from turbulence import TurbulenceGenerator

    gen = TurbulenceGenerator(pupil_diameter=0.01, grid_size=1024, r0=0.0015,
                               wind_speed=0.5, seed=42)

    print("Initialising SH-WFS (TCoG centroiding)…")
    t0 = time.perf_counter()
    wfs = SHWFSSimulator(gen.pupil_grid, pupil_diameter=0.01, num_lenslets=16,
                          f_number=20, wavelength=gen.wavelength,
                          flux_scale=1e9, seed=7)
    print(f"  Init took {time.perf_counter() - t0:.1f} s")

    print(f"  Subapertures : {wfs.n_subapertures}")
    print(f"  Method       : {wfs.centroid_method}")
    print(f"  f_lenslet    : {wfs.f_lenslet*1e3:.2f} mm")

    phase = gen.get_phase_screen(t=0.0)

    print("\nSimulating frame (noisy)…")
    t0 = time.perf_counter()
    image, slopes = wfs.simulate_frame(phase, noisy=True)
    print(f"  Frame took {time.perf_counter() - t0:.1f} s")

    print(f"  Detector : shape={image.shaped.shape}, peak={image.max():.1f} counts")
    print(f"  Slopes   : shape={slopes.shape}, RMS={np.std(slopes):.4e} m")
    print(f"  SNR      : min={wfs.last_snr.min():.1f}, "
          f"median={np.median(wfs.last_snr):.1f}, "
          f"max={wfs.last_snr.max():.1f}")

    # Quick comparison: noisy vs noise-free.
    _, slopes_clean = wfs.simulate_frame(phase, noisy=False)
    corr = np.corrcoef(slopes.ravel(), slopes_clean.ravel())[0, 1]
    print(f"\n  Noisy ↔ clean slope correlation: {corr:.4f}")
