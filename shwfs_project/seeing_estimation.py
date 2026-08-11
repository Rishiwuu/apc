"""
Stage 8 -- Seeing Estimation (r0 / tau0)

Estimates atmospheric parameters from a time series of wavefront data:

  SeeingEstimator
  ---------------
  - r0 estimation from Zernike-mode variance using Noll (1976) theory.
  - tau0 estimation from temporal autocorrelation of tip/tilt coefficients.

Both estimates are compared against the known input parameters of the
turbulence generator to validate the pipeline.

References
----------
  - R. J. Noll, "Zernike polynomials and atmospheric turbulence," JOSA 66 (1976)
  - Greenwood approximation: tau0 ~ 0.314 * r0 / v_wind
"""

import numpy as np
from scipy.optimize import minimize_scalar


# Noll (1976) Table I: theoretical Zernike-mode variances for Kolmogorov
# turbulence, normalised by (D/r0)^(5/3).
# Index 0 = piston (j=1), index 1 = tip (j=2), etc.
# These are the diagonal elements Delta_j from Noll's paper.
NOLL_COEFFICIENTS = np.array([
    0.0,       # j=1  piston (not used for seeing fitting)
    0.448,     # j=2  tip
    0.448,     # j=3  tilt
    0.0232,    # j=4  defocus
    0.0232,    # j=5  astig
    0.0232,    # j=6  astig
    0.0062,    # j=7  coma
    0.0062,    # j=8  coma
    0.0062,    # j=9  trefoil
    0.0062,    # j=10 trefoil
    0.0019,    # j=11 spherical
    0.0019,    # j=12
    0.0019,    # j=13
    0.0019,    # j=14
    0.0019,    # j=15
    0.00062,   # j=16
    0.00062,   # j=17
    0.00062,   # j=18
    0.00062,   # j=19
    0.00062,   # j=20
])


class SeeingEstimator:
    """
    Estimates r0 and tau0 from a Zernike coefficient time series.

    Parameters
    ----------
    pupil_diameter : float
        Physical pupil diameter in metres.
    dt : float
        Time step between frames in seconds.
    fit_modes : tuple of int
        Range of Noll indices (inclusive) to use for r0 fitting.
        Default (4, 15) skips tip/tilt (which are affected by tracking)
        and high-order modes (which have poor SNR).
    """

    def __init__(self, pupil_diameter, dt, fit_modes=(4, 15)):
        self.D = pupil_diameter
        self.dt = dt
        self.fit_j_start, self.fit_j_end = fit_modes

    def estimate_r0(self, coefficients_series):
        """
        Estimate r0 from the temporal variance of Zernike coefficients.

        Uses Noll's theoretical relation:
            Var(a_j) = k_j * (D / r0)^(5/3)

        where k_j are the Noll coefficients.  We fit r0 by least-squares
        over the selected mode range.

        Parameters
        ----------
        coefficients_series : np.ndarray, shape (n_frames, n_modes)
            Zernike coefficients for each frame.

        Returns
        -------
        r0_est : float
            Estimated Fried parameter in metres.
        diagnostics : dict
            Intermediate quantities for inspection.
        """
        n_frames, n_modes = coefficients_series.shape

        # Use the second moment (mean square) of each mode to retain low-frequency components
        var_measured = np.mean(coefficients_series ** 2, axis=0)

        # Select modes for fitting.
        j_start = self.fit_j_start
        j_end = min(self.fit_j_end, n_modes)
        idx = slice(j_start - 1, j_end)  # 0-based
        var_fit = var_measured[idx]
        k_fit = NOLL_COEFFICIENTS[idx] if j_end <= len(NOLL_COEFFICIENTS) else \
                NOLL_COEFFICIENTS[j_start-1:min(j_end, len(NOLL_COEFFICIENTS))]

        # Fit: var_j = k_j * (D/r0)^(5/3)
        # => (D/r0)^(5/3) = var_j / k_j  (for each mode)
        # Least-squares estimate of the common factor.
        ratios = var_fit / k_fit
        # Weighted mean (inverse-variance weighting -- modes with larger
        # variance get more weight, which is appropriate since they have
        # better SNR in the estimation).
        weights = var_fit ** 2
        w_sum = weights.sum()
        if w_sum > 0:
            D_over_r0_53 = np.sum(weights * ratios) / w_sum
        else:
            D_over_r0_53 = np.mean(ratios)

        r0_est = self.D / (D_over_r0_53 ** (3.0 / 5.0)) if D_over_r0_53 > 0 else np.inf

        diagnostics = dict(
            var_measured=var_measured,
            var_fit=var_fit,
            k_fit=k_fit,
            D_over_r0_53=D_over_r0_53,
            fit_modes=list(range(j_start, j_end + 1)),
        )
        return r0_est, diagnostics

    def estimate_tau0(self, coefficients_series, modes=(2, 3)):
        """
        Estimate tau0 from the temporal autocorrelation of tip/tilt.

        Fits an exponential decay to the autocorrelation function and
        extracts the 1/e correlation time.

        Parameters
        ----------
        coefficients_series : np.ndarray, shape (n_frames, n_modes)
        modes : tuple of int
            Noll indices to use (default: tip + tilt).

        Returns
        -------
        tau0_est : float
            Estimated coherence time in seconds.
        diagnostics : dict
        """
        n_frames = coefficients_series.shape[0]

        # Average autocorrelation over the selected modes.
        autocorr_sum = np.zeros(n_frames)
        for j in modes:
            c = coefficients_series[:, j - 1]
            c = c - c.mean()
            ac = np.correlate(c, c, mode='full')
            ac = ac[n_frames - 1:]  # positive lags only
            ac = ac / ac[0] if ac[0] > 0 else ac
            autocorr_sum += ac
        autocorr = autocorr_sum / len(modes)

        # Find the 1/e crossing.
        lags_sec = np.arange(n_frames) * self.dt
        threshold = 1.0 / np.e

        # Find first crossing below 1/e.
        below = np.where(autocorr < threshold)[0]
        if len(below) > 0 and below[0] > 0:
            # Linear interpolation for sub-sample accuracy.
            i = below[0]
            t0 = lags_sec[i - 1]
            t1 = lags_sec[i]
            a0 = autocorr[i - 1]
            a1 = autocorr[i]
            tau0_est = t0 + (t1 - t0) * (a0 - threshold) / (a0 - a1)
        else:
            # Autocorrelation doesn't drop below 1/e in the data window.
            tau0_est = lags_sec[-1]

        diagnostics = dict(
            autocorrelation=autocorr,
            lags_sec=lags_sec,
            modes_used=list(modes),
        )
        return tau0_est, diagnostics


if __name__ == "__main__":
    import time, sys
    sys.path.insert(0, ".")
    from turbulence import TurbulenceGenerator
    from shwfs_sim import SHWFSSimulator
    from reconstruction import ZernikeDecomposer

    D = 0.01
    GS = 1024
    WL = 500e-9
    r0_true = 0.0015
    v_wind = 0.5

    gen = TurbulenceGenerator(pupil_diameter=D, grid_size=GS, r0=r0_true,
                               wind_speed=v_wind, seed=42)

    print("Building Zernike decomposer...")
    zd = ZernikeDecomposer(gen.pupil_grid, D, num_modes=20)

    # Generate time series (using ground-truth phase directly, no SH-WFS).
    tau0_theory = gen.expected_tau0()
    dt = tau0_theory / 5  # sample at ~5x the coherence time
    n_frames = 100
    print(f"Generating {n_frames} frames, dt={dt*1e3:.2f} ms "
          f"(tau0_theory={tau0_theory*1e3:.2f} ms)...")

    t0 = time.perf_counter()
    screens, timestamps = gen.generate_time_series(n_frames, dt)
    print(f"  Generated in {time.perf_counter() - t0:.1f} s")

    # Decompose each frame.
    coeffs = np.zeros((n_frames, 20))
    for i in range(n_frames):
        coeffs[i] = zd.decompose(screens[i])
    print(f"  Decomposed {n_frames} frames")

    # Estimate r0 and tau0.
    est = SeeingEstimator(D, dt)
    r0_est, r0_diag = est.estimate_r0(coeffs)
    tau0_est, tau0_diag = est.estimate_tau0(coeffs)

    print(f"\n  r0:   true={r0_true*1e3:.2f} mm,  estimated={r0_est*1e3:.2f} mm,  "
          f"error={abs(r0_est - r0_true)/r0_true*100:.1f}%")
    print(f"  tau0: theory={tau0_theory*1e3:.2f} ms,  estimated={tau0_est*1e3:.2f} ms,  "
          f"error={abs(tau0_est - tau0_theory)/tau0_theory*100:.1f}%")
