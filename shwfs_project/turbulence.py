"""
Stage 1 — Synthetic Atmospheric Turbulence

Generates Kolmogorov frozen-flow phase screens using HCIPy, with adjustable
r0 (Fried parameter), wind velocity, and outer scale L0. Produces a
continuous time-series of ground-truth wavefront phase maps, which everything
downstream (SH-WFS simulation, reconstruction, r0/tau0 estimation) will be
validated against.

Frozen-flow model: a single turbulent phase screen is translated across the
pupil at a constant wind velocity, rather than being regenerated each frame.
This is what gives the time series a realistic, physically-grounded coherence
time (tau0) -- tau0 emerges naturally from r0 and wind speed via
tau0 ~ 0.314 * r0 / v_wind (Greenwood time constant approximation), so we
don't have to fake it separately.
"""

import _hcipy_compat
import numpy as np
import hcipy as hp
from scipy.interpolate import RegularGridInterpolator


class TurbulenceGenerator:
    """
    Produces a stable time series of ground-truth phase screens over a pupil.
    Generates a single large static phase screen using HCIPy's FiniteAtmosphericLayer
    and interpolates it with wrapped coordinates to simulate stable, infinite frozen-flow.
    """

    def __init__(self, pupil_diameter=1.0, grid_size=128, r0=0.15,
                 wind_speed=10.0, wind_direction_deg=0.0, outer_scale=20.0,
                 wavelength=500e-9, seed=None):
        self.pupil_diameter = pupil_diameter
        self.grid_size = grid_size
        self.r0 = r0
        self.wind_speed = wind_speed
        self.wind_direction_deg = wind_direction_deg
        self.outer_scale = outer_scale
        self.wavelength = wavelength

        self.pupil_grid = hp.make_pupil_grid(grid_size, pupil_diameter)

        # Velocity vector from speed + direction
        theta = np.deg2rad(wind_direction_deg)
        self.velocity = wind_speed * np.array([np.cos(theta), np.sin(theta)])

        # Determine large grid diameter to allow smooth spatial interpolation.
        # We make the large screen cover at least 3 times the pupil diameter.
        large_diameter = pupil_diameter * 3.0
        pixel_scale = pupil_diameter / grid_size
        large_grid_size = int(np.ceil(large_diameter / pixel_scale))
        large_diameter = large_grid_size * pixel_scale

        self.large_grid = hp.make_pupil_grid(large_grid_size, large_diameter)
        cn_squared = hp.Cn_squared_from_fried_parameter(r0, wavelength)

        # Generate the stable static screen once
        self.layer = hp.FiniteAtmosphericLayer(
            self.large_grid,
            Cn_squared=cn_squared,
            L0=outer_scale,
            height=0,
            seed=seed,
        )
        self.large_phase = np.asarray(self.layer.phase_for(self.wavelength))

        # Setup periodic coordinate wrapping
        self.W = large_diameter
        
        # Setup interpolator coordinates
        x_large = self.large_grid.x.reshape(large_grid_size, large_grid_size)[0, :]
        y_large = self.large_grid.y.reshape(large_grid_size, large_grid_size)[:, 0]

        self.interpolator = RegularGridInterpolator(
            (y_large, x_large),
            self.large_phase.reshape(large_grid_size, large_grid_size),
            method='linear',
            bounds_error=False,
            fill_value=0.0
        )

        self.aperture = hp.make_circular_aperture(pupil_diameter)(self.pupil_grid)
        self._t = 0.0

    def reset_time(self, t=0.0):
        """Reset internal clock."""
        self._t = t

    def get_phase_screen(self, t=None):
        """
        Return the current phase screen in radians.
        """
        if t is not None:
            self._t = t

        # Shift vector
        shift = self.velocity * self._t

        # Wrap pupil coordinates to stay within large grid boundaries
        px_shifted = ((self.pupil_grid.x + shift[0] + self.W/2) % self.W) - self.W/2
        py_shifted = ((self.pupil_grid.y + shift[1] + self.W/2) % self.W) - self.W/2

        # Query interpolator
        pts = np.column_stack([py_shifted, px_shifted])
        phase_flat = self.interpolator(pts)

        phase = phase_flat.reshape(self.grid_size, self.grid_size)

        mask = self.aperture.shaped > 0.5
        phase_masked = np.full_like(phase, np.nan)
        phase_masked[mask] = phase[mask]
        return phase_masked

    def step(self, dt):
        """Advance frozen-flow time by dt seconds and return the new phase screen."""
        self._t += dt
        return self.get_phase_screen(self._t)

    def generate_time_series(self, n_frames, dt):
        """Generate a time series of phase screens."""
        screens = np.empty((n_frames, self.grid_size, self.grid_size))
        timestamps = np.empty(n_frames)
        for i in range(n_frames):
            t = i * dt
            screens[i] = self.get_phase_screen(t)
            timestamps[i] = t
        return screens, timestamps

    def expected_tau0(self):
        """Quick theoretical estimate of the coherence time."""
        return 0.314 * self.r0 / self.wind_speed


if __name__ == "__main__":
    # Quick smoke test: generate a short time series and report basic stats.
    gen = TurbulenceGenerator(pupil_diameter=1.0, grid_size=128, r0=0.15,
                               wind_speed=10.0, seed=42)
    screens, t = gen.generate_time_series(n_frames=20, dt=0.002)

    valid = ~np.isnan(screens[0])
    print(f"Phase screen shape: {screens.shape}")
    print(f"Frame 0 phase RMS over pupil: {np.std(screens[0][valid]):.4f} rad")
    print(f"Theoretical tau0 estimate: {gen.expected_tau0()*1000:.2f} ms")
    print(f"Time step used: {(t[1]-t[0])*1000:.2f} ms -> "
          f"{(t[1]-t[0])/gen.expected_tau0():.2f}x tau0 per frame")
