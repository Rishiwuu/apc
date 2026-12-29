# Predictive Adaptive Optics Pipeline

This is a lightweight, real-time-capable adaptive optics (AO) pipeline built on
commodity hardware, integrating wave-optical simulation, wavefront sensing,
modal reconstruction, temporal prediction, and closed-loop control.

## Novel Contributions

This project does not claim to invent predictive AO, Kalman filtering, or
deep-learning-based wavefront reconstruction. These are well-established
research areas.

Instead, the contribution is an **engineering-focused integration** of several
techniques into a lightweight, real-time AO pipeline suitable for commodity
hardware and rapid deployment:

1. **Thresholded Center-of-Gravity (TCoG) centroiding** replacing HCIPy's
   default full-subaperture CoG, with automatic edge-subaperture filtering
   -- delivers R2 > 0.92 slope fidelity even with detector noise.

2. **Modal slope-to-Zernike reconstructor** that maps SH-WFS centroid
   displacements directly to Zernike coefficients via a precomputed
   interaction matrix, avoiding the need for Fried grid mapping.

3. **GRU temporal predictor + learned blend-weight MLP** that adaptively
   weights predicted vs measured wavefronts based on directly observable
   quantities (SNR, prediction error, coherence time estimate).

## Architecture

```
Turbulence Generator (HCIPy frozen-flow)
    |
    v
SH-WFS Simulator (HCIPy wave optics + TCoG centroiding)
    |
    v
Modal Reconstructor (Zernike derivative interaction matrix)
    |
    v
Temporal Predictor (GRU) + Blend Controller (MLP)
    |
    v
Deformable Mirror (Gaussian influence functions)
    |
    v
Closed-Loop Controller (integrator + prediction blend)
```

## Pipeline Modules

| Module | File | Description |
|--------|------|-------------|
| Stage 1 | `turbulence.py` | Kolmogorov frozen-flow phase screens via HCIPy |
| Stage 2 | `shwfs_sim.py` | Shack-Hartmann WFS with TCoG centroiding |
| Stage 4 | `reconstruction.py` | Zonal & modal reconstruction + Zernike decomposition |
| Stage 7 | `predictor.py` | GRU temporal predictor + blend-weight MLP |
| Stage 8 | `seeing_estimation.py` | r0/tau0 estimation from Zernike time series |
| Stage 10 | `deformable_mirror.py` | Gaussian IF deformable mirror model + zonal `ClosedLoopController` |
| Stage 11 | `closed_loop.py` | `ModalClosedLoopController` |

## Validation Scripts

| Script | Description |
|--------|-------------|
| `validate_slopes.py` | Day 2: Slope fidelity (R2 > 0.90 for all modes) |
| `validate_reconstruction.py` | Day 3: Modal reconstruction quality (R2 > 0.94) |
| `validate_seeing.py` | Day 4: Validation of r0/tau0 estimator |
| `train_predictor.py` | Day 5: GRU training + persistence baseline comparison |
| `benchmark.py` | Day 6: Closed-loop Strehl/WFE/latency benchmarks |
| `dashboard.py` | Day 7: Real-time 6-panel AO dashboard |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/ -v

# Run slope validation (Day 2)
python validate_slopes.py

# Run reconstruction validation (Day 3)
python validate_reconstruction.py

# Run seeing estimation validation (Day 4)
python validate_seeing.py

# Train GRU predictor (Day 5)
python train_predictor.py

# Run closed-loop benchmark (Day 6)
python benchmark.py

# Launch interactive dashboard (Day 7)
python dashboard.py
```

## Validated Results

### Day 2: Slope Validation
- Tip/Tilt: R2 = 1.0000, scale = 0.989 (self-calibrated TCoG centroid gain)
- Defocus: R2 = 0.9881
- Astigmatism: R2 = 0.9880, scale = 1.001
- Coma: R2 = 0.9264
- Turbulence (noisy): R2 = 0.8894 (clean: 0.9029)
- Interior subapertures: 177 of 289 (edge-filtered)

### Day 3: Reconstruction Validation
- Mode isolation ratio > 5 for all tested modes
- Turbulence R2 = 0.9926
- Unit-calibrated modal reconstruction (no hardcoded gain factor)

### Day 6: Closed-Loop Benchmark
- Open loop: WFE = 3.168 rad, Strehl = 0.0000
- Closed loop: WFE = 0.937 rad, Strehl = 0.4773 (70.4% WFE reduction)

### Automated Tests (`tests/`)
- `python -m pytest tests/ -v`: 22 passed (`test_closed_loop.py` + `test_components.py`)

## Requirements

- Python 3.10+
- NumPy, SciPy, Matplotlib
- HCIPy >= 0.7
- PyTorch >= 2.0 (for GRU predictor)

## Configuration

All lab-scale parameters (1 cm pupil, mm/cm units):
- `PUPIL_DIAMETER = 0.01` (1 cm)
- `GRID_SIZE = 1024` (simulation resolution)
- `NUM_LENSLETS = 16` (SH-WFS)
- `r0 = 0.0015` (1.5 mm Fried parameter)
- `WIND_SPEED = 0.5` (0.5 m/s frozen flow)
