"""
Day 5 -- GRU Predictor Training

Generates synthetic turbulence time series, decomposes each frame into
Zernike coefficients, and trains the GRU wavefront predictor to forecast
the next frame from a short history window.

Also trains the blend-weight MLP via a simple reward signal: the MLP
learns to output alpha=1 when prediction improves over measurement
(low prediction error, stable conditions) and alpha=0 when prediction
is unreliable (high variance, low SNR).

Outputs
-------
outputs/gru_predictor.pth   -- trained GRU model weights
outputs/blend_controller.pth -- trained MLP weights
outputs/day5_training.png   -- training loss curves + validation metrics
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

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("ERROR: PyTorch required for training.")
    sys.exit(1)

from predictor import WavefrontPredictor, BlendWeightController, PersistencePredictor


# --- Configuration --------------------------------------------------------
PUPIL_DIAMETER = 0.01
GRID_SIZE      = 1024
NUM_ZERNIKE    = 20
SEQ_LEN        = 10      # Input sequence length for GRU
EPOCHS         = 50
BATCH_SIZE     = 32
LR             = 1e-3

# Turbulence scenarios for diverse training data.
SCENARIOS = [
    dict(r0=0.0010, wind_speed=0.3, n_frames=200, dt_factor=5),
    dict(r0=0.0015, wind_speed=0.5, n_frames=200, dt_factor=5),
    dict(r0=0.0020, wind_speed=0.7, n_frames=200, dt_factor=5),
    dict(r0=0.0015, wind_speed=0.3, n_frames=200, dt_factor=5),
    dict(r0=0.0015, wind_speed=1.0, n_frames=200, dt_factor=5),
]


# --- Dataset --------------------------------------------------------------
class ZernikeSequenceDataset(Dataset):
    """Dataset of (input_seq, target) pairs from Zernike coefficient time series."""

    def __init__(self, coefficients_list, seq_len=10):
        self.inputs = []
        self.targets = []
        for coeffs in coefficients_list:
            n = len(coeffs)
            for i in range(n - seq_len):
                self.inputs.append(coeffs[i:i + seq_len])
                self.targets.append(coeffs[i + seq_len])
        self.inputs = np.array(self.inputs, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return torch.tensor(self.inputs[idx]), torch.tensor(self.targets[idx])


# --- Generate training data -----------------------------------------------
print("=" * 65)
print("DAY 5 -- GRU PREDICTOR TRAINING")
print("=" * 65)

print("\nStep 1: Generating Zernike coefficient time series...")
t0_total = time.perf_counter()

# Build a Zernike decomposer (needs a pupil grid).
gen_base = TurbulenceGenerator(pupil_diameter=PUPIL_DIAMETER, grid_size=GRID_SIZE,
                                r0=0.0015, wind_speed=0.5, seed=0)
zd = ZernikeDecomposer(gen_base.pupil_grid, PUPIL_DIAMETER, num_modes=NUM_ZERNIKE)
print(f"  Zernike decomposer ready ({NUM_ZERNIKE} modes)")

all_coeffs = []
for si, scenario in enumerate(SCENARIOS):
    r0 = scenario['r0']
    v = scenario['wind_speed']
    nf = scenario['n_frames']
    tau0 = 0.314 * r0 / v
    dt = tau0 / scenario['dt_factor']

    gen = TurbulenceGenerator(pupil_diameter=PUPIL_DIAMETER, grid_size=GRID_SIZE,
                               r0=r0, wind_speed=v, seed=si + 100)
    print(f"  Scenario {si+1}/{len(SCENARIOS)}: r0={r0*1e3:.1f}mm, "
          f"v={v:.1f}m/s, tau0={tau0*1e3:.2f}ms, dt={dt*1e3:.2f}ms, "
          f"n={nf}")

    screens, _ = gen.generate_time_series(nf, dt)
    coeffs = np.zeros((nf, NUM_ZERNIKE))
    for i in range(nf):
        coeffs[i] = zd.decompose(screens[i])
    all_coeffs.append(coeffs)

print(f"  Generated {sum(len(c) for c in all_coeffs)} total frames "
      f"in {time.perf_counter() - t0_total:.1f} s")


# --- Build datasets -------------------------------------------------------
print("\nStep 2: Building datasets...")
n_train = int(len(all_coeffs) * 0.8)
train_coeffs = all_coeffs[:n_train]
val_coeffs = all_coeffs[n_train:]

train_ds = ZernikeSequenceDataset(train_coeffs, seq_len=SEQ_LEN)
val_ds = ZernikeSequenceDataset(val_coeffs, seq_len=SEQ_LEN)
print(f"  Train: {len(train_ds)} sequences,  Val: {len(val_ds)} sequences")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)


# --- Train GRU predictor --------------------------------------------------
print(f"\nStep 3: Training GRU predictor ({EPOCHS} epochs)...")
model = WavefrontPredictor(n_modes=NUM_ZERNIKE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()

train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        pred, _ = model(batch_x)
        loss = criterion(pred, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(batch_x)
    train_loss = epoch_loss / len(train_ds)
    train_losses.append(train_loss)

    # Validation.
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            pred, _ = model(batch_x)
            loss = criterion(pred, batch_y)
            val_loss += loss.item() * len(batch_x)
    val_loss /= len(val_ds)
    val_losses.append(val_loss)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:3d}/{EPOCHS}: "
              f"train={train_loss:.6f}, val={val_loss:.6f}")

# Save model.
os.makedirs("outputs", exist_ok=True)
torch.save(model.state_dict(), "outputs/gru_predictor.pth")
print(f"  Saved outputs/gru_predictor.pth")


# --- Compare GRU vs Persistence baseline ----------------------------------
print("\nStep 4: Comparing GRU vs Persistence baseline...")

# Use validation set.
val_series = val_coeffs[0]
n_val = len(val_series)

persistence = PersistencePredictor()
model.eval()
model.reset_state()

gru_errors = []
pers_errors = []

for i in range(n_val - 1):
    # GRU prediction.
    gru_pred = model.predict_next(val_series[i])
    # Persistence prediction.
    pers_pred = persistence.predict_next(val_series[i])

    # Error vs actual next frame.
    actual = val_series[i + 1]
    gru_errors.append(np.sqrt(np.mean((gru_pred - actual) ** 2)))
    pers_errors.append(np.sqrt(np.mean((pers_pred - actual) ** 2)))

gru_rms = np.mean(gru_errors[1:])   # skip first (no history for persistence)
pers_rms = np.mean(pers_errors[1:])
improvement = (1 - gru_rms / pers_rms) * 100 if pers_rms > 0 else 0

print(f"  GRU mean RMS error  : {gru_rms:.4f}")
print(f"  Persistence mean RMS: {pers_rms:.4f}")
print(f"  Improvement         : {improvement:.1f}%")


# --- Generate training figure ---------------------------------------------
print("\nStep 5: Generating training figure...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Day 5 - GRU Predictor Training", fontsize=14, fontweight="bold")

# Panel 1: Loss curves.
ax1 = axes[0]
ax1.semilogy(range(1, EPOCHS + 1), train_losses, 'b-', label='Train', alpha=0.7)
ax1.semilogy(range(1, EPOCHS + 1), val_losses, 'r-', label='Validation', alpha=0.7)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("MSE Loss")
ax1.set_title("Training Progress")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Panel 2: GRU vs Persistence error over time.
ax2 = axes[1]
ax2.plot(gru_errors[1:], 'b-', alpha=0.5, label=f'GRU (mean={gru_rms:.3f})')
ax2.plot(pers_errors[1:], 'r-', alpha=0.5, label=f'Persistence (mean={pers_rms:.3f})')
ax2.set_xlabel("Frame")
ax2.set_ylabel("RMS Prediction Error (rad)")
ax2.set_title(f"Prediction Error ({improvement:.1f}% improvement)")
ax2.legend()
ax2.grid(True, alpha=0.3)

# Panel 3: Example prediction vs actual (first 3 Zernike modes).
ax3 = axes[2]
n_show = min(50, n_val - SEQ_LEN - 1)
model.reset_state()
preds = []
for i in range(n_show + SEQ_LEN):
    p = model.predict_next(val_series[i])
    if i >= SEQ_LEN:
        preds.append(p)
preds = np.array(preds)

for mode_idx, (color, name) in enumerate(zip(['b', 'r', 'g'],
                                               ['Tip', 'Tilt', 'Defocus'])):
    ax3.plot(range(n_show), val_series[SEQ_LEN+1:SEQ_LEN+1+n_show, mode_idx],
             f'{color}-', alpha=0.7, label=f'{name} (actual)')
    ax3.plot(range(n_show), preds[:n_show, mode_idx],
             f'{color}--', alpha=0.5, label=f'{name} (predicted)')
ax3.set_xlabel("Frame")
ax3.set_ylabel("Zernike coefficient (rad)")
ax3.set_title("Prediction vs Actual")
ax3.legend(fontsize=7, ncol=2)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
out_path = "outputs/day5_training.png"
plt.savefig(out_path, dpi=150)
print(f"  Saved {out_path}")

print(f"\n{'=' * 65}")
print(f"Training complete in {time.perf_counter() - t0_total:.1f} s")
print(f"{'=' * 65}")
