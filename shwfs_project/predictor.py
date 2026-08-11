"""
Stage 7 -- Temporal Wavefront Predictor + Adaptive Blend Controller

Provides two neural network components:

  WavefrontPredictor (GRU-based)
  ------------------------------
  Predicts the next frame's Zernike coefficients from a short history of
  previous frames.  A lightweight 2-layer GRU processes sequences of
  Zernike coefficient vectors and outputs the predicted coefficients for
  t+1.  Hidden state is carried across frames for online operation.

  BlendWeightController (MLP)
  ----------------------------
  The core engineering contribution (Contribution 3).  Takes directly
  observable quantities and outputs a scalar alpha in [0, 1] that controls
  the balance between predicted and measured wavefront estimates:

      blended = alpha * predicted + (1 - alpha) * measured

  Inputs: [tau0_estimate, prediction_error_rms, coefficient_variance,
           mean_snr, frame_rate]

  This replaces a classical Kalman/LQG covariance-based weighting scheme
  with a simple, interpretable learned controller.
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not found. Neural predictor/controller unavailable.")


# ===========================================================================
#  GRU Wavefront Predictor
# ===========================================================================

if HAS_TORCH:
    class WavefrontPredictor(nn.Module):
        """
        GRU-based temporal predictor for Zernike coefficients.

        Parameters
        ----------
        n_modes : int
            Number of Zernike modes (input/output dimension).
        hidden_size : int
            GRU hidden state dimension.
        num_layers : int
            Number of stacked GRU layers.
        dropout : float
            Dropout between GRU layers (only active during training).
        """

        def __init__(self, n_modes=20, hidden_size=64, num_layers=2,
                     dropout=0.1):
            super().__init__()
            self.n_modes = n_modes
            self.hidden_size = hidden_size
            self.num_layers = num_layers

            self.gru = nn.GRU(
                input_size=n_modes,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.fc = nn.Linear(hidden_size, n_modes)

            # Persistent hidden state for online (frame-by-frame) inference.
            self._hidden = None

        def forward(self, x, hidden=None):
            """
            Parameters
            ----------
            x : Tensor, shape (batch, seq_len, n_modes)
                Sequence of Zernike coefficient vectors.
            hidden : Tensor or None
                GRU hidden state from previous call.

            Returns
            -------
            pred : Tensor, shape (batch, n_modes)
                Predicted coefficients for frame t+1.
            hidden : Tensor
                Updated hidden state.
            """
            out, hidden = self.gru(x, hidden)
            pred = self.fc(out[:, -1, :])  # Use last time step.
            return pred, hidden

        def reset_state(self):
            """Clear persistent hidden state (call at start of new sequence)."""
            self._hidden = None

        def predict_next(self, coefficients):
            """
            Online prediction: feed one frame, get prediction for next frame.

            Parameters
            ----------
            coefficients : np.ndarray, shape (n_modes,)
                Current frame's Zernike coefficients.

            Returns
            -------
            predicted : np.ndarray, shape (n_modes,)
                Predicted coefficients for the next frame.
            """
            self.eval()
            x = torch.tensor(coefficients, dtype=torch.float32)
            x = x.unsqueeze(0).unsqueeze(0)  # (1, 1, n_modes)
            with torch.no_grad():
                pred, self._hidden = self.forward(x, self._hidden)
            return pred.squeeze().numpy()


    # ===================================================================
    #  Blend-Weight Controller (MLP)
    # ===================================================================

    class BlendWeightController(nn.Module):
        """
        Learned adaptive blend-weight controller.

        Outputs alpha in [0, 1] from directly observable quantities.

        Input features (5-dimensional):
          0: tau0_estimate      -- estimated coherence time (seconds)
          1: pred_error_rms     -- recent prediction error RMS (radians)
          2: coeff_variance     -- mean variance of recent Zernike coefficients
          3: mean_snr           -- mean per-subaperture SNR
          4: frame_rate         -- current processing frame rate (Hz)

        Architecture: 5 -> 32 -> 16 -> 1 with ReLU activations and
        sigmoid output.
        """

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(5, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
                nn.Sigmoid(),
            )

        def forward(self, features):
            """
            Parameters
            ----------
            features : Tensor, shape (batch, 5) or (5,)

            Returns
            -------
            alpha : Tensor, shape (batch, 1) or (1,)
                Blend weight in [0, 1].
            """
            if features.dim() == 1:
                features = features.unsqueeze(0)
            return self.net(features)

        def compute_alpha(self, tau0, pred_error, coeff_var, snr, fps):
            """
            Convenience wrapper for single-sample inference.

            Returns
            -------
            alpha : float
                Blend weight in [0, 1].
            """
            self.eval()
            x = torch.tensor([tau0, pred_error, coeff_var, snr, fps],
                             dtype=torch.float32)
            with torch.no_grad():
                return self.net(x.unsqueeze(0)).item()

else:
    # Fallback: no-op classes if PyTorch is not installed.
    class WavefrontPredictor:
        def __init__(self, *a, **kw):
            raise ImportError("PyTorch required for WavefrontPredictor")

    class BlendWeightController:
        def __init__(self, *a, **kw):
            raise ImportError("PyTorch required for BlendWeightController")


# ===========================================================================
#  Persistence baseline (no learning -- just last-frame extrapolation)
# ===========================================================================

class PersistencePredictor:
    """
    Trivial baseline: predict that the next frame equals the current one.
    Used as a comparison point for the GRU predictor.
    """

    def __init__(self):
        self._last = None

    def reset_state(self):
        self._last = None

    def predict_next(self, coefficients):
        pred = self._last if self._last is not None else coefficients
        self._last = coefficients.copy()
        return pred


# ===========================================================================
#  Quick self-test
# ===========================================================================

if __name__ == "__main__":
    print("=== Predictor module self-test ===")

    if not HAS_TORCH:
        print("PyTorch not available -- skipping neural model tests.")
    else:
        n_modes = 20
        print(f"\nWavefrontPredictor (n_modes={n_modes}):")
        pred = WavefrontPredictor(n_modes=n_modes)
        n_params = sum(p.numel() for p in pred.parameters())
        print(f"  Parameters: {n_params:,}")

        # Synthetic sequence.
        seq = torch.randn(1, 10, n_modes)
        out, h = pred(seq)
        print(f"  Input: {seq.shape} -> Output: {out.shape}, Hidden: {h.shape}")

        # Online prediction.
        pred.reset_state()
        c = np.random.randn(n_modes)
        p = pred.predict_next(c)
        print(f"  Online: in={c.shape} -> pred={p.shape}")

        print(f"\nBlendWeightController:")
        ctrl = BlendWeightController()
        n_params_c = sum(p.numel() for p in ctrl.parameters())
        print(f"  Parameters: {n_params_c:,}")
        alpha = ctrl.compute_alpha(0.005, 0.1, 0.5, 20.0, 100.0)
        print(f"  alpha = {alpha:.4f}")

    print(f"\nPersistencePredictor:")
    pp = PersistencePredictor()
    c1 = np.array([1.0, 2.0, 3.0])
    p1 = pp.predict_next(c1)
    print(f"  First call (no history): pred={p1}")
    c2 = np.array([1.5, 2.5, 3.5])
    p2 = pp.predict_next(c2)
    print(f"  Second call: pred={p2} (should be previous frame)")

    print("\nDone.")
