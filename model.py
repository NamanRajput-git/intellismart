"""
model.py — CNN + Transformer Hybrid for NILM (UK-DALE)

Architecture (must match nilm_model.pt exactly):
  1. CNN Stem      → local transient features     [B, 1, T] → [B, d, T]
  2. Pos Encoding  → inject temporal position     [B, T, d]
  3. Transformer   → global context modeling      [B, T, d]
  4. Heads × A     → per-appliance power traces   [B, T, A]

Config matches training:
  WINDOW_SIZE  = 480   (480 × 6 s = 48 min context)
  D_MODEL      = 128
  N_HEADS      = 4
  N_LAYERS     = 2
  CNN_CHANNELS = [32, 64, 128]
  DROPOUT      = 0.1
  N_APPLIANCES = 5  (kettle, fridge, washing_machine, microwave, dish_washer)
"""

import math
import torch
import torch.nn as nn
from torch import Tensor
from typing import Tuple, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Global config (must stay in sync with training)
# ─────────────────────────────────────────────────────────────────────────────

APPLIANCE_NAMES = ["kettle", "fridge", "washing_machine", "microwave", "dish_washer"]
N_APPLIANCES    = len(APPLIANCE_NAMES)          # 5
WINDOW_SIZE     = 480
D_MODEL         = 128
N_HEADS         = 4
N_LAYERS        = 2
CNN_CHANNELS    = [32, 64, 128]
DROPOUT         = 0.1

ON_THRESHOLDS = {                               # Watts — below this = OFF
    "kettle":          2000.0,
    "fridge":            50.0,
    "washing_machine":   20.0,
    "microwave":        200.0,
    "dish_washer":       10.0,
}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — CNN Stem
# Extracts local transient features: [B, 1, T] → [B, D_MODEL, T]
# ─────────────────────────────────────────────────────────────────────────────

class CNNStem(nn.Module):
    """
    Stacked Conv1d blocks matching CNN_CHANNELS = [32, 64, 128].
    Preserves sequence length (padding='same' / same-padding trick).
    """

    def __init__(self, channels: list = CNN_CHANNELS, dropout: float = DROPOUT):
        super().__init__()
        layers = []
        in_ch  = 1
        for out_ch in channels:
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            in_ch = out_ch
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, 1, T]  →  out: [B, D_MODEL, T]"""
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Positional Encoding
# Injects temporal position into transformer input: [B, T, d]
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int = D_MODEL, max_len: int = 512, dropout: float = DROPOUT):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # [1, max_len, d_model]

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, T, d]"""
        return self.dropout(x + self.pe[:, :x.size(1), :])


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Transformer Encoder
# Global context modeling: [B, T, d] → [B, T, d]
# ─────────────────────────────────────────────────────────────────────────────

class TransformerEncoder(nn.Module):
    def __init__(
        self,
        d_model: int  = D_MODEL,
        n_heads: int  = N_HEADS,
        n_layers: int = N_LAYERS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, T, d]  →  out: [B, T, d]"""
        return self.encoder(x)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — Per-Appliance Heads
# Produces per-appliance power traces: [B, T, d] → [B, T, A]
# ─────────────────────────────────────────────────────────────────────────────

class ApplianceHeads(nn.Module):
    """
    One independent linear head per appliance.
    Output is a power trace over the full window — same length as input T.
    """

    def __init__(self, d_model: int = D_MODEL, n_appliances: int = N_APPLIANCES):
        super().__init__()
        # Single linear projection shared across time, separate per appliance
        self.heads = nn.Linear(d_model, n_appliances)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, T, d]  →  out: [B, T, A]  (ReLU — power ≥ 0)"""
        return torch.relu(self.heads(x))


# ─────────────────────────────────────────────────────────────────────────────
# Full Model — NILMModel
# ─────────────────────────────────────────────────────────────────────────────

class NILMModel(nn.Module):
    """
    CNN + Transformer hybrid for NILM disaggregation.

    Input:
      x: [B, 1, T]  — normalized aggregate power, T = WINDOW_SIZE = 480

    Output:
      power_traces: [B, T, A]  — per-appliance power traces (Watts, denorm externally)
      state_pred:   [B, A]     — ON/OFF per appliance (majority vote over window)
    """

    def __init__(
        self,
        n_appliances: int  = N_APPLIANCES,
        d_model: int       = D_MODEL,
        n_heads: int       = N_HEADS,
        n_layers: int      = N_LAYERS,
        cnn_channels: list = None,
        dropout: float     = DROPOUT,
        window_size: int   = WINDOW_SIZE,
    ):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = CNN_CHANNELS

        self.n_appliances = n_appliances
        self.d_model      = d_model
        self.window_size  = window_size

        self.cnn       = CNNStem(cnn_channels, dropout)
        self.pos_enc   = PositionalEncoding(d_model, max_len=window_size + 4, dropout=dropout)
        self.transformer = TransformerEncoder(d_model, n_heads, n_layers, dropout)
        self.heads     = ApplianceHeads(d_model, n_appliances)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        x: [B, 1, T]
        Returns:
          power_traces: [B, T, A]  — per-appliance power at each time step
          state_pred:   [B, A]     — ON/OFF probability (fraction of window ON)
        """
        # Stage 1: CNN stem [B,1,T] → [B,d,T]
        features = self.cnn(x)                    # [B, D_MODEL, T]

        # Stage 2: Reshape + positional encoding [B,T,d]
        features = features.permute(0, 2, 1)      # [B, T, D_MODEL]
        features = self.pos_enc(features)

        # Stage 3: Transformer [B,T,d]
        features = self.transformer(features)     # [B, T, D_MODEL]

        # Stage 4: Heads [B,T,A]
        power_traces = self.heads(features)       # [B, T, A]

        # State: fraction of timesteps above ON threshold (per appliance)
        # For inference — caller applies per-appliance thresholds
        state_pred = (power_traces > 0.0).float().mean(dim=1)  # [B, A]

        return power_traces, state_pred


# ─────────────────────────────────────────────────────────────────────────────
# MC-Dropout inference
# ─────────────────────────────────────────────────────────────────────────────

def mc_dropout_inference(
    model: NILMModel,
    x: "torch.Tensor",
    n_samples: int = 30,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    Run MC-Dropout inference for uncertainty estimation.
    Enables dropout at test time and averages N_samples forward passes.

    Returns (all on CPU):
      power_mean: [B, T, A]  — mean power trace
      power_std:  [B, T, A]  — uncertainty (std across MC samples)
      state_mean: [B, A]     — mean ON fraction
      state_std:  [B, A]     — uncertainty in state
    """
    model.train()   # activate dropout layers
    pw_list, st_list = [], []

    with torch.no_grad():
        for _ in range(n_samples):
            pw, st = model(x)
            pw_list.append(pw)
            st_list.append(st)

    model.eval()

    pw_stack = torch.stack(pw_list, dim=0)   # [n, B, T, A]
    st_stack = torch.stack(st_list, dim=0)   # [n, B, A]

    return (
        pw_stack.mean(0),   # power_mean  [B, T, A]
        pw_stack.std(0),    # power_std   [B, T, A]
        st_stack.mean(0),   # state_mean  [B, A]
        st_stack.std(0),    # state_std   [B, A]
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sanity test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    m = NILMModel()
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"NILMModel — parameters: {n:,}")

    x = torch.randn(4, 1, WINDOW_SIZE)
    pw, st = m(x)
    print(f"power_traces shape: {pw.shape}   (expect [4, {WINDOW_SIZE}, {N_APPLIANCES}])")
    print(f"state_pred   shape: {st.shape}   (expect [4, {N_APPLIANCES}])")

    pm, ps, sm, ss = mc_dropout_inference(m, x, n_samples=5)
    print(f"MC power mean: {pm.shape}   (expect [4, {WINDOW_SIZE}, {N_APPLIANCES}])")
    print(f"MC power std:  {ps.shape}")
