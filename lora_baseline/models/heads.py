"""Output heads: Gaussian geometry (1D track) and distogram (2D track).

pred_1d layout (identical to the legacy benchmark):
  [0:2] mu_theta   (L2-normalized unit vector: sin/cos of the bond angle)
  [2:3] log var(theta)
  [3:5] mu_tau     (L2-normalized unit vector: sin/cos of the pseudo-torsion)
  [5:6] log var(tau)
  [6:7] mu_d       (softplus -> positive virtual bond length)
  [7:8] log var(d)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_gaussian_geometry_bias(out_layer: nn.Linear) -> None:
    """Physical priors: unit-ish angles, var 1.0, mean C-alpha spacing 3.77 A.

    The bias mirrors the legacy convention exactly. The weights get a tiny
    (1e-3) noise instead of exact zeros: the legacy model routed gradients
    around its zero-initialized output layer via the SpatialAttentionPooler,
    which this baseline removes -- with exact zeros, no geometry/3D gradient
    could reach the backbone at step 0. The noise keeps initial predictions
    at the physical priors while opening the gradient path from all losses.
    """
    nn.init.normal_(out_layer.weight, mean=0.0, std=1e-3)
    out_layer.bias.data = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 3.77, 0.0])


class GaussianGeometryHead(nn.Module):
    """1D track: final ESM-2+LoRA representations -> [B, L, 8] Gaussian geometry.

    Decoupled from the 2D track on purpose: swapping in a von Mises head or an
    MC-Dropout variant only requires replacing this module.
    """

    def __init__(self, d_in: int = 1280, hidden: int = 128):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, hidden)
        self.out = nn.Linear(hidden, 8)
        init_gaussian_geometry_bias(self.out)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.proj(self.norm(h)))
        out = self.out(x)
        # fp32 island inside the autocast region: the unit-vector
        # normalization (F.normalize) and softplus must never run in bf16 --
        # the (sin, cos) means and mu_d feed the Gaussian NLL (exp(-logvar))
        # and the differentiable NeRF directly, where bf16's ~3 decimal
        # digits of mantissa visibly corrupt geometry. The autocast guard
        # makes this structural rather than trusting elementwise-op dtype
        # propagation.
        with torch.autocast(device_type=out.device.type, enabled=False):
            out = out.float()
            mu_theta = F.normalize(out[..., 0:2], p=2, dim=-1)
            mu_tau = F.normalize(out[..., 3:5], p=2, dim=-1)
            mu_d = F.softplus(out[..., 6:7])
            return torch.cat(
                [mu_theta, out[..., 2:3], mu_tau, out[..., 5:6], mu_d, out[..., 7:8]],
                dim=-1,
            )


class DistogramHead(nn.Module):
    """2D track: pair features -> symmetrized 64-bin distance logits."""

    def __init__(self, d_pair: int = 128, bins: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_pair, d_pair),
            nn.GELU(),
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, bins),
        )

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        logits = self.mlp(pair)
        return (logits + logits.transpose(1, 2)) / 2.0
