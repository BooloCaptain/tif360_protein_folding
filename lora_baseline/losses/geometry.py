"""Gaussian NLL on (sin, cos) unit vectors and scalar distances, plus the
bounded "compass" angular MSE that blocks the variance-inflation escape
hatch: the NLL alone is minimized by claiming high variance, which shrinks
the gradient on mu by exp(-logvar); the compass keeps a direct, bounded
pull on the mean direction.

For unit vectors, MSE = 1 - cos(delta), so the compass adds lambda_mse to
the mu-gradient weight without moving the optimal mean direction or the
logvar stationary point (logvar* = log E[1 - cos(delta)]).

Formulation:
    NLL      = 0.5 * exp(-logvar) * MSE + 0.5 * logvar,  logvar clamped to +/- 4
    compass  = masked mean of (MSE_theta + MSE_tau) on the raw unit vectors
    geometry = NLL + lambda_mse * compass        (lambda_mse = 0.1)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def gaussian_nll_loss(pred_1d: torch.Tensor, target_angles: torch.Tensor,
                      target_distances: torch.Tensor, mask_1d: torch.Tensor,
                      logvar_clamp: float = 4.0,
                      lambda_mse: float = 0.1) -> torch.Tensor:
    """pred_1d: [B, L, 8]; target_angles: [B, L, 4]; target_distances: [B, L]; mask_1d: [B, L]."""
    mu_theta = pred_1d[..., 0:2]
    logvar_theta = pred_1d[..., 2:3]
    mu_tau = pred_1d[..., 3:5]
    logvar_tau = pred_1d[..., 5:6]
    mu_d = pred_1d[..., 6:7]
    logvar_d = pred_1d[..., 7:8]

    logvar_theta = torch.clamp(logvar_theta, min=-logvar_clamp, max=logvar_clamp)
    logvar_tau = torch.clamp(logvar_tau, min=-logvar_clamp, max=logvar_clamp)
    logvar_d = torch.clamp(logvar_d, min=-logvar_clamp, max=logvar_clamp)

    target_theta = target_angles[..., 0:2]
    target_tau = target_angles[..., 2:4]
    target_d = target_distances.unsqueeze(-1)

    def nll(mu, target, logvar):
        mse = F.mse_loss(mu, target, reduction='none')
        if mse.shape[-1] > 1:
            mse = mse.mean(dim=-1, keepdim=True)
        return 0.5 * torch.exp(-logvar) * mse + 0.5 * logvar

    loss_theta = nll(mu_theta, target_theta, logvar_theta)
    loss_tau = nll(mu_tau, target_tau, logvar_tau)
    loss_d = nll(mu_d, target_d, logvar_d)

    total_nll = (loss_theta + loss_tau + loss_d).squeeze(-1)
    mask = mask_1d.float()
    final_nll = (total_nll * mask).sum() / mask.sum().clamp(min=1.0)

    # Decoupled compass: pure MSE on unit vectors (max error 4.0, cannot explode).
    compass_theta = F.mse_loss(mu_theta, target_theta, reduction='none').mean(dim=-1)
    compass_tau = F.mse_loss(mu_tau, target_tau, reduction='none').mean(dim=-1)
    final_compass = ((compass_theta + compass_tau) * mask).sum() / mask.sum().clamp(min=1.0)

    return final_nll + lambda_mse * final_compass
