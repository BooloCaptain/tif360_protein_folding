"""Confidence-masked L-BFGS torsion refinement (decoupled, inference-only).

Exact legacy defaults: optimize (mu_theta, mu_tau) with mu_d frozen; residues
with log var(theta) < -1.0 / log var(tau) < -2.0 are rigid; attractive pairs
from the distogram expectation filtered by distance < 16.0 A and entropy < 4.0;
objective = MSE(attracted distances) + 10.0 * softened steric (ReLU(3.8 - d)^2,
excluding |i - j| <= 2); L-BFGS lr 1.0, max_iter 20, strong Wolfe, 5 outer
steps, early stop when total loss < 0.1.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import RefinementConfig
from ..models.nerf import angles_to_coords


def distogram_kinematics(disto_logits: torch.Tensor, dist_min: float = 2.0,
                         dist_max: float = 22.0):
    """Expected distances and entropy from distogram logits [B, L, L, bins]."""
    probs = F.softmax(disto_logits.float().detach(), dim=-1)
    num_bins = probs.shape[-1]
    bin_indices = torch.arange(num_bins, device=probs.device, dtype=probs.dtype)
    expected_bins = (probs * bin_indices).sum(dim=-1)
    span = (dist_max - dist_min) / num_bins
    expected_dists = expected_bins * span + dist_min
    log_probs = torch.log(probs + 1e-8)
    entropy = -(probs * log_probs).sum(dim=-1)
    return expected_dists, entropy


def softened_steric_loss(coords: torch.Tensor, clash_cutoff: float = 3.8,
                         seq_exclusion: int = 2) -> torch.Tensor:
    """Differentiable steric penalty: mean of ReLU(cutoff - d)^2 over valid pairs."""
    L = coords.shape[0]
    diff = coords.unsqueeze(1) - coords.unsqueeze(0)
    dists = torch.norm(diff + 1e-8, dim=-1)
    violations = F.relu(clash_cutoff - dists)
    seq_idx = torch.arange(L, device=coords.device)
    seq_sep = torch.abs(seq_idx.unsqueeze(0) - seq_idx.unsqueeze(1))
    valid = (seq_sep > seq_exclusion).float()
    return (violations ** 2 * valid).sum() / valid.sum().clamp(min=1.0)


def refine_structure(
    pred_means: torch.Tensor,          # [1, L, 5] or [L, 5]
    expected_dists: torch.Tensor,      # [L, L]
    log_var_theta: torch.Tensor,      # [L]
    log_var_tau: torch.Tensor,        # [L]
    entropy: torch.Tensor,            # [L, L]
    cfg: RefinementConfig,
    dist_min: float = 2.0,
    dist_max: float = 22.0,
) -> torch.Tensor:
    """Run the masked L-BFGS refinement; returns refined [L, 5] means."""
    if pred_means.dim() == 3:
        pred_means = pred_means[0]
    L = pred_means.shape[0]

    optimizable = pred_means.clone().detach().float().requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [optimizable], lr=float(cfg.lr), max_iter=int(cfg.max_iter),
        line_search_fn=cfg.line_search,
    )

    is_rigid_theta = (log_var_theta < cfg.logvar_threshold_theta).squeeze()
    is_rigid_tau = (log_var_tau < cfg.logvar_threshold_tau).squeeze()

    valid_pairs = (expected_dists < cfg.contact_cutoff) & (entropy < cfg.entropy_cutoff)
    torch.diagonal(valid_pairs).fill_(False)
    if valid_pairs.sum() == 0:
        return pred_means.detach()

    target_d = expected_dists[valid_pairs].detach().float()

    def closure():
        optimizer.zero_grad()
        coords = angles_to_coords(optimizable.unsqueeze(0))[0]
        diff = coords.unsqueeze(1) - coords.unsqueeze(0)
        current_d = torch.norm(diff + 1e-8, dim=-1)

        dist_loss = F.mse_loss(current_d[valid_pairs], target_d)
        steric = softened_steric_loss(
            coords, clash_cutoff=cfg.clash_cutoff, seq_exclusion=cfg.clash_exclusion
        )
        total = dist_loss + cfg.clash_weight * steric
        total.backward()

        if optimizable.grad is not None:
            optimizable.grad[is_rigid_theta, 0:2] = 0.0
            optimizable.grad[is_rigid_tau, 2:4] = 0.0
            optimizable.grad[:, 4] = 0.0  # bond lengths always frozen
        return total

    for _ in range(int(cfg.steps)):
        loss = optimizer.step(closure)
        if loss is None or loss.item() < cfg.early_stop_loss:
            break

    return optimizable.detach()
