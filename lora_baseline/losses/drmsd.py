"""Sliding-window L1 dRMSD over reconstructed coordinates.

Exact legacy formulation: absolute (L1) pairwise distance error restricted to
sequence separations in (0, window]; per-protein mean then batch mean.
"""

from __future__ import annotations

import torch


def sliding_window_drmsd(pred_coords: torch.Tensor, target_coords: torch.Tensor,
                        mask_1d: torch.Tensor, window: int = 16) -> torch.Tensor:
    """pred/target_coords: [B, L, 3]; mask_1d: [B, L]."""
    B, L, _ = pred_coords.shape
    device = pred_coords.device

    pred_pdists = torch.cdist(pred_coords, pred_coords)
    true_pdists = torch.cdist(target_coords, target_coords)
    error = torch.abs(pred_pdists - true_pdists)

    seq_idx = torch.arange(L, device=device)
    seq_sep = torch.abs(seq_idx.unsqueeze(0) - seq_idx.unsqueeze(1))
    window_mask = (seq_sep > 0) & (seq_sep <= window)
    window_mask = window_mask.unsqueeze(0).expand(B, -1, -1)

    valid = mask_1d.unsqueeze(-1).bool() & mask_1d.unsqueeze(-2).bool()
    final_mask = (window_mask & valid).float()

    per_protein = (error * final_mask).sum(dim=(1, 2)) / final_mask.sum(dim=(1, 2)).clamp(min=1.0)
    return per_protein.mean()
