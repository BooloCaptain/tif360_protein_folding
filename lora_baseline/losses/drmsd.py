"""Sliding-window L1 dRMSD over reconstructed coordinates.

Absolute (L1) pairwise distance error restricted to sequence separations
in (0, window]; a pair (i, j) must be UNBROKEN (no masked residue between
the endpoints -- across a gap the NeRF must hallucinate bridging geometry,
so the across-gap distance is unlearnable noise); per-protein mean then
batch mean.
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
    window_mask = (seq_sep > 0) & (seq_sep <= window)   # [L, L]

    valid = mask_1d.unsqueeze(-1).bool() & mask_1d.unsqueeze(-2).bool()

    # Unbroken-chain mask via prefix sums: cum[i] counts masked residues in
    # [0, i]; for valid endpoints, cum[i] == cum[j] means no masked residue
    # lies strictly between i and j.
    invalid_cum = torch.cumsum((mask_1d == 0).to(torch.int32), dim=1)
    unbroken = invalid_cum.unsqueeze(2) == invalid_cum.unsqueeze(1)

    final_mask = (window_mask & valid & unbroken).float()

    # Defensive zero-masking (never 0 * NaN): a NaN in `error` must not
    # propagate through the mask if any coordinate pair ever degenerates.
    error = torch.where(final_mask > 0, error, torch.zeros_like(error))
    per_protein = error.sum(dim=(1, 2)) / final_mask.sum(dim=(1, 2)).clamp(min=1.0)
    return per_protein.mean()
