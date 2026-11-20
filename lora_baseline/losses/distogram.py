"""Distogram cross-entropy over 64 distance bins (2-22 A).

Exact legacy weighting: label smoothing 0.05; sequence-separation weight
1 + scale * clamp(sep / ref, 0, 1); contacts (< threshold A) weighted 2x;
per-protein mean then batch mean so long proteins do not dominate.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def distogram_cross_entropy(
    disto_logits: torch.Tensor,
    target_coords: torch.Tensor,
    mask_1d: torch.Tensor,
    num_bins: int = 64,
    dist_min: float = 2.0,
    dist_max: float = 22.0,
    label_smoothing: float = 0.05,
    contact_threshold: float = 8.0,
    seq_weight_scale: float = 4.0,
    seq_weight_ref: float = 100.0,
) -> torch.Tensor:
    """disto_logits: [B, L, L, bins]; target_coords: [B, L, 3]; mask_1d: [B, L]."""
    B, L, _ = target_coords.shape
    device = disto_logits.device

    diff = target_coords.unsqueeze(2) - target_coords.unsqueeze(1)
    target_pdists = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)

    target_bins = torch.floor((target_pdists - dist_min) / (dist_max - dist_min) * num_bins).long()
    target_bins = torch.clamp(target_bins, min=0, max=num_bins - 1)

    mask_2d = mask_1d.unsqueeze(-1) * mask_1d.unsqueeze(-2)
    target_bins_masked = target_bins.clone()
    target_bins_masked[mask_2d == 0] = -100  # ignore index

    # NOTE: the historical degenerate-input guard
    #   `if (target_bins_masked == -100).all(): return torch.tensor(0.0, ...)`
    # was removed: branching on a GPU tensor is a full device sync every
    # microbatch. The unguarded path is semantically equivalent for the
    # all-masked case: F.cross_entropy(ignore_index=-100, reduction='none')
    # yields exact zeros, the per-protein denominators below are clamped to
    # 1.0, so the loss is exactly 0.0 and its gradient contribution is exactly
    # zero -- identical to the leaf-tensor the guard used to return.

    raw_loss = F.cross_entropy(
        disto_logits.float().permute(0, 3, 1, 2),
        target_bins_masked,
        ignore_index=-100,
        reduction='none',
        label_smoothing=label_smoothing,
    )

    seq_idx = torch.arange(L, device=device)
    seq_sep = torch.abs(seq_idx.unsqueeze(0) - seq_idx.unsqueeze(1)).float().unsqueeze(0)
    seq_weight = 1.0 + seq_weight_scale * torch.clamp(seq_sep / seq_weight_ref, 0.0, 1.0)

    is_contact = target_pdists < contact_threshold
    class_weight = torch.where(is_contact, 2.0, 1.0)

    weighted = raw_loss * seq_weight * class_weight

    # Batch-safe averaging: per-protein mean, then mean over the batch.
    valid = (target_bins_masked != -100).float()
    per_protein = (weighted * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
    return per_protein.mean()
