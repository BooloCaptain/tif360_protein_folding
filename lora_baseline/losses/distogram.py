"""Distogram cross-entropy over 64 distance bins (2-22 A).

Per-pair CE, averaged as a seq-weighted mean: label smoothing 0.05;
sequence-separation weight 1 + scale * clamp(sep / ref, 0, 1); optional
contact upweight (contact_weight on pairs closer than contact_threshold);
the i == j diagonal is excluded (self-distances carry no information).
Per-protein mean then batch mean, with the seq weights in the denominator
so the loss reads in true nats and stays length-invariant.

contact_weight is a target-dependent CE weight: it shifts the learned
optimum to q*(b|s) ~ w(b) * p_true(b|s), so any value above 1.0 inflates
the predicted odds of contact bins. Keep 1.0 when the distogram is
consumed as calibrated probabilities (refinement entropy cutoffs, soft
contact potentials).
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
    contact_weight: float = 1.0,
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

    seq_idx = torch.arange(L, device=device)
    seq_sep = torch.abs(seq_idx.unsqueeze(0) - seq_idx.unsqueeze(1))
    seq_weight = 1.0 + seq_weight_scale * torch.clamp(
        seq_sep.float() / seq_weight_ref, 0.0, 1.0
    )

    # Pair validity: both residues present AND i != j (the diagonal carries
    # no structural information).
    pair_valid = (mask_1d.unsqueeze(-1) * mask_1d.unsqueeze(-2)).bool() & (seq_sep > 0)
    target_bins_masked = target_bins.clone()
    target_bins_masked[~pair_valid] = -100  # ignore index

    raw_loss = F.cross_entropy(
        disto_logits.float().permute(0, 3, 1, 2),
        target_bins_masked,
        ignore_index=-100,
        reduction='none',
        label_smoothing=label_smoothing,
    )

    is_contact = target_pdists < contact_threshold
    class_weight = torch.where(
        is_contact, torch.full_like(target_pdists, contact_weight),
        torch.ones_like(target_pdists),
    )

    weighted = raw_loss * seq_weight * class_weight

    # Per-protein seq-weighted mean, then batch mean: the loss reads in true
    # nats and long proteins (mean seq weight up to ~4.6x) cannot dominate.
    valid = pair_valid.float()
    denom = (seq_weight * valid).sum(dim=(1, 2)).clamp(min=1.0)
    per_protein = (weighted * valid).sum(dim=(1, 2)) / denom
    return per_protein.mean()
