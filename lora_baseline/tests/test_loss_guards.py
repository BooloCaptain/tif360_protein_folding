"""Regression tests for the loss/data-quality guards.

Covers:
  1. Distogram CE with uniform logits == ln(num_bins) exactly: the
     per-protein denominator must carry the seq weights and the
     i == j diagonal must be excluded.
  2. The diagonal is really excluded (confident-correct off-diagonal
     logits, confidently-wrong diagonal logits -> loss ~ 0).
  3. sliding_window_drmsd matches a brute-force reference that drops
     pairs straddling masked residues.
  4. The dataset masks residues with non-finite coords and chain-break
     CA-CA bonds even when the record's mask string marks them present.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..data.dataset import ProteinDataset
from ..losses import distogram_cross_entropy, sliding_window_drmsd


def test_uniform_logits_loss_is_ln_bins():
    """With uniform logits every pair's CE is ln(bins) regardless of the
    target bin, so a correctly normalized weighted mean must return
    exactly ln(bins). contact_weight=1.0: any contact upweight would
    inflate the result by the contact fraction."""
    torch.manual_seed(0)
    B, L, bins = 2, 200, 64
    coords = torch.randn(B, L, 3) * 10.0
    mask = torch.ones(B, L)
    logits = torch.zeros(B, L, L, bins)
    loss = distogram_cross_entropy(logits, coords, mask, num_bins=bins,
                                   contact_weight=1.0)
    assert torch.allclose(loss, torch.tensor(math.log(bins)), atol=1e-4), float(loss)


def test_diagonal_excluded():
    # Two residues 10 A apart -> off-diagonal true bin 25; diagonal true
    # bin 0. Confident-correct off-diagonal, confidently-wrong diagonal:
    # the loss is ~0 only if the diagonal is excluded.
    L, bins = 2, 64
    coords = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]])
    mask = torch.ones(1, L)
    logits = torch.full((1, L, L, bins), -20.0)
    logits[..., 25] = 20.0                       # correct for (0,1)/(1,0)
    logits[0, 0, 0, 63] = 20.0                   # wrong for the diagonal
    logits[0, 1, 1, 63] = 20.0
    loss = distogram_cross_entropy(logits, coords, mask, num_bins=bins,
                                  label_smoothing=0.0)
    assert float(loss) < 1e-3, float(loss)


def test_contact_weight_scale():
    """contact_weight=1.0 must not change the loss on an all-far target
    (no contacts); the knob only touches <threshold pairs."""
    torch.manual_seed(2)
    L, bins = 32, 64
    # residues spread along x: all pairwise distances >= 8 A
    coords = torch.zeros(1, L, 3)
    coords[0, :, 0] = torch.arange(L, dtype=torch.float32) * 10.0
    mask = torch.ones(1, L)
    logits = torch.randn(1, L, L, bins)
    l1 = distogram_cross_entropy(logits, coords, mask, num_bins=bins,
                                 contact_weight=1.0)
    l2 = distogram_cross_entropy(logits, coords, mask, num_bins=bins,
                                 contact_weight=2.0)
    assert torch.allclose(l1, l2, atol=1e-6), (float(l1), float(l2))


def test_drmsd_matches_bruteforce_with_gap_rule():
    torch.manual_seed(1)
    B, L, window = 3, 24, 16
    pred = torch.randn(B, L, 3)
    true = torch.randn(B, L, 3)
    mask = torch.ones(B, L)
    mask[0, 10] = 0.0        # internal gap in protein 0
    mask[1, :] = 0.0         # fully masked protein -> loss 0
    mask[2, 5:9] = 0.0       # 4-residue gap in protein 2

    loss = sliding_window_drmsd(pred, true, mask, window=window)

    per_protein = []
    for b in range(B):
        num, den = 0.0, 0
        for i in range(L):
            for j in range(L):
                sep = abs(i - j)
                if not (0 < sep <= window):
                    continue
                if mask[b, i] == 0 or mask[b, j] == 0:
                    continue
                lo, hi = min(i, j), max(i, j)
                if (mask[b, lo:hi + 1] == 0).any():
                    continue  # straddles a gap
                pi = torch.cdist(pred[b, i:i + 1], pred[b, j:j + 1])
                ti = torch.cdist(true[b, i:i + 1], true[b, j:j + 1])
                num += float(torch.abs(pi - ti))
                den += 1
        per_protein.append(num / max(den, 1))
    ref = float(np.mean(per_protein))
    assert abs(float(loss) - ref) < 1e-4, (float(loss), ref)


def _fake_record(L=24):
    rng = np.random.RandomState(0)
    # gentle zig-zag chain with ~3.8 A spacing (all bonds in [2, 4.5] A)
    coords = np.zeros((L, 3), dtype=np.float32)
    step = np.array([3.8, 0.0, 0.0], dtype=np.float32)
    for i in range(1, L):
        pert = rng.randn(3).astype(np.float32) * 0.15
        coords[i] = coords[i - 1] + step + pert
    coords[5] = np.nan                      # SCN says present, pickle says NaN
    coords[10] = coords[9] + np.array([26.0, 0.0, 0.0], dtype=np.float32)
    return {
        "primary": "ACDEFGHIKLMNPQRSTVWYACDE",
        "coords": coords,
        "masks": "+" * L,
    }


def test_dataset_masks_corrupt_residues():
    rec = _fake_record()
    ds = ProteinDataset({"train-eval": [rec]}, split="train-eval")
    item = ds[0]
    mask = item["mask_1d"]
    # NaN-coord residue + cascade (5..8, plus 9 via the NaN backfill bond)
    assert (mask[5:9] == 0.0).all()
    # chain-break residue + cascade (10..13)
    assert (mask[10:14] == 0.0).all()
    # clean N-terminal residues stay supervised
    assert mask[0:5].min() == 1.0
    # no non-finite or unphysical target is ever supervised
    valid_d = item["distances"][mask == 1.0]
    assert np.isfinite(valid_d).all()
    assert (valid_d >= 2.0).all() and (valid_d <= 4.5).all()
    assert np.isfinite(item["angles"][mask == 1.0]).all()
