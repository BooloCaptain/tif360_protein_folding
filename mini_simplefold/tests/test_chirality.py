"""Signed triple-product chirality loss: antisymmetry, masking, grads."""

from __future__ import annotations

import pytest
import torch

from mini_simplefold.flow import (
    apply_rotation, chirality_loss, random_proper_rotation, signed_chirality,
)

from conftest import make_cfg, make_protein


def _batch(L=40, B=3, seed=0):
    coords, masks = [], []
    for b in range(B):
        c, m = make_protein(L, seed=seed + b)
        coords.append(torch.tensor(c))
        masks.append(torch.tensor(m))
    return torch.stack(coords), torch.stack(masks)


def test_chirality_antisymmetric_under_reflection():
    """c_i(-X) = -c_i(X) exactly (the mirror discriminator)."""
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    c_pos, mask = signed_chirality(x, valid, seg)
    c_neg, mask_neg = signed_chirality(-x, valid, seg)
    assert torch.allclose(c_pos, -c_neg, atol=1e-6)
    assert torch.equal(mask, mask_neg)
    assert (mask > 0).all()          # fully valid chains: every 4-tuple live


def test_chirality_bounded_and_nonconstant():
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    c, mask = signed_chirality(x, valid, seg)
    assert c.abs().max() <= 1.0 + 1e-5      # normalized triple product
    # The synthetic chain is a PERFECT helix: c_i is a large CONSTANT
    # (right-handed CA-trace signature) -- an informative handedness signal.
    assert c.abs().mean() > 0.1
    assert (c.std(dim=1) < 1e-4).all()


def test_chirality_proper_rotation_invariance():
    """Proper SO(3) rotations preserve signed volumes exactly (so the
    multi-copy augmentation target stays valid)."""
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    c, _ = signed_chirality(x, valid, seg)
    R = random_proper_rotation(x.shape[0], x.device)
    c_rot, _ = signed_chirality(apply_rotation(x, R), valid, seg)
    assert torch.allclose(c, c_rot, atol=1e-5)


def test_chirality_loss_zero_on_identity_and_positive_on_mirror():
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    l_same = chirality_loss(x, x, valid, seg)
    l_mirror = chirality_loss(-x, x, valid, seg)
    assert float(l_same.max()) < 1e-10
    assert float(l_mirror.min()) > 0.1       # reflection is penalized hard


def test_chirality_gap_straddling_tuples_masked():
    """4-tuples crossing an internal gap (segment break) contribute 0."""
    B, L = 1, 40
    coords, mask = make_protein(L, seed=3, gap=20)
    x = torch.tensor(coords)[None]
    valid = torch.tensor(mask)[None]
    # segment ids: break at the gap
    seg = torch.zeros(B, L, dtype=torch.long)
    seg[0, 21:] = 1
    c, m = signed_chirality(x, valid, seg)
    # tuples (i..i+3) with i in [18..20] straddle the gap -> masked
    assert m[0, 18] == 0 and m[0, 19] == 0 and m[0, 20] == 0
    assert m[0, 0] == 1 and m[0, 25] == 1
    # Masked loss: the multi-scale loss averages the per-stride masked
    # MSE (k in {1, 2, 4}); verify against a manual per-stride computation.
    from mini_simplefold.models.simplefold_dit import stride_chirality
    l = chirality_loss(-x, x, valid, seg)
    per_stride = []
    for k in (1, 2, 4):
        c_pred, m_k = stride_chirality(-x, valid, seg, k)
        c_true, _ = stride_chirality(x, valid, seg, k)
        per_stride.append((((c_pred - c_true) ** 2) * m_k).sum()
                          / m_k.sum())
    manual = torch.stack(per_stride).mean()
    assert torch.allclose(l, manual[None], atol=1e-6)


def test_chirality_loss_finite_grads():
    """Gradients flow through the 1-step clean estimate path."""
    torch.manual_seed(0)
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    x_pred = (x + 0.1 * torch.randn_like(x)).requires_grad_(True)
    l = chirality_loss(x_pred, x, valid, seg).mean()
    l.backward()
    assert x_pred.grad is not None
    assert torch.isfinite(x_pred.grad).all()
    assert x_pred.grad.abs().sum() > 0


def test_training_step_includes_chiral_loss():
    """training_step logs loss_chiral and the total includes the term."""
    from mini_simplefold.flow import build_multicopy_batch, training_step
    from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT

    cfg = make_cfg(use_pair_bias=True, lambda_chiral=2.0)
    model = MiniSimpleFoldDiT(cfg)
    B, L = 2, 24
    coords = torch.rand(B, L, 3) * 10
    valid = torch.ones(B, L)
    esm = torch.randn(B, L, 1280)
    seg = torch.zeros(B, L, dtype=torch.long)
    mc = build_multicopy_batch(model, coords, valid, esm, cfg)
    out = training_step(model, mc, coords, seg, cfg)
    assert "loss_chiral" in out
    assert torch.isfinite(out["loss_chiral"]).all()
    # lambda_chiral = 0 disables cleanly
    cfg0 = make_cfg(use_pair_bias=True, lambda_chiral=0.0)
    mc0 = build_multicopy_batch(model, coords, valid, esm, cfg0)
    out0 = training_step(model, mc0, coords, seg, cfg0)
    assert "loss_chiral" not in out0
