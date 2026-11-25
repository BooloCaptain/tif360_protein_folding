"""Batched K-sample SDE inference & probabilistic metrics."""

from __future__ import annotations

import numpy as np
import torch

from mini_simplefold.flow import sample
from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT

from conftest import make_cfg


def test_batched_k4_sampling_finite():
    """K=4 batched sampling returns finite [B, K, L, 3] coordinates."""
    cfg = make_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).eval()
    B, L = 3, 32
    esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16).to(device)
    valid = torch.ones(B, L, device=device)
    valid[0, -4:] = 0                       # ragged validity
    with torch.autocast(device_type=device.type, enabled=False):
        tokens = model.project_esm(esm_emb)
    for sampler in ("ode", "sde"):
        out = sample(model, tokens, valid, cfg, num_samples=4,
                     sampler=sampler, steps=10)
        assert out.shape == (B, 4, L, 3)
        assert torch.isfinite(out).all(), f"non-finite coords ({sampler})"
        # Padded rows exactly zero.
        pad = (valid <= 0)
        assert (out[pad[:, None].expand_as(out[..., 0])] == 0).all() or \
            out[pad].abs().max() == 0


def test_plddt_logits_returned_when_enabled():
    cfg = make_cfg(use_plddt_head=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).eval()
    B, L = 2, 24
    esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16).to(device)
    valid = torch.ones(B, L, device=device)
    with torch.autocast(device_type=device.type, enabled=False):
        tokens = model.project_esm(esm_emb)
    coords, plddt = sample(model, tokens, valid, cfg, num_samples=2,
                           sampler="sde", steps=8, return_plddt=True)
    assert coords.shape == (B, 2, L, 3)
    assert plddt.shape[:3] == (B, 2, L)
    assert plddt.shape[3] == cfg.model.plddt_bins
    assert torch.isfinite(plddt).all()


def test_aleatoric_spread_metrics():
    """Pairwise-distance std / Kabsch RMSF on synthetic ensembles."""
    from mini_simplefold.evaluate import _aleatoric_spread

    rng = np.random.RandomState(0)
    base = rng.randn(40, 3)
    # Identical samples -> zero spread.
    same = [base.copy() for _ in range(4)]
    m = _aleatoric_spread(same)
    assert m["sigma_bar_d"] < 1e-8 and m["rmsf"] < 1e-8
    # Growing noise -> growing spread.
    noisy = [base + 0.1 * k * rng.randn(40, 3) for k in range(4)]
    m2 = _aleatoric_spread(noisy)
    assert m2["sigma_bar_d"] > m["sigma_bar_d"]
    assert m2["rmsf"] > m["rmsf"]
    # K=1 -> NaN (undefined).
    m3 = _aleatoric_spread([base])
    assert np.isnan(m3["sigma_bar_d"])


def test_tau_sweep_changes_spread():
    """Higher Langevin temperature -> larger within-model spread."""
    cfg = make_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).eval()
    B, L = 2, 32
    esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16).to(device)
    valid = torch.ones(B, L, device=device)
    with torch.autocast(device_type=device.type, enabled=False):
        tokens = model.project_esm(esm_emb)
    spreads = []
    for tau in (0.01, 1.0):
        g = torch.Generator(device=device)
        g.manual_seed(7)
        out = sample(model, tokens, valid, cfg, num_samples=4,
                      sampler="sde", tau=tau, steps=12, generator=g)
        # Within-sample-pair distance std across the K copies.
        D = torch.stack([torch.cdist(out[:, k], out[:, k])
                         for k in range(4)])
        spreads.append(float(D.std(axis=0).mean()))
    assert spreads[1] > spreads[0], \
        f"tau=1.0 spread {spreads[1]} should exceed tau=0.01 {spreads[0]}"
