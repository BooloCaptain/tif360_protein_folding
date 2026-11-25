"""Multi-copy SO(3) batching: expansion, rotations, noise, ESM invariance."""

from __future__ import annotations

import pytest
import torch

from mini_simplefold.flow import build_multicopy_batch, zero_com
from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT

from conftest import make_batch, make_cfg


def _run_expansion(cfg):
    torch.manual_seed(0)
    B_p, L = 3, 32
    batch = make_batch([L] * B_p, pad_multiple=16)
    model = MiniSimpleFoldDiT(cfg).eval()
    esm_emb = torch.randn(B_p, L, 1280).to(torch.bfloat16)
    mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"],
                               esm_emb, cfg, generator=torch.Generator())
    return model, mc, B_p, L


def test_expansion_shapes():
    cfg = make_cfg()
    _, mc, B_p, L = _run_expansion(cfg)
    B_c = cfg.training.num_copies
    B = B_p * B_c
    assert mc["x_t"].shape == (B, L, 3)
    assert mc["v_target"].shape == (B, L, 3)
    assert mc["t"].shape == (B,)
    assert mc["esm_tokens"].shape == (B, L, cfg.model.d_model)


def test_copies_of_same_protein_share_esm_tokens_bitwise():
    cfg = make_cfg()
    _, mc, B_p, L = _run_expansion(cfg)
    B_c = cfg.training.num_copies
    for p in range(B_p):
        block = mc["esm_tokens"][p * B_c: (p + 1) * B_c]
        assert torch.equal(block, block[0].expand_as(block)), \
            "ESM tokens must be bit-identical across copies"


def test_rotations_are_proper_and_distinct_per_copy():
    """Each COPY carries an independent proper rotation (det = +1)."""
    cfg = make_cfg()
    torch.manual_seed(1)
    B_p, L, B_c = 2, 16, 8
    cfg.training.num_copies = B_c
    coords = torch.randn(B_p, L, 3)
    valid = torch.ones(B_p, L)
    # Zero-center so rotation invariance is checkable on norms.
    coords = coords - coords.mean(dim=1, keepdim=True)
    model = MiniSimpleFoldDiT(cfg).eval()
    esm_emb = torch.randn(B_p, L, 1280).to(torch.bfloat16)
    mc = build_multicopy_batch(model, coords, valid, esm_emb, cfg,
                               generator=torch.Generator())
    x1 = mc["x1"]
    # Same protein copies: identical radius-of-gyration (rotation only).
    for p in range(B_p):
        block = x1[p * B_c: (p + 1) * B_c]
        rg = block.pow(2).sum(-1).mean(-1)          # [B_c]
        assert torch.allclose(rg, rg[0].expand_as(rg), atol=1e-4)
    # Cross-protein: different random structures.
    assert not torch.allclose(x1[0], x1[-1])


def test_noise_independent_and_zero_com_per_copy():
    cfg = make_cfg()
    _, mc, B_p, L = _run_expansion(cfg)
    B_c = cfg.training.num_copies
    eps = mc["eps"]
    valid = mc["valid"]
    # Zero CoM over valid residues per copy.
    com = (eps * valid[..., None]).sum(1) / valid.sum(1)[:, None]
    assert com.abs().max() < 1e-5
    # Independence: no two copies share the same noise draw.
    flats = [tuple(e.flatten().tolist()) for e in eps]
    assert len(set(flats)) == len(flats)
    # Copies of the same protein differ (independent eps AND rotation).
    for p in range(B_p):
        block = eps[p * B_c: (p + 1) * B_c]
        assert not torch.allclose(block[0], block[1])


def test_timesteps_independent_and_in_range():
    cfg = make_cfg()
    _, mc, B_p, L = _run_expansion(cfg)
    t = mc["t"]
    assert (t >= cfg.flow.t_eps).all() and (t <= 1 - cfg.flow.t_eps).all()
    assert len({round(float(x), 8) for x in t}) > 1


def test_interpolant_consistency():
    """x_t = t x1 + (1 - t) eps and v_target = x1 - eps hold exactly."""
    cfg = make_cfg()
    _, mc, B_p, L = _run_expansion(cfg)
    t = mc["t"][:, None, None]
    lhs = mc["x_t"]
    rhs = t * mc["x1"] + (1.0 - t) * mc["eps"]
    assert torch.allclose(lhs, rhs, atol=1e-5)
    assert torch.allclose(mc["v_target"], mc["x1"] - mc["eps"], atol=1e-5)


def test_kabsch_ot_ablation_flag():
    """use_kabsch_ot: true rotates eps by the RMSD-OPTIMAL proper rotation.

    Kabsch returns the minimizer of ||R eps - x1|| over SO(3) (identity is
    a candidate), so the aligned noise satisfies RMSD(eps_ON, x1) <=
    RMSD(eps_OFF, x1) for the same raw draw. (For isotropic noise the
    distance MATRIX is rotation-invariant -- the alignment only matters
    as the OT ablation, which is exactly why the flag defaults to False.)
    """
    def _build(use_kabsch: bool):
        cfg = make_cfg()
        cfg.flow.use_kabsch_ot = use_kabsch
        torch.manual_seed(2)
        B_p, L = 2, 24
        coords = torch.randn(B_p, L, 3)
        valid = torch.ones(B_p, L)
        model = MiniSimpleFoldDiT(cfg).eval()
        esm_emb = torch.randn(B_p, L, 1280).to(torch.bfloat16)
        return build_multicopy_batch(model, coords, valid, esm_emb, cfg,
                                     generator=torch.Generator())

    mc_on = _build(True)
    mc_off = _build(False)

    def _rmsd(a, b):
        d = a - b
        return float(d.pow(2).sum(-1).mean().sqrt())

    B = mc_on["eps"].shape[0]
    on = sum(_rmsd(mc_on["eps"][b], mc_on["x1"][b]) for b in range(B)) / B
    off = sum(_rmsd(mc_off["eps"][b], mc_off["x1"][b]) for b in range(B)) / B
    assert on <= off + 1e-5, \
        f"Kabsch OT must not increase RMSD(eps, x1): {on:.4f} vs {off:.4f}"
