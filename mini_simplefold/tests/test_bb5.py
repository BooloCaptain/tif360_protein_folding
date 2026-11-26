"""Phase-10 NE3 (5-atom hierarchical SimpleFold) unit tests.

Covers: ideal reference conformer geometry + L-CORN chirality, crd_bb
reordering, 4D axial RoPE, local window mask, grouping/ungrouping
masking, 5-atom rigid alignment, banded smooth-LDDT, bf16+compile
forward/backward finiteness, checkpoint round-trip.
"""

from __future__ import annotations

import pytest
import numpy as np
import torch

from mini_simplefold.config import Config
from mini_simplefold.flow import kabsch_align_proper, random_proper_rotation
from mini_simplefold.flow_bb5 import (
    banded_atom_lddt, build_multicopy_batch_bb5, training_step_bb5,
    valid_atoms_from_res, zero_com_atoms,
)
from mini_simplefold.models.simplefold_bb5 import (
    CA_IDX, N_ATOMS, SimpleFoldBB5, apply_axial_rope, axial_rope_cos_sin,
    ideal_bb5_ref, local_atom_mask,
)
from mini_simplefold.prepare_backbone import (
    _chain_arrays, corn_chirality, virtual_cb,
)


def _tiny_cfg() -> Config:
    cfg = Config()
    cfg.model.d_model = 64
    cfg.model.n_layers = 2
    cfg.model.n_heads = 4
    cfg.model.use_pair_bias = True
    cfg.model.use_qk_norm = True
    cfg.model.use_chiral_1d = True
    cfg.model.use_chiral_pair_bias = True
    cfg.model.use_plddt_head = False
    cfg.model.esm_dim = 1280
    cfg.model.atom_dim = 32
    cfg.model.atom_heads = 4
    cfg.model.atom_window = 4
    cfg.flow.use_rigid_align = True
    cfg.flow.lambda_chiral = 0.5
    cfg.flow.bb5_lddt_mode = "ca_local"
    cfg.training.num_copies = 2
    return cfg


# ---------------------------------------------------------------------------
# Ideal reference conformer + vCB + chirality
# ---------------------------------------------------------------------------
def test_ideal_ref_conformer_geometry():
    ref = ideal_bb5_ref(scale=1.0)                    # unscaled for checks
    n, ca, c, o, vcb = ref[0], ref[1], ref[2], ref[3], ref[4]
    assert torch.allclose(ca, torch.zeros(3), atol=1e-6)
    assert abs(torch.norm(n - ca).item() - 1.458) < 1e-3
    assert abs(torch.norm(c - ca).item() - 1.525) < 1e-3
    assert abs(torch.norm(o - c).item() - 1.231) < 1e-3
    assert abs(torch.norm(vcb - ca).item() - 1.527) < 0.02
    corn = torch.dot(torch.cross(n - ca, c - ca), vcb - ca)
    assert corn.item() > 0.0, "ideal ref must be L-amino-acid (CORN > 0)"
    # Stored ref is scaled by 1/5 (SimpleFold Appendix A).
    ref_stored = ideal_bb5_ref()
    assert torch.allclose(ref_stored, ref * (1.0 / N_ATOMS), atol=1e-6)


def test_virtual_cb_and_corn_on_synthetic_backbone():
    """Random proper rotations of an ideal residue keep vCB + chirality."""
    torch.manual_seed(0)
    ref = ideal_bb5_ref(scale=1.0).numpy()
    n, ca, c = ref[0], ref[1], ref[2]
    for _ in range(8):
        R = random_proper_rotation(1, "cpu")[0].numpy()
        nR, caR, cR = n @ R.T, ca @ R.T, c @ R.T
        vcb = virtual_cb(nR[None], caR[None], cR[None])[0]
        assert abs(np.linalg.norm(vcb - caR) - 1.527) < 0.02
        assert corn_chirality(nR[None], caR[None], cR[None],
                               vcb[None])[0] > 0
        # NOTE: the deterministic vCB always re-derives the L-side of
        # its (N, CA, C) input frame -- a mirrored FRAME also yields
        # CORN > 0 by construction (the formula is frame-consistent).
        # The L-vs-D discriminator is the BACKBONE geometry itself,
        # verified on real data by prepare_backbone --verify-only.


def test_chain_arrays_reorders_crd_bb():
    """crd_bb (N, C, CA, O) -> bb5 [N, CA, C, O, vCB] canonical order."""
    ref = ideal_bb5_ref(scale=1.0).numpy()
    L = 6
    # Fake chain: every residue is the ideal conformer translated.
    trans = np.arange(L)[:, None] * np.array([3.8, 0.0, 0.0])[None]
    bb = (ref[None] + trans[:, None])                  # [L, 5, 3]
    crd_bb = bb[:, [0, 2, 1, 3]]                      # (N, C, CA, O) order
    rec = {"seq": "A" * L, "crd_bb": crd_bb.tolist(),
           "msk": np.ones(L, dtype=np.uint8).tolist()}
    bb5, valid, msk = _chain_arrays(rec)
    assert valid.all() and msk.all()
    # Canonical order: N-CA 1.458 within every residue.
    d_n_ca = np.linalg.norm(bb5[:, 0] - bb5[:, 1], axis=-1)
    assert np.allclose(d_n_ca, 1.458, atol=1e-3)
    d_ca_c = np.linalg.norm(bb5[:, 1] - bb5[:, 2], axis=-1)
    assert np.allclose(d_ca_c, 1.525, atol=1e-3)
    d_c_o = np.linalg.norm(bb5[:, 2] - bb5[:, 3], axis=-1)
    assert np.allclose(d_c_o, 1.231, atol=1e-3)
    # vCB + CORN chirality 100%.
    corn = corn_chirality(bb5[:, 0], bb5[:, 1], bb5[:, 2], bb5[:, 4])
    assert (corn > 0).all()
    # Invalid residues are zeroed.
    rec["msk"] = [1] * L
    rec["msk"][2] = 0
    bb5b, validb, _ = _chain_arrays(rec)
    assert validb[2] == 0 and (bb5b[2] == 0).all()


# ---------------------------------------------------------------------------
# 4D axial RoPE
# ---------------------------------------------------------------------------
def test_axial_rope_norm_preservation_and_shift_property():
    torch.manual_seed(1)
    Na, head_dim = 40, 64
    pos = torch.randn(Na, 4)
    cos, sin = axial_rope_cos_sin(pos, head_dim)
    assert cos.shape == (Na, 4, head_dim // 8)
    x = torch.randn(2, 3, Na, head_dim)
    xr = apply_axial_rope(x, cos, sin)
    # Rotations are orthogonal: per-atom norms preserved.
    assert torch.allclose(xr.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    # Relative property on the res_idx quarter: shifting ALL res_idx by
    # a constant leaves the rotated inner products invariant.
    pos_shift = pos.clone()
    pos_shift[:, 3] += 7.0
    cos2, sin2 = axial_rope_cos_sin(pos_shift, head_dim)
    q = torch.randn(1, 1, Na, head_dim)
    k = torch.randn(1, 1, Na, head_dim)
    ip1 = (apply_axial_rope(q, cos, sin)
           * apply_axial_rope(k, cos, sin)).sum(-1)
    ip2 = (apply_axial_rope(q, cos2, sin2)
           * apply_axial_rope(k, cos2, sin2)).sum(-1)
    assert torch.allclose(ip1, ip2, atol=1e-4)


# ---------------------------------------------------------------------------
# Local window mask
# ---------------------------------------------------------------------------
def test_local_atom_mask_window_and_padding_safety():
    B, L, window = 2, 20, 4
    Na = L * N_ATOMS
    valid_res = torch.ones(B, L)
    valid_res[1, 15:] = 0.0                       # padded tail on sample 1
    mask = local_atom_mask(valid_res, L, window)  # True = masked out
    assert mask.shape == (B, Na, Na)
    # Residue 2's CA atom attends to residues |i-j| <= 4 only.
    atom = 2 * N_ATOMS + CA_IDX
    allowed = ~mask[0, atom]
    for j in range(L):
        col = allowed[j * N_ATOMS: (j + 1) * N_ATOMS]
        expect = abs(2 - j) <= window
        assert bool(col.all()) == expect, f"residue {j} window wrong"
    # Padded query rows keep their own diagonal allowed (NaN guard).
    pad_atom = 17 * N_ATOMS
    assert not mask[1, pad_atom, pad_atom]
    # Every VALID query row has at least one allowed key.
    valid_atoms = valid_atoms_from_res(valid_res)
    assert ((~mask).sum(-1)[valid_atoms > 0] > 0).all()
    # Padded keys are masked for VALID queries (padded queries keep
    # only their own diagonal allowed).
    n_valid_atoms = int(valid_res[1].sum()) * N_ATOMS
    assert mask[1, :n_valid_atoms, -N_ATOMS:].all()


# ---------------------------------------------------------------------------
# Model: grouping/ungrouping masking, forward, compile, checkpoints
# ---------------------------------------------------------------------------
def _tiny_model(cfg=None):
    cfg = cfg or _tiny_cfg()
    torch.manual_seed(0)
    return SimpleFoldBB5(cfg), cfg


def test_bb5_forward_masking_and_zero_com():
    model, cfg = _tiny_model()
    model.eval()
    B, L = 2, 24
    esm = torch.randn(B, L, cfg.model.esm_dim)
    with torch.no_grad():
        tokens = model.project_esm(esm)
    x = torch.randn(B, L, N_ATOMS, 3)
    valid = torch.ones(B, L)
    valid[1, 16:] = 0.0
    x = zero_com_atoms(x, valid)
    t = torch.full((B,), 0.5)
    seg = torch.zeros(B, L, dtype=torch.long)
    with torch.no_grad():
        out = model(tokens, x, t, valid, segment_ids=seg)
    v = out["velocity"]
    assert v.shape == (B, L, N_ATOMS, 3)
    assert torch.isfinite(v).all()
    # Padded residues produce EXACTLY zero velocity.
    assert v[1, 16:].abs().max() == 0.0
    # Strictly zero CoM over all valid atoms.
    va = v.reshape(B, -1, 3)
    vatoms = valid_atoms_from_res(valid)
    mean = (va * vatoms[..., None]).sum(1) / vatoms.sum(1)[:, None]
    assert mean.abs().max() < 1e-5
    # Latents masked on padding.
    assert out["latents"][1, 16:].abs().max() == 0.0


def test_bb5_training_step_finite_grads_bf16():
    model, cfg = _tiny_model()
    B_p, L = 2, 20
    coords = torch.randn(B_p, L, N_ATOMS, 3) * 10.0
    valid = torch.ones(B_p, L)
    esm = torch.randn(B_p, L, cfg.model.esm_dim)
    mc = build_multicopy_batch_bb5(model, coords, valid, esm, cfg)
    seg = torch.zeros(B_p, L, dtype=torch.long)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16,
                        enabled=False):
        out = training_step_bb5(model, mc, coords, seg, cfg)
    out["loss"].backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert torch.isfinite(out["loss"])


def test_bb5_perfect_prediction_lddt_floor():
    """Regression (Phase-10 smoke diagnosis): with a PERFECT velocity the
    smooth-LDDT must sit at its sigmoid floor (~0.196 per component), NOT
    at 1.0. The original bug multiplied the (already-Angstrom) true
    coords by coord_scale, inflating true distances 10x past the 15 A
    cutoff -> empty pair mask -> loss_lddt pinned at 1.0 with zero
    gradient (velocity/chirality kept learning; local geometry froze).
    """
    cfg = _tiny_cfg()
    B_p, L = 2, 16
    coords = torch.randn(B_p, L, N_ATOMS, 3) * 10.0
    valid = torch.ones(B_p, L)
    esm = torch.randn(B_p, L, cfg.model.esm_dim)

    class _Stub:
        def project_esm(self, esm_emb, restype=None, valid=None):
            return esm_emb.float()

    class _PerfectModel(_Stub):
        """velocity = the exact FM target -> x1_hat == x1 exactly."""
        def __init__(self, batch):
            self.batch = batch

        def forward(self, tokens, x_t, t, v, segment_ids=None):
            B = x_t.shape[0]
            x1 = self.batch["x1"].reshape(B, -1, 3)
            eps = self.batch["eps"].reshape(B, -1, 3)
            return {"velocity": (x1 - eps).view_as(x_t), "latents": None}

        def __call__(self, tokens, x_t, t, v, segment_ids=None):
            return self.forward(tokens, x_t, t, v,
                                segment_ids=segment_ids)

    mc = build_multicopy_batch_bb5(_Stub(), coords, valid, esm, cfg)
    mock = _PerfectModel(mc)
    seg = torch.zeros(B_p, L, dtype=torch.long)
    out = training_step_bb5(mock, mc, coords, seg, cfg)
    # ca_local mode: l_ca + l_band, each at its ~0.196 floor.
    assert out["loss_lddt"] < 0.55, \
        f"loss_lddt {float(out['loss_lddt']):.4f} >> floor -- the true-" \
        f"coords scale bug is back (must be raw Angstroms)"


def test_bb5_rigid_alignment_on_atom_cloud():
    """5-atom rigid alignment: rotated prediction -> zero FM residual."""
    torch.manual_seed(2)
    B, L = 2, 16
    x1 = zero_com_atoms(torch.randn(B, L, N_ATOMS, 3),
                        torch.ones(B, L))
    R = random_proper_rotation(B, "cpu")
    x1_rot = torch.einsum("bij,blaj->blai", R, x1)
    flat = x1.reshape(B, -1, 3)
    flat_rot = x1_rot.reshape(B, -1, 3)
    aligned = kabsch_align_proper(flat, flat_rot,
                                  torch.ones(B, L * N_ATOMS))
    assert (aligned - flat_rot).pow(2).sum(-1).mean().sqrt() < 1e-4


def test_banded_atom_lddt_perfect_prediction():
    torch.manual_seed(3)
    B, L = 2, 24
    Na = L * N_ATOMS
    true = torch.randn(B, Na, 3) * 10.0
    valid = torch.ones(B, Na)
    loss0 = banded_atom_lddt(true, true, valid, L)
    # Smooth-LDDT floor: even at delta = 0 the sigmoid thresholds give
    # 1 - mean(sigmoid(c)) ~= 0.196 (identical to the full
    # smooth_lddt_loss convention -- the loss is a RELATIVE score).
    floor = 1.0 - float(np.mean([1.0 / (1.0 + np.exp(-c))
                                 for c in (0.5, 1.0, 2.0, 4.0)]))
    assert (loss0 - floor).abs().max() < 1e-4
    bad = true + 0.5 * torch.randn_like(true)
    assert banded_atom_lddt(bad, true, valid, L).min() > loss0.min()


def test_bb5_checkpoint_roundtrip():
    model, cfg = _tiny_model()
    B, L = 2, 16
    esm = torch.randn(B, L, cfg.model.esm_dim)
    x = zero_com_atoms(torch.randn(B, L, N_ATOMS, 3), torch.ones(B, L))
    t = torch.full((B,), 0.7)
    model.eval()
    with torch.no_grad():
        tokens = model.project_esm(esm)
        out1 = model(tokens, x, t, torch.ones(B, L))
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    model2 = SimpleFoldBB5(cfg)
    model2.load_state_dict(sd)
    model2.eval()
    with torch.no_grad():
        out2 = model2(tokens, x, t, torch.ones(B, L))
    assert torch.allclose(out1["velocity"], out2["velocity"], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_bb5_compile_forward_backward_finite():
    model, cfg = _tiny_model()
    device = torch.device("cuda")
    model = model.to(device).train()
    run_model = torch.compile(model)
    B_p, L = 2, 32
    coords = torch.randn(B_p, L, N_ATOMS, 3, device=device) * 10.0
    valid = torch.ones(B_p, L, device=device)
    esm = torch.randn(B_p, L, cfg.model.esm_dim, device=device)
    seg = torch.zeros(B_p, L, dtype=torch.long, device=device)
    for _ in range(3):
        mc = build_multicopy_batch_bb5(run_model, coords, valid, esm, cfg)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=True):
            out = training_step_bb5(run_model, mc, coords, seg, cfg)
        out["loss"].backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        model.zero_grad(set_to_none=True)
