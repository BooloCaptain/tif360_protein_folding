"""SimpleFold Appendix C.2 proper-rotation rigid alignment (Phase-10 Step 1).

Pinned properties:
  * Exact proper-rotation recovery: kabsch_align_proper(x, R @ x) == R @ x
    for random R in SO(3) (det = +1) -> zero FM loss when the model
    predicts a perfectly-shaped but globally-rotated structure.
  * Strict reflection refusal: kabsch_align_proper(x, -x) NEVER aligns
    the mirror away (large residual RMSD, signed chirality preserved,
    det(R) = +1 by construction).
  * No gradient flow through the Kabsch alignment (detached target).
  * Padding invariance and [B, L, 3] / [B, 5*L, 3] shape support.
  * Finite grads through the full use_rigid_align training step under
    bf16 autocast (+ torch.compile on CUDA).
"""

from __future__ import annotations

import pytest
import torch

from mini_simplefold.config import Config
from mini_simplefold.flow import (
    build_multicopy_batch, kabsch_align_proper, kabsch_proper_rotation,
    random_proper_rotation, training_step, velocity_mse_loss, zero_com,
)


def _random_cloud(B: int, L: int, seed: int = 0,
                  device: str = "cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, L, 3, generator=g).to(device)
    return zero_com(x, torch.ones(B, L, device=device))


def _rmsd(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).pow(2).sum(-1).mean().sqrt())


# ---------------------------------------------------------------------------
# Proper-rotation recovery
# ---------------------------------------------------------------------------
def test_kabsch_recovers_exact_proper_rotation():
    x = _random_cloud(4, 64, seed=1)
    R = random_proper_rotation(4, x.device)
    x_rot = torch.einsum("bij,blj->bli", R, x)
    aligned = kabsch_align_proper(x, x_rot)
    assert _rmsd(aligned, x_rot) < 1e-4
    # det of the recovered rotation is +1 (proper): the aligned cloud is
    # a proper rotation of src, never a reflection.
    R_rec = kabsch_proper_rotation(x, aligned)
    assert torch.allclose(torch.linalg.det(R_rec),
                          torch.ones(4), atol=1e-5)


def test_rigid_align_zero_fm_loss_for_rotated_prediction():
    """Perfect shape, wrong global rotation -> zero FM loss (App. C.2).

    The model's 1-step clean estimate x1_hat is a PERFECT structure in
    the wrong global rotation: rigid alignment rotates the ground truth
    into that frame, so the FM velocity target equals the prediction.
    """
    torch.manual_seed(0)
    B, L = 3, 48
    valid = torch.ones(B, L)
    x1 = _random_cloud(B, L, seed=2)          # zero-CoM ground truth
    eps = zero_com(torch.randn(B, L, 3), valid)
    R = random_proper_rotation(B, x1.device)
    x1_rot = torch.einsum("bij,blj->bli", R, x1)   # zero-CoM as well
    # Model's clean estimate: perfect shape, wrong rotation.
    x1_hat = x1_rot.detach()
    x1_aligned = kabsch_align_proper(x1, x1_hat, valid)
    assert _rmsd(x1_aligned, x1_hat) < 1e-4
    v_pred = (x1_rot - eps).float()
    v_target = x1_aligned - eps
    assert velocity_mse_loss(v_pred, v_target, valid).max() < 1e-6
    # Without rigid alignment the same prediction is heavily penalized.
    v_target_plain = x1 - eps
    assert velocity_mse_loss(v_pred, v_target_plain, valid).min() > 1e-2


# ---------------------------------------------------------------------------
# Reflection refusal
# ---------------------------------------------------------------------------
def test_kabsch_refuses_reflection():
    x = _random_cloud(4, 64, seed=3)
    mirror = -x
    R = kabsch_proper_rotation(x, mirror)
    assert torch.allclose(torch.linalg.det(R), torch.ones(4), atol=1e-5)
    aligned = kabsch_align_proper(x, mirror)
    # The mirror is NOT aligned away: large residual RMSD remains.
    assert _rmsd(aligned, mirror) > 0.5 * _rmsd(x, mirror)
    # Signed triple products are PRESERVED by the proper rotation
    # (handedness of src survives; the mirror target has them negated).
    def _triples(y):
        u = y[:, 1:] - y[:, :-1]
        u = u / (u.norm(dim=-1, keepdim=True) + 1e-6)
        return (torch.cross(u[:, :-2], u[:, 1:-1], dim=-1) * u[:, 2:]).sum(-1)
    c_src = _triples(x)
    assert torch.allclose(_triples(aligned), c_src, atol=1e-4)
    assert torch.allclose(_triples(mirror), -c_src, atol=1e-4)
    # ... and the FM loss against the mirror stays large.
    eps = zero_com(torch.randn_like(x), torch.ones_like(x[:, :, 0]))
    v_pred = (mirror - eps).float()
    v_target = kabsch_align_proper(x, mirror) - eps
    assert velocity_mse_loss(v_pred, v_target,
                             torch.ones(x.shape[:2])).min() > 1e-2


# ---------------------------------------------------------------------------
# Gradient / padding / shape properties
# ---------------------------------------------------------------------------
def test_kabsch_no_grad_flow():
    x = _random_cloud(2, 32, seed=4).requires_grad_(True)
    dst = _random_cloud(2, 32, seed=5)
    aligned = kabsch_align_proper(x, dst)
    assert aligned.requires_grad is False


def test_kabsch_padding_invariance():
    B, L, P = 3, 40, 24
    x = _random_cloud(B, L, seed=6)
    dst = _random_cloud(B, L, seed=7)
    valid = torch.ones(B, L)
    ref = kabsch_align_proper(x, dst, valid)
    # Extra fully-padded rows must not change the aligned valid rows.
    x_pad = torch.cat([x, torch.zeros(B, P, 3)], dim=1)
    dst_pad = torch.cat([dst, torch.randn(B, P, 3)], dim=1)
    valid_pad = torch.cat([valid, torch.zeros(B, P)], dim=1)
    aligned = kabsch_align_proper(x_pad, dst_pad, valid_pad)
    assert torch.allclose(aligned[:, :L], ref, atol=1e-5)
    assert aligned[:, L:].abs().max() == 0.0


def test_kabsch_5atom_shape_support():
    """[B, 5*L, 3] atom layout (NE3 backbone) aligns exactly."""
    B, L = 2, 30
    ca = _random_cloud(B, L, seed=8)
    # Synthetic 5-atom backbone: atoms = CA + small rigid offsets.
    offsets = torch.randn(5, 3).cumsum(0) * 0.1
    atoms = (ca[:, :, None, :] + offsets[None, None]).reshape(B, 5 * L, 3)
    R = random_proper_rotation(B, atoms.device)
    atoms_rot = torch.einsum("bij,bnj->bni", R, atoms)
    aligned = kabsch_align_proper(atoms, atoms_rot)
    # kabsch_align_proper returns the ZERO-CoM aligned cloud; compare
    # against the zero-CoM target.
    atoms_rot_c = zero_com(atoms_rot, torch.ones_like(atoms[:, :, 0]))
    assert _rmsd(aligned, atoms_rot_c) < 1e-4


def test_training_step_rigid_align_finite_grads_bf16():
    """Full use_rigid_align training step: finite losses + grads (bf16)."""
    from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT
    torch.manual_seed(0)
    cfg = Config()
    cfg.flow.use_rigid_align = True
    cfg.flow.lambda_chiral = 0.5
    cfg.model.so3_equivariant = False
    cfg.model.use_pair_bias = False
    cfg.model.use_chiral_1d = False
    cfg.model.use_plddt_head = False
    cfg.model.d_model = 64
    cfg.model.n_layers = 2
    cfg.model.n_heads = 4
    cfg.training.num_copies = 2
    device = torch.device("cpu")
    model = MiniSimpleFoldDiT(cfg).to(device)
    B_p, L = 2, 40
    coords = _random_cloud(B_p, L, seed=9) * 10.0
    valid = torch.ones(B_p, L)
    esm = torch.randn(B_p, L, cfg.model.esm_dim)
    mc = build_multicopy_batch(model, coords, valid, esm, cfg)
    seg = torch.zeros(B_p, L, dtype=torch.long)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16,
                        enabled=False):
        out = training_step(model, mc, coords, seg, cfg)
    out["loss"].backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["loss_vel"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_training_step_rigid_align_compile_cuda():
    """bf16 autocast + torch.compile: finite grads through App. C.2."""
    from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT
    torch.manual_seed(0)
    cfg = Config()
    cfg.flow.use_rigid_align = True
    cfg.flow.lambda_chiral = 0.5
    cfg.model.so3_equivariant = False
    cfg.model.use_pair_bias = False
    cfg.model.use_chiral_1d = False
    cfg.model.use_plddt_head = False
    cfg.model.d_model = 64
    cfg.model.n_layers = 2
    cfg.model.n_heads = 4
    cfg.training.num_copies = 2
    device = torch.device("cuda")
    model = MiniSimpleFoldDiT(cfg).to(device)
    run_model = torch.compile(model)
    B_p, L = 2, 64
    coords = _random_cloud(B_p, L, seed=10, device="cuda") * 10.0
    valid = torch.ones(B_p, L, device=device)
    esm = torch.randn(B_p, L, cfg.model.esm_dim, device=device)
    seg = torch.zeros(B_p, L, dtype=torch.long, device=device)
    for _ in range(3):
        mc = build_multicopy_batch(run_model, coords, valid, esm, cfg)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=True):
            out = training_step(run_model, mc, coords, seg, cfg)
        out["loss"].backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        model.zero_grad(set_to_none=True)
