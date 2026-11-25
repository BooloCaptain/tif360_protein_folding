"""Global-anchor SO(3) I/O adapter: exact symmetry pins (Phase 7).

Covers ``model.so3_equivariant: true``:
  * EXACT SO(3) equivariance of the full model velocity:
    ||v(R x_t) - R v(x_t)||_max < 1e-4 on mixed-length padded gapped
    batches (fp32, non-zero output-head weights),
  * strict reflection breaking: ||v(-x_t) + v(x_t)|| > 1e-2 (the O(3)
    mirror shortcut is structurally gone),
  * non-collapsing global anchors at step 0 (rank-3 on Gaussian noise),
  * strictly zero-CoM masked output + padding invariance,
  * input-feature parity (odd/even columns, SO(3) invariance) and the
    s_glob pair-channel symmetry,
  * finite grads on mixed gapped batches (2 optimizer steps; the
    zero-init coefficient Linear opens the trunk gradient path at
    step 1 exactly like the Phase-<=6 vel_head),
  * bf16 autocast + torch.compile grad finiteness,
  * training.compile checkpoint round-trip (clean keys, bit-exact).
"""

from __future__ import annotations

import pytest
import torch

from mini_simplefold.flow import (
    apply_rotation, build_multicopy_batch, random_proper_rotation,
    training_step, zero_com,
)
from mini_simplefold.models.simplefold_dit import (
    MiniSimpleFoldDiT, PairBiasEncoder,
)

from conftest import make_batch, make_cfg


def _tiny_so3_cfg():
    cfg = make_cfg(use_pair_bias=True, use_plddt_head=False,
                   lambda_chiral=2.0)
    cfg.model.use_qk_norm = True
    cfg.model.use_chiral_pair_bias = True
    cfg.model.use_chiral_1d = True
    cfg.model.so3_equivariant = True
    cfg.model.num_anchors = 16
    cfg.model.d_model = 32
    cfg.model.n_heads = 4
    cfg.model.n_layers = 1
    cfg.data.max_len = 48
    cfg.data.pad_multiple = 16
    return cfg


def _so3_model(cfg, nonzero_head=True):
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    if nonzero_head:
        # Zero-init coefficient Linear by design (DiT convention); the
        # symmetry tests need a live output head. Scale 0.1 ~ trained
        # magnitudes: the residual ||v(Rx) - Rv(x)|| is pure fp32
        # rounding AMPLIFIED by the head weights, so the pin tolerance
        # requires a realistic (not maximal) random scale.
        with torch.no_grad():
            model.so3_head.coeff.weight.normal_(0.0, 0.1)
            model.so3_head.coeff.bias.normal_(0.0, 0.1)
    return model


def _run(model, batch, x=None, seed=0):
    """fp32 forward on a collated batch -> (out, x, tokens, t)."""
    B, L = batch["mask_1d"].shape
    torch.manual_seed(seed)
    esm = torch.randn(B, L, 1280)
    with torch.no_grad():
        tokens = model.project_esm(esm)
    if x is None:
        x = batch["coords"].float() / 10.0        # normalized space
    t = torch.full((B,), 0.5)
    with torch.no_grad():
        out = model(tokens, x, t, batch["mask_1d"],
                    segment_ids=batch["segment_ids"])
    return out, x, tokens, t


# ---------------------------------------------------------------------------
# Exact SO(3) equivariance / reflection breaking (full model, fp32)
# ---------------------------------------------------------------------------
def test_so3_exact_equivariance():
    """||v(R x_t) - R v(x_t)||_max < 1e-4 for random proper rotations."""
    cfg = _tiny_so3_cfg()
    model = _so3_model(cfg)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    out, x, tokens, t = _run(model, batch)
    v = out["velocity"]
    B = x.shape[0]
    R = random_proper_rotation(B, x.device)
    with torch.no_grad():
        v_rot = model(tokens, apply_rotation(x, R), t, batch["mask_1d"],
                      segment_ids=batch["segment_ids"])["velocity"]
    err = (apply_rotation(v, R) - v_rot).abs().max()
    assert float(err) < 1e-4, f"equivariance error {float(err):.2e}"


def test_reflection_symmetry_broken():
    """||v(-x_t) + v(x_t)|| > 1e-2: the O(3) mirror shortcut is gone."""
    cfg = _tiny_so3_cfg()
    model = _so3_model(cfg)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    out, x, tokens, t = _run(model, batch)
    v_pos = out["velocity"]
    with torch.no_grad():
        v_neg = model(tokens, -x, t, batch["mask_1d"],
                      segment_ids=batch["segment_ids"])["velocity"]
    n = (v_pos + v_neg).norm(dim=-1)               # [B, L]
    live = batch["mask_1d"] > 0
    assert float(n[live].max()) > 1e-2, \
        f"reflection-breaking norm too small: {float(n[live].max()):.2e}"


def test_anchors_noncollapsing_step0():
    """Step-0 global anchors on pure Gaussian noise have rank 3."""
    cfg = _tiny_so3_cfg()
    model = _so3_model(cfg)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    torch.manual_seed(0)
    esm = torch.randn(B, L, 1280)
    with torch.no_grad():
        tokens = model.project_esm(esm)
    valid = batch["mask_1d"]
    torch.manual_seed(1)
    x = zero_com(torch.randn(B, L, 3), valid)      # t ~ 0 pure noise
    with torch.no_grad():
        _, a0, a0_unit = model.so3_input(x, valid, tokens)
    # Non-zero norms and pairwise cross products -> rank 3.
    assert float(a0.norm(dim=-1).min()) > 1e-3
    crosses = torch.cross(a0[:, 0::2], a0[:, 1::2], dim=-1)
    assert float(crosses.norm(dim=-1).min()) > 1e-3
    assert torch.allclose(a0_unit.norm(dim=-1), torch.ones_like(
        a0_unit.norm(dim=-1)), atol=1e-3)


# ---------------------------------------------------------------------------
# Output masking / padding invariance
# ---------------------------------------------------------------------------
def test_zero_com_and_padding_zero():
    """Velocity is strictly zero-CoM over valid residues; padded rows 0."""
    cfg = _tiny_so3_cfg()
    model = _so3_model(cfg)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    out, _, _, _ = _run(model, batch)
    v = out["velocity"]
    valid = batch["mask_1d"]
    mean = (v * valid[..., None]).sum(1) / valid.sum(1)[:, None]
    assert float(mean.abs().max()) < 1e-5
    assert float(v[valid == 0].abs().max()) == 0.0


def test_padding_invariance():
    """Valid-residue velocities do not depend on the pad length."""
    cfg = _tiny_so3_cfg()
    model = _so3_model(cfg)
    b1 = make_batch([11, 16, 23, 40], gaps={2: 12}, pad_multiple=16)
    b2 = make_batch([11, 16, 23, 40], gaps={2: 12}, pad_multiple=32)
    L1, L2 = b1["mask_1d"].shape[1], b2["mask_1d"].shape[1]
    assert L2 > L1
    B = b1["mask_1d"].shape[0]
    torch.manual_seed(0)
    esm = torch.randn(B, L2, 1280)
    with torch.no_grad():
        t1 = model.project_esm(esm[:, :L1])
        t2 = model.project_esm(esm[:, :L2])
    t = torch.full((B,), 0.5)
    with torch.no_grad():
        v1 = model(t1, b1["coords"].float() / 10.0, t, b1["mask_1d"],
                   segment_ids=b1["segment_ids"])["velocity"]
        v2 = model(t2, b2["coords"].float() / 10.0, t, b2["mask_1d"],
                   segment_ids=b2["segment_ids"])["velocity"]
    live = b1["mask_1d"] > 0
    diff = (v1 - v2[:, :L1]).abs()[live].max()
    assert float(diff) < 1e-5, f"padding leak: {float(diff):.2e}"


# ---------------------------------------------------------------------------
# Input-feature parity + s_glob pair channel
# ---------------------------------------------------------------------------
def test_so3_input_feature_parity():
    """Anchors flip under reflection; tokens are SO(3)-invariant and
    reflection-sensitive (the ODD chiral columns are live)."""
    cfg = _tiny_so3_cfg()
    model = _so3_model(cfg)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    torch.manual_seed(0)
    tokens = model.project_esm(torch.randn(B, L, 1280))
    valid = batch["mask_1d"]
    x = batch["coords"].float() / 10.0
    with torch.no_grad():
        tok_pos, a0, a0u = model.so3_input(x, valid, tokens)
        tok_neg, a0n, a0un = model.so3_input(-x, valid, tokens)
    # Anchors are linear in x: strictly ODD under reflection.
    assert torch.allclose(a0n, -a0, atol=1e-5)
    assert torch.allclose(a0un, -a0u, atol=1e-5)
    # Tokens: SO(3)-invariant; anchors are equivariant (they rotate).
    R = random_proper_rotation(B, x.device)
    with torch.no_grad():
        tok_rot, _, a0u_rot = model.so3_input(apply_rotation(x, R),
                                              valid, tokens)
    assert torch.allclose(tok_rot, tok_pos, atol=1e-5)
    assert torch.allclose(a0u_rot, apply_rotation(a0u, R), atol=1e-5)
    assert not torch.allclose(tok_neg, tok_pos, atol=1e-4)


def test_global_chiral_pairs_symmetry():
    """s_glob: strictly SO(3)-invariant, strictly reflection-ODD, masked."""
    torch.manual_seed(0)
    B, L = 2, 40
    x = torch.randn(B, L, 3)
    valid = torch.ones(B, L)
    valid[0, 30:] = 0
    x = zero_com(x, valid)
    anchor = torch.nn.functional.normalize(torch.randn(B, 3), dim=-1)
    s = PairBiasEncoder._global_chiral_pairs(x, valid, anchor)
    # Reflection: (-x_i x -x_j) . (-a0) = -(x_i x x_j) . a0.
    s_neg = PairBiasEncoder._global_chiral_pairs(-x, valid, -anchor)
    assert torch.allclose(s_neg, -s, atol=1e-6)
    # Proper rotation: triple products are invariant.
    R = random_proper_rotation(B, x.device)
    a_rot = torch.einsum("bij,bj->bi", R, anchor)
    s_rot = PairBiasEncoder._global_chiral_pairs(apply_rotation(x, R),
                                                 valid, a_rot)
    assert torch.allclose(s_rot, s, atol=1e-5)
    # Masking: diagonal and padded rows/cols exactly zero.
    eye = torch.eye(L, dtype=torch.bool)
    assert (s[0][eye] == 0).all()
    assert (s[0][:, 30:] == 0).all() and (s[0][30:, :] == 0).all()
    assert s.abs().max() <= 1.0 + 1e-5


# ---------------------------------------------------------------------------
# Gradients: mixed gapped batch, bf16 autocast, torch.compile
# ---------------------------------------------------------------------------
def test_so3_grads_mixed_batch():
    """Finite grads on a mixed-length gapped batch; the so3 adapter
    participates in the loss graph after the zero-init head opens the
    trunk gradient path (2 optimizer steps, vel_head convention)."""
    torch.manual_seed(0)
    cfg = _tiny_so3_cfg()
    model = MiniSimpleFoldDiT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm = torch.randn(B, L, 1280)
    for _ in range(2):
        mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"],
                                   esm, cfg)
        out = training_step(model, mc, batch["coords"], batch["segment_ids"],
                            cfg)
        assert torch.isfinite(out["loss"]).all()
        assert "loss_chiral" in out and torch.isfinite(out["loss_chiral"]).all()
        opt.zero_grad(set_to_none=True)
        out["loss"].mean().backward()
        for p in model.parameters():
            assert p.grad is None or torch.isfinite(p.grad).all()
        opt.step()
    # The so3 head coefficients and the so3 input encoder both receive
    # gradient once the output path is open.
    assert model.so3_head.coeff.weight.grad is not None
    assert model.so3_head.coeff.weight.grad.abs().sum() > 0
    assert model.so3_input.proj[3].weight.grad is not None
    assert model.so3_input.proj[3].weight.grad.abs().sum() > 0


def test_so3_bf16_autocast_finite():
    """bf16 autocast forward with the full so3 adapter stays finite."""
    torch.manual_seed(0)
    cfg = _tiny_so3_cfg()
    model = MiniSimpleFoldDiT(cfg).eval()
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm = torch.randn(B, L, 1280)
    mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"],
                               esm, cfg)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        o = model(mc["esm_tokens"], mc["x_t"], mc["t"], mc["valid"],
                  segment_ids=batch["segment_ids"].repeat_interleave(
                      cfg.training.num_copies, dim=0))
    assert torch.isfinite(o["velocity"]).all()
    assert torch.isfinite(o["latents"]).all()


@pytest.mark.compile
def test_so3_compiled_bf16_grads_finite():
    """Zero NaN/Inf grads under bf16 + torch.compile (so3 adapter)."""
    torch.manual_seed(0)
    cfg = _tiny_so3_cfg()
    model = MiniSimpleFoldDiT(cfg)
    try:
        cmodel = torch.compile(model)
    except Exception as e:                                   # pragma: no cover
        pytest.skip(f"torch.compile unavailable: {repr(e)[:120]}")
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm = torch.randn(B, L, 1280)
    for _ in range(2):
        # Fresh multi-copy batch per iteration (project_esm builds a
        # grad graph shared with the loss; reusing it across backwards
        # would traverse a freed graph).
        mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"],
                                   esm, cfg)
        seg = batch["segment_ids"].repeat_interleave(cfg.training.num_copies,
                                                     dim=0)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            o = cmodel(mc["esm_tokens"], mc["x_t"], mc["t"], mc["valid"],
                       segment_ids=seg)
        loss = (o["velocity"].float() ** 2).mean()
        model.zero_grad(set_to_none=True)
        loss.backward()
        for p in model.parameters():
            assert p.grad is None or torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# training.compile checkpoint round-trip
# ---------------------------------------------------------------------------
@pytest.mark.compile
def test_so3_compile_checkpoint_roundtrip_bitexact():
    """Save from the uncompiled module -> bit-exact reload (clean keys,
    _orig_mod stripping for legacy compiled saves)."""
    torch.manual_seed(0)
    cfg = _tiny_so3_cfg()
    base = MiniSimpleFoldDiT(cfg)
    try:
        run = torch.compile(base)
    except Exception as e:                                   # pragma: no cover
        pytest.skip(f"torch.compile unavailable: {repr(e)[:120]}")
    batch = make_batch([16, 24], gaps={1: 12})
    B, L = batch["mask_1d"].shape
    esm = torch.randn(B, L, 1280)
    mc = build_multicopy_batch(base, batch["coords"], batch["mask_1d"],
                               esm, cfg)
    with torch.no_grad():
        out_c = run(mc["esm_tokens"], mc["x_t"], mc["t"], mc["valid"],
                    segment_ids=batch["segment_ids"].repeat_interleave(
                        cfg.training.num_copies, dim=0))

    # train.py saves from the UNCOMPILED module: keys carry no prefix.
    sd = base.state_dict()
    assert not any(k.startswith("_orig_mod.") for k in sd)
    clone = MiniSimpleFoldDiT(cfg)
    clone.load_state_dict(sd)                     # strict: exact match
    clone.eval()
    with torch.no_grad():
        out_clone = clone(mc["esm_tokens"], mc["x_t"], mc["t"], mc["valid"],
                          segment_ids=batch["segment_ids"].repeat_interleave(
                              cfg.training.num_copies, dim=0))
    assert torch.equal(out_c["velocity"], out_clone["velocity"])

    # Legacy compiled-save guard: '_orig_mod.' prefixes strip cleanly.
    from mini_simplefold.train import strip_orig_mod
    prefixed = {f"_orig_mod.{k}": v for k, v in sd.items()}
    clone2 = MiniSimpleFoldDiT(cfg)
    clone2.load_state_dict(strip_orig_mod(prefixed))
