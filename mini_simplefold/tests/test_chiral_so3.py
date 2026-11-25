"""SO(3)-chiral closure: exact symmetry pins for the new chiral features.

Covers the Phase-6 additions:
  * PairBiasEncoder signed local-binormal pair feature s_ij
    (strict SO(3) invariance, strict reflection antisymmetry),
  * multi-scale 1D chiral features c_i^(k) / cos_i^(k), k in {1, 2, 4}
    (c reflection-ODD, cos reflection-EVEN, SO(3)-invariant),
  * multi-scale chirality loss + chiral_schedule time gating,
  * finite grads on mixed-length gapped batches under bf16 autocast
    + torch.compile,
  * training.compile checkpoint save/resume round-trip (clean keys,
    _orig_mod stripping, bit-exact reload into an uncompiled model).
"""

from __future__ import annotations

import pytest
import torch

from mini_simplefold.flow import (
    apply_rotation, build_multicopy_batch, chiral_t_weight, chirality_loss,
    random_proper_rotation, training_step,
)
from mini_simplefold.models.simplefold_dit import (
    CHIRAL_STRIDES, MiniSimpleFoldDiT, PairBiasEncoder, multiscale_chiral_feats,
    stride_chirality,
)
from mini_simplefold.train import strip_orig_mod

from conftest import make_batch, make_cfg, make_protein


def _coords(L=40, B=3, seed=0, gap=None):
    coords, masks = [], []
    for b in range(B):
        c, m = make_protein(L, seed=seed + b, gap=gap)
        coords.append(torch.tensor(c))
        masks.append(torch.tensor(m))
    return torch.stack(coords), torch.stack(masks)


# ---------------------------------------------------------------------------
# Signed binormal pair feature s_ij (PairBiasEncoder)
# ---------------------------------------------------------------------------
def test_pair_bias_s_ij_so3_invariant():
    """s_ij is strictly invariant under proper rotations (< 1e-5)."""
    x, valid = _coords()
    seg = torch.zeros_like(x[:, :, 0]).long()
    s = PairBiasEncoder._signed_binormal_pairs(x, valid, seg)
    R = random_proper_rotation(x.shape[0], x.device)
    s_rot = PairBiasEncoder._signed_binormal_pairs(
        apply_rotation(x, R), valid, seg)
    assert torch.allclose(s, s_rot, atol=1e-5)
    assert s.abs().max() <= 1.0 + 1e-5


def test_pair_bias_s_ij_reflection_odd():
    """s_ij(-X) = -s_ij(X) EXACTLY: d_hat flips, the binormal does not."""
    x, valid = _coords()
    seg = torch.zeros_like(x[:, :, 0]).long()
    s_pos = PairBiasEncoder._signed_binormal_pairs(x, valid, seg)
    s_neg = PairBiasEncoder._signed_binormal_pairs(-x, valid, seg)
    assert torch.allclose(s_pos, -s_neg, atol=1e-6)


def test_pair_bias_s_ij_masking():
    """Zero on the diagonal, on padded rows/cols, and across gaps."""
    B, L = 1, 40
    coords, mask = make_protein(L, seed=3, gap=20)
    x = torch.tensor(coords)[None]
    valid = torch.tensor(mask)[None]
    seg = torch.zeros(B, L, dtype=torch.long)
    seg[0, 21:] = 1                      # break at the gap
    s = PairBiasEncoder._signed_binormal_pairs(x, valid, seg)
    eye = torch.eye(L, dtype=torch.bool)
    assert (s[0][eye] == 0).all()                       # diagonal
    assert (s[0][:, 20] == 0).all() and (s[0][20, :] == 0).all()
    # Binormals die on every triple touching the gap (i in 19..21) or
    # crossing the segment break -> those query rows are all zero.
    for i in (19, 20, 21):
        assert (s[0, i] == 0).all(), f"row {i} must be dead"
    # Live rows exist and are informative (nonzero somewhere).
    assert s[0, 5].abs().sum() > 0


def test_pair_bias_encoder_chiral_forward_shapes():
    """Full PairBiasEncoder forward with the s_ij channel appended."""
    enc = PairBiasEncoder(n_heads=4, use_chiral=True)
    x, valid = _coords()
    seg = torch.zeros_like(x[:, :, 0]).long()
    D = torch.cdist(x, x)
    bias = enc(D, valid, x, seg)
    assert bias.shape == (x.shape[0], 4, x.shape[1], x.shape[1])
    assert torch.isfinite(bias).all()
    # Reflection flips the SIGN of s_ij but the bias net still runs.
    bias_neg = enc(D, valid, -x, seg)
    assert torch.isfinite(bias_neg).all()


# ---------------------------------------------------------------------------
# Multi-scale 1D chiral features
# ---------------------------------------------------------------------------
def test_multiscale_feats_reflection_symmetry():
    """c-columns are strictly ODD, cos-columns strictly EVEN."""
    x, valid = _coords()
    seg = torch.zeros_like(x[:, :, 0]).long()
    feats_pos, mask = multiscale_chiral_feats(x, valid, seg)
    feats_neg, mask_neg = multiscale_chiral_feats(-x, valid, seg)
    assert torch.equal(mask, mask_neg)
    for j, k in enumerate(CHIRAL_STRIDES):
        c_pos, c_neg = feats_pos[..., 2 * j], feats_neg[..., 2 * j]
        cos_pos, cos_neg = feats_pos[..., 2 * j + 1], feats_neg[..., 2 * j + 1]
        assert torch.allclose(c_pos, -c_neg, atol=1e-6), f"stride {k}"
        assert torch.allclose(cos_pos, cos_neg, atol=1e-6), f"stride {k}"


def test_multiscale_feats_so3_invariant():
    x, valid = _coords()
    seg = torch.zeros_like(x[:, :, 0]).long()
    feats, mask = multiscale_chiral_feats(x, valid, seg)
    R = random_proper_rotation(x.shape[0], x.device)
    feats_rot, mask_rot = multiscale_chiral_feats(
        apply_rotation(x, R), valid, seg)
    assert torch.allclose(feats, feats_rot, atol=1e-5)
    assert torch.equal(mask, mask_rot)


def test_stride_chirality_k1_matches_signed_chirality():
    """k = 1 reduces to the sequential-bond triple product."""
    from mini_simplefold.flow import signed_chirality
    x, valid = _coords()
    seg = torch.zeros_like(x[:, :, 0]).long()
    c_ref, m_ref = signed_chirality(x, valid, seg)
    c_k1, m_k1 = stride_chirality(x, valid, seg, 1)
    assert c_k1.shape == c_ref.shape
    # 1e-4 vs 1e-6 unit-vector eps -> small tolerance
    assert torch.allclose(c_k1, c_ref, atol=1e-4)
    assert torch.equal(m_k1, m_ref)


def test_multiscale_feats_gap_masking():
    """Positions whose 3k+1 span crosses a gap are exactly zero."""
    B, L = 1, 40
    coords, mask = make_protein(L, seed=5, gap=20)
    x = torch.tensor(coords)[None]
    valid = torch.tensor(mask)[None]
    seg = torch.zeros(B, L, dtype=torch.long)
    seg[0, 21:] = 1
    feats, m = multiscale_chiral_feats(x, valid, seg)
    # Stride 4: anchors i, i+4, i+8, i+12. For i in 8..12 the span hits
    # the gap (residue 20 invalid) or crosses the segment break -> dead.
    _, m4 = stride_chirality(x, valid, seg, 4)
    assert (m4[0, 8:13] == 0).all()
    assert m4[0, 0] == 1 and m4[0, 25] == 1
    # Stride-4 feature columns are exactly zero at every dead position.
    dead4 = m4 == 0
    assert (feats[:, :m4.shape[1], 4:6][dead4] == 0).all()
    # The COMBINED mask is the per-stride max: stride 1 stays live at 8.
    assert m[0, 8] == 1
    # Every combined-dead position has all-zero features.
    dead = m == 0
    assert (feats[dead] == 0).all()


# ---------------------------------------------------------------------------
# Multi-scale chirality loss + chiral_schedule
# ---------------------------------------------------------------------------
def test_multiscale_chirality_loss_identity_and_mirror():
    x, valid = _coords()
    seg = torch.zeros_like(x[:, :, 0]).long()
    l_same = chirality_loss(x, x, valid, seg)
    l_mirror = chirality_loss(-x, x, valid, seg)
    assert float(l_same.max()) < 1e-10
    assert float(l_mirror.min()) > 0.1


def test_chiral_schedule_modes():
    t = torch.tensor([0.1, 0.5, 0.9])
    assert torch.allclose(chiral_t_weight(t, "t"), t)
    assert torch.allclose(chiral_t_weight(t, "constant"),
                          torch.ones_like(t))
    assert torch.allclose(chiral_t_weight(t, "t_squared"), t ** 2)


def test_chiral_loss_averages_over_strides():
    """loss == mean over k in {1,2,4} of the per-stride masked MSE."""
    x, valid = _coords()
    seg = torch.zeros_like(x[:, :, 0]).long()
    x_pred = x + 0.05 * torch.randn_like(x)
    l = chirality_loss(x_pred, x, valid, seg)
    per = []
    for k in CHIRAL_STRIDES:
        c_p, m_k = stride_chirality(x_pred, valid, seg, k)
        c_t, _ = stride_chirality(x, valid, seg, k)
        per.append((((c_p - c_t) ** 2) * m_k).sum(dim=1)
                   / m_k.sum(dim=1).clamp(min=1.0))
    manual = torch.stack(per).mean(dim=0)
    assert torch.allclose(l, manual, atol=1e-6)


# ---------------------------------------------------------------------------
# Full model: chiral features active, finite grads, bf16 + torch.compile
# ---------------------------------------------------------------------------
def _tiny_chiral_cfg():
    cfg = make_cfg(use_pair_bias=True, use_plddt_head=False,
                   lambda_chiral=2.0)
    cfg.model.use_qk_norm = True
    cfg.model.use_chiral_pair_bias = True
    cfg.model.use_chiral_1d = True
    cfg.model.d_model = 32
    cfg.model.n_heads = 4
    cfg.model.n_layers = 1
    cfg.data.max_len = 32
    cfg.data.pad_multiple = 16
    return cfg


def test_model_chiral_forward_and_grads_mixed_batch():
    """Finite outputs + finite grads on a mixed-length gapped batch;
    the chiral 1D encoder participates in the loss graph.

    Two optimizer steps: the DiT zero-init velocity head blocks trunk
    gradients at step 0 BY DESIGN (vel_head.weight learns first, then
    opens the gradient path into the trunk) -- from step 1 on, the
    chiral encoder must receive nonzero gradient.
    """
    torch.manual_seed(0)
    cfg = _tiny_chiral_cfg()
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
    # The chiral encoder received gradients once the velocity path opened.
    assert model.chiral_enc.proj.weight.grad is not None
    assert model.chiral_enc.proj.weight.grad.abs().sum() > 0


def test_model_bf16_autocast_finite():
    """bf16 autocast forward with all chiral features stays finite."""
    torch.manual_seed(0)
    cfg = _tiny_chiral_cfg()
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
def test_model_compiled_bf16_grads_finite():
    """Zero NaN/Inf grads on a mixed gapped batch under bf16 + compile."""
    torch.manual_seed(0)
    cfg = _tiny_chiral_cfg()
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
def test_compile_checkpoint_roundtrip_bitexact():
    """Save from the uncompiled module -> bit-exact reload (clean keys,
    _orig_mod stripping for legacy compiled saves)."""
    torch.manual_seed(0)
    cfg = _tiny_chiral_cfg()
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
        out_e = clone(mc["esm_tokens"], mc["x_t"], mc["t"], mc["valid"],
                      segment_ids=batch["segment_ids"].repeat_interleave(
                          cfg.training.num_copies, dim=0))
    assert torch.equal(out_c["velocity"], out_e["velocity"])

    # Legacy compiled saves (_orig_mod-prefixed) strip cleanly.
    prefixed = {f"_orig_mod.{k}": v for k, v in sd.items()}
    stripped = strip_orig_mod(prefixed)
    assert set(stripped) == set(sd)
    clone2 = MiniSimpleFoldDiT(cfg)
    clone2.load_state_dict(stripped)
    with torch.no_grad():
        out_e2 = clone2(mc["esm_tokens"], mc["x_t"], mc["t"], mc["valid"],
                        segment_ids=batch["segment_ids"].repeat_interleave(
                            cfg.training.num_copies, dim=0))
    assert torch.equal(out_c["velocity"], out_e2["velocity"])
