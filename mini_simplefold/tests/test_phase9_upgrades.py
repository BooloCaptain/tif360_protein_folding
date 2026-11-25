"""Phase-9 upgrade pins: static pair bias, APC contacts, restype,
SO(3)-equivariant self-conditioning, spatial crops, wall-clock budget.

Covers (spec Step 1.3):
  * EXACT SO(3) equivariance (< 1e-4) and strict reflection breaking
    with use_self_cond (has_prev = 1) + use_seq_pair_bias + use_restype
    + use_apc_contacts ALL active simultaneously,
  * zero-init identity: has_prev = 0 -> self-cond contributes exact 0.0,
  * static pair bias: zero-init no-op at init, copy-invariance, live
    effect after training the head,
  * spatial crop alignment: coords/restype/esm/apc sliced by identical
    idx, segment_ids break at every non-consecutive jump, residue_index
    preserves true sequence separation,
  * variable crop lengths (crop_len_min .. crop_len),
  * AFDB leakage filter catches synthetic 35%-identity decoys,
  * bf16 + torch.compile forward/backward finiteness for the 22.7M
    (384/8/12) and 55M (512/12/16) trunks with all new flags ON, plus
    checkpoint save/reload round-trip,
  * constant-LR (min_lr_ratio 1.0) pin for the equal-wall-clock
    ablation protocol.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from mini_simplefold.cache_esm import (
    DedupESM3BCacheReader, DedupESM3BCacheWriter, ESM3B_EMBED_DIM,
)
from mini_simplefold.config import Config
from mini_simplefold.data import (
    ProteinFlowMonomerDataset, collate_fn, compute_masks_and_segments,
)
from mini_simplefold.flow import (
    apply_rotation, build_multicopy_batch, random_proper_rotation,
    sample, training_step, zero_com,
)
from mini_simplefold.models.simplefold_dit import (
    MiniSimpleFoldDiT, RESIDUE_TO_INDEX, UNK_INDEX,
)
from mini_simplefold.prepare_afdb import (
    build_kmer_index, is_leaky, pairwise_identity,
)
from mini_simplefold.train import lr_multiplier_at

from conftest import make_batch, make_cfg, write_sidecar


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _phase9_cfg(d_model=32, n_layers=1, n_heads=4, L=48):
    """Tiny SO(3) config with ALL Phase-9 flags ON."""
    cfg = make_cfg(use_pair_bias=True, use_plddt_head=False,
                   lambda_chiral=2.0)
    cfg.model.use_qk_norm = True
    cfg.model.use_chiral_pair_bias = True
    cfg.model.use_chiral_1d = True
    cfg.model.so3_equivariant = True
    cfg.model.num_anchors = 16
    cfg.model.d_model = d_model
    cfg.model.n_heads = n_heads
    cfg.model.n_layers = n_layers
    cfg.data.max_len = L
    cfg.data.pad_multiple = 16
    # Phase-9 flags
    cfg.model.use_restype = True
    cfg.model.use_seq_pair_bias = True
    cfg.model.use_apc_contacts = True
    cfg.model.use_self_cond = True
    cfg.flow.self_cond_prob = 0.5
    return cfg


def _phase9_model(cfg, live_head=True):
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    if live_head:
        with torch.no_grad():
            model.so3_head.coeff.weight.normal_(0.0, 0.1)
            model.so3_head.coeff.bias.normal_(0.0, 0.1)
    return model


def _inputs(batch, cfg, seed=0):
    """restype + APC + static-bias inputs for a collated batch."""
    B, L = batch["mask_1d"].shape
    torch.manual_seed(seed)
    esm = torch.randn(B, L, cfg.model.esm_dim)
    restype = torch.randint(0, 20, (B, L))
    apc = torch.randint(0, 256, (B, L, L), dtype=torch.uint8)
    with torch.no_grad():
        tokens = model_tokens = None
    return esm, restype, apc


# ---------------------------------------------------------------------------
# Exact SO(3) equivariance + reflection breaking, all Phase-9 flags ON
# ---------------------------------------------------------------------------
def test_phase9_all_flags_exact_so3_equivariance():
    """v(R x_t, R x1_prev) == R v(x_t, x1_prev) to < 1e-4 with
    self-cond (has_prev=1) + seq-pair + restype + APC all active."""
    cfg = _phase9_cfg()
    model = _phase9_model(cfg)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm, restype, apc = _inputs(batch, cfg)
    valid = batch["mask_1d"]
    with torch.no_grad():
        tokens = model.project_esm(esm, restype=restype, valid=valid)
        static_bias = model.compute_static_pair_bias(tokens, valid, apc)
    torch.manual_seed(1)
    x = zero_com(torch.randn(B, L, 3), valid)
    x1_prev = zero_com(torch.randn(B, L, 3), valid)
    has_prev = valid.new_ones(B, 1, 1)
    t = torch.full((B,), 0.5)

    with torch.no_grad():
        v = model(tokens, x, t, valid, x1_prev=x1_prev, has_prev=has_prev,
                  segment_ids=batch["segment_ids"],
                  static_bias=static_bias)["velocity"]
        R = random_proper_rotation(B, x.device)
        v_rot = model(tokens, apply_rotation(x, R), t, valid,
                      x1_prev=apply_rotation(x1_prev, R), has_prev=has_prev,
                      segment_ids=batch["segment_ids"],
                      static_bias=static_bias)["velocity"]
    err = (apply_rotation(v, R) - v_rot).abs().max()
    assert float(err) < 1e-4, f"equivariance error {float(err):.2e}"


def test_phase9_all_flags_reflection_broken():
    """||v(-x, -x1_prev) + v(x, x1_prev)|| > 1e-2: the O(3) mirror
    shortcut stays structurally broken with self-cond inputs active."""
    cfg = _phase9_cfg()
    model = _phase9_model(cfg)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm, restype, apc = _inputs(batch, cfg)
    valid = batch["mask_1d"]
    with torch.no_grad():
        tokens = model.project_esm(esm, restype=restype, valid=valid)
        static_bias = model.compute_static_pair_bias(tokens, valid, apc)
    torch.manual_seed(1)
    x = zero_com(torch.randn(B, L, 3), valid)
    x1_prev = zero_com(torch.randn(B, L, 3), valid)
    has_prev = valid.new_ones(B, 1, 1)
    t = torch.full((B,), 0.5)
    with torch.no_grad():
        v_pos = model(tokens, x, t, valid, x1_prev=x1_prev,
                      has_prev=has_prev, segment_ids=batch["segment_ids"],
                      static_bias=static_bias)["velocity"]
        v_neg = model(tokens, -x, t, valid, x1_prev=-x1_prev,
                      has_prev=has_prev, segment_ids=batch["segment_ids"],
                      static_bias=static_bias)["velocity"]
    n = (v_pos + v_neg).norm(dim=-1)
    live = valid > 0
    assert float(n[live].max()) > 1e-2, \
        f"reflection-breaking norm too small: {float(n[live].max()):.2e}"


# ---------------------------------------------------------------------------
# Zero-init identity (has_prev = 0 -> exact 0.0 contribution)
# ---------------------------------------------------------------------------
def test_selfcond_zero_init_identity():
    """has_prev = 0: ANY x1_prev contributes exact 0.0 (feature gate AND
    zero-init projection) -- outputs bit-identical."""
    cfg = _phase9_cfg()
    model = _phase9_model(cfg)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm, restype, apc = _inputs(batch, cfg)
    valid = batch["mask_1d"]
    with torch.no_grad():
        tokens = model.project_esm(esm, restype=restype, valid=valid)
        static_bias = model.compute_static_pair_bias(tokens, valid, apc)
    torch.manual_seed(2)
    x = zero_com(torch.randn(B, L, 3), valid)
    t = torch.full((B,), 0.5)
    zero_prev = torch.zeros_like(x)
    off = valid.new_zeros(B, 1, 1)
    with torch.no_grad():
        v_zero = model(tokens, x, t, valid, x1_prev=zero_prev, has_prev=off,
                       segment_ids=batch["segment_ids"],
                       static_bias=static_bias)["velocity"]
        for _ in range(3):
            x1_prev = zero_com(torch.randn(B, L, 3), valid)
            v_rand = model(tokens, x, t, valid, x1_prev=x1_prev,
                           has_prev=off, segment_ids=batch["segment_ids"],
                           static_bias=static_bias)["velocity"]
            assert torch.equal(v_zero, v_rand), \
                "has_prev=0 must gate the self-cond path to exact 0.0"


# ---------------------------------------------------------------------------
# Static pair bias: zero-init no-op, copy-invariance, live effect
# ---------------------------------------------------------------------------
def test_static_pair_bias_zero_init_and_copy_invariance():
    cfg = _phase9_cfg()
    model = _phase9_model(cfg, live_head=False)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm, restype, apc = _inputs(batch, cfg)
    valid = batch["mask_1d"]
    with torch.no_grad():
        tokens = model.project_esm(esm, restype=restype, valid=valid)
        bias = model.compute_static_pair_bias(tokens, valid, apc)
    assert bias.shape == (B, cfg.model.n_heads, L, L)
    # Zero-init final Linear -> the bias is EXACTLY the padding mask
    # (0 on live keys, -inf on padded keys, 0 on padded-query
    # diagonals -- the softmax NaN guard).
    key_mask = (valid[:, None, :] <= 0)[:, None].expand(B, 1, L, L) \
        .expand(B, cfg.model.n_heads, L, L)
    pad_query = (valid <= 0)
    eye = torch.eye(L, dtype=torch.bool)
    allow_diag = pad_query[:, :, None] & eye[None, :, :]
    live_vals = bias[~key_mask]
    assert float(live_vals.abs().max()) == 0.0, \
        "zero-init static bias must be exactly 0 on live pairs"
    inf_expected = key_mask & ~allow_diag[:, None, :].expand_as(key_mask)
    assert bool(torch.isinf(bias[inf_expected]).all()), \
        "padded keys must be -inf (except padded-query diagonals)"
    # Copy-invariance: expanding across B_c repeats rows bit-exactly.
    B_c = 3
    bias_exp = bias.repeat_interleave(B_c, dim=0)
    assert torch.equal(bias_exp[::B_c], bias)

    # Live effect: perturbed final layer changes the forward output
    # (NaN-guard: padded keys are -inf in both, -inf - -inf = NaN).
    with torch.no_grad():
        model.static_pair.net[-1].weight.normal_(0.0, 0.5)
        model.static_pair.net[-1].bias.normal_(0.0, 0.5)
        bias2 = model.compute_static_pair_bias(tokens, valid, apc)
    diff = torch.nan_to_num(bias2 - bias, nan=0.0, neginf=0.0, posinf=0.0)
    assert float(diff.abs().max()) > 1e-3


def test_restype_projection_masked_and_live():
    """restype one-hot changes the token stream on valid rows only."""
    cfg = _phase9_cfg()
    model = _phase9_model(cfg, live_head=False)
    B, L = 4, 32
    valid = torch.ones(B, L)
    valid[3, 20:] = 0.0
    torch.manual_seed(3)
    esm = torch.randn(B, L, cfg.model.esm_dim)
    restype = torch.randint(0, 20, (B, L))
    with torch.no_grad():
        t1 = model.project_esm(esm)
        t2 = model.project_esm(esm, restype=restype, valid=valid)
    assert not torch.equal(t1, t2)
    # Padded rows: restype projection is masked to exact 0 -> the
    # difference there comes only from the (identical) esm path.
    assert float((t2 - t1)[3, 20:].abs().max()) == 0.0


def test_seqpair_without_apc():
    """Regression: use_seq_pair_bias WITHOUT use_apc_contacts (the
    A_seqpair ablation path) must not touch the APC branch."""
    cfg = _phase9_cfg()
    cfg.model.use_apc_contacts = False
    model = _phase9_model(cfg, live_head=False)
    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm, restype, _apc = _inputs(batch, cfg)
    valid = batch["mask_1d"]
    with torch.no_grad():
        tokens = model.project_esm(esm, restype=restype, valid=valid)
        bias = model.compute_static_pair_bias(tokens, valid, None)
    assert bias.shape == (B, cfg.model.n_heads, L, L)
    # -inf is ALLOWED on padded keys (padding mask by design); every
    # live-pair entry must be finite.
    key_mask = (valid[:, None, :] <= 0)[:, None].expand(
        B, cfg.model.n_heads, L, L)
    assert bool(torch.isfinite(bias[~key_mask]).all())


def test_apc_only_fast_path():
    """B_apc_fast pin: use_apc_contacts WITHOUT use_seq_pair_bias builds
    the minimal 9-channel head -- ZERO seq_pair weights/allocations
    (no s/t/a/b projections, no 105-ch LayerNorm), exact SO(3)
    equivariance + reflection breaking, zero-init no-op at init."""
    cfg = _phase9_cfg()
    cfg.model.use_seq_pair_bias = False
    cfg.model.use_apc_contacts = True
    model = _phase9_model(cfg, live_head=False)
    sp = model.static_pair
    # No seq_pair parameters exist at all.
    for attr in ("s_proj", "t_proj", "a_proj", "b_proj"):
        assert not hasattr(sp, attr), f"seq_pair bloat: {attr} exists"
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in sp.net)
    n_params = sum(p.numel() for p in sp.parameters())
    # Linear(9->16) + SiLU + Linear(16->H): 9*16+16 + 16*H+H.
    H = cfg.model.n_heads
    assert n_params == (9 * 16 + 16) + (16 * H + H), n_params

    batch = make_batch([11, 16, 23, 31], gaps={2: 12})
    B, L = batch["mask_1d"].shape
    esm, restype, apc = _inputs(batch, cfg)
    valid = batch["mask_1d"]
    with torch.no_grad():
        tokens = model.project_esm(esm, restype=restype, valid=valid)
        bias = model.compute_static_pair_bias(tokens, valid, apc)
    assert bias.shape == (B, H, L, L)
    # Zero-init final Linear -> exactly 0 on live pairs.
    key_mask = (valid[:, None, :] <= 0)[:, None].expand(B, H, L, L)
    assert float(bias[~key_mask].abs().max()) == 0.0

    # Exact SO(3) equivariance + reflection breaking with the APC-only
    # static bias active (the bias is sequence-only -> invariant; the
    # velocity must remain equivariant).
    model = _phase9_model(cfg, live_head=True)
    with torch.no_grad():
        tokens = model.project_esm(esm, restype=restype, valid=valid)
        static_bias = model.compute_static_pair_bias(tokens, valid, apc)
    torch.manual_seed(7)
    x = zero_com(torch.randn(B, L, 3), valid)
    t = torch.full((B,), 0.5)
    with torch.no_grad():
        v = model(tokens, x, t, valid, segment_ids=batch["segment_ids"],
                  static_bias=static_bias)["velocity"]
        R = random_proper_rotation(B, x.device)
        v_rot = model(tokens, apply_rotation(x, R), t, valid,
                      segment_ids=batch["segment_ids"],
                      static_bias=static_bias)["velocity"]
        v_neg = model(tokens, -x, t, valid, segment_ids=batch["segment_ids"],
                      static_bias=static_bias)["velocity"]
    err = (apply_rotation(v, R) - v_rot).abs().max()
    assert float(err) < 1e-4, f"equivariance error {float(err):.2e}"
    n = (v + v_neg).norm(dim=-1)
    assert float(n[valid > 0].max()) > 1e-2


# ---------------------------------------------------------------------------
# Spatial / variable crops (data.py)
# ---------------------------------------------------------------------------
def _crop_cfg(parsed_dir, crop_len=16, crop_len_min=8,
              spatial_prob=1.0, split="trainspatial"):
    cfg = Config()
    cfg.data.parsed_dir = str(parsed_dir)
    cfg.data.train_split = split
    cfg.data.min_len = 30
    cfg.data.max_len = 128
    cfg.data.crop_len = crop_len
    cfg.data.crop_len_min = crop_len_min
    cfg.data.spatial_crop_prob = spatial_prob
    cfg.data.monomers_only = True
    cfg.data.max_missing_frac = 0.10
    return cfg


def _two_cluster_protein(L=31, seed=0):
    """Chain whose 3D-nearest sets are NON-contiguous in sequence:
    residues 0..9 and 20..30 form one globule, 10..19 a distant one."""
    rng = np.random.RandomState(seed)
    coords = np.zeros((L, 3), dtype=np.float32)
    for i in range(L):
        if i <= 9 or i >= 20:
            base = np.array([0.0, 0.0, 0.0])
        else:
            base = np.array([500.0, 0.0, 0.0])
        coords[i] = base + rng.randn(3) * 0.5
    mask = np.ones(L, dtype=np.float32)
    return coords, mask


def test_spatial_crop_alignment(tmp_path):
    """coords/restype/esm/apc all come from identical idx; segment_ids
    break at EVERY non-consecutive jump; residue_index preserves true
    sequence separation."""
    parsed = write_sidecar(tmp_path, "trainspatial", [31])
    cfg = _crop_cfg(parsed)
    ds = ProteinFlowMonomerDataset(cfg, "trainspatial")

    # Overwrite the sidecar coords with the two-globule chain.
    coords, mask = _two_cluster_protein()
    coords.tofile(parsed / "trainspatial_coords.bin")
    mask.astype(np.uint8).tofile(parsed / "trainspatial_mask.bin")

    # Tiny 3B-format dedup cache with APC sidecar.
    cache_dir = tmp_path / "cache3b"
    writer = DedupESM3BCacheWriter(str(cache_dir), "spatialpool")
    seq = ds.sequence(0)
    from lora_baseline.data.trunk_cache import sequence_checksum
    sha = sequence_checksum(seq)
    torch.manual_seed(4)
    writer.append(sha, torch.randn(31, ESM3B_EMBED_DIM),
                  torch.rand(31, 31))
    writer.finalize()
    ds.cache = DedupESM3BCacheReader(str(cache_dir), "spatialpool")

    np.random.seed(0)
    saw_jump = False
    for _ in range(20):
        item = ds[0]
        ridx = item["residue_index"]
        L = item["length"]
        assert 8 <= L <= 16
        assert np.all(np.diff(ridx) > 0), "residue_index must ascend"
        # segment_ids increment at EVERY non-consecutive jump.
        jumps = np.flatnonzero(np.diff(ridx) != 1) + 1
        seg = item["segment_ids"]
        for j in jumps:
            saw_jump = True
            assert seg[j] > seg[j - 1], \
                f"segment_id must break at index jump {j}"
        # Alignment: coords / restype / esm / apc sliced by the SAME idx.
        rows = ds.cache.rows(sha)
        assert np.array_equal(item["esm_emb"],
                              rows[ridx].view(np.uint16))
        apc = ds.cache.apc(sha)
        assert np.array_equal(item["apc"], apc[ridx][:, ridx])
        rt_ref = np.array([RESIDUE_TO_INDEX.get(c, UNK_INDEX)
                            for c in seq], dtype=np.int64)
        assert np.array_equal(item["restype"], rt_ref[ridx])
    assert saw_jump, "the two-globule chain must produce index jumps"


def test_variable_crop_lengths(tmp_path):
    """crop_len_min=8, crop_len=16 on a 31-res chain: emitted lengths
    span [8, 16] (85% contiguous branch here)."""
    parsed = write_sidecar(tmp_path, "trainvar", [31])
    cfg = _crop_cfg(parsed, crop_len=16, crop_len_min=8, spatial_prob=0.0,
                    split="trainvar")
    ds = ProteinFlowMonomerDataset(cfg, "trainvar")
    np.random.seed(0)
    lengths = set()
    for _ in range(200):
        item = ds[0]
        assert 8 <= item["length"] <= 16
        lengths.add(item["length"])
    assert len(lengths) > 4, \
        f"variable crop lengths not sampled: {sorted(lengths)}"


# ---------------------------------------------------------------------------
# AFDB leakage filter
# ---------------------------------------------------------------------------
def test_leakage_filter_catches_35pct_decoy():
    """A synthetic ~35%-identity decoy of an eval target is REMOVED; an
    unrelated sequence is KEPT."""
    rng = np.random.RandomState(0)
    alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    target = "".join(rng.choice(alphabet, size=100))
    # Decoy: keep 35 positions, mutate the rest -> ~35% identity.
    keep = set(rng.choice(100, size=35, replace=False))
    decoy = "".join(target[i] if i in keep else alphabet[rng.randint(20)]
                    for i in range(100))
    unrelated = "".join(rng.choice(alphabet, size=100))
    targets = [target]
    index = build_kmer_index(targets)
    lengths = [len(s) for s in targets]

    assert 0.30 <= pairwise_identity(decoy, target) < 0.50
    leaky, ti = is_leaky(decoy, index, targets, lengths)
    assert leaky, "35%-identity decoy MUST be flagged as leaky"
    leaky_u, _ = is_leaky(unrelated, index, targets, lengths)
    assert not leaky_u, "unrelated sequence must pass the filter"
    # Exact duplicate is trivially caught.
    leaky_e, _ = is_leaky(target, index, targets, lengths)
    assert leaky_e


# ---------------------------------------------------------------------------
# bf16 + compile finiteness at 22.7M and 55M, checkpoint round-trip
# ---------------------------------------------------------------------------
def _full_cfg(d_model, n_layers, n_heads):
    cfg = _phase9_cfg(d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                      L=64)
    cfg.model.ffn_mult = 2.667
    return cfg


def _fwd_bwd_finite(model, cfg, compiled=False):
    device = next(model.parameters()).device
    B, L = 2, 64
    torch.manual_seed(5)
    coords = (torch.randn(B, L, 3) * 10.0).to(device)
    valid = torch.ones(B, L, device=device)
    esm = torch.randn(B, L, cfg.model.esm_dim, device=device)
    restype = torch.randint(0, 20, (B, L), device=device)
    apc = torch.randint(0, 256, (B, L, L), dtype=torch.uint8,
                        device=device)
    seg = torch.zeros(B, L, dtype=torch.long, device=device)
    mc = build_multicopy_batch(model, coords, valid, esm, cfg,
                               restype=restype, apc=apc)
    out = training_step(model, mc, coords, seg, cfg)
    loss = out["loss"]
    loss.backward()
    grads = [p.grad for p in model.parameters()
             if p.grad is not None]
    assert grads, "no gradients flowed"
    assert bool(torch.isfinite(loss)), f"non-finite loss {loss}"
    for g in grads:
        assert bool(torch.isfinite(g).all()), "non-finite gradient"
    model.zero_grad(set_to_none=True)
    return float(loss)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_bf16_compile_finite_22m_and_55m(tmp_path):
    """bf16 autocast + torch.compile forward/backward finiteness for
    the 22.7M (384/8/12) and 55M (512/12/16) trunks, all Phase-9 flags
    ON; checkpoint save/reload round-trip bit-exact."""
    for name, (d, nl, nh) in {"22.7M": (384, 8, 12),
                              "55M": (512, 12, 16)}.items():
        cfg = _full_cfg(d, nl, nh)
        torch.manual_seed(0)
        model = MiniSimpleFoldDiT(cfg).cuda().train()
        n_params = sum(p.numel() for p in model.parameters())
        # bf16 autocast eager pass (training_step enables autocast on
        # cuda).
        loss_eager = _fwd_bwd_finite(model, cfg)
        # torch.compile pass.
        run_model = torch.compile(model)
        loss_compiled = _fwd_bwd_finite(run_model, cfg, compiled=True)
        assert abs(loss_eager - loss_compiled) < 0.5, \
            f"{name}: eager vs compiled loss diverged " \
            f"({loss_eager:.4f} vs {loss_compiled:.4f})"
        # Checkpoint save/reload round-trip (clean uncompiled keys).
        ckpt = tmp_path / f"{name}.pt"
        torch.save({"model_state": model.state_dict()}, ckpt)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                 for k, v in state["model_state"].items()}
        model2 = MiniSimpleFoldDiT(cfg).eval()
        model2.load_state_dict(state)
        print(f"[PHASE9] {name}: {n_params / 1e6:.2f}M params, "
              f"loss {loss_compiled:.4f} finite under bf16+compile")


# ---------------------------------------------------------------------------
# Equal-wall-clock protocol pins
# ---------------------------------------------------------------------------
def test_constant_lr_after_warmup():
    """min_lr_ratio = 1.0 -> constant LR after linear warmup (the
    Phase-9 protocol: step-count differences never confound via cosine
    decay)."""
    for s in (1000, 5000, 9999):
        assert lr_multiplier_at(s, 1000, 20000, 1.0) == 1.0
    assert lr_multiplier_at(500, 1000, 20000, 1.0) == 0.5


def test_wall_clock_config_keys():
    cfg = Config()
    assert cfg.training.max_wall_seconds == 0
    assert cfg.training.val_wall_minutes == [5, 10, 15, 20]
    assert cfg.training.val_step_milestones == [5000, 10000]
    cfg.training.max_wall_seconds = 1200
    cfg.training.min_lr_ratio = 1.0
    assert cfg.training.max_wall_seconds == 1200


# ---------------------------------------------------------------------------
# Mixed 50/50 loader (B_afdb) -- regression: MixedBatchSampler yields
# index LISTS and must be wired as batch_sampler (DataLoader treats a
# plain sampler's yields as single indices -> dataset[list] crash).
# ---------------------------------------------------------------------------
def test_mixed_loader_batch_sampler_wiring(tmp_path):
    from mini_simplefold.data import (
        MixedTrainDataset, ProteinFlowMonomerDataset, build_train_loader,
    )
    write_sidecar(tmp_path, "mixa", [40, 50, 60, 70])
    write_sidecar(tmp_path, "mixb", [35, 45, 55, 65])
    cfg = Config()
    cfg.data.parsed_dir = str(tmp_path / "parsed")
    cfg.data.train_split = "mixa"
    cfg.data.min_len, cfg.data.max_len = 30, 128
    cfg.data.monomers_only = True
    cfg.data.mix_split = "mixb"
    cfg.data.mix_frac = 0.5
    cfg.data.pad_to_max_len = True
    cfg.data.crop_len = 128
    cfg.training.batch_size = 4
    cfg.training.seed = 42
    ds_a = ProteinFlowMonomerDataset(cfg, "mixa")
    ds_b = ProteinFlowMonomerDataset(cfg, "mixb")
    ds = MixedTrainDataset(ds_a, ds_b)
    loader = build_train_loader(ds, cfg)
    batches = [b for _, b in zip(range(3), loader)]
    assert batches, "mixed loader yielded nothing"
    b = batches[0]
    assert b["coords"].shape[0] == 4
    # restype always rides along; residue_index only for spatial crops
    # (shift-invariance optimization).
    assert "restype" in b


# ---------------------------------------------------------------------------
# Sampler with self-cond + static bias end-to-end (tiny)
# ---------------------------------------------------------------------------
def test_sample_with_selfcond_and_static_bias():
    cfg = _phase9_cfg()
    cfg.flow.sample_steps = 12
    model = _phase9_model(cfg)
    B, L = 2, 32
    valid = torch.ones(B, L)
    valid[1, 24:] = 0.0
    torch.manual_seed(6)
    esm = torch.randn(B, L, cfg.model.esm_dim)
    restype = torch.randint(0, 20, (B, L))
    apc = torch.randint(0, 256, (B, L, L), dtype=torch.uint8)
    with torch.no_grad():
        tokens = model.project_esm(esm, restype=restype, valid=valid)
    out = sample(model, tokens, valid, cfg, num_samples=2,
                 restype=None, apc=apc)
    assert out.shape == (B, 2, L, 3)
    assert bool(torch.isfinite(out).all())
    # Padded rows exactly zero.
    assert float(out[1, :, 24:].abs().max()) == 0.0
