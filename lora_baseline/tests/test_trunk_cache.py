"""Trunk-cache tests: bit-exact trunk/tail split, cached-crop divergence
(documented semantics change), memmap round-trip + integrity, and cached
gradient flow (with and without gradient checkpointing).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from ..data.dataset import ESM_AA_TO_IDX
from ..data.trunk_cache import EMBED_DIM, TrunkCacheReader, TrunkCacheWriter
from ..losses import distogram_cross_entropy, gaussian_nll_loss
from .conftest import make_config, synthetic_batch


def _rand_tokens(length: int, seed: int) -> torch.Tensor:
    rng = np.random.RandomState(seed)
    aas = list(ESM_AA_TO_IDX.values())
    return torch.tensor(rng.choice(aas, size=length), dtype=torch.long)


def _monolithic_reference(backbone, tokens):
    """The ORIGINAL live forward: one esm_model(..., need_head_weights=True) call."""
    B, L = tokens.shape
    esm_tokens = backbone._add_special_tokens(tokens)
    out = backbone.esm_model(esm_tokens, repr_layers=[backbone.num_layers],
                             need_head_weights=True)
    reps = out["representations"][backbone.num_layers][:, 1: L + 1, :]
    attn = out["attentions"][:, -backbone.extract_layers:, :, 1: L + 1, 1: L + 1]
    B_a, n_ext, n_heads, _, _ = attn.shape
    attn = attn.reshape(B_a, n_ext * n_heads, L, L).permute(0, 2, 3, 1)
    return reps, attn


# ---------------------------------------------------------------------------
# 1. Trunk/tail split is bit-exact vs. the monolithic fair-esm forward
# ---------------------------------------------------------------------------
def test_trunk_tail_bit_exact(model, device):
    was_training = model.training
    model.eval()  # dropout off -> deterministic
    try:
        batch = synthetic_batch()  # 2 proteins, unequal lengths -> padding
        tokens = batch["tokens"].to(device)
        with torch.no_grad():
            reps_new, attn_new = model.backbone(tokens)
            reps_old, attn_old = _monolithic_reference(model.backbone, tokens)
        assert torch.equal(reps_new, reps_old), "reps differ from monolithic forward"
        assert torch.equal(attn_new, attn_old), "attn differs from monolithic forward"

        # Composition identity: forward == forward_tail(forward_trunk(...)).
        with torch.no_grad():
            hidden, padding_mask = model.backbone.forward_trunk(tokens)
            assert hidden.shape == (tokens.shape[0], tokens.shape[1] + 2, EMBED_DIM)
            reps_c, attn_c = model.backbone.forward_tail(hidden, padding_mask)
        assert torch.equal(reps_c, reps_new)
        assert torch.equal(attn_c, attn_new)
    finally:
        model.train(was_training)


# ---------------------------------------------------------------------------
# 2. Cached-crop semantics: uncropped == bit-exact, cropped == diverges
# ---------------------------------------------------------------------------
def test_cached_crop_divergence(model, device):
    """Slicing a cached FULL-length trunk embedding is NOT the same as running
    the trunk on the crop -- ESM-2 is globally attentive. This is the
    documented semantics change of cached training; this test pins it so
    nobody mistakes it for a bug (or silently "fixes" it).
    """
    was_training = model.training
    model.eval()
    try:
        L_full, start, end = 300, 100, 200
        tokens_full = _rand_tokens(L_full, seed=7).unsqueeze(0).to(device)

        with torch.no_grad():
            hidden, _ = model.backbone.forward_trunk(tokens_full)  # [1, 302, 1280]

            # --- uncropped window: [BOS, all residues, EOS] ------------------
            window = hidden[:, 0: L_full + 2]
            reps_cached, attn_cached = model.backbone.forward_tail(window, None)
            reps_live, attn_live = model.backbone(tokens_full)
        assert torch.equal(reps_cached, reps_live), (
            "uncropped cached window must be bit-exact with live mode")
        assert torch.equal(attn_cached, attn_live)

        # --- cropped window: [BOS, residues 100..200, EOS] ------------------
        with torch.no_grad():
            window = torch.cat(
                (hidden[:, 0:1], hidden[:, start + 1: end + 1],
                 hidden[:, L_full + 1: L_full + 2]), dim=1)
            reps_cached, attn_cached = model.backbone.forward_tail(window, None)
            reps_live, attn_live = model.backbone(tokens_full[:, start:end])
        assert reps_cached.shape == reps_live.shape
        assert attn_cached.shape == attn_live.shape
        reps_diff = (reps_cached - reps_live).abs().max().item()
        attn_diff = (attn_cached - attn_live).abs().max().item()
        print(f"\n[DIVergence] cached-crop vs live-crop: reps max|diff| = {reps_diff:.4f}, "
              f"attn max|diff| = {attn_diff:.4f}  (expected: NON-zero)")
        assert reps_diff > 1e-4, (
            "cached crop unexpectedly identical to live crop -- if the trunk "
            "became windowed/local this test (and the semantics note) must be "
            "revisited")
    finally:
        model.train(was_training)


# ---------------------------------------------------------------------------
# 3. Cache round-trip, integrity checks, DataLoader workers
# ---------------------------------------------------------------------------
class _RowDataset(Dataset):
    def __init__(self, reader):
        self.reader = reader

    def __len__(self):
        return len(self.reader)

    def __getitem__(self, idx):
        return torch.from_numpy(self.reader.rows(idx).copy())


def _write_tiny_cache(tmp_path, sequences, trunk_end=27):
    rng = np.random.RandomState(0)
    writer = TrunkCacheWriter(str(tmp_path), "train", num_records=len(sequences))
    hiddens = []
    for pos, seq in enumerate(sequences):
        L = len(seq)
        hidden = torch.from_numpy(rng.randn(L + 2, EMBED_DIM).astype(np.float32))
        hiddens.append(hidden)
        writer.append(pos, hidden, seq)
    meta = writer.finalize({
        "esm_model_name": "esm2_t33_650M_UR50D",
        "trunk_end": trunk_end,
        "casp_version": 12,
        "thinning": 30,
        "max_len": 1024,
        "skipped_long": 0,
    })
    return hiddens, meta


def test_cache_roundtrip_and_integrity(tmp_path):
    sequences = ["ACDEFGHIKL", "ACDEFGHIKLACDEFGHIKL", "ACDEFGHIKLACDEFGH"]
    hiddens, meta = _write_tiny_cache(tmp_path, sequences)

    expected = {"esm_model_name": "esm2_t33_650M_UR50D", "trunk_end": 27,
                "casp_version": 12, "thinning": 30, "max_len": 1024}
    reader = TrunkCacheReader(str(tmp_path), "train", expected, sequences)
    assert len(reader) == 3

    # Bit-exact bf16 recovery through the int16 memmap path.
    for i, hidden in enumerate(hiddens):
        rows = reader.rows(i)  # int16 [L+2, 1280]
        recovered = torch.from_numpy(rows).view(torch.bfloat16).float()
        assert torch.equal(recovered, hidden.to(torch.bfloat16).float()), (
            f"protein {i}: bf16 round-trip not bit-exact")

    # DataLoader workers read cleanly (lazy per-worker memmap open).
    # batch_size=1: proteins have different row counts, so default collate
    # cannot stack them -- the point here is worker-side memmap access.
    loader = DataLoader(_RowDataset(reader), batch_size=1, num_workers=2)
    seen = 0
    for batch in loader:
        seen += batch.shape[0]
        assert batch.shape[2] == EMBED_DIM
    assert seen == 3

    # --- fail loudly on mismatches ------------------------------------------
    bad = dict(expected, trunk_end=26)
    with pytest.raises(ValueError, match="trunk_end"):
        TrunkCacheReader(str(tmp_path), "train", bad, sequences)

    with pytest.raises(ValueError, match="misaligned"):
        TrunkCacheReader(str(tmp_path), "train", expected, sequences[::-1])

    with pytest.raises(ValueError, match="different filter"):
        TrunkCacheReader(str(tmp_path), "train", expected, sequences[:2])

    with pytest.raises(FileNotFoundError):
        TrunkCacheReader(str(tmp_path), "valid-10", expected, sequences)


# ---------------------------------------------------------------------------
# 4. Cached gradient flow (LoRA + heads), with and without checkpointing
# ---------------------------------------------------------------------------
def _assert_cached_gradients(model, device):
    batch = synthetic_batch(seed=3)
    tokens = batch["tokens"].to(device)
    mask = batch["mask_1d"].to(device)

    # Build a cached-style batch: trunk rows + tail padding mask.
    with torch.no_grad():
        hidden, padding_mask = model.backbone.forward_trunk(tokens)

    model.zero_grad(set_to_none=True)
    pred_1d, disto_logits = model.forward_from_trunk(hidden, padding_mask)
    total = (gaussian_nll_loss(pred_1d, batch["angles"].to(device),
                               batch["distances"].to(device), mask)
             + distogram_cross_entropy(disto_logits, batch["coords"].to(device), mask))
    total.backward()

    lora_names = [n for n, p in model.named_parameters()
                  if "lora_A" in n or "lora_B" in n]
    lora_grad = sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                    if ("lora_A" in n or "lora_B" in n) and p.grad is not None)
    assert lora_grad > 0, "cached forward produced no LoRA gradients"
    for name, p in model.named_parameters():
        if "esm_model" in name and "lora" not in name:
            assert p.grad is None, f"frozen base param got a gradient: {name}"
        elif "esm_model" not in name:
            assert p.grad is not None and p.grad.abs().sum().item() > 0, \
                f"head param got no gradient: {name}"
    assert lora_names, "no LoRA parameters found"


def test_cached_gradients(model, device):
    _assert_cached_gradients(model, device)


def test_cached_gradients_checkpointing(device):
    """Gradient checkpointing is patched onto the LoRA layer forwards; the
    tail must still carry gradients through the recomputation."""
    cfg = make_config(gradient_checkpointing=True)
    m = None
    try:
        from ..models import build_model
        m = build_model(cfg).to(device)
        m.train()
        _assert_cached_gradients(m, device)
    finally:
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
