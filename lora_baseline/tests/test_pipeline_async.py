"""Pipeline-async regression guards.

Training throughput depends on the training step (forward + losses +
backward) containing NO hidden host-device synchronizations. Every sync
drains the GPU queue and re-serializes the CPU/GPU pipeline, costing
~25-30% of GPU utilization (measured 2026-11-20 on the ROCm/WSL box; see
lora_baseline/bench_gpu_util.py to re-measure). These tests pin the fixes
that removed the three historical syncs:

  1. forward_tail/forward_trunk must not branch on GPU tensors (the old
     `not padding_mask.any()` check) -- an all-False mask is bit-identical
     to None downstream.
  2. distogram_cross_entropy must not guard on
     `(target_bins_masked == -100).all()` -- the unguarded path yields
     exactly 0.0 loss with exactly-zero gradients for all-masked inputs.
  3. build_ca_coords_nerf must not build its origin constant via
     `torch.tensor([...], device=cuda)` (blocking H2D every call, plus once
     more during checkpoint recompute in backward).

The runtime guard (test_training_step_is_sync_free) catches ANY new sync
in the hot path -- not just these three -- by running a full training step
under torch.cuda.set_sync_debug_mode("error").
"""

from __future__ import annotations

import pathlib

import torch

from ..losses import compute_losses, distogram_cross_entropy
from ..models.nerf import _ORIGIN_CACHE, build_ca_coords_nerf
from .conftest import synthetic_batch

# Known synchronizing patterns that were removed from the hot path. The
# runtime test below is the real guard; this static check makes the failure
# mode obvious even on CPU-only machines.
_KNOWN_SYNC_PATTERNS = {
    "lora_baseline/models/esm2_lora.py": [
        "padding_mask.any()",           # full device sync per forward
    ],
    "lora_baseline/losses/distogram.py": [
        "(target_bins_masked == -100).all()",  # full device sync per forward
    ],
    "lora_baseline/models/nerf.py": [
        "torch.tensor([0.0, 0.0, 0.0, 1.0]",   # blocking H2D per call
    ],
}


def _strip_comments(source: str) -> str:
    """Drop '#' comment portions so documented history in comments doesn't
    trip the pattern check (none of these files use '#' inside strings)."""
    return "\n".join(line.split("#", 1)[0] for line in source.splitlines())


def test_known_sync_patterns_stay_removed():
    root = pathlib.Path(__file__).resolve().parents[2]
    for rel_path, patterns in _KNOWN_SYNC_PATTERNS.items():
        source = _strip_comments((root / rel_path).read_text())
        for pattern in patterns:
            assert pattern not in source, (
                f"{rel_path} reintroduced a device sync: {pattern!r}. "
                "Branching on / constructing GPU tensors in the hot path "
                "serializes the pipeline (see bench_gpu_util.py)."
            )


def test_degenerate_distogram_all_masked():
    """All-masked input: exactly 0.0 loss and exactly-zero gradients.

    Pins the equivalence of removing the historical
    `if (target_bins_masked == -100).all(): return leaf 0.0` guard: with
    ignore_index=-100 and clamped per-protein denominators, the unguarded
    path must reproduce the guard's behavior bit-for-bit.
    """
    torch.manual_seed(0)
    B, L = 2, 16
    logits = torch.randn(B, L, L, 64, requires_grad=True)
    coords = torch.randn(B, L, 3)

    # Fully degenerate batch: every pair ignored.
    mask = torch.zeros(B, L)
    loss = distogram_cross_entropy(logits, coords, mask)
    assert loss.item() == 0.0, f"expected exactly 0.0, got {loss.item()!r}"
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.abs().max().item() == 0.0, "grads must be exactly zero"

    # Mixed batch: one all-masked protein must contribute 0 loss/grad and
    # must not poison the healthy protein.
    logits2 = torch.randn(B, L, L, 64, requires_grad=True)
    mask2 = torch.ones(B, L)
    mask2[0] = 0.0
    loss2 = distogram_cross_entropy(logits2, coords, mask2)
    assert torch.isfinite(loss2) and loss2.item() > 0.0
    loss2.backward()
    assert torch.isfinite(logits2.grad).all()
    assert (logits2.grad[0] == 0).all(), "masked protein must get zero grads"
    assert (logits2.grad[1] != 0).any(), "healthy protein must get grads"


def test_nerf_origin_constant_exact_and_cached():
    """The cached homogeneous origin must be exactly [0, 0, 0, 1] and reused.

    Guards the replacement of the blocking `torch.tensor([...], device=...)`
    construction with an async-built cached constant.
    """
    bond = torch.full((1, 8), 3.8)
    theta = torch.zeros(1, 8)
    phi = torch.zeros(1, 8)
    out1 = build_ca_coords_nerf(bond, theta, phi)
    out2 = build_ca_coords_nerf(bond, theta, phi)
    assert out1.shape == (1, 8, 3)
    assert torch.isfinite(out1).all()
    assert torch.equal(out1, out2), "cached origin must give identical results"

    key = (bond.device.type, bond.device.index, bond.dtype)
    assert key in _ORIGIN_CACHE, "origin constant should be cached after a call"
    assert torch.equal(
        _ORIGIN_CACHE[key].flatten(),
        torch.tensor([0.0, 0.0, 0.0, 1.0]),
    ), "cached origin must be exactly [0, 0, 0, 1]"


def _cuda_sync_probe(model, cfg, device, batch):
    """Run one full training step under sync-debug mode; raise on any sync."""
    rng_state = torch.cuda.get_rng_state()
    model.zero_grad(set_to_none=True)
    try:
        torch.cuda.set_sync_debug_mode("error")
        try:
            losses = compute_losses(model, batch, cfg, device)
            losses["total"].backward()
            del losses
        finally:
            torch.cuda.set_sync_debug_mode("default")
    finally:
        torch.cuda.set_rng_state(rng_state)
        model.zero_grad(set_to_none=True)


def test_training_step_is_sync_free(model, cfg, device):
    """Live + cached training steps must not synchronize host and device.

    This is the runtime regression guard for GPU utilization: any new
    .item()/.any()/blocking-copy in the hot path raises here. Skipped on
    CPU-only machines (sync-debug mode is a CUDA feature).
    """
    if device.type != "cuda":
        import pytest
        pytest.skip("CUDA sync-debug probe requires a GPU")

    # -- live path (forward_trunk + forward_tail + heads + losses) --------
    batch = synthetic_batch()
    _cuda_sync_probe(model, cfg, device, batch)

    # -- cached path (forward_from_trunk on bf16 trunk rows) --------------
    with torch.no_grad():
        hidden, _ = model.backbone.forward_trunk(batch["tokens"].to(device))
    B, T, dim = hidden.shape
    trunk_hidden = torch.zeros(B, T, dim, dtype=torch.bfloat16)
    tail_padding_mask = torch.ones(B, T, dtype=torch.bool)  # True = pad
    for i, length in enumerate(batch["lengths"]):
        trunk_hidden[i, : length + 2] = hidden[i, : length + 2].bfloat16()
        tail_padding_mask[i, : length + 2] = False
    cached_batch = dict(batch)
    cached_batch["trunk_hidden"] = trunk_hidden
    cached_batch["tail_padding_mask"] = tail_padding_mask
    _cuda_sync_probe(model, cfg, device, cached_batch)
