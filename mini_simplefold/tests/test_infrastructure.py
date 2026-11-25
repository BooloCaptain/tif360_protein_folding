"""Infrastructure invariants: schedule, EMA resume, RNG, sync-free, cache."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mini_simplefold.cache_esm import Layer33CacheWriter, Layer33CacheReader
from mini_simplefold.config import Config
from mini_simplefold.flow import build_multicopy_batch, training_step
from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT
from mini_simplefold.train import (
    EMA, build_lr_scheduler, lr_multiplier_at, save_resume_checkpoint,
    load_resume_checkpoint,
)

from conftest import make_batch, make_cfg


# ---------------------------------------------------------------------------
# Cosine schedule
# ---------------------------------------------------------------------------
def test_lr_schedule_warmup_and_cosine():
    assert lr_multiplier_at(0, 100, 1000, 0.05) == 0.0
    assert abs(lr_multiplier_at(50, 100, 1000, 0.05) - 0.5) < 1e-9
    assert abs(lr_multiplier_at(100, 100, 1000, 0.05) - 1.0) < 1e-9
    # Midpoint of the cosine arc.
    mid = lr_multiplier_at(550, 100, 1000, 0.05)
    assert abs(mid - (0.05 + 0.95 * 0.5)) < 1e-9
    # Clamped past total.
    assert lr_multiplier_at(5000, 100, 1000, 0.05) == 0.05
    # min_lr_ratio 1.0 = constant after warmup (overfit preset).
    assert lr_multiplier_at(700, 100, 1000, 1.0) == 1.0


def test_lr_scheduler_roundtrip():
    cfg = make_cfg()
    cfg.training.warmup_steps = 2
    cfg.training.total_steps = 10
    cfg.training.min_lr_ratio = 0.05
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = build_lr_scheduler(opt, cfg)
    for _ in range(5):
        opt.step()
        sched.step()
    state = sched.state_dict()
    sched2 = build_lr_scheduler(
        opt, cfg)
    sched2.load_state_dict(state)
    opt.step()
    sched.step()
    l1 = opt.param_groups[0]["lr"]
    opt.step()
    sched2.step()
    assert opt.param_groups[0]["lr"] == l1  # same trajectory


# ---------------------------------------------------------------------------
# EMA + full resume round-trip
# ---------------------------------------------------------------------------
def test_ema_karras_warmup():
    model = torch.nn.Linear(4, 4)
    ema = EMA(model, decay=0.999)
    with torch.no_grad():
        model.weight += 1.0
    ema.update(model, step=0)
    # Warmup dominates at step 0: decay = 1/10 -> shadow moved 90%.
    moved = (ema.shadow["weight"] - (model.weight - 1.0)).abs().max()
    assert 0.85 < float(moved) < 0.95
    ema.update(model, step=100000)
    # Past warmup: full decay.
    w_before = ema.shadow["weight"].clone()
    with torch.no_grad():
        model.weight += 1.0
    ema.update(model, step=100001)
    delta = (ema.shadow["weight"] - w_before).abs().max()
    assert 0.0005 < float(delta) < 0.0015   # ~ (1 - 0.999) * 1.0


def test_full_resume_roundtrip(tmp_path):
    cfg = make_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = build_lr_scheduler(opt, cfg)
    ema = EMA(model, decay=0.99)
    # Two real steps.
    batch = make_batch([16, 24], pad_multiple=16)
    B, L = batch["coords"].shape[:2]
    esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16)
    for _ in range(2):
        mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"],
                                   esm_emb, cfg)
        out = training_step(model, mc, batch["coords"], batch["segment_ids"],
                            cfg)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        sched.step()
        ema.update(model, step=2)
    path = tmp_path / "last.pt"
    save_resume_checkpoint(path, model, ema, opt, sched, 2, 1234, 0.5)

    model2 = MiniSimpleFoldDiT(cfg)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = build_lr_scheduler(opt2, cfg)
    ema2 = EMA(model2, decay=0.99)
    state = load_resume_checkpoint(path, model2, ema2, opt2, sched2)
    assert state["step"] == 2 and state["tokens_seen"] == 1234
    assert abs(state["best_val_tm"] - 0.5) < 1e-9
    for (n1, p1), (n2, p2) in zip(model.named_parameters(),
                                  model2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    for k in ema.shadow:
        assert torch.equal(ema.shadow[k], ema2.shadow[k])
    s1, s2 = opt.state_dict()["state"], opt2.state_dict()["state"]
    assert set(s1) == set(s2)
    for k in s1:
        for f, v in s1[k].items():
            if torch.is_tensor(v):
                assert torch.equal(v, s2[k][f]), f"opt state mismatch {k}.{f}"


# ---------------------------------------------------------------------------
# Deterministic validation RNG
# ---------------------------------------------------------------------------
def test_deterministic_validation_rng():
    """Same seed -> identical SDE draws; global RNG state untouched."""
    cfg = make_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    B, L = 2, 24
    esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16)
    valid = torch.ones(B, L)
    tokens = model.project_esm(esm_emb)

    state_before = torch.get_rng_state()
    g1 = torch.Generator()
    g1.manual_seed(1234)
    out1 = __import__("mini_simplefold.flow", fromlist=["sample"]).sample(
        model, tokens, valid, cfg, num_samples=2, sampler="sde", steps=8,
        generator=g1)
    state_mid = torch.get_rng_state()
    g2 = torch.Generator()
    g2.manual_seed(1234)
    out2 = __import__("mini_simplefold.flow", fromlist=["sample"]).sample(
        model, tokens, valid, cfg, num_samples=2, sampler="sde", steps=8,
        generator=g2)
    assert torch.equal(out1, out2)
    # Global RNG untouched by the generator-scoped draws.
    assert torch.equal(state_before, state_mid)
    assert torch.equal(state_mid, torch.get_rng_state())


# ---------------------------------------------------------------------------
# Sync-free hot path (CUDA only)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm only")
def test_sync_free_training_step():
    """A non-logging training step runs with sync debugging set to ERROR."""
    cfg = make_cfg()
    device = torch.device("cuda")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = make_batch([16, 32], pad_multiple=16)
    B, L = batch["coords"].shape[:2]
    esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16).to(device)
    coords = batch["coords"].to(device)
    valid = batch["mask_1d"].to(device)
    seg = batch["segment_ids"].to(device)

    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(2):
            mc = build_multicopy_batch(model, coords, valid, esm_emb, cfg)
            out = training_step(model, mc, coords, seg, cfg)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema = EMA(model, decay=0.99)
            ema.update(model, step=1)
    finally:
        torch.cuda.set_sync_debug_mode("default")


# ---------------------------------------------------------------------------
# Mini Layer-33 cache round-trip + checksum guard
# ---------------------------------------------------------------------------
def test_cache_roundtrip_and_checksum(tmp_path):
    torch.manual_seed(0)
    n = 3
    writer = Layer33CacheWriter(str(tmp_path), "train", num_records=n)
    seqs, hiddens = [], []
    for i in range(n):
        L = 8 + 4 * i
        seq = ("ACDEFGHIKLMNPQRSTVWY" * 10)[:L]
        seqs.append(seq)
        hiddens.append(torch.randn(L, 1280))
        writer.append(i, hiddens[-1], seq)
    writer.finalize(extra_meta={"limit_indices": list(range(n))})

    reader = Layer33CacheReader(str(tmp_path), "train")
    assert reader.num_records == n
    for i in range(n):
        rows = reader.rows(i, seq=seqs[i])
        back = torch.from_numpy(np.array(rows, copy=True)).view(torch.bfloat16)
        ref = hiddens[i].to(torch.bfloat16)
        assert torch.equal(back, ref), f"cache roundtrip mismatch at {i}"

    # Corrupted sequence -> checksum error.
    with pytest.raises(ValueError, match="checksum mismatch"):
        reader.rows(0, seq="WWWWWWWW")


def test_cache_reader_missing_split(tmp_path):
    with pytest.raises(FileNotFoundError):
        Layer33CacheReader(str(tmp_path), "valid")
