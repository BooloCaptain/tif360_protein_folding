"""Test 3: end-to-end smoke tests.

One training step (forward + loss + backward + optimizer), one L-BFGS
refinement, and one evaluation-metrics call -- all on synthetic data,
without touching SidechainNet or any file outside lora_baseline/.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ..losses import compute_losses
from ..refinement import distogram_kinematics, refine_structure
from ..evaluation.metrics import (
    calculate_gdt_ts, calculate_steric_clashes, calculate_tm_score,
    compute_contiguous_drmsd, kabsch_align, rmsd_after_alignment,
)
from .conftest import synthetic_batch


def test_one_training_step(model, cfg, device):
    batch = synthetic_batch(B=2, L=48, seed=11)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-4)

    before = {n: p.detach().clone() for n, p in model.named_parameters()
              if "lora_B" in n}
    losses = compute_losses(model, batch, cfg, device)
    assert torch.isfinite(losses["total"]), "Non-finite total loss"

    optimizer.zero_grad(set_to_none=True)
    (losses["total"] / 1.0).backward()
    torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
    optimizer.step()

    changed = any(
        not torch.equal(before[n], p.detach()) for n, p in model.named_parameters()
        if "lora_B" in n
    )
    assert changed, "Optimizer step did not update LoRA weights"


def test_one_lbfgs_refinement_step(cfg, device):
    rng = np.random.RandomState(0)
    L = 40
    pred_means = torch.tensor(
        np.stack([np.sin(np.full(L, 1.2)), np.cos(np.full(L, 1.2)),
                  np.sin(np.linspace(-2, 2, L)), np.cos(np.linspace(-2, 2, L)),
                  np.full(L, 3.8)], axis=-1),
        dtype=torch.float32, device=device,
    ).unsqueeze(0)

    logits = torch.randn(1, L, L, cfg.model.disto_bins, device=device) * 2.0
    expected_dists, entropy = distogram_kinematics(
        logits, cfg.model.disto_min, cfg.model.disto_max
    )
    logvar_theta = torch.full((L,), -2.5, device=device)   # all rigid
    logvar_tau = torch.full((L,), 0.5, device=device)      # all flexible

    refined = refine_structure(
        pred_means, expected_dists[0], logvar_theta, logvar_tau, entropy[0],
        cfg.refinement, cfg.model.disto_min, cfg.model.disto_max,
    )
    assert refined.shape == (L, 5)
    assert torch.isfinite(refined).all(), "L-BFGS produced non-finite means"
    # Bond lengths must never move.
    assert torch.allclose(refined[:, 4], pred_means[0][:, 4], atol=1e-6), \
        "Refinement moved frozen bond lengths"


def test_evaluation_metrics_perfect_prediction():
    rng = np.random.RandomState(2)
    true = rng.randn(60, 3).astype(np.float32) * 5.0
    ss = np.array([0] * 20 + [1] * 20 + [2] * 20)

    aligned = kabsch_align(true, true.copy())
    assert rmsd_after_alignment(aligned, true) < 1e-5
    assert calculate_tm_score(aligned, true) > 0.999
    assert calculate_gdt_ts(aligned, true) > 0.999
    assert calculate_steric_clashes(true) >= 0.0

    drmsd = compute_contiguous_drmsd(true, true, ss)
    assert drmsd["full_drmsd"] < 1e-5
    assert drmsd["intra_helix_drmsd"] < 1e-5
    assert drmsd["intra_sheet_drmsd"] < 1e-5

    # A degraded prediction must score worse.
    noisy = true + rng.randn(*true.shape).astype(np.float32) * 3.0
    aligned_noisy = kabsch_align(true, noisy)
    assert calculate_tm_score(aligned_noisy, true) < calculate_tm_score(aligned, true)
    assert rmsd_after_alignment(aligned_noisy, true) > 1.0


def test_validation_loop(model, cfg, device):
    """run_validation must return finite losses and restore training mode."""
    from ..train import run_validation

    batches = [synthetic_batch(B=2, L=48, seed=21),
               synthetic_batch(B=1, L=32, seed=22)]
    model.train()
    val = run_validation(model, batches, cfg, device)
    for key in ("nll", "disto", "3d_local", "total"):
        assert np.isfinite(val[key]), f"Non-finite validation loss: {key}"
    assert model.training, "run_validation must restore training mode"


def test_amp_fp32_islands(model, cfg, device):
    """Under bf16 autocast, the sensitive math must stay fp32:
    unit-vector means (head), Gaussian NLL (exp(-logvar)), NeRF + 3D loss."""
    if device.type != "cuda":
        pytest.skip("bf16 autocast requires CUDA")

    batch = synthetic_batch(seed=31)
    tokens = batch["tokens"].to(device)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        pred_1d, _ = model(tokens)
    assert pred_1d.dtype == torch.float32, \
        "Unit-vector means must leave the geometry head in fp32 under autocast"

    losses = compute_losses(model, batch, cfg, device)
    assert losses["nll"].dtype == torch.float32, "Gaussian NLL must be fp32"
    assert losses["3d_local"].dtype == torch.float32, "3D loss must be fp32"
    assert losses["pred_coords"].dtype == torch.float32, "NeRF output must be fp32"
    assert torch.isfinite(losses["total"]), "Non-finite total loss under AMP"


def test_gradient_checkpointing_smoke(device):
    """The optional checkpointing path must produce identical-shape outputs."""
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 4 * 1024 ** 3:
            pytest.skip(
                f"only {free_bytes / 1e9:.1f} GB free VRAM "
                "(a training run may be active); needs ~4 GB for a second model"
            )
    from ..models import build_model
    from .conftest import make_config

    cfg = make_config(gradient_checkpointing=True)
    m = build_model(cfg).to(device)
    m.train()
    batch = synthetic_batch(B=1, L=32, seed=13)
    tokens = batch["tokens"].to(device)
    pred_1d, disto_logits = m(tokens)
    Lp = tokens.shape[1]  # collate pads to a multiple of 64
    assert pred_1d.shape == (1, Lp, 8)
    assert disto_logits.shape[:3] == (1, Lp, Lp)
    assert torch.isfinite(pred_1d).all()

    # Gradients must flow through the checkpointed LoRA layers, including the
    # FIRST one whose input has requires_grad=False (everything below is frozen).
    m.zero_grad(set_to_none=True)
    (pred_1d.sum() + disto_logits.sum()).backward()
    lora_gradsum = sum(p.grad.abs().sum().item() for n, p in m.named_parameters()
                      if "lora" in n and p.grad is not None)
    assert lora_gradsum > 0, "No gradients through checkpointed LoRA layers"
    # Clean up the large model promptly.
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
