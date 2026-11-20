"""Test 1: parameter freezing and gradient flow.

Verifies:
  * All base ESM-2 parameters are frozen; only LoRA adapters and the 1D/2D
    heads have requires_grad=True.
  * The Gaussian NLL (1D track) produces non-zero LoRA gradients.
  * The 2D distogram loss produces non-zero LoRA gradients -- proving
    gradients reach the adapters through the extracted attention maps.
  * The 3D reconstruction loss produces non-zero LoRA gradients.
  * Frozen base weights never receive gradients.

Note: the Gaussian head's output layer uses the legacy physical-prior bias
init with a tiny (1e-3) weight noise so that all losses reach the backbone at
step 0 (the legacy model routed gradients around its zero-init via the
SpatialAttentionPooler, which this baseline removes).
"""

from __future__ import annotations

import torch

from ..losses import distogram_cross_entropy, gaussian_nll_loss, sliding_window_drmsd
from .conftest import synthetic_batch


def _lora_named_params(model):
    return [(n, p) for n, p in model.named_parameters()
            if "lora_A" in n or "lora_B" in n]


def _lora_gradsum(model):
    return sum(p.grad.abs().sum().item() for _, p in _lora_named_params(model)
               if p.grad is not None)


def test_freezing_pattern(model):
    lora_names = {n for n, _ in _lora_named_params(model)}
    for name, p in model.named_parameters():
        if name in lora_names:
            assert p.requires_grad, f"LoRA param should be trainable: {name}"
        elif "esm_model" in name:
            assert not p.requires_grad, f"Base ESM param should be frozen: {name}"
        else:
            assert p.requires_grad, f"Head param should be trainable: {name}"


def test_nll_gradients_reach_lora(model, device):
    batch = synthetic_batch()
    tokens = batch["tokens"].to(device)
    mask = batch["mask_1d"].to(device)
    angles = batch["angles"].to(device)
    distances = batch["distances"].to(device)

    model.zero_grad(set_to_none=True)
    pred_1d, _ = model(tokens)
    loss = gaussian_nll_loss(pred_1d, angles, distances, mask)
    loss.backward()

    assert _lora_gradsum(model) > 0, "NLL produced no LoRA gradients"
    for name, p in model.named_parameters():
        if "esm_model" in name and "lora" not in name:
            assert p.grad is None, f"Frozen base param got a gradient: {name}"


def test_distogram_loss_gradients_reach_lora_via_attention(model, device):
    """The distogram head consumes extracted attention maps; gradients must
    backpropagate into the LoRA adapters through them."""
    batch = synthetic_batch(seed=1)
    tokens = batch["tokens"].to(device)
    mask = batch["mask_1d"].to(device)
    coords = batch["coords"].to(device)

    model.zero_grad(set_to_none=True)
    _, disto_logits = model(tokens)
    loss = distogram_cross_entropy(disto_logits, coords, mask)
    loss.backward()

    nonzero = [n for n, p in _lora_named_params(model)
               if p.grad is not None and p.grad.abs().sum().item() > 0]
    assert nonzero, ("Distogram loss produced no LoRA gradients -- attention "
                     "maps are not carrying gradients")


def test_3d_loss_gradients_reach_lora(model, device):
    """The sliding-window dRMSD flows through mu (normalize/softplus) and the
    differentiable NeRF back into the LoRA adapters."""
    batch = synthetic_batch(seed=2)
    tokens = batch["tokens"].to(device)
    mask = batch["mask_1d"].to(device)
    coords = batch["coords"].to(device)

    model.zero_grad(set_to_none=True)
    pred_1d, _ = model(tokens)
    pred_coords = model.predict_coords(pred_1d)
    loss = sliding_window_drmsd(pred_coords, coords, mask)
    loss.backward()

    assert _lora_gradsum(model) > 0, "3D loss produced no LoRA gradients"


def test_head_gradients(model, device):
    batch = synthetic_batch(seed=4)
    tokens = batch["tokens"].to(device)
    mask = batch["mask_1d"].to(device)
    coords = batch["coords"].to(device)

    model.zero_grad(set_to_none=True)
    pred_1d, disto_logits = model(tokens)
    total = (gaussian_nll_loss(pred_1d, batch["angles"].to(device),
                               batch["distances"].to(device), mask)
             + distogram_cross_entropy(disto_logits, coords, mask))
    total.backward()

    for name, p in model.named_parameters():
        if "esm_model" not in name:
            assert p.grad is not None and p.grad.abs().sum().item() > 0, \
                f"Head param got no gradient: {name}"
