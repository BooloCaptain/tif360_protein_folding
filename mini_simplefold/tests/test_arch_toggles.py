"""Architecture toggles & NaN safety under bf16 autocast + fp32 loss island.

Both ``use_pair_bias`` modes (plus the pLDDT head) on mixed-length padded
batches with internal gaps: zero NaN/Inf in outputs and grads, the
gradient cascade opens within a few steps (zero-init velocity head is the
ONLY zero-init in the output path), and the pLDDT loss contributes ZERO
gradient into the DiT trunk.
"""

from __future__ import annotations

import pytest
import torch

from mini_simplefold.flow import build_multicopy_batch, training_step
from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT

from conftest import make_batch, make_cfg


def _train_a_few_steps(cfg, batch, steps=4, device="cpu"):
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    esm_emb = batch["esm_emb"] if "esm_emb" in batch else None
    if esm_emb is None:
        B, L = batch["coords"].shape[:2]
        esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16).to(device)
    coords = batch["coords"].to(device)
    valid = batch["mask_1d"].to(device)
    seg = batch["segment_ids"].to(device)
    for _ in range(steps):
        mc = build_multicopy_batch(model, coords, valid, esm_emb, cfg)
        out = training_step(model, mc, coords, seg, cfg)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
    return model, out


@pytest.mark.parametrize("pair_bias", [False, True])
def test_no_nan_and_gradient_cascade(pair_bias, mixed_batch):
    """4 steps: finite outputs/grads; every active param gets nonzero grad."""
    cfg = make_cfg(use_pair_bias=pair_bias)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = mixed_batch
    B, L = batch["coords"].shape[:2]
    esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16).to(device)
    coords = batch["coords"].to(device)
    valid = batch["mask_1d"].to(device)
    seg = batch["segment_ids"].to(device)

    for step in range(4):
        mc = build_multicopy_batch(model, coords, valid, esm_emb, cfg)
        out = training_step(model, mc, coords, seg, cfg)
        assert torch.isfinite(out["loss"]).all(), f"non-finite loss @ {step}"
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        if device == "cuda":
            torch.cuda.synchronize()
        for name, p in model.named_parameters():
            assert p.grad is None or torch.isfinite(p.grad).all(), \
                f"non-finite grad in {name} @ step {step}"
        opt.step()

    # After the cascade opens (<= 3 steps), every active param moved.
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, \
            f"dead parameter (zero grad after 4 steps): {name}"


def test_plddt_loss_zero_gradient_into_trunk(mixed_batch):
    """The pLDDT CE loss contributes EXACTLY zero gradient to the trunk."""
    from mini_simplefold.flow import plddt_ce_loss

    cfg = make_cfg(use_plddt_head=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    batch = mixed_batch
    B, L = batch["coords"].shape[:2]
    esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16).to(device)
    coords = batch["coords"].to(device)
    valid = batch["mask_1d"].to(device)
    seg = batch["segment_ids"].to(device)
    mc = build_multicopy_batch(model, coords, valid, esm_emb, cfg)

    # Full loss: trunk + head both receive gradient.
    out = training_step(model, mc, coords, seg, cfg)
    out["loss"].backward()
    full_grads = {n: p.grad.clone() for n, p in model.named_parameters()
                  if p.grad is not None}
    trunk_names = [n for n in full_grads if not n.startswith("plddt_head.")]
    assert any(full_grads[n].abs().sum() > 0 for n in trunk_names)

    # pLDDT-only loss: gradient reaches ONLY the pLDDT head.
    model.zero_grad(set_to_none=True)
    torch.manual_seed(123)
    mc2 = build_multicopy_batch(model, coords, valid, esm_emb, cfg)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device == "cuda"):
        out2 = model(mc2["esm_tokens"], mc2["x_t"], mc2["t"], mc2["valid"])
    with torch.autocast(device_type=device.type, enabled=False):
        t_expand = mc2["t"][:, None, None]
        x1_hat = mc2["x_t"] + (1.0 - t_expand) * out2["velocity"].float().detach()
        pred_ang = x1_hat * cfg.data.coord_scale
        true_ang = coords.float().repeat_interleave(
            cfg.training.num_copies, dim=0)
        l_plddt = plddt_ce_loss(out2["plddt_logits"], pred_ang, true_ang,
                                mc2["valid"], mc2["t"], cfg)
    l_plddt.mean().backward()
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        assert n.startswith("plddt_head."), \
            f"pLDDT loss leaked gradient into trunk param {n}"


def test_padded_rows_exactly_zero(mixed_batch):
    """Padded positions produce exactly-zero velocity and latents."""
    for pair_bias in (False, True):
        cfg = make_cfg(use_pair_bias=pair_bias)
        torch.manual_seed(0)
        model = MiniSimpleFoldDiT(cfg).eval()
        batch = mixed_batch
        B, L = batch["coords"].shape[:2]
        esm_emb = torch.randn(B, L, 1280).to(torch.bfloat16)
        tokens = model.project_esm(esm_emb)
        x_t = torch.randn(B, L, 3)
        t = torch.rand(B) * 0.9 + 0.05
        out = model(tokens, x_t, t, batch["mask_1d"])
        pad = (batch["mask_1d"] <= 0)
        assert (out["velocity"][pad] == 0).all()
        assert (out["latents"][pad] == 0).all()
        if "plddt_logits" in out:
            assert torch.isfinite(out["plddt_logits"]).all()


def test_pair_bias_param_delta():
    """use_pair_bias: true adds exactly the PairBiasEncoder parameters."""
    cfg_off = make_cfg(use_pair_bias=False)
    cfg_on = make_cfg(use_pair_bias=True)
    m_off = MiniSimpleFoldDiT(cfg_off)
    m_on = MiniSimpleFoldDiT(cfg_on)
    n_off = sum(p.numel() for p in m_off.parameters())
    n_on = sum(p.numel() for p in m_on.parameters())
    assert n_on > n_off
    # The delta is exactly the pair-bias encoder.
    pb = sum(p.numel() for p in m_on.pair_bias.parameters())
    assert n_on - n_off == pb
