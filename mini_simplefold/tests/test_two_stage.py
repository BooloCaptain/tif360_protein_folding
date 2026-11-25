"""Two-stage support: init_from EMA transfer, QK-norm, frozen-trunk pLDDT."""

from __future__ import annotations

import torch

from mini_simplefold.flow import build_multicopy_batch, training_step
from mini_simplefold.models.simplefold_dit import (
    MiniSimpleFoldDiT, PLddtTransformer, QKNorm, count_parameters,
)
from mini_simplefold.train import EMA, apply_init_from
from mini_simplefold.train_plddt import _masked_ce, _plddt_step

from conftest import make_batch, make_cfg


def test_qk_norm_normalizes_and_scales():
    qk = QKNorm(head_dim=8)
    x = torch.randn(4, 8) * 100.0
    out = qk(x)
    rms = out.float().pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_model_with_qk_norm_forward_finite():
    cfg = make_cfg(use_pair_bias=True)
    cfg.model.use_qk_norm = True
    model = MiniSimpleFoldDiT(cfg)
    B, L = 2, 24
    tokens = torch.randn(B, L, cfg.model.d_model)
    x = torch.randn(B, L, 3)
    t = torch.rand(B)
    valid = torch.ones(B, L)
    out = model(tokens, x, t, valid)
    assert torch.isfinite(out["velocity"]).all()
    # QK-norm parameters exist and are trainable.
    qk_params = [n for n, _ in model.named_parameters() if "qk_norm" in n]
    assert qk_params, "use_qk_norm must create QKNorm parameters"
    n_with = count_parameters(model)
    cfg2 = make_cfg(use_pair_bias=True)
    cfg2.model.use_qk_norm = False
    n_without = count_parameters(MiniSimpleFoldDiT(cfg2))
    assert n_with > n_without


def test_init_from_loads_ema_weights():
    """init_from loads the checkpoint's EMA weights into the model."""
    cfg = make_cfg(use_pair_bias=True)
    model_a = MiniSimpleFoldDiT(cfg)
    # Distinct "pretrained" weights + a distinct EMA shadow.
    with torch.no_grad():
        for p in model_a.parameters():
            p.add_(0.33)
    ema = EMA(model_a, decay=0.99)
    with torch.no_grad():
        for p in model_a.parameters():
            p.add_(0.5)          # live weights now differ from EMA
    ckpt_path = "/tmp/mini_simplefold_test_init_from.pt"
    torch.save({"model_state": model_a.state_dict(),
                "ema_state": ema.state_dict(),
                "step": 12345, "best_val_tm": 0.9}, ckpt_path)

    cfg.training.init_from = ckpt_path
    model_b = MiniSimpleFoldDiT(cfg)
    what = apply_init_from(cfg, model_b)
    assert what == "EMA"
    for n, p in model_b.named_parameters():
        assert torch.equal(p.detach(), ema.shadow[n].to(p.dtype)), \
            f"init_from must load EMA weights at '{n}'"
    # A fresh EMA over the loaded model shadows exactly those weights.
    ema_b = EMA(model_b, decay=0.99)
    for n, p in model_b.named_parameters():
        assert torch.equal(ema_b.shadow[n], ema.shadow[n])


def test_plddt_stage_trunk_bit_identical():
    """The frozen trunk is BIT-IDENTICAL after pLDDT head training steps;
    gradients reach ONLY the head."""
    torch.manual_seed(0)
    cfg = make_cfg(use_pair_bias=True)
    cfg.model.use_plddt_head = False
    model = MiniSimpleFoldDiT(cfg)
    # Simulate a trained folding checkpoint (real format: model_state
    # with buffers + EMA shadow of the parameters).
    ckpt = {"model_state": model.state_dict(),
            "ema_state": {n: p.detach().clone().float()
                          for n, p in model.named_parameters()},
            "step": 3000}
    ckpt_path = "/tmp/mini_simplefold_test_plddt_trunk.pt"
    torch.save(ckpt, ckpt_path)

    from mini_simplefold.evaluate import load_model_from_checkpoint
    model = load_model_from_checkpoint(cfg, ckpt_path,
                                       torch.device("cpu"))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    trunk_before = {n: t.clone() for n, t in model.state_dict().items()}

    plddt = PLddtTransformer(d_model=cfg.model.d_model,
                             n_heads=2, n_layers=2,
                             n_bins=cfg.model.plddt_bins)
    opt = torch.optim.AdamW(plddt.parameters(), lr=1e-4)

    B, L = 2, 32
    batch = make_batch([L, L - 5])
    batch["esm_emb"] = torch.zeros(
        B, batch["coords"].shape[1], 1280, dtype=torch.uint16)
    device = torch.device("cpu")
    for _ in range(3):
        logits, target_bins, valid = _plddt_step(
            model, plddt, batch, cfg, device)
        loss = _masked_ce(logits, target_bins, valid)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Only the head received gradients.
        head_grads = [q.grad for q in plddt.parameters()
                      if q.grad is not None]
        assert head_grads and all(torch.isfinite(g).all() for g in head_grads)
        opt.step()

    for n, t in model.state_dict().items():
        assert torch.equal(t, trunk_before[n]), \
            f"frozen trunk mutated at '{n}'"


def test_plddt_transformer_shape_and_padding():
    cfg = make_cfg()
    plddt = PLddtTransformer(d_model=cfg.model.d_model, n_heads=2,
                             n_layers=4, n_bins=50)
    B, L = 2, 32
    latents = torch.randn(B, L, cfg.model.d_model)
    valid = torch.ones(B, L)
    valid[1, 20:] = 0
    out = plddt(latents, valid)
    assert out.shape == (B, L, 50)
    assert torch.isfinite(out).all()
