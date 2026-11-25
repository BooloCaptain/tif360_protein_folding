"""Standalone frozen-trunk pLDDT trainer (SimpleFold Section 2.5 / Fig. 8).

``python -m mini_simplefold.train_plddt --config <cfg>``

The paper trains pLDDT as a SEPARATE stage, NOT jointly with folding
(measured on the 32-protein overfit: the joint head's Spearman stays
~0 because the trunk never receives confidence gradients and the head
barely separates in short runs). This trainer implements the paper
recipe exactly:

  1. Load a trained folding checkpoint's **EMA weights** and FREEZE all
     folding trunk parameters (bit-identical across the whole stage --
     pinned by tests).
  2. On each batch, generate structures on the fly with the frozen
     folding model (``plddt.sample_steps`` SDE steps at the paper's
     ``plddt.tau = 0.3``), batched.
  3. Compute ground-truth per-residue lDDT-Ca of the generated sample
     against the true coords -> 50-bin targets.
  4. Feed the generated clean structure back through the frozen trunk
     at **t = 1.0** and take the final residue latents r.
  5. Train a 4-layer standard Transformer pLDDT module (no AdaLN) with
     masked 50-bin cross-entropy (AdamW, lr 1e-4).

Saves ``plddt_best.pt`` (head state + architecture dims + paired
folding checkpoint) selected by ``val_plddt_spearman``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config, load_config
from .data import ProteinFlowMonomerDataset, build_val_loader
from .flow import per_residue_lddt, plddt_bins, sample, zero_com
from .models.simplefold_dit import MiniSimpleFoldDiT, PLddtTransformer
from .evaluate import load_model_from_checkpoint
from .train import CsvLogger, _spearman, attach_cache, make_datasets


def build_plddt_module(cfg: Config) -> PLddtTransformer:
    p = cfg.plddt
    return PLddtTransformer(d_model=cfg.model.d_model, n_heads=p.n_heads,
                            n_layers=p.n_layers,
                            n_bins=cfg.model.plddt_bins)


def _trunk_latents_at_t1(model: MiniSimpleFoldDiT,
                         tokens: torch.Tensor, coords_ang: torch.Tensor,
                         valid: torch.Tensor, cfg: Config,
                         segment_ids: torch.Tensor = None) -> torch.Tensor:
    """Frozen-trunk residue latents r for the GENERATED clean structure.

    The generated sample is re-centered and re-scaled into the flow's
    normalized space and evaluated at t = 1.0 (the clean-data endpoint).
    """
    with torch.no_grad():
        x = zero_com(coords_ang.float() / cfg.data.coord_scale, valid)
        t = torch.ones(coords_ang.shape[0], device=coords_ang.device)
        out = model(tokens, x, t, valid, segment_ids=segment_ids)
    return out["latents"].detach()


def _plddt_step(model: MiniSimpleFoldDiT, plddt: PLddtTransformer,
                batch: Dict, cfg: Config, device: torch.device,
                generator: torch.Generator = None):
    """One pLDDT training/eval forward -> (logits, target_bins, valid)."""
    esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
    valid = batch["mask_1d"].to(device)
    coords = batch["coords"].to(device)
    seg = batch["segment_ids"].to(device)
    with torch.autocast(device_type=device.type, enabled=False):
        tokens = model.project_esm(esm_emb, restype=batch["restype"].to(device),
                                   valid=valid)
    with torch.no_grad():
        pred = sample(model, tokens, valid, cfg, num_samples=1,
                      tau=cfg.plddt.tau, steps=cfg.plddt.sample_steps,
                      generator=generator, segment_ids=seg,
                      apc=batch["apc"].to(device) if "apc" in batch else None,
                      residue_index=(batch["residue_index"].to(device)
                                     if "residue_index" in batch else None))[:, 0]
    with torch.autocast(device_type=device.type, enabled=False):
        true_lr = per_residue_lddt(pred, coords.float(), valid)
        target_bins = plddt_bins(true_lr, cfg.model.plddt_bins)
        latents = _trunk_latents_at_t1(model, tokens, pred, valid, cfg, seg)
    logits = plddt(latents, valid)
    return logits, target_bins, valid


def _masked_ce(logits, target_bins, valid):
    ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                         target_bins.reshape(-1),
                         reduction="none").reshape_as(target_bins)
    return (ce * valid).sum() / valid.sum().clamp(min=1.0)


@torch.no_grad()
def validate_plddt(model, plddt, loader, cfg, device,
                   seed: int = 0) -> Dict[str, float]:
    """Deterministic validation pass -> mean per-protein Spearman rho."""
    model.eval()
    plddt.eval()
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if device.type == "cuda" else None
    rhos, ces = [], []
    try:
        for batch in loader:
            logits, target_bins, valid = _plddt_step(
                model, plddt, batch, cfg, device, generator=g)
            probs = torch.softmax(logits.float(), dim=-1)     # [B, L, bins]
            n_bins = probs.shape[-1]
            conf = (probs * torch.arange(n_bins, device=probs.device)[
                None, None]).sum(-1) / n_bins                  # [B, L]
            true_lr = target_bins.float() / n_bins
            for b in range(conf.shape[0]):
                v = valid[b] > 0
                if v.sum() < 8:
                    continue
                rhos.append(_spearman(conf[b][v].cpu().numpy(),
                                       true_lr[b][v].cpu().numpy()))
                ces.append(float(_masked_ce(
                    logits[b:b + 1], target_bins[b:b + 1],
                    valid[b:b + 1])))
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)
    out = {"val_plddt_spearman": float(np.nanmean(rhos)) if rhos else float("nan"),
           "val_plddt_ce": float(np.mean(ces)) if ces else float("nan")}
    plddt.train()
    return out


def train_plddt(cfg: Config, cache_dir=None) -> Path:
    device = torch.device(cfg.device if torch.cuda.is_available()
                          or cfg.device == "cpu" else "cpu")
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)
    p = cfg.plddt

    out_dir = Path(p.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Frozen folding trunk (EMA weights from the folding checkpoint).
    ckpt_path = p.folding_checkpoint or cfg.evaluation.checkpoint_path or \
        str(Path(cfg.training.output_dir) / "best.pt")
    model = load_model_from_checkpoint(cfg, ckpt_path, device)
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()
    # Optional compiled trunk: accelerates the on-the-fly SDE sampling;
    # the frozen-trunk hash/assert below stays on the UNCOMPILED module
    # (parameters are shared, so bit-identity is preserved exactly).
    run_model = model
    if p.compile_trunk:
        try:
            run_model = torch.compile(model)
            print("[PLDDT] torch.compile enabled on the frozen trunk "
                  "(sampling + t=1 latents).")
        except Exception as e:
            print(f"[PLDDT] torch.compile FAILED ({repr(e)[:120]}); "
                  f"continuing eager.")
    trunk_hashes = {n: t.clone() for n, t in model.state_dict().items()}

    train_ds, val_ds = make_datasets(cfg, cache_dir)
    val_loader = build_val_loader(val_ds, cfg)

    plddt = build_plddt_module(cfg).to(device)
    n_head = sum(q.numel() for q in plddt.parameters())
    print(f"[PLDDT] frozen trunk from {ckpt_path}; training pLDDT module: "
          f"{n_head / 1e6:.3f}M params, {p.n_layers} layers, "
          f"{p.sample_steps}-step SDE samples at tau={p.tau:g}"
          + (" [compiled trunk]" if run_model is not model else "") + ".")

    opt = torch.optim.AdamW(plddt.parameters(), lr=p.lr,
                            weight_decay=p.weight_decay)
    warmup = max(1, p.warmup_steps)

    train_logger = CsvLogger(str(out_dir / "plddt_train.csv"),
                             ["step", "loss_ce", "lr"])
    val_logger = CsvLogger(str(out_dir / "plddt_val.csv"),
                           ["step", "val_plddt_spearman", "val_plddt_ce"])

    best = -float("inf")
    best_path = out_dir / "plddt_best.pt"

    def lr_at(s: int) -> float:
        if s < warmup:
            return p.lr * (s / warmup)
        prog = (s - warmup) / max(1, p.total_steps - warmup)
        return p.lr * 0.5 * (1.0 + np.cos(np.pi * min(prog, 1.0)))

    # Infinite batch stream over the train loader.
    from .data import build_train_loader
    train_loader = build_train_loader(train_ds, cfg)
    batch_iter = iter(train_loader)

    def next_batch():
        nonlocal batch_iter
        try:
            return next(batch_iter)
        except StopIteration:
            batch_iter = iter(train_loader)
            return next(batch_iter)

    step = 0
    t0 = time.time()
    ce_acc = 0.0
    while step < p.total_steps:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v)
                     else v) for k, v in next_batch().items()}
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        logits, target_bins, valid = _plddt_step(run_model, plddt, batch, cfg,
                                                device)
        loss = _masked_ce(logits, target_bins, valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(plddt.parameters(), 1.0)
        opt.step()
        ce_acc += float(loss)
        step += 1

        if step % p.log_interval == 0:
            train_logger.log({"step": step,
                              "loss_ce": round(ce_acc / p.log_interval, 5),
                              "lr": lr_at(step)})
            print(f"[PLDDT] step {step}/{p.total_steps} "
                  f"CE {ce_acc / p.log_interval:.4f} "
                  f"({(time.time() - t0) / step:.2f} s/step)")
            ce_acc = 0.0

        if step % p.val_interval == 0 or step == p.total_steps:
            vm = validate_plddt(run_model, plddt, val_loader, cfg, device,
                                seed=cfg.training.seed + 1000)
            vm["step"] = step
            val_logger.log({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in vm.items()})
            print(f"[PLDDT-VAL] step {step}: " +
                  " ".join(f"{k}={v:.3f}" for k, v in vm.items()
                           if isinstance(v, float)))
            rho = vm["val_plddt_spearman"]
            if rho == rho and rho > best:
                best = rho
                torch.save({"plddt_state": plddt.state_dict(),
                            "d_model": cfg.model.d_model,
                            "n_heads": p.n_heads,
                            "n_layers": p.n_layers,
                            "n_bins": cfg.model.plddt_bins,
                            "folding_checkpoint": str(ckpt_path),
                            "sample_steps": p.sample_steps,
                            "tau": p.tau,
                            "step": step,
                            "val_plddt_spearman": float(rho)}, best_path)
                print(f"[PLDDT-VAL] new best spearman={rho:.4f} -> {best_path}")

    # Hard guarantee: the trunk is BIT-IDENTICAL after the whole stage.
    for n, t in model.state_dict().items():
        assert torch.equal(t, trunk_hashes[n]), \
            f"frozen trunk mutated at '{n}' during pLDDT training"
    print(f"[PLDDT] done. best val_plddt_spearman={best:.4f} -> {best_path}")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_plddt(cfg, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
