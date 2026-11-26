"""Trainer for the 5-atom backbone model (Phase-10 NE3).

``python -m mini_simplefold.train_bb5 --config <cfg.yaml>``

Mirrors ``mini_simplefold.train`` exactly (honest per-step
torch.cuda.synchronize() wall clock, active_train_s budget, wall/step
validation marks, Karras EMA, CSV logs, best-by-val_tm checkpoints) --
only the dataset / flow / model / validation-sampling are bb5.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from lora_baseline.evaluation.metrics import (
    calculate_gdt_ts, calculate_steric_clashes, calculate_tm_score,
    kabsch_align, rmsd_after_alignment,
)

from .config import Config, load_config
from .data_bb5 import (
    ProteinFlowBB5Dataset, build_train_loader_bb5, build_val_loader_bb5,
)
from .flow_bb5 import build_multicopy_batch_bb5, sample_bb5, training_step_bb5
from .models.simplefold_bb5 import CA_IDX, N_ATOMS, SimpleFoldBB5
from .models.simplefold_dit import count_parameters
from .train import (
    EMA, CsvLogger, _bond_len_err, build_ema_eval_model, _chirality_right_pct,
    _helix_labels_from_ca, attach_cache, build_lr_scheduler,
    load_resume_checkpoint, save_resume_checkpoint,
)


# ---------------------------------------------------------------------------
# Validation: SDE/ODE sampling + CA-channel structure metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate_sampled_bb5(model, loader, cfg: Config, device,
                         max_proteins: Optional[int] = None,
                         seed: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    g = None
    if seed is not None:
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if device.type == "cuda" else None
    try:
        tms, rmsds, gdts, bonds, clashes, chir = [], [], [], [], [], []
        n = 0
        for batch in loader:
            esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
            valid = batch["mask_1d"].to(device)
            coords_bb5 = batch["coords_bb5"].to(device)
            ridx = batch.get("residue_index")
            ridx = ridx.to(device) if ridx is not None else None
            with torch.autocast(device_type=device.type, enabled=False):
                tokens = model.project_esm(esm_emb)
            pred = sample_bb5(model, tokens, valid, cfg, num_samples=1,
                              steps=cfg.flow.val_sample_steps,
                              generator=g,
                              segment_ids=batch["segment_ids"].to(device))
            pred = pred[:, 0].float().cpu().numpy()      # [B, L, 5, 3]
            for b in range(pred.shape[0]):
                L = batch["lengths"][b]
                v = batch["mask_1d"][b, :L].numpy() > 0
                true = batch["coords_bb5"][b, :L, CA_IDX].numpy()
                p = pred[b, :L, CA_IDX][v]
                t = true[v]
                if len(p) < 4 or not np.isfinite(p).all():
                    continue
                aligned = kabsch_align(t, p)
                tms.append(calculate_tm_score(aligned, t))
                rmsds.append(rmsd_after_alignment(aligned, t))
                gdts.append(calculate_gdt_ts(aligned, t))
                bonds.append(_bond_len_err(pred[b, :L, CA_IDX], v))
                clashes.append(calculate_steric_clashes(p))
                helix = _helix_labels_from_ca(true, v)
                chir.append(_chirality_right_pct(pred[b, :L, CA_IDX], v, helix))
                n += 1
                if max_proteins is not None and n >= max_proteins:
                    break
            if max_proteins is not None and n >= max_proteins:
                break
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)

    def _m(x):
        x = [q for q in x if q == q]
        return float(np.mean(x)) if x else float("nan")

    return {"val_tm": _m(tms), "val_rmsd": _m(rmsds),
            "val_gdt": _m(gdts), "val_bond_len_err": _m(bonds),
            "val_clash": _m(clashes),
            "val_chirality_right_pct": _m(chir), "val_n_proteins": n}


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def make_datasets_bb5(cfg: Config, cache_dir: Optional[str] = None):
    train_ds = ProteinFlowBB5Dataset(cfg, cfg.data.train_split)
    train_ds = attach_cache(train_ds, cfg, cfg.data.train_split, cache_dir)
    # Smoke check: mechanical overfit on the first N filtered records.
    n_max = int(getattr(cfg.data, "max_train_proteins", 0) or 0)
    if n_max > 0:
        train_ds.records = train_ds.records[:n_max]
        print(f"[DATA] smoke: train restricted to {len(train_ds)} "
              f"proteins.")
    val_ds = ProteinFlowBB5Dataset(cfg, cfg.data.val_split,
                                    deterministic_crops=True)
    val_ds = attach_cache(val_ds, cfg, cfg.data.val_split, cache_dir)
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Training loop (honest wall clock; mirrors mini_simplefold.train)
# ---------------------------------------------------------------------------
def train_bb5(cfg: Config, cache_dir: Optional[str] = None) -> Path:
    device = torch.device(cfg.device if torch.cuda.is_available()
                          or cfg.device == "cpu" else "cpu")
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)

    out_dir = Path(cfg.training.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = make_datasets_bb5(cfg, cache_dir)

    model = SimpleFoldBB5(cfg).to(device)
    n_params = count_parameters(model)
    print(f"[TRAIN] SimpleFoldBB5 (d={cfg.model.d_model}x"
          f"{cfg.model.n_layers}x{cfg.model.n_heads}, atom "
          f"d_a={cfg.model.atom_dim}x{cfg.model.atom_heads}, window "
          f"{cfg.model.atom_window}, lddt={cfg.flow.bb5_lddt_mode}): "
          f"{n_params / 1e6:.2f}M trainable parameters on {device}.")

    run_model = model
    if cfg.training.compile:
        try:
            run_model = torch.compile(model)
            print("[TRAIN] torch.compile enabled (checkpoints saved from "
                  "the uncompiled module).")
        except Exception as e:
            print(f"[TRAIN] torch.compile FAILED ({repr(e)[:120]}); "
                  f"continuing eager.")

    train_loader = build_train_loader_bb5(train_ds, cfg)
    val_loader = build_val_loader_bb5(val_ds, cfg)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr,
                            weight_decay=cfg.training.weight_decay)
    scheduler = build_lr_scheduler(opt, cfg)
    ema = EMA(model, cfg.training.ema_decay)

    train_logger = CsvLogger(
        str(out_dir / "train_metrics.csv"),
        ["step", "tokens", "tok_s", "peak_vram_gb", "active_train_s",
         "ms_per_step", "data_ms_per_step", "loss", "grad_norm",
         "loss_vel", "loss_lddt", "loss_chiral", "t_mean", "lr"],
        append=cfg.training.resume)
    val_logger = CsvLogger(
        str(out_dir / "val_metrics.csv"),
        ["step", "val_tm", "val_rmsd", "val_gdt", "val_bond_len_err",
         "val_clash", "val_chirality_right_pct", "val_n_proteins"],
        append=cfg.training.resume)

    best_tm = -float("inf")
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"

    model.train()
    step = 0
    tokens_seen = 0
    if cfg.training.resume and last_path.exists():
        state = load_resume_checkpoint(last_path, model, ema, opt, scheduler)
        step = state["step"]
        tokens_seen = state["tokens_seen"]
        best_tm = state["best_val_tm"]
        print(f"[TRAIN] resumed from {last_path}: step {step}, "
              f"best val_tm {best_tm:.4f}.")

    val_seed = cfg.training.seed + 1000
    max_wall = int(getattr(cfg.training, "max_wall_seconds", 0) or 0)
    wall_marks = ([m * 60 for m in cfg.training.val_wall_minutes]
                  if max_wall > 0 else [])
    step_marks = (list(cfg.training.val_step_milestones)
                  if max_wall > 0 else [])
    active_train_s = 0.0
    COMPILE_WARMUP_STEPS = 5
    tok_acc = torch.zeros((), device=device)
    zero = torch.zeros((), device=device)
    acc: Dict[str, torch.Tensor] = {}
    batch_iter = iter(train_loader)
    time_acc = 0.0
    data_wait_acc = 0.0
    steps_since_log = 0

    def to_device(batch: Dict) -> Dict:
        return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v)
                    else v) for k, v in batch.items()}

    def next_batch():
        nonlocal batch_iter
        try:
            return next(batch_iter)
        except StopIteration:
            batch_iter = iter(train_loader)
            return next(batch_iter)

    LOG_KEYS = ("loss", "grad_norm", "loss_vel", "loss_lddt", "loss_chiral",
                "t_mean")

    while step < cfg.training.total_steps:
        t_step0 = time.time()
        batch = to_device(next_batch())
        t_data = time.time() - t_step0
        esm_emb = batch["esm_emb"].view(torch.bfloat16)
        coords_bb5 = batch["coords_bb5"]
        valid = batch["mask_1d"]

        mc = build_multicopy_batch_bb5(
            run_model, coords_bb5, valid, esm_emb, cfg,
            restype=batch["restype"])
        out = training_step_bb5(run_model, mc, coords_bb5,
                                 batch["segment_ids"], cfg)
        loss = out["loss"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   cfg.training.grad_clip)
        opt.step()
        scheduler.step()
        ema.update(model, step)

        if device.type == "cuda":
            torch.cuda.synchronize()
        step_wall = time.time() - t_step0
        if step >= COMPILE_WARMUP_STEPS:
            active_train_s += step_wall
            data_wait_acc += t_data

        tok_acc = tok_acc + valid.sum() * cfg.training.num_copies
        with torch.no_grad():
            acc["loss"] = acc.get("loss", zero) + loss.detach()
            acc["grad_norm"] = acc.get("grad_norm", zero) + grad_norm.detach()
            for k in LOG_KEYS[2:]:
                if k in out:
                    acc[k] = acc.get(k, zero) + out[k]
        steps_since_log += 1
        time_acc += step_wall

        if (step + 1) % cfg.training.log_interval == 0:
            n_tok = int(tok_acc.item())
            tokens_seen += n_tok
            tok_s = n_tok / max(time_acc, 1e-6)
            peak = (torch.cuda.max_memory_allocated() / 2**30
                    if device.type == "cuda" else 0.0)
            bad = {k: float(v.item()) for k, v in acc.items()
                   if not bool(torch.isfinite(v))}
            assert not bad, f"non-finite loss/grad at step {step + 1}: {bad}"
            row = {"step": step + 1, "tokens": n_tok,
                   "tok_s": round(tok_s, 1), "peak_vram_gb": round(peak, 2),
                   "active_train_s": round(active_train_s, 1),
                   "ms_per_step": round(1000.0 * time_acc
                                        / max(steps_since_log, 1), 2),
                   "data_ms_per_step": round(1000.0 * data_wait_acc
                                              / max(steps_since_log, 1), 2)}
            for k in LOG_KEYS:
                if k in acc:
                    row[k] = round(float(acc[k].item()) / steps_since_log, 5)
            row["lr"] = scheduler.get_last_lr()[0]
            train_logger.log(row)
            print(f"[TRAIN] step {step + 1}/{cfg.training.total_steps} "
                  f"loss {row['loss']:.4f} tok/s {tok_s:.0f} "
                  f"active {active_train_s:.0f}s "
                  f"data {row['data_ms_per_step']:.0f}ms")
            tok_acc = torch.zeros((), device=device)
            acc = {}
            steps_since_log = 0
            time_acc = 0.0
            data_wait_acc = 0.0

        do_val = ((step + 1) % cfg.training.val_interval == 0
                  or (step + 1) == cfg.training.total_steps)
        val_tag = ""
        if max_wall > 0:
            if (step + 1) in step_marks:
                do_val = True
                val_tag = f" stepmark={step + 1}"
            elif wall_marks and active_train_s >= wall_marks[0]:
                do_val = True
                val_tag = f" wallmark={wall_marks[0] // 60}min"
                wall_marks = wall_marks[1:]
        if do_val:
            eval_model = build_ema_eval_model(model, ema, device)
            val_metrics = validate_sampled_bb5(
                eval_model, val_loader, cfg, device,
                max_proteins=cfg.data.val_max_proteins, seed=val_seed)
            val_metrics["step"] = step + 1
            val_logger.log({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in val_metrics.items()})
            print(f"[VAL] step {step + 1} (active {active_train_s:.0f}s"
                  f"{val_tag}): " +
                  " ".join(f"{k}={v:.3f}" for k, v in val_metrics.items()
                           if isinstance(v, float)))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            tm = val_metrics["val_tm"]
            if tm == tm and tm > best_tm:
                best_tm = tm
                torch.save({"model_state": model.state_dict(),
                            "ema_state": ema.state_dict(),
                            "step": step + 1, "val_tm": tm}, best_path)
                print(f"[VAL] new best val_tm={tm:.4f} -> {best_path}")
            del eval_model

        if (step + 1) % cfg.training.checkpoint_interval == 0:
            tokens_seen += int(tok_acc.item())
            tok_acc = torch.zeros((), device=device)
            save_resume_checkpoint(last_path, model, ema, opt, scheduler,
                                   step + 1, tokens_seen, best_tm)

        step += 1

        if max_wall > 0 and active_train_s >= max_wall:
            print(f"[TRAIN] max_wall_seconds={max_wall} reached at step "
                  f"{step} (active {active_train_s:.0f}s); stopping.")
            break

    tokens_seen += int(tok_acc.item())
    save_resume_checkpoint(last_path, model, ema, opt, scheduler, step,
                           tokens_seen, best_tm)
    print(f"[TRAIN] done. best val_tm={best_tm:.4f}; best -> {best_path}")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_bb5(cfg, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
