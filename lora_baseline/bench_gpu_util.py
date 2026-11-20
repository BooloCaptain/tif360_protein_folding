"""GPU utilization / throughput benchmark for the LoRA-ESM2 training loop.

Replicates the exact train.py inner loop (cached or live mode, per config) for
a fixed number of microbatches and reports:

  * wall ms per microbatch and tokens/s (matches the train.py log metric)
  * data-wait ms per microbatch (DataLoader starvation)
  * phase breakdown: data-wait, forward+losses enqueue, backward enqueue,
    .item() sync wait, optimizer step
  * GPU floor: wall time per microbatch when the GPU queue is kept deep
    (same batch, fwd+bwd back-to-back, no data wait, no sync). The gap
    between the real-loop wall time and this floor is CPU-induced GPU idle;
    floor / wall is the honest "GPU busy" estimate. (HIP event elapsed_time
    and torch.profiler device events are both unreliable/unavailable on
    ROCm/WSL, so wall-clock deep-queue timing is used instead.)

Usage:
    python -m lora_baseline.bench_gpu_util --config lora_baseline/configs/default.yaml \
        [--microbatches 160] [--warmup 20] \
        [--pin-memory] [--workers N] [--no-item-sync] [--max-tokens N]
"""

from __future__ import annotations

import argparse
import time
from typing import Optional

import torch

from .config import Config, load_config
from .data import collate_fn
from .losses import compute_losses
from .models import build_model
from .train import (build_optimizer, build_train_loader, load_sidechainnet,
                    set_seed)


def run(cfg: Config, args) -> dict:
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")

    model = build_model(cfg).to(device)
    model.train()
    optimizer = build_optimizer(model, cfg)

    print("[INFO] Loading SidechainNet...")
    raw = load_sidechainnet(cfg)
    trunk_end = int(model.backbone.trunk_end)

    if args.max_tokens:
        cfg.training.max_tokens = int(args.max_tokens)

    loader = build_train_loader(cfg, raw, trunk_end)
    if args.pin_memory or args.workers:
        # Rebuild the loader with overridden settings.
        from torch.utils.data import DataLoader
        from .data import ProteinDataset, MaxTokensBatchSampler
        split_data = raw[cfg.data.train_split]
        if hasattr(split_data, "dataset"):
            split_data = split_data.dataset
        cache_on = bool(cfg.cache.enabled)
        ds = ProteinDataset(raw_data=split_data, split=cfg.data.train_split,
                            crop_len=cfg.data.crop_len,
                            filter_max_len=cfg.cache.max_len if cache_on else None)
        if cache_on:
            from .train import attach_trunk_cache
            attach_trunk_cache(ds, cfg, cfg.data.train_split, trunk_end)
        lengths = [min(ds.get_length(i), cfg.data.crop_len) for i in range(len(ds))]
        sampler = MaxTokensBatchSampler(
            lengths, max_tokens=cfg.training.max_tokens,
            megabatch_size=cfg.training.megabatch_size, seed=cfg.training.seed)
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_fn,
                            num_workers=args.workers or 2,
                            persistent_workers=(args.workers or 2) > 0,
                            pin_memory=bool(args.pin_memory))
        print(f"[BENCH] loader override: workers={args.workers or 2} "
              f"pin_memory={bool(args.pin_memory)}")

    accum = cfg.training.accumulation_steps
    n_total = args.microbatches
    n_warm = args.warmup

    it = iter(loader)
    phases = {"data": 0.0, "fwd": 0.0, "bwd": 0.0, "item": 0.0, "opt": 0.0}
    tokens_seen = 0

    # GPU-tensor loss accumulator for --no-item-sync mode.
    run_sum = None

    def microbatch(batch):
        nonlocal run_sum
        t0 = time.perf_counter()
        losses = compute_losses(model, batch, cfg, device)
        t1 = time.perf_counter()
        (losses["total"] / accum).backward()
        t2 = time.perf_counter()
        if args.item_sync:
            _ = losses["nll"].item()   # legacy: blocks until the GPU queue drains
            _ = losses["disto"].item()
            _ = losses["3d_local"].item()
            t3 = time.perf_counter()
        else:
            # Mirrors the fixed train.py: accumulate on-GPU, no host sync.
            vals = torch.stack([losses["nll"].detach(),
                                losses["disto"].detach(),
                                losses["3d_local"].detach()])
            run_sum = vals if run_sum is None else run_sum + vals
            t3 = time.perf_counter()
        del losses
        return (t1 - t0), (t2 - t1), (t3 - t2)

    # ---- warmup (no timing) -----------------------------------------------
    for i in range(n_warm):
        batch = next(it)
        microbatch(batch)
        if (i + 1) % accum == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    optimizer.zero_grad(set_to_none=True)

    # ---- measured window ----------------------------------------------------
    n_meas = n_total - n_warm
    wall_start = time.perf_counter()
    for i in range(n_warm, n_total):
        t0 = time.perf_counter()
        batch = next(it)
        phases["data"] += time.perf_counter() - t0
        tokens_seen += int(batch["mask_1d"].sum())

        fwd, bwd, item = microbatch(batch)
        phases["fwd"] += fwd
        phases["bwd"] += bwd
        phases["item"] += item

        if (i - n_warm + 1) % accum == 0:
            t0 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),
                                           max_norm=cfg.training.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            # NOTE: no torch.cuda.synchronize() here -- train.py does not sync
            # in its optimizer phase, and syncing would drain the pipeline
            # every `accum` microbatches, re-creating the idle the fixes
            # removed. The opt phase is CPU-enqueue time only.
            phases["opt"] += time.perf_counter() - t0
    wall = time.perf_counter() - wall_start

    # ---- GPU floor: saturated deep-queue fwd+bwd on one held-out batch -----
    floor_ms = float("nan")
    if args.saturated > 0:
        sat_batch = next(it)
        for _ in range(3):            # allocator / autotune warmup
            microbatch(sat_batch)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.saturated):
            losses = compute_losses(model, sat_batch, cfg, device)
            (losses["total"] / accum).backward()
            del losses
        torch.cuda.synchronize()
        floor_ms = (time.perf_counter() - t0) * 1e3 / args.saturated
        optimizer.zero_grad(set_to_none=True)

    tok_s = tokens_seen / wall
    result = {
        "microbatches_measured": n_meas,
        "tokens": tokens_seen,
        "wall_s": wall,
        "tok_per_s": tok_s,
        "ms_per_microbatch": wall * 1e3 / n_meas,
        "gpu_floor_ms_per_mb": floor_ms,
        "gpu_busy_estimate": (floor_ms / (wall * 1e3 / n_meas)
                              if floor_ms == floor_ms else float("nan")),
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "phases_ms_per_mb": {k: v * 1e3 / n_meas for k, v in phases.items()},
    }
    return result


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="lora_baseline/configs/default.yaml")
    parser.add_argument("--microbatches", type=int, default=160)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--item-sync", action="store_true",
                        help="legacy per-microbatch .item() syncs (pre-fix train.py)")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--saturated", type=int, default=40,
                        help="microbatches for the GPU-floor measurement (0=skip)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)
    res = run(cfg, args)

    print("\n===== BENCHMARK RESULT =====")
    print(f"microbatches measured : {res['microbatches_measured']}")
    print(f"wall time             : {res['wall_s']:.2f} s")
    print(f"throughput           : {res['tok_per_s'] / 1e3:.2f}k tok/s")
    print(f"ms / microbatch      : {res['ms_per_microbatch']:.1f}")
    print(f"peak VRAM            : {res['peak_vram_gib']:.2f} GiB")
    if res["gpu_floor_ms_per_mb"] == res["gpu_floor_ms_per_mb"]:
        print(f"GPU floor (saturated) : {res['gpu_floor_ms_per_mb']:.1f} ms/mb "
              f"-> busy estimate {res['gpu_busy_estimate'] * 100:.1f}% "
              f"(CPU-induced idle "
              f"{res['ms_per_microbatch'] - res['gpu_floor_ms_per_mb']:.1f} ms/mb)")
    print("phase ms/microbatch   : " + " | ".join(
        f"{k} {v:.1f}" for k, v in res["phases_ms_per_mb"].items()))


if __name__ == "__main__":
    main()
