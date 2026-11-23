"""Training entry point for the LoRA-ESM2 baseline.

Usage:
    python -m lora_baseline.train --config lora_baseline/configs/default.yaml
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import time
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from .config import Config, load_config, lr_multiplier_at
from .data import MaxTokensBatchSampler, ProteinDataset, TrunkCacheReader, collate_fn
from .losses import compute_losses
from .models import build_model
from .models.esm2_lora import ESM2_650M_DIM, ESM2_650M_LAYERS

import warnings
warnings.filterwarnings("ignore", message=".*bgemm_internal_cublaslt.*")

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return torch.device(requested if torch.cuda.is_available() else "cpu")


def load_sidechainnet(cfg: Config):
    import sidechainnet as scn
    return scn.load(
        casp_version=cfg.data.casp_version,
        casp_thinning=cfg.data.thinning,
        with_pytorch="dataloaders",
        batch_size=1,
    )


def _cache_expected_meta(cfg: Config, trunk_end: int) -> dict:
    """Metadata the cache must carry to be valid for this configuration."""
    return {
        "esm_model_name": "esm2_t33_650M_UR50D",
        "trunk_end": int(trunk_end),
        "casp_version": int(cfg.data.casp_version),
        "thinning": int(cfg.data.thinning),
        "max_len": int(cfg.cache.max_len),
    }


class _CacheRebuild:
    """Opt-in automatic re-extraction of missing/stale cache splits.

    Built once in main() (backbone + SidechainNet + device + config path are
    all available there) and passed to the loader builders so
    `attach_trunk_cache` can rebuild a split in-process -- as a distinct,
    loudly-bannerred phase BEFORE any training step -- when
    `cache.rebuild_on_mismatch` is enabled. With the flag off (default) the
    context is still used to print the exact rebuild command on failure.
    """

    def __init__(self, backbone, raw, device: torch.device, config_path: str,
                 max_batch_tokens: int = 16384):
        self.backbone = backbone
        self.raw = raw
        self.device = device
        self.config_path = config_path
        self.max_batch_tokens = max_batch_tokens

    def rebuild(self, cfg: Config, split: str, reason: Optional[str] = None) -> None:
        from .cache_embeddings import extract_split  # lazy: keeps import graph lean
        why = f" ({reason})" if reason else ""
        print(f"[CACHE] split '{split}': cache is missing or stale{why} and "
              f"cache.rebuild_on_mismatch is enabled -> re-extracting NOW, "
              f"BEFORE training starts. This runs the frozen trunk on the "
              f"FULL uncropped split (disk-space margin still enforced) and "
              f"may take a long time. Batches are attention-footprint "
              f"budgeted so the extraction cannot overflow VRAM on top of "
              f"the resident training model.")
        if self.device.type == "cuda":
            # The training-start GPU probe ran just before this and its
            # cached allocator segments are dead weight for extraction's
            # much larger transients -- drop them so the rebuild starts from
            # the real free-VRAM floor (extract_split re-checks and reports).
            torch.cuda.empty_cache()
        extract_split(self.backbone, cfg, self.raw, split, self.device,
                      self.max_batch_tokens)
        if self.device.type == "cuda":
            # Extraction's large transient blocks are likewise useless to the
            # training loop -- hand the allocator back a clean, small floor.
            torch.cuda.empty_cache()
        print(f"[CACHE] split '{split}': rebuild complete.")


def attach_trunk_cache(ds: ProteinDataset, cfg: Config, split: str,
                        trunk_end: int,
                        rebuild: Optional[_CacheRebuild] = None) -> None:
    """Verify and attach the trunk cache to an already-filtered dataset.

    On a missing or stale cache this raises SystemExit carrying the exact
    rebuild command. If `rebuild` is provided and cfg.cache.rebuild_on_mismatch
    is true, the split is re-extracted in-process first (a distinct phase
    before training) and the fresh cache is attached instead of failing.
    """
    sequences = [ds.sequence(i) for i in range(len(ds))]
    expected = _cache_expected_meta(cfg, trunk_end)
    try:
        reader = TrunkCacheReader(cfg.cache.dir, split, expected=expected,
                                  sequences=sequences)
    except (FileNotFoundError, ValueError) as exc:
        if rebuild is None or not cfg.cache.rebuild_on_mismatch:
            config_path = rebuild.config_path if rebuild is not None else "<config.yaml>"
            raise SystemExit(
                f"{exc}\n"
                f"Rebuild the cache with:\n"
                f"  python -m lora_baseline.cache_embeddings --config "
                f"{config_path} --overwrite --splits {split}\n"
                f"(or set cache.rebuild_on_mismatch: true in the config to "
                f"rebuild automatically before training starts)"
            )
        # Surface WHY the cache was rejected -- the rebuild overwrites the
        # evidence, so without this the trigger is undiagnosable afterwards.
        rebuild.rebuild(cfg, split, reason=str(exc).splitlines()[0])
        # Must succeed against the freshly written cache.
        reader = TrunkCacheReader(cfg.cache.dir, split, expected=expected,
                                  sequences=sequences)
    ds.trunk_cache = reader
    skipped = int(reader.meta.get("skipped_long", 0))
    print(f"[CACHE] split '{split}': using cached trunk features for {len(ds)} "
          f"proteins (checksums verified; {skipped} proteins > max_len "
          f"{cfg.cache.max_len} were excluded at extraction time and are NOT "
          f"in this training set).")


def build_train_loader(cfg: Config, raw, trunk_end: int,
                       rebuild: Optional[_CacheRebuild] = None) -> DataLoader:
    split_data = raw[cfg.data.train_split]
    if hasattr(split_data, "dataset"):  # DataLoader -> SCNDataset
        split_data = split_data.dataset
    cache_on = bool(cfg.cache.enabled)
    if cache_on and cfg.cache.max_len < cfg.data.crop_len:
        raise ValueError("cache.max_len must be >= data.crop_len")
    ds = ProteinDataset(
        raw_data=split_data,
        split=cfg.data.train_split,
        crop_len=cfg.data.crop_len,
        filter_max_len=cfg.cache.max_len if cache_on else None,
    )
    if cache_on:
        # LOUD: cached mode trains on a length-filtered subset. Live mode has
        # no train length filter, so this is a (small) semantics change.
        attach_trunk_cache(ds, cfg, cfg.data.train_split, trunk_end,
                            rebuild=rebuild)
    # Budget micro-batches by the POST-CROP length (train items are cropped
    # to crop_len), not the raw record length -- otherwise proteins with long
    # uncropped sequences consume token budget they never use, shrinking
    # batches to ~60% of the intended tokens/step.
    lengths = [min(ds.get_length(i), cfg.data.crop_len) for i in range(len(ds))]
    sampler = MaxTokensBatchSampler(
        lengths, max_tokens=cfg.training.max_tokens,
        megabatch_size=cfg.training.megabatch_size, seed=cfg.training.seed,
    )
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate_fn,
                      num_workers=2, persistent_workers=True, pin_memory=True)


def _pack_batches(lengths, max_tokens: int,
                  pair_budget: Optional[int] = None) -> list:
    """Finite length-sorted token-budget batching (for validation passes).

    `pair_budget` additionally caps B * max(L)^2 per batch: the distogram
    tensors grow quadratically with chain length, so a token budget alone
    admits batches (e.g. two 1024-res proteins) whose [B, L, L, bins]
    tensors spike VRAM far above any training microbatch and spill into
    shared memory on 16 GB GPUs.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, current, current_max = [], [], 0
    for idx in order:
        length = lengths[idx]
        next_max = max(current_max, length)
        over_tokens = current and next_max * (len(current) + 1) > max_tokens
        over_pairs = (pair_budget is not None and current
                      and (len(current) + 1) * next_max ** 2 > pair_budget)
        if over_tokens or over_pairs:
            batches.append(current)
            current, current_max = [idx], length
        else:
            current.append(idx)
            current_max = next_max
    if current:
        batches.append(current)
    return batches


def build_val_loader(cfg: Config, raw, splits: List[str], trunk_end: int,
                     rebuild: Optional[_CacheRebuild] = None) -> DataLoader:
    """Held-out validation pool (never cropped, length-filtered, finite).

    `splits` may contain several SidechainNet splits (e.g. valid-10..valid-50)
    which are concatenated into one pool for lower-noise best-model selection.
    """
    if bool(cfg.cache.enabled) and cfg.cache.max_len != cfg.data.val_max_len:
        print(f"[WARN] cache.max_len ({cfg.cache.max_len}) != data.val_max_len "
              f"({cfg.data.val_max_len}): cached validation uses cache.max_len.")
    datasets = []
    for split in splits:
        split_data = raw[split]
        if hasattr(split_data, "dataset"):
            split_data = split_data.dataset
        datasets.append(ProteinDataset(
            raw_data=split_data,
            split=split,
            crop_len=10 ** 9,  # never crop validation proteins
            filter_max_len=cfg.cache.max_len if cfg.cache.enabled else cfg.data.val_max_len,
        ))
        if cfg.cache.enabled:
            attach_trunk_cache(datasets[-1], cfg, split, trunk_end,
                                rebuild=rebuild)
    ds = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
    lengths = []
    for d in datasets:
        lengths.extend(d.get_length(i) for i in range(len(d)))
    batches = _pack_batches(lengths, cfg.training.max_tokens,
                            pair_budget=cfg.training.val_pair_budget)
    return DataLoader(ds, batch_sampler=batches, collate_fn=collate_fn,
                      num_workers=0, pin_memory=False)


def build_optimizer(model, cfg: Config):
    lora_params = model.backbone.trainable_parameters()
    head_params = model.head_parameters()
    groups = [
        {"params": lora_params, "lr": cfg.training.lr_lora},
        {"params": head_params, "lr": cfg.training.lr_head},
    ]
    n_lora = sum(p.numel() for p in lora_params)
    n_head = sum(p.numel() for p in head_params)
    print(f"[INFO] Trainable parameters -- LoRA: {n_lora / 1e6:.2f}M, heads: {n_head / 1e6:.2f}M")
    return torch.optim.AdamW(groups, weight_decay=cfg.training.weight_decay)


def build_scheduler(optimizer, cfg: Config):
    def fn(step):
        return lr_multiplier_at(step, cfg.training.warmup_steps,
                                cfg.training.decay_steps, cfg.training.min_lr_ratio)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def save_checkpoint(path: str, model, optimizer, scheduler, global_step: int,
                    total_tokens: int, extra: Optional[dict] = None) -> None:
    """Store only trainable weights (LoRA + heads): ~50 MB instead of ~2.6 GB."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "global_step": global_step,
        "total_tokens": total_tokens,
        "model": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
    }
    if extra:
        state.update(extra)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def _synthetic_probe_batch(cfg: Config, B: int = 12, L: int = 200) -> dict:
    """Fabricated batch (~2400 tokens) for the startup GPU-utilization probe.

    Deliberately synthetic (never touches the DataLoader) so the probe
    cannot shift dataset RNG state or consume sampler items.
    """
    batch = {
        "tokens": torch.randint(4, 25, (B, L), dtype=torch.long),
        "mask_1d": torch.ones(B, L),
        "mask_3d": torch.ones(B, L),
        "angles": torch.randn(B, L, 4) * 0.5,
        "distances": torch.full((B, L), 3.8),
        "coords": torch.randn(B, L, 3) * 8.0,
    }
    if bool(cfg.cache.enabled):
        T = L + 2
        batch["trunk_hidden"] = torch.randn(B, T, ESM2_650M_DIM,
                                             dtype=torch.bfloat16)
        batch["tail_padding_mask"] = torch.zeros(B, T, dtype=torch.bool)
    return batch


# Probe batch shapes: ~2400 tokens each, different B/T so the probe sees the
# shape variation (allocator churn, per-shape kernel selection) of real
# training instead of a single fixed shape.
_PROBE_SHAPES = ((12, 200), (10, 192), (14, 176))


def _probe_gpu_utilization(model, cfg: Config, device: torch.device,
                           n_loop: int = 16, n_floor: int = 16,
                           n_warm: int = 3) -> None:
    """Startup health check: measure the GPU utilization of the training
    step and warn if it drops below cfg.training.utilization_warn_threshold.

    Utilization = saturated GPU floor / real-loop wall time, measured on a
    synthetic batch with the exact training step (forward + losses +
    backward + grad clipping). The floor run keeps the GPU queue deep
    (pure kernel time); the loop run mimics the training loop. The ratio is
    the in-process equivalent of Task Manager's GPU reading: its complement
    is per-microbatch GPU idle from pipeline stalls (data loading, hidden
    device syncs, host-side launch overhead).

    NOTE: a healthy pipeline reads ~81% on this probe on the ROCm/WSL box
    (measured 2026-11-21; the ~19% complement is shape-variation overhead:
    allocator churn and per-shape kernel selection). Scope: this GENERAL
    check catches gross pipeline regressions (heavy per-step CPU work,
    blocking copies, allocator thrash). It is deliberately NOT
    sync-specific -- a synthetic loop is in fact insensitive to subtle
    hidden syncs (verified: reintroducing the historical .any()/.item()
    syncs still reads ~82%), which is why the sync-free property of the
    hot path is additionally pinned by
    lora_baseline/tests/test_pipeline_async.py. The FULL training loop
    (data loading + logging) runs lower end-to-end on WSL -- measure that
    with `python -m lora_baseline.bench_gpu_util --config <cfg>`.

    Best-effort: never raises, silently skips on CPU. State-safe: restores
    the CUDA RNG, zeroes gradients, and never steps the optimizer (weights
    and Adam moments untouched).
    """
    if device.type != "cuda":
        return
    accum = max(1, cfg.training.accumulation_steps)
    rng_state = torch.cuda.get_rng_state()
    model.zero_grad(set_to_none=True)
    try:
        batches = [_synthetic_probe_batch(cfg, B, L) for B, L in _PROBE_SHAPES]

        # Warmup: allocator, hipBLAS handles, autotune.
        for _ in range(n_warm):
            losses = compute_losses(model, batches[0], cfg, device)
            (losses["total"] / accum).backward()
            del losses
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        # 1) Real-loop style: the training step per micro-batch (cycling
        #    shapes), grad clipping every `accum` steps, no host syncs.
        t0 = time.perf_counter()
        for i in range(n_loop):
            losses = compute_losses(model, batches[i % len(batches)], cfg, device)
            (losses["total"] / accum).backward()
            del losses
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),
                                               max_norm=cfg.training.grad_clip)
                model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        loop_ms = (time.perf_counter() - t0) * 1e3 / n_loop

        # 2) Saturated GPU floor: same batches back-to-back, queue kept deep.
        t0 = time.perf_counter()
        for i in range(n_floor):
            losses = compute_losses(model, batches[i % len(batches)], cfg, device)
            (losses["total"] / accum).backward()
            del losses
        torch.cuda.synchronize()
        floor_ms = (time.perf_counter() - t0) * 1e3 / n_floor

        utilization = floor_ms / loop_ms if loop_ms > 0 else 0.0
        print(f"[INFO] GPU utilization probe: {utilization * 100:.1f}% "
              f"(training step {loop_ms:.1f} ms/mb vs GPU floor "
              f"{floor_ms:.1f} ms/mb, {n_loop}+{n_floor} synthetic "
              f"micro-batches).")
        threshold = float(cfg.training.utilization_warn_threshold)
        if utilization < threshold:
            print(f"[WARN] GPU utilization {utilization * 100:.1f}% is below "
                  f"the configured threshold {threshold * 100:.1f}%: the GPU "
                  f"is idle {loop_ms - floor_ms:.1f} ms per micro-batch. "
                  "Common causes: hidden device syncs in the step (see "
                  "lora_baseline/tests/test_pipeline_async.py), data-loader "
                  "starvation, or host-side launch overhead. Diagnose with "
                  "`python -m lora_baseline.bench_gpu_util --config <cfg>`. "
                  "If this stack's healthy ceiling is simply below the "
                  "threshold, tune training.utilization_warn_threshold.")
    except Exception as exc:
        # Never let the health check break training startup.
        print(f"[WARN] GPU utilization probe skipped ({exc}).")
    finally:
        torch.cuda.set_rng_state(rng_state)
        model.zero_grad(set_to_none=True)


def _check_checkpoint_cache_mode(path: str, cfg: Config) -> None:
    """Refuse to resume across cache modes (different training semantics).

    Cached training feeds the LoRA tail trunk features computed on the FULL
    sequence; live training computes them on the crop only. A checkpoint
    resumed across modes would mix two different input distributions.
    """
    header = torch.load(path, map_location="cpu")
    ckpt_cache = bool(header.get("cache_mode", False))
    if ckpt_cache != bool(cfg.cache.enabled):
        raise RuntimeError(
            f"Checkpoint '{path}' was trained with cache_mode={ckpt_cache} but "
            f"the current config has cache.enabled={bool(cfg.cache.enabled)}. "
            f"Cached and live training have different semantics (full-length vs "
            f"crop-context trunk features); resuming across modes would create "
            f"a franken-checkpoint. Start from scratch or match the setting."
        )


@torch.no_grad()
def run_validation(model, val_loader, cfg: Config, device: torch.device) -> dict:
    """Evaluate the three training losses on the held-out split.

    Returns {"nll", "disto", "3d_local", "total"} as protein-weighted means.
    Restores the model's previous training mode afterwards.

    Batches are token-budgeted, so a 2-protein long-chain batch would carry
    the same weight as a 35-protein short-chain batch under a plain batch
    mean; weighting by protein count makes every protein contribute equally.
    """
    was_training = model.training
    model.eval()
    # Release the fragmented training pool first: validation's long-chain
    # blocks cannot fit in the small crop-shaped segments, and stacking them
    # on top of the training reservation is what spills VRAM into shared
    # memory (and stalls the pipeline) on 16 GB GPUs.
    if device.type == "cuda":
        torch.cuda.empty_cache()
    totals = {"nll": 0.0, "disto": 0.0, "3d_local": 0.0, "total": 0.0}
    total_weight = 0.0
    for batch in val_loader:
        losses = compute_losses(model, batch, cfg, device)
        weight = float(batch["tokens"].shape[0])  # proteins in this batch
        for key in totals:
            totals[key] += losses[key].item() * weight
        total_weight += weight
    if was_training:
        model.train()
    return {key: value / max(1.0, total_weight) for key, value in totals.items()}


def load_checkpoint(path: str, model, optimizer, scheduler) -> tuple:
    ckpt = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    unexpected = [k for k in unexpected]
    if unexpected:
        print(f"[WARN] Unexpected checkpoint keys: {unexpected[:5]}")
    if "optimizer" in ckpt and optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler"):
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt.get("global_step", 0), ckpt.get("total_tokens", 0)


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Train the LoRA-ESM2 baseline")
    parser.add_argument("--config", default="lora_baseline/configs/default.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)
    device = resolve_device(cfg.device)
    torch.set_float32_matmul_precision("high")

    print(f"[INFO] Building LoRA-ESM2 model (last {cfg.lora.num_layers} layers, "
          f"rank={cfg.lora.rank}, alpha={cfg.lora.alpha})...")
    model = build_model(cfg).to(device)
    model.train()
    _probe_gpu_utilization(model, cfg, device)

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    global_step, total_tokens = 0, 0
    ckpt_path = cfg.training.checkpoint_path
    if cfg.training.resume and os.path.exists(ckpt_path):
        _check_checkpoint_cache_mode(ckpt_path, cfg)
        global_step, total_tokens = load_checkpoint(ckpt_path, model, optimizer, scheduler)
        print(f"[INFO] Resumed from {ckpt_path} at step {global_step}.")
    else:
        print("[INFO] No checkpoint found. Starting from scratch.")

    print("[INFO] Loading SidechainNet (CASP12, 30% thinning)...")
    raw = load_sidechainnet(cfg)
    trunk_end = int(model.backbone.trunk_end)
    rebuild = _CacheRebuild(model.backbone, raw, device, args.config)
    loader = build_train_loader(cfg, raw, trunk_end, rebuild=rebuild)

    val_loader = None
    val_splits: List[str] = []
    if cfg.training.valid_interval > 0:
        val_splits = cfg.data.validation_splits
        val_loader = build_val_loader(cfg, raw, val_splits, trunk_end,
                                       rebuild=rebuild)
        print(f"[INFO] Validation every {cfg.training.valid_interval} steps on "
              f"'{'+'.join(val_splits)}'; this same pool drives best-model "
              f"selection on {cfg.training.best_metric}")

    os.makedirs(cfg.training.output_dir, exist_ok=True)
    metrics_csv = os.path.join(cfg.training.output_dir, "training_metrics.csv")
    write_header = not os.path.exists(metrics_csv)
    val_csv = os.path.join(cfg.training.output_dir, "validation_metrics.csv")
    write_val_header = not os.path.exists(val_csv)

    best_key = cfg.training.best_metric.removeprefix("val_")
    best_path = cfg.training.best_checkpoint_path
    best_value = float("inf")
    if cfg.training.resume and os.path.exists(best_path):
        # Outside the try: a cache-mode mismatch must HARD-FAIL, not degrade
        # into a "best tracking restarts" warning.
        _check_checkpoint_cache_mode(best_path, cfg)
        try:
            prev_best = torch.load(best_path, map_location="cpu")
            best_value = float(prev_best.get("val_metric", float("inf")))
            print(f"[INFO] Resuming best {cfg.training.best_metric} = "
                  f"{best_value:.4f} (step {prev_best.get('global_step', '?')}).")
        except Exception as exc:
            print(f"[WARN] Could not read best checkpoint ({exc}); "
                  f"best tracking restarts from scratch.")

    accum = cfg.training.accumulation_steps
    optimizer.zero_grad(set_to_none=True)

    # Running loss averages live ON THE GPU: .item() per microbatch is a full
    # device sync that re-serializes the pipeline every ~150 ms (the CPU can
    # never enqueue the next microbatch while the GPU still works). One host
    # sync per log interval instead; logged values are identical up to fp32
    # summation order.
    run_avg = torch.zeros(3, device=device)   # [nll, disto, 3d_local]
    micro_batches = 0
    t0 = time.time()
    start_tokens = total_tokens  # exclude tokens loaded from a checkpoint

    while global_step < cfg.training.total_steps:
        for batch in loader:
            losses = compute_losses(model, batch, cfg, device)
            total_tokens += int(batch["mask_1d"].sum())

            (losses["total"] / accum).backward()
            run_avg[0] += losses["nll"].detach()
            run_avg[1] += losses["disto"].detach()
            run_avg[2] += losses["3d_local"].detach()
            micro_batches += 1
            # Free the prediction tensors (pred_1d, disto_logits,
            # pred_coords) before the next forward pass instead of letting
            # them linger until the next compute_losses call.
            del losses

            if micro_batches % accum != 0:
                continue

            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),
                                           max_norm=cfg.training.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % cfg.training.log_interval == 0:
                denom = cfg.training.log_interval * accum
                lr_now = optimizer.param_groups[0]["lr"]
                tok_s = (total_tokens - start_tokens) / max(1e-9, time.time() - t0)
                avg = (run_avg / denom).tolist()   # the one host sync per interval
                print(f"Step {global_step:6d} | tokens {total_tokens / 1e6:6.2f}M "
                      f"({tok_s / 1e3:5.1f}k/s) | lr {lr_now:.2e} | "
                      f"NLL {avg[0]:7.4f} | "
                      f"Disto {avg[1]:7.4f} | "
                      f"3D {avg[2]:7.4f}")
                with open(metrics_csv, "a", newline="") as fh:
                    writer = csv.writer(fh)
                    if write_header:
                        writer.writerow(["step", "tokens", "lr", "nll", "disto", "3d_local"])
                        write_header = False
                    writer.writerow([global_step, total_tokens, lr_now,
                                     avg[0], avg[1], avg[2]])
                run_avg = torch.zeros_like(run_avg)

            if global_step % cfg.training.checkpoint_interval == 0:
                save_checkpoint(ckpt_path, model, optimizer, scheduler,
                                global_step, total_tokens,
                                extra={"cache_mode": bool(cfg.cache.enabled)})
                print(f"[CKPT] Saved step {global_step} -> {ckpt_path}")

            if val_loader is not None and global_step % cfg.training.valid_interval == 0:
                val = run_validation(model, val_loader, cfg, device)
                is_best = val[best_key] < best_value
                if is_best:
                    best_value = val[best_key]
                    save_checkpoint(best_path, model, optimizer, scheduler,
                                    global_step, total_tokens,
                                    extra={"val_metric": best_value,
                                           "val_metrics": val,
                                           "cache_mode": bool(cfg.cache.enabled)})
                tag = (f" | NEW BEST -> {os.path.basename(best_path)}"
                       if is_best else f" | best {best_value:.4f}")
                print(f"[VALID {'+'.join(val_splits)}] Step {global_step:6d} | "
                      f"NLL {val['nll']:7.4f} | Disto {val['disto']:7.4f} | "
                      f"3D {val['3d_local']:7.4f} | total {val['total']:7.4f}{tag}")
                with open(val_csv, "a", newline="") as fh:
                    writer = csv.writer(fh)
                    if write_val_header:
                        writer.writerow(["step", "val_nll", "val_disto",
                                         "val_3d_local", "val_total",
                                         "best_total", "is_best"])
                        write_val_header = False
                    writer.writerow([global_step, val["nll"], val["disto"],
                                     val["3d_local"], val["total"],
                                     best_value, int(is_best)])
                # Validation allocates huge long-chain blocks (distogram
                # tensors up to ~0.5 GiB for 1024-res proteins). Left in the
                # caching allocator, they fragment the pool and the async
                # training loop degrades over time (fragmentation-driven
                # cudaMalloc/cudaFree cycles each sync the device). Drop the
                # cache here -- the pipeline is already drained after
                # validation, so this single sync is free.
                torch.cuda.empty_cache()

            if global_step >= cfg.training.total_steps:
                break

    save_checkpoint(ckpt_path, model, optimizer, scheduler, global_step, total_tokens,
                    extra={"cache_mode": bool(cfg.cache.enabled)})
    print(f"[DONE] Training complete at step {global_step}. Final checkpoint: {ckpt_path}")
    if val_loader is not None:
        print(f"[DONE] Best {cfg.training.best_metric} = {best_value:.4f} "
              f"-> {best_path}")


if __name__ == "__main__":
    main()
