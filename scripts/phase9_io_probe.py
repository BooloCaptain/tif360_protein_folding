"""Phase-9 Step-1 /mnt/d I/O + step-time probe (REAL hot loop, honest timer).

Benchmarks the true training step (DataLoader wait + H2D + multi-copy
build + compiled forward/backward + optimizer + EMA + per-step CUDA
sync) on the real drvfs-backed cache, across (B_p, B_c) x num_workers
variants, and reports:

  * median total ms/step (GPU-drained, the same clock the
    max_wall_seconds budget uses after the Step-1 fix),
  * median DataLoader-wait ms/step (next_batch + H2D) and wait %,
  * tok/s, peak VRAM GiB.

Usage:
    PYTHONPATH=$(pwd) python scripts/phase9_io_probe.py \
        --config mini_simplefold/configs/phase9/B_esm3b.yaml \
        --variants 32,4,2 32,4,4 16,8,2 16,8,4 [--warmup 15] [--steps 50]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mini_simplefold.config import load_config          # noqa: E402
from mini_simplefold.data import build_train_loader      # noqa: E402
from mini_simplefold.flow import (                      # noqa: E402
    build_multicopy_batch, training_step,
)
from mini_simplefold.models.simplefold_dit import (     # noqa: E402
    MiniSimpleFoldDiT,
)
from mini_simplefold.train import EMA, make_datasets     # noqa: E402


def probe_variant(cfg, B_p: int, B_c: int, workers: int, warmup: int,
                  steps: int, device) -> dict:
    cfg.training.batch_size = B_p
    cfg.training.num_copies = B_c
    cfg.data.num_workers = workers
    train_ds, _ = make_datasets(cfg)
    loader = build_train_loader(train_ds, cfg)

    torch.manual_seed(cfg.training.seed)
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    run_model = torch.compile(model)
    if hasattr(model, "static_pair"):
        model._compiled_static_pair = torch.compile(model.static_pair)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr,
                            weight_decay=cfg.training.weight_decay)
    ema = EMA(model, cfg.training.ema_decay)

    batch_iter = iter(loader)

    def next_batch():
        nonlocal batch_iter
        try:
            return next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader)
            return next(batch_iter)

    walls, datas = [], []
    tok_total = 0
    for it in range(warmup + steps):
        t0 = time.time()
        batch = {k: (v.to(device, non_blocking=True)
                     if torch.is_tensor(v) else v)
                 for k, v in next_batch().items()}
        t_data = time.time() - t0
        esm_emb = batch["esm_emb"].view(torch.bfloat16)
        mc = build_multicopy_batch(
            run_model, batch["coords"], batch["mask_1d"], esm_emb, cfg,
            restype=batch["restype"],
            apc=batch.get("apc"),
            residue_index=batch.get("residue_index"))
        out = training_step(run_model, mc, batch["coords"],
                            batch["segment_ids"], cfg)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),
                                       cfg.training.grad_clip)
        opt.step()
        ema.update(model, it)
        torch.cuda.synchronize()          # honest step boundary
        wall = time.time() - t0
        if it >= warmup:
            walls.append(wall * 1000.0)
            datas.append(t_data * 1000.0)
            tok_total += int(batch["mask_1d"].sum()) * B_c

    ms = statistics.median(walls)
    dms = statistics.median(datas)
    peak = torch.cuda.max_memory_allocated() / 2**30
    n_params = sum(p.numel() for p in model.parameters())
    return {"B_p": B_p, "B_c": B_c, "workers": workers,
            "ms_step": round(ms, 1), "data_ms": round(dms, 1),
            "data_pct": round(100.0 * dms / ms, 1),
            "tok_s": round(tok_total / (sum(walls) / 1000.0), 0),
            "peak_vram_gib": round(peak, 2),
            "params_m": round(n_params / 1e6, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--variants", nargs="+",
                        default=["32,4,2", "32,4,4", "16,8,2", "16,8,4"],
                        help="B_p,B_c,num_workers per variant.")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[IO-PROBE] config={args.config} warmup={args.warmup} "
          f"steps={args.steps} on {device}")
    results = []
    for v in args.variants:
        B_p, B_c, workers = (int(x) for x in v.split(","))
        cfg = load_config(args.config)
        r = probe_variant(cfg, B_p, B_c, workers, args.warmup, args.steps,
                          device)
        results.append(r)
        print(f"[IO-PROBE] ({B_p},{B_c}) w={workers}: "
              f"{r['ms_step']} ms/step, data {r['data_ms']} ms "
              f"({r['data_pct']}%), {r['tok_s']:.0f} tok/s, "
              f"VRAM {r['peak_vram_gib']} GiB, {r['params_m']}M params")
        torch.cuda.empty_cache()
        time.sleep(2.0)   # allocator settle between variants

    best = max(results, key=lambda r: r["tok_s"])
    print(f"[IO-PROBE] BEST: ({best['B_p']},{best['B_c']}) "
          f"workers={best['workers']} at {best['ms_step']} ms/step "
          f"({best['data_pct']}% data wait)")


if __name__ == "__main__":
    main()
