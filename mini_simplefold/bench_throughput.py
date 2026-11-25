"""Phase 4: steady-state training throughput benchmark on realistic batches.

Sweeps on the 16 GB ROCm GPU with realistic L <= 128 batches:
  1. Multi-copy splits (B_p, B_c) in {(8, 8), (16, 8), (16, 16), (32, 8)},
  2. use_pair_bias false vs. true,
  3. torch.compile off vs. on (ROCm/Triton failures caught + reported,
     never crashing the sweep),
  4. batched eval speed for K = 1 and K = 16 SDE samples per protein.

Reports ms/step, tok/s (B_p * B_c * L tokens), peak VRAM, and a
GPU-floor utilization estimate (saturated deep-queue fwd+bwd on one
batch vs. the pipelined loop -- the verified measurement method on this
ROCm/WSL box, since HIP events and external monitors are unreliable).

Usage:
    python -m mini_simplefold.bench_throughput [--steps 30] [--out json]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .flow import build_multicopy_batch, sample, training_step
from .models.simplefold_dit import MiniSimpleFoldDiT, count_parameters


def _make_batch(B_p: int, L: int, device):
    """Realistic synthetic batch: compact chains + ragged validity."""
    torch.manual_seed(0)
    t = torch.arange(L, device=device, dtype=torch.float32)
    ang = t * (100.0 / 180.0 * np.pi)
    base = torch.stack([2.3 * torch.cos(ang), 2.3 * torch.sin(ang),
                        1.5 * t], dim=-1)
    coords = base[None].repeat(B_p, 1, 1) + 0.3 * torch.randn(
        B_p, L, 3, device=device)
    valid = torch.ones(B_p, L, device=device)
    # Ragged tails (realistic mixed lengths within the pad grid).
    for b in range(B_p):
        cut = L - (b % 17)
        if cut < L:
            valid[b, cut:] = 0
            coords[b, cut:] = 0
    esm_emb = torch.randn(B_p, L, 1280, device=device).to(torch.bfloat16)
    seg = torch.zeros(B_p, L, dtype=torch.long, device=device)
    return coords, valid, esm_emb, seg


def _bench_config(model, cfg, batch, steps: int, warmup: int = 5):
    device = batch[1].device
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    times = []
    for i in range(warmup + steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mc = build_multicopy_batch(model, *batch[:3], cfg)
        out = training_step(model, mc, batch[0], batch[3], cfg)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    ms = 1000.0 * float(np.median(times))
    peak = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    return ms, peak


def _bench_gpu_floor(model, cfg, batch, reps: int = 8):
    """Saturated deep-queue fwd+bwd on ONE batch (true GPU kernel time).

    The graph is rebuilt every rep (backward frees it), but the launch
    queue stays deep because the loop never synchronizes.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        mc = build_multicopy_batch(model, *batch[:3], cfg)
        out = training_step(model, mc, batch[0], batch[3], cfg)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def _bench_eval(model, cfg, batch, K: int, steps: int = 50):
    device = batch[1].device
    tokens = model.project_esm(batch[2])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = sample(model, tokens, batch[1], cfg, num_samples=K,
                 sampler="sde", steps=steps)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, out.shape


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--L", type=int, default=128)
    parser.add_argument("--out", type=str,
                        default="mini_simplefold/runs/bench_throughput.json")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "benchmark requires the ROCm GPU"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    results = {"train": [], "eval": [], "compile": {}, "params": {}}
    splits = [(8, 8), (16, 8), (16, 16), (32, 8)]

    for pair_bias in (False, True):
        for (B_p, B_c) in splits:
            cfg = Config()
            cfg.model.use_pair_bias = pair_bias
            # New default architecture: QK-norm + signed chirality loss.
            cfg.model.use_qk_norm = True
            cfg.flow.lambda_chiral = 2.0
            cfg.training.num_copies = B_c
            model = MiniSimpleFoldDiT(cfg).to(device).train()
            if pair_bias:
                results["params"]["pair_bias_on"] = count_parameters(model)
            else:
                results["params"]["pair_bias_off"] = count_parameters(model)
            batch = _make_batch(B_p, args.L, device)
            ms, peak = _bench_config(model, cfg, batch, args.steps)
            floor = _bench_gpu_floor(model, cfg, batch)
            tok_s = B_p * B_c * args.L / (ms / 1000.0)
            row = {"B_p": B_p, "B_c": B_c, "pair_bias": pair_bias,
                   "ms_per_step": round(ms, 2),
                   "tok_s": int(tok_s),
                   "peak_vram_gb": round(peak, 2),
                   "gpu_floor_ms": round(floor * 1000, 2),
                   "util_est": round(floor * 1000 / ms, 3)}
            results["train"].append(row)
            print(f"[BENCH] B_p={B_p:>2} B_c={B_c:>2} bias={int(pair_bias)} "
                  f"ms/step={ms:7.2f} tok/s={tok_s:8.0f} "
                  f"peak={peak:5.2f} GiB util~{row['util_est']}")
            del model, batch
            torch.cuda.empty_cache()

    # torch.compile on the best strict config (graceful ROCm failure).
    cfg = Config()
    cfg.model.use_qk_norm = True
    cfg.flow.lambda_chiral = 2.0
    cfg.training.num_copies = 8
    batch = _make_batch(16, args.L, device)
    try:
        model = MiniSimpleFoldDiT(cfg).to(device).train()
        model_c = torch.compile(model)
        ms_c, peak_c = _bench_config(model_c, cfg, batch, args.steps)
        ms_e, _ = _bench_config(model, cfg, batch, args.steps)
        results["compile"] = {"eager_ms": round(ms_e, 2),
                             "compiled_ms": round(ms_c, 2),
                             "status": "ok",
                             "speedup": round(ms_e / ms_c, 3)}
        print(f"[BENCH] torch.compile: eager {ms_e:.2f} ms -> "
              f"compiled {ms_c:.2f} ms ({ms_e / ms_c:.2f}x)")
    except Exception as e:
        results["compile"] = {"status": "failed",
                               "error": repr(e)[:300]}
        print(f"[BENCH] torch.compile FAILED (reported, not fatal): "
              f"{repr(e)[:200]}")

    # torch.compile on the PRIMARY pair-bias arch at (8, 8) and (16, 8)
    # (Phase 4 only compiled strict; pair-bias is the go-forward model).
    for (B_p, B_c) in ((8, 8), (16, 8)):
        cfg = Config()
        cfg.model.use_pair_bias = True
        cfg.model.use_qk_norm = True
        cfg.flow.lambda_chiral = 2.0
        cfg.training.num_copies = B_c
        batch = _make_batch(B_p, args.L, device)
        row = {"B_p": B_p, "B_c": B_c, "pair_bias": True}
        try:
            model = MiniSimpleFoldDiT(cfg).to(device).train()
            ms_e, peak_e = _bench_config(model, cfg, batch, args.steps)
            model_c = torch.compile(model)
            ms_c, peak_c = _bench_config(model_c, cfg, batch, args.steps)
            row.update({"eager_ms": round(ms_e, 2),
                        "compiled_ms": round(ms_c, 2),
                        "eager_peak_vram_gb": round(peak_e, 2),
                        "compiled_peak_vram_gb": round(peak_c, 2),
                        "speedup": round(ms_e / ms_c, 3),
                        "status": "ok"})
            print(f"[BENCH] pair-bias compile B_p={B_p} B_c={B_c}: "
                  f"eager {ms_e:.2f} ms -> compiled {ms_c:.2f} ms "
                  f"({ms_e / ms_c:.2f}x)")
        except Exception as e:
            row.update({"status": "failed", "error": repr(e)[:300]})
            print(f"[BENCH] pair-bias compile B_p={B_p} FAILED "
                  f"(reported, not fatal): {repr(e)[:200]}")
        results["compile"][f"pair_bias_{B_p}x{B_c}"] = row
        del batch
        torch.cuda.empty_cache()

    # Batched eval speed: K = 1 and K = 16 SDE samples per protein.
    model = MiniSimpleFoldDiT(cfg).to(device).eval()
    for K in (1, 16):
        batch = _make_batch(16, args.L, device)
        sec, shape = _bench_eval(model, cfg, batch, K)
        results["eval"].append({
            "B_p": 16, "K": K, "L": args.L, "seconds": round(sec, 3),
            "ms_per_protein_sample": round(sec / (16 * K) * 1000, 2),
            "out_shape": list(shape)})
        print(f"[BENCH] eval B_p=16 K={K:>2}: {sec:.2f} s "
              f"({sec / (16 * K) * 1000:.1f} ms per protein-sample)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[BENCH] saved {out_path}")


if __name__ == "__main__":
    main()
