"""Phase 7: compiled (16, 8) L=128 throughput probe, SO(3) adapter ON.

Mirrors the Phase-6 bench_chiral_probe: 10-step steady-state training
(multi-copy build + training_step + backward + clip + AdamW step) on
the full-size pair-bias DiT with model.so3_equivariant: true, eager vs
torch.compile. Reports ms/step, tok/s, peak VRAM, trainable params.

Usage:
    PYTHONPATH=$(pwd) python scripts/bench_so3_probe.py \
        [--steps 10] [--out mini_simplefold/runs/bench_so3_probe.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mini_simplefold.config import Config
from mini_simplefold.flow import build_multicopy_batch, training_step
from mini_simplefold.models.simplefold_dit import (
    MiniSimpleFoldDiT, count_parameters,
)


def _make_batch(B_p: int, L: int, device):
    torch.manual_seed(0)
    t = torch.arange(L, device=device, dtype=torch.float32)
    ang = t * (100.0 / 180.0 * np.pi)
    base = torch.stack([2.3 * torch.cos(ang), 2.3 * torch.sin(ang),
                        1.5 * t], dim=-1)
    coords = base[None].repeat(B_p, 1, 1) + 0.3 * torch.randn(
        B_p, L, 3, device=device)
    valid = torch.ones(B_p, L, device=device)
    for b in range(B_p):
        cut = L - (b % 17)
        if cut < L:
            valid[b, cut:] = 0
            coords[b, cut:] = 0
    esm_emb = torch.randn(B_p, L, 1280, device=device).to(torch.bfloat16)
    seg = torch.zeros(B_p, L, dtype=torch.long, device=device)
    return coords, valid, esm_emb, seg


def _bench(model, cfg, batch, steps: int, warmup: int = 3):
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--Bp", type=int, default=16)
    ap.add_argument("--Bc", type=int, default=8)
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--out", type=str,
                    default="mini_simplefold/runs/bench_so3_probe.json")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "probe requires the ROCm GPU"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    cfg = Config()
    cfg.model.use_pair_bias = True
    cfg.model.use_qk_norm = True
    cfg.model.use_chiral_pair_bias = True
    cfg.model.use_chiral_1d = True
    cfg.model.so3_equivariant = True
    cfg.model.num_anchors = 16
    cfg.model.use_plddt_head = False
    cfg.flow.lambda_chiral = 2.0
    cfg.flow.chiral_schedule = "t"
    cfg.training.num_copies = args.Bc
    cfg.training.amp = True

    batch = _make_batch(args.Bp, args.L, device)
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    params_m = count_parameters(model) / 1e6
    print(f"[BENCH] so3 DiT: {params_m:.3f}M trainable parameters")

    ms_e, peak_e = _bench(model, cfg, batch, args.steps)
    print(f"[BENCH] eager:    {ms_e:8.2f} ms/step  peak {peak_e:.2f} GiB")

    try:
        run_model = torch.compile(model)
        ms_c, peak_c = _bench(run_model, cfg, batch, args.steps)
        print(f"[BENCH] compiled: {ms_c:8.2f} ms/step  peak {peak_c:.2f} GiB"
              f"  ({ms_e / ms_c:.2f}x)")
        results = {
            "B_p": args.Bp, "B_c": args.Bc, "L": args.L,
            "eager_ms": round(ms_e, 2), "compiled_ms": round(ms_c, 2),
            "speedup": round(ms_e / ms_c, 3),
            "tok_s_compiled": int(args.Bp * args.Bc * args.L
                                  / (ms_c / 1000.0)),
            "eager_peak_vram_gb": round(peak_e, 2),
            "compiled_peak_vram_gb": round(peak_c, 2),
            "params_m": round(params_m, 3),
            "so3_equivariant": True, "num_anchors": cfg.model.num_anchors,
        }
    except Exception as e:
        print(f"[BENCH] torch.compile FAILED: {repr(e)[:200]}")
        results = {"status": "compile_failed", "error": repr(e)[:300],
                   "eager_ms": round(ms_e, 2),
                   "eager_peak_vram_gb": round(peak_e, 2),
                   "params_m": round(params_m, 3)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[BENCH] saved {out}")


if __name__ == "__main__":
    main()
