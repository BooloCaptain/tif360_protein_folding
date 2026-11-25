"""Mean ||x_t|| timeline under the SDE sampler vs the training coupling.

Phase-8 Step-2 gate diagnostic: if the SDE trajectory norm contracts far
below the training-time coupling norm E||t x1 + (1-t) eps||, the
SO3VelocityHead directional basis (built from UNNORMALIZED cross
products divided by (|a||b| + 1)) shrinks with it and the field degrades
outside its training distribution.

Usage:
  PYTHONPATH=. python scripts/diag_norm_timeline.py \
      --config mini_simplefold/configs/overfit_32_pairbias.yaml \
      [--steps 200] [--tau 0.01] [--proteins 8]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mini_simplefold.config import load_config
from mini_simplefold.data import ProteinFlowMonomerDataset, collate_fn
from mini_simplefold.evaluate import load_model_from_checkpoint
from mini_simplefold.flow import (
    sample_timesteps, sampler_grid, sde_drift, stable_sde_coeffs, zero_com,
)
from mini_simplefold.train import attach_cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--proteins", type=int, default=8)
    ap.add_argument("--sampler", type=str, default="sde",
                    choices=["sde", "ode"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.checkpoint or str(
        Path(cfg.training.output_dir) / "best.pt")
    model = load_model_from_checkpoint(cfg, ckpt, device)

    ds = ProteinFlowMonomerDataset(cfg, cfg.data.eval_split)
    ds = attach_cache(ds, cfg, cfg.data.eval_split)
    ds.records = ds.records[:args.proteins]

    items = [ds[i] for i in range(len(ds))]
    batch = collate_fn(items, cfg.data.pad_multiple)
    esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
    valid = batch["mask_1d"].to(device)
    seg = batch["segment_ids"].to(device)
    coords = batch["coords"].to(device)
    with torch.autocast(device_type=device.type, enabled=False):
        tokens = model.project_esm(esm_emb)
    B, L, _ = coords.shape

    # Training-coupling reference: x1 (zero-CoM, scaled) + fresh eps at
    # the SAME grid times -> E||x_t|| the model was trained on.
    x1 = zero_com(coords.float(), valid) / cfg.data.coord_scale
    eps = zero_com(torch.randn(B, L, 3, device=device), valid)

    grid = sampler_grid(args.steps, cfg.flow.time_grid, cfg.flow.t_eps,
                        device=device)
    probes = sorted(set(int(round(f * (args.steps - 1)))
                        for f in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2,
                                  0.3, 0.5, 0.7, 0.9, 1.0)))

    with torch.autocast(device_type=device.type, enabled=False), \
            torch.no_grad():
        x = zero_com(torch.randn(B, L, 3, device=device), valid)
        rows = []
        for k in range(args.steps):
            t_val = float(grid[k])
            t = torch.full((B,), t_val, device=device)
            if k in probes:
                vsum = valid.sum()
                norm_s = (x.norm(dim=-1) * valid).sum() / vsum
                ref = t_val * x1 + (1.0 - t_val) * eps
                norm_r = (ref.norm(dim=-1) * valid).sum() / vsum
                rows.append((k, t_val, float(norm_s), float(norm_r)))
            with torch.autocast(device_type=device.type,
                                dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                out = model(tokens, x, t, valid, segment_ids=seg)
            v = out["velocity"].float()
            dt = float(grid[k + 1] - grid[k])
            final = (k == args.steps - 1)
            if args.sampler == "ode" or final or t_val >= 0.99:
                x = x + dt * v
            else:
                c_eff, w_eff = stable_sde_coeffs(
                    t_val, dt, cfg.flow.sde_eta, cfg.flow.sde_w_scale)
                drift = sde_drift(x, v, t, c_eff)
                std = float(np.sqrt(args.tau * w_eff * dt))
                xi = zero_com(torch.randn(B, L, 3, device=device), valid)
                x = x + dt * drift + std * xi
            x = zero_com(x, valid)

    print(f"[NORM] sampler={args.sampler} tau={args.tau:g} "
          f"S={args.steps} eta={cfg.flow.sde_eta:g} "
          f"({len(ds)} proteins, checkpoint {ckpt})")
    print(f"{'k':>4} {'t':>8} {'mean||x_t||':>12} {'train ref':>10} "
          f"{'ratio':>6}")
    worst = 1.0
    for k, t_val, ns, nr in rows:
        ratio = ns / max(nr, 1e-9)
        worst = min(worst, ratio)
        print(f"{k:>4d} {t_val:>8.4f} {ns:>12.4f} {nr:>10.4f} "
              f"{ratio:>6.3f}")
    print(f"[NORM] worst sampler/train norm ratio: {worst:.3f} "
          f"(< 0.5 => directional-basis shrink confirmed)")


if __name__ == "__main__":
    main()
