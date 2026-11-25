"""Per-timestep chirality diagnostics on the SDE sampling trajectory.

For each of the 32 overfit proteins (K samples each), walk the SDE
sampler grid and record, at deciled grid points:
  * agree_x_t  -- sign agreement of the CURRENT state's stride-1 signed
    chirality c_i(x_t) with the ground truth c_i(x1) (where has the
    trajectory's handedness locked in, and to which mirror);
  * agree_x1hat-- sign agreement of the model's 1-step clean estimate
    x1_hat = x_t + (1 - t) v_theta (is the FIELD pointing at the
    correct mirror even when the state is on the wrong one?);
  * |c| mean   -- chirality signal magnitude (how handed the state is).

Also reports the final mirror-flip rate (TM(-X) > TM(X)) per sample.

Usage:
    python scripts/diag_chiral_timeline.py [--samples 5] [--steps 200]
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
from mini_simplefold.flow import (
    sampler_grid, sde_drift, stable_sde_coeffs, stride_chirality, zero_com,
)
from mini_simplefold.evaluate import load_model_from_checkpoint
from mini_simplefold.train import attach_cache

from lora_baseline.evaluation.metrics import (
    calculate_tm_score, kabsch_align,
)


def chirality_stats(x, x_hat, x_true, valid, seg):
    """(agree_xt, agree_xhat, |c|, P(fix|wrong), P(keep|right)).

    The conditional probabilities isolate the FIELD's mirror response,
    conditioned on the CURRENT state's hand (the Phase-6 bug: they were
    conditioned on the x1_hat hand itself, which trivially gave
    P(fix|wrong) ~ P(keep|right) ~ 0.6 at every t):
      P(fix|wrong)  = P(c(x1_hat) true-handed | c(x_t) wrong-handed)
      P(keep|right) = P(c(x1_hat) true-handed | c(x_t) right-handed)
    A hand-CORRECTING field has P(fix|wrong) -> 1; a hand-PRESERVING
    field has P(fix|wrong) -> 0 (and at t -> 1, where x1_hat ~ x_t,
    P(fix|wrong) -> 0 and P(keep|right) -> 1 by construction).
    """
    c, m = stride_chirality(x, valid, seg, 1)
    with torch.no_grad():
        c_true, _ = stride_chirality(x_true, valid, seg, 1)
        c_hat, _ = stride_chirality(x_hat, valid, seg, 1)
    live = m > 0
    if live.sum() == 0:
        return float("nan"), float("nan"), 0.0, float("nan"), float("nan")
    s_xt = c[live].sign()
    s_hat = c_hat[live].sign()
    s_true = c_true[live].sign()
    agree_xt = float((s_xt * s_true > 0).float().mean())
    agree_xh = float((s_hat * s_true > 0).float().mean())
    mag = float(c[live].abs().mean())
    wrong = (s_xt * s_true < 0)
    right = (s_xt * s_true > 0)
    p_fix = float((s_hat[wrong] * s_true[wrong] > 0).float().mean()) \
        if wrong.any() else float("nan")
    p_keep = float((s_hat[right] * s_true[right] > 0).float().mean()) \
        if right.any() else float("nan")
    return agree_xt, agree_xh, mag, p_fix, p_keep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=
                    "mini_simplefold/configs/overfit_32_pairbias.yaml")
    ap.add_argument("--checkpoint", default=
                    "mini_simplefold/runs/overfit_32_pairbias/last.pt")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--tau", type=float, default=0.01)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_checkpoint(cfg, args.checkpoint, device)

    ds = ProteinFlowMonomerDataset(cfg, cfg.data.eval_split)
    ds = attach_cache(ds, cfg, cfg.data.eval_split)

    K = args.samples
    grid = sampler_grid(args.steps, cfg.flow.time_grid, cfg.flow.t_eps,
                        device=device)
    # Deciled probe points (skip the t~0 pure-noise prefix).
    probes = sorted(set(int(round(f * args.steps)) for f in
                        (0.0, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.2,
                         0.3, 0.5, 0.7, 0.9, 1.0)))
    acc = {p: {"xt": [], "xh": [], "mag": [], "fix": [], "keep": []}
           for p in probes}

    flips, total = 0, 0
    B = 8
    tms = []
    for start in range(0, len(ds), B):
        idxs = list(range(start, min(start + B, len(ds))))
        items = [ds[i] for i in idxs]
        batch = collate_fn(items, cfg.data.pad_multiple)
        esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
        valid = batch["mask_1d"].to(device)
        seg = batch["segment_ids"].to(device)
        coords = batch["coords"].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            tokens = model.project_esm(esm_emb)
        B_p, L, _ = coords.shape
        tokens = tokens.repeat_interleave(K, dim=0)
        valid_exp = valid.repeat_interleave(K, dim=0)
        seg_exp = seg.repeat_interleave(K, dim=0)
        x1_true = zero_com(coords.float(), valid).repeat_interleave(
            K, dim=0) / cfg.data.coord_scale
        B = B_p * K
        with torch.autocast(device_type=device.type, enabled=False), \
                torch.no_grad():
            x = torch.randn(B, L, 3, device=device)
            x = zero_com(x, valid_exp)
            for k in range(args.steps):
                t_val = float(grid[k])
                t = torch.full((B,), t_val, device=device)
                with torch.autocast(device_type=device.type,
                                   dtype=torch.bfloat16,
                                   enabled=device.type == "cuda"):
                    out = model(tokens, x, t, valid_exp, segment_ids=seg_exp)
                v = out["velocity"].float()
                if k in probes:
                    xh = x + (1.0 - t_val) * v
                    a_xt, a_xh, mag, p_fix, p_keep = chirality_stats(
                        x, xh, x1_true, valid_exp, seg_exp)
                    acc[k]["xt"].append(a_xt)
                    acc[k]["xh"].append(a_xh)
                    acc[k]["mag"].append(mag)
                    acc[k]["fix"].append(p_fix)
                    acc[k]["keep"].append(p_keep)
                dt = float(grid[k + 1] - grid[k])
                final = (k == args.steps - 1)
                if final or t_val >= 0.99:
                    x = x + dt * v
                else:
                    # Phase-8 stability-capped Fokker-Planck schedule
                    # (mirrors flow.sample / flow.stable_sde_coeffs).
                    c_eff, w_eff = stable_sde_coeffs(
                        t_val, dt, cfg.flow.sde_eta, cfg.flow.sde_w_scale)
                    drift = sde_drift(x, v, t, c_eff)
                    std = np.sqrt(args.tau * w_eff * dt)
                    xi = zero_com(torch.randn(B, L, 3, device=device),
                                   valid_exp)
                    x = x + dt * drift + std * xi
                x = zero_com(x, valid_exp)

        pred = (x * cfg.data.coord_scale).cpu().numpy()
        for b in range(B_p):
            Lb = batch["lengths"][b]
            v = batch["mask_1d"][b, :Lb].numpy() > 0
            true = batch["coords"][b, :Lb].numpy()
            for kk in range(K):
                s = pred[b * K + kk, :Lb][v]
                t_ = true[v]
                if len(s) < 4:
                    continue
                tm_pos = calculate_tm_score(kabsch_align(t_, s), t_)
                tm_neg = calculate_tm_score(kabsch_align(t_, -s), t_)
                flips += int(tm_neg > tm_pos)
                total += 1
                tms.append(max(tm_pos, tm_neg))

    print(f"final mirror-flip rate: {100.0 * flips / total:.1f}% "
          f"({flips}/{total} samples); tm_mirror_inv mean "
          f"{np.mean(tms):.4f}")
    print(f"{'k':>5} {'t':>7} {'agree c(x_t)':>13} {'agree c(x1_hat)':>16} "
          f"{'|c(x_t)|':>9} {'P(fix|wrong)':>13} {'P(keep|right)':>14}")
    for k in probes:
        t_val = float(grid[k])
        a_xt = np.nanmean(acc[k]["xt"]) if acc[k]["xt"] else float("nan")
        a_xh = np.nanmean(acc[k]["xh"]) if acc[k]["xh"] else float("nan")
        mag = np.nanmean(acc[k]["mag"]) if acc[k]["mag"] else float("nan")
        fix = np.nanmean(acc[k]["fix"]) if acc[k]["fix"] else float("nan")
        keep = np.nanmean(acc[k]["keep"]) if acc[k]["keep"] else float("nan")
        print(f"{k:>5} {t_val:>7.4f} {a_xt:>13.4f} {a_xh:>16.4f} {mag:>9.4f} "
              f"{fix:>13.4f} {keep:>14.4f}")


if __name__ == "__main__":
    main()
