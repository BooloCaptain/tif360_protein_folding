"""Confidence-calibration diagnostics for the LoRA-ESM2 baseline.

Reports the distribution of predicted log-variances (theta, tau) and distogram
entropy over a validation pool, and how the FIXED legacy L-BFGS thresholds
would carve them up:

  * logvar_threshold_theta: -1.0  -> residues below this are frozen (theta)
  * logvar_threshold_tau:   -2.0  -> residues below this are frozen (tau)
  * entropy_cutoff:         4.0  -> only pairs below this attract
  * contact_cutoff:        16.0  -> only pairs closer than this attract

If LoRA makes the Gaussian head noticeably sharper (or softer) than the old
transformer, these fixed cutoffs could freeze too much or too little of the
backbone -- run this after (or during) training to decide whether to retune
`refinement.*` in the config.

Usage:
    python -m lora_baseline.diagnostics --config lora_baseline/configs/default.yaml \
        [--checkpoint PATH] [--max-proteins N]
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import numpy as np
import torch

from .config import Config, load_config
from .models import build_model
from .refinement.lbfgs import distogram_kinematics
from .train import build_val_loader, load_sidechainnet, resolve_device


def _percentiles(arr: np.ndarray, name: str) -> str:
    if arr.size == 0:
        return f"{name}: (no data)"
    pcts = np.percentile(arr, [5, 25, 50, 75, 95])
    return (f"{name}: p5={pcts[0]:+.2f} p25={pcts[1]:+.2f} p50={pcts[2]:+.2f} "
            f"p75={pcts[3]:+.2f} p95={pcts[4]:+.2f}")


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Confidence calibration diagnostics")
    parser.add_argument("--config", default="lora_baseline/configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--max-proteins", type=int, default=50,
                        help="Number of validation proteins to scan (0 = all)")
    args = parser.parse_args(argv)

    cfg: Config = load_config(args.config)
    ckpt_path = args.checkpoint or cfg.evaluation.checkpoint_path
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = resolve_device(cfg.device)
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    print(f"[INFO] Loaded checkpoint from step {ckpt.get('global_step', '?')} "
          f"({ckpt_path}).")

    print(f"[INFO] Loading validation pool: {'+'.join(cfg.data.validation_splits)}")
    raw = load_sidechainnet(cfg)
    loader = build_val_loader(cfg, raw, cfg.data.validation_splits)

    logvar_theta, logvar_tau = [], []
    entropies, max_item_len = [], 0
    n_proteins = 0

    with torch.no_grad():
        for batch in loader:
            tokens = batch["tokens"].to(device)
            mask = batch["mask_1d"].to(device).bool()
            use_amp = bool(cfg.training.amp) and device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=use_amp):
                pred_1d, disto_logits = model(tokens)
            pred_1d = pred_1d.float()
            _, entropy = distogram_kinematics(
                disto_logits.float(), cfg.model.disto_min, cfg.model.disto_max
            )

            for b in range(tokens.shape[0]):
                L = int(batch["lengths"][b])
                max_item_len = max(max_item_len, L)
                valid = mask[b, :L]
                if valid.sum() < cfg.data.min_valid_len:
                    continue
                logvar_theta.append(pred_1d[b, :L, 2][valid].cpu().numpy())
                logvar_tau.append(pred_1d[b, :L, 5][valid].cpu().numpy())
                entropies.append(entropy[b, :L, :L][valid][:, valid].cpu().numpy().ravel())
                n_proteins += 1
                if args.max_proteins and n_proteins >= args.max_proteins:
                    break
            if args.max_proteins and n_proteins >= args.max_proteins:
                break

    lv_theta = np.concatenate(logvar_theta)
    lv_tau = np.concatenate(logvar_tau)
    ent = np.concatenate(entropies)

    ref = cfg.refinement
    frac_theta_frozen = float((lv_theta < ref.logvar_threshold_theta).mean())
    frac_tau_frozen = float((lv_tau < ref.logvar_threshold_tau).mean())
    frac_low_entropy = float((ent < ref.entropy_cutoff).mean())

    print("\n" + "=" * 70)
    print(f"CONFIDENCE CALIBRATION ({n_proteins} proteins, "
          f"{lv_theta.size} residues, {ent.size} pairs)")
    print("=" * 70)
    print(_percentiles(lv_theta, "logvar_theta"))
    print(_percentiles(lv_tau, "logvar_tau"))
    print(_percentiles(ent, "distogram entropy"))
    print("-" * 70)
    print(f"L-BFGS freeze check (legacy fixed thresholds):")
    print(f"  theta frozen (logvar < {ref.logvar_threshold_theta}): "
          f"{100 * frac_theta_frozen:5.1f}% of residues")
    print(f"  tau   frozen (logvar < {ref.logvar_threshold_tau}): "
          f"{100 * frac_tau_frozen:5.1f}% of residues")
    print(f"  pairs eligible to attract (entropy < {ref.entropy_cutoff}): "
          f"{100 * frac_low_entropy:5.1f}%")
    print("-" * 70)
    print(f"Crop note: longest item among the {n_proteins} scanned proteins = "
          f"{max_item_len} residues. Batches are packed shortest-first, so a "
          f"small --max-proteins scan sees mostly short chains; the structural "
          f"guarantee is that build_val_loader passes crop_len=10**9 and "
          f"'valid-*' splits never crop (crop_len={cfg.data.crop_len} is "
          f"train-only).")
    print("=" * 70)

    if frac_theta_frozen > 0.9 or frac_tau_frozen > 0.9:
        print("[WARN] >90% of residues would be frozen -- the head is much "
              "sharper than the legacy model; consider lowering (more negative) "
              "logvar thresholds in refinement.*")
    elif frac_theta_frozen < 0.05 and frac_tau_frozen < 0.05:
        print("[WARN] <5% of residues would be frozen -- refinement will move "
              "nearly everything; consider raising logvar thresholds.")
    else:
        print("[OK] Freeze fractions are in a healthy middle band.")


if __name__ == "__main__":
    main()
