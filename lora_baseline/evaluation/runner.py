"""Length-stratified evaluation runner: Base vs. L-BFGS Refined metrics.

Reproduces the legacy benchmark protocol: per protein, valid residues =
(mask_1d > 0) & non-NaN coordinates; skip if fewer than `min_valid_len`;
buckets by valid length (Short < short_max, Medium < medium_max, Long >=).
Outputs per-protein CSV plus a stratified JSON summary and console table.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from ..models.model import LoRAESM2FoldingModel
from ..models.nerf import angles_to_coords
from ..refinement.lbfgs import distogram_kinematics, refine_structure
from .metrics import (
    calculate_gdt_ts, calculate_steric_clashes, calculate_tm_score,
    compute_contiguous_drmsd, kabsch_align, rmsd_after_alignment,
)

METRIC_KEYS = ["tm_score", "gdt_ts", "rmsd", "helix_drmsd", "sheet_drmsd", "clash_severity"]


def _protein_metrics(pred_coords: np.ndarray, true_coords: np.ndarray,
                     target_ss: np.ndarray) -> Dict:
    aligned = kabsch_align(true_coords, pred_coords)
    ss_drmsd = compute_contiguous_drmsd(pred_coords, true_coords, target_ss)
    return {
        "tm_score": calculate_tm_score(aligned, true_coords),
        "gdt_ts": calculate_gdt_ts(aligned, true_coords),
        "rmsd": rmsd_after_alignment(aligned, true_coords),
        "helix_drmsd": ss_drmsd["intra_helix_drmsd"],
        "sheet_drmsd": ss_drmsd["intra_sheet_drmsd"],
        "clash_severity": calculate_steric_clashes(pred_coords),
    }


def _bucket(length: int, cfg: Config) -> str:
    if length < cfg.evaluation.short_max:
        return "Short"
    if length < cfg.evaluation.medium_max:
        return "Medium"
    return "Long"


def _stratified_summary(records: List[Dict], cfg: Config) -> Dict:
    lengths = np.array([r["valid_length"] for r in records])
    buckets = {
        "Global": np.ones(len(records), dtype=bool),
        "Short": lengths < cfg.evaluation.short_max,
        "Medium": (lengths >= cfg.evaluation.short_max) & (lengths < cfg.evaluation.medium_max),
        "Long": lengths >= cfg.evaluation.medium_max,
    }
    summary = {}
    for bucket, mask in buckets.items():
        entry = {"n": int(mask.sum())}
        for stage in ("base", "refined"):
            for key in METRIC_KEYS:
                vals = np.array([r[f"{stage}_{key}"] for r in records])[mask]
                entry[f"{stage}_{key}"] = float(np.nanmean(vals)) if len(vals) else float("nan")
        summary[bucket] = entry
    return summary


def evaluate_model(model: LoRAESM2FoldingModel, loader, cfg: Config,
                   device: torch.device, max_proteins: Optional[int] = None,
                   verbose: bool = True) -> Dict:
    """Run Base + Refined evaluation over `loader`; returns the summary dict."""
    model.eval()
    records: List[Dict] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            tokens = batch["tokens"].to(device)
            pad_mask = batch["pad_mask"].to(device)
            use_amp = bool(cfg.training.amp) and device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred_1d, disto_logits = model(tokens)
            pred_1d = pred_1d.float()
            disto_logits = disto_logits.float()

            base_coords = model.predict_coords(pred_1d)
            expected_dists, entropy = distogram_kinematics(
                disto_logits, cfg.model.disto_min, cfg.model.disto_max
            )

            for b in range(tokens.shape[0]):
                L = int(batch["lengths"][b])
                mask_1d = batch["mask_1d"][b, :L].numpy()
                true_coords = batch["coords"][b, :L].numpy()
                target_ss = batch["target_ss"][b, :L].numpy()

                valid = (mask_1d > 0) & ~np.isnan(true_coords).any(axis=1)
                valid_len = int(valid.sum())
                if valid_len < cfg.data.min_valid_len:
                    continue

                base_np = base_coords[b, :L].float().cpu().numpy()[valid]
                true_np = true_coords[valid]
                ss_np = target_ss[valid]

                if np.isnan(base_np).any() or np.isinf(base_np).any():
                    continue

                # --- L-BFGS refinement (needs gradients) ---
                pred_means = torch.cat(
                    [pred_1d[b, :L, 0:2], pred_1d[b, :L, 3:5], pred_1d[b, :L, 6:7]],
                    dim=-1,
                )
                with torch.enable_grad():
                    refined_means = refine_structure(
                        pred_means,
                        expected_dists[b, :L, :L],
                        pred_1d[b, :L, 2],
                        pred_1d[b, :L, 5],
                        entropy[b, :L, :L],
                        cfg.refinement,
                        dist_min=cfg.model.disto_min,
                        dist_max=cfg.model.disto_max,
                    )
                with torch.no_grad():
                    refined_np = angles_to_coords(refined_means.unsqueeze(0))[0].cpu().numpy()[valid]

                base_metrics = _protein_metrics(base_np, true_np, ss_np)
                ref_metrics = _protein_metrics(refined_np, true_np, ss_np)

                record = {"sample": len(records), "valid_length": valid_len,
                          "bucket": _bucket(valid_len, cfg)}
                for key, val in base_metrics.items():
                    record[f"base_{key}"] = val
                for key, val in ref_metrics.items():
                    record[f"refined_{key}"] = val
                records.append(record)

                if verbose and len(records) % 50 == 0:
                    print(f"  [EVAL] {len(records)} proteins | "
                          f"last TM base={base_metrics['tm_score']:.3f} "
                          f"ref={ref_metrics['tm_score']:.3f}")

                if max_proteins is not None and len(records) >= max_proteins:
                    break
            if max_proteins is not None and len(records) >= max_proteins:
                break

    if not records:
        raise RuntimeError("Evaluation produced 0 valid proteins.")

    summary = _stratified_summary(records, cfg)

    # ---- persist artifacts ----
    out_dir = cfg.evaluation.output_dir
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "per_protein_metrics.csv")
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    json_path = os.path.join(out_dir, "summary.json")
    with open(json_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    if verbose:
        print(f"\n{'Bucket':<8} {'N':>5} | " + " | ".join(
            f"{k:<22}" for k in
            ["TM (base->ref)", "GDT-TS", "RMSD A", "Helix dRMSD", "Sheet dRMSD", "Clash"]
        ))
        for bucket, entry in summary.items():
            print(f"{bucket:<8} {entry['n']:>5} | "
                  f"{entry['base_tm_score']:.3f}->{entry['refined_tm_score']:.3f} | "
                  f"{entry['base_gdt_ts']:.3f}->{entry['refined_gdt_ts']:.3f} | "
                  f"{entry['base_rmsd']:.1f}->{entry['refined_rmsd']:.1f} | "
                  f"{entry['base_helix_drmsd']:.2f}->{entry['refined_helix_drmsd']:.2f} | "
                  f"{entry['base_sheet_drmsd']:.2f}->{entry['refined_sheet_drmsd']:.2f} | "
                  f"{entry['base_clash_severity']:.2f}->{entry['refined_clash_severity']:.2f}")
        print(f"[EVAL] Per-protein CSV: {csv_path}\n[EVAL] Summary JSON: {json_path}")

    return summary
