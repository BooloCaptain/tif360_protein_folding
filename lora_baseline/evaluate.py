"""Evaluation entry point for the LoRA-ESM2 baseline.

Runs Base + L-BFGS Refined metrics on the CASP12 test split, stratified by
length (Short <200, Medium 200-499, Long >=500), matching the legacy
benchmark protocol (N=984 with max_len_eval=1024 and no subsampling).

Usage:
    python -m lora_baseline.evaluate --config lora_baseline/configs/default.yaml
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import torch
from torch.utils.data import DataLoader

from .config import Config, load_config
from .data import ProteinDataset, collate_fn
from .evaluation import evaluate_model
from .models import build_model


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_eval_dataset(cfg: Config) -> ProteinDataset:
    import sidechainnet as scn
    raw = scn.load(
        casp_version=cfg.data.casp_version,
        casp_thinning=cfg.data.thinning,
        with_pytorch="dataloaders",
        batch_size=1,
    )
    split_data = raw[cfg.data.eval_split]
    if hasattr(split_data, "dataset"):
        split_data = split_data.dataset
    return ProteinDataset(
        raw_data=split_data,
        split=cfg.data.eval_split,
        crop_len=10 ** 9,  # never crop evaluation proteins
        filter_max_len=cfg.data.max_len_eval,
        subset_size=cfg.data.eval_subset_size,
    )


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the LoRA-ESM2 baseline")
    parser.add_argument("--config", default="lora_baseline/configs/default.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="Override the checkpoint path from the config")
    parser.add_argument("--subset", type=int, default=None,
                        help="Evaluate only the first N valid proteins (smoke runs)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.checkpoint:
        cfg.evaluation.checkpoint_path = args.checkpoint
    subset = args.subset if args.subset is not None else cfg.data.eval_subset_size

    device = resolve_device(cfg.device)
    print(f"[INFO] Building model and loading checkpoint: {cfg.evaluation.checkpoint_path}")
    model = build_model(cfg).to(device)

    ckpt_path = cfg.evaluation.checkpoint_path
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Train first (python -m lora_baseline.train)."
        )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    real_missing = [k for k in missing if "lora" not in k and "esm_model" not in k]
    if real_missing:
        print(f"[WARN] Missing head weights in checkpoint: {real_missing[:5]}")
    print(f"[INFO] Loaded checkpoint from step {ckpt.get('global_step', '?')}.")

    print("[INFO] Loading SidechainNet eval split...")
    ds = load_eval_dataset(cfg)
    loader = DataLoader(ds, collate_fn=collate_fn, batch_size=1, shuffle=False,
                        num_workers=2, persistent_workers=True)

    print(f"[INFO] Evaluating (subset={subset if subset else 'full'})...")
    summary = evaluate_model(model, loader, cfg, device, max_proteins=subset)

    print("\n[EVAL] Stratified summary (base -> refined):")
    for bucket, entry in summary.items():
        print(f"  {bucket:<7} N={entry['n']:<4} "
              f"TM {entry['base_tm_score']:.3f}->{entry['refined_tm_score']:.3f}  "
              f"GDT {entry['base_gdt_ts']:.3f}->{entry['refined_gdt_ts']:.3f}  "
              f"RMSD {entry['base_rmsd']:.1f}->{entry['refined_rmsd']:.1f} A")
    return summary


if __name__ == "__main__":
    main()
