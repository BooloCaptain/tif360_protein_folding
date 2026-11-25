"""Phase-9 length-stratified validation slice (30-80 vs 81-128 res).

Loads a Phase-9 ablation run's best.pt (EMA weights), samples all 174
valid monomers at the ablation protocol (S=100, tau=0.01, K=1, seed
fixed), and reports per-bucket mean TM + bond + chirality. Required for
the A_aug / B_afdb stratified columns of the final ROI table.

Usage:
    PYTHONPATH=$(pwd) python scripts/phase9_length_slice.py \
        --config mini_simplefold/configs/phase9/A_aug.yaml \
        [--checkpoint mini_simplefold/runs/phase9_ablations/A_aug/best.pt]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mini_simplefold.config import load_config          # noqa: E402
from mini_simplefold.data import build_val_loader       # noqa: E402
from mini_simplefold.flow import sample                 # noqa: E402
from mini_simplefold.models.simplefold_dit import (     # noqa: E402
    MiniSimpleFoldDiT,
)
from mini_simplefold.train import (                     # noqa: E402
    attach_cache, strip_orig_mod, validate_sampled,
)
from mini_simplefold.data import ProteinFlowMonomerDataset  # noqa: E402

BUCKETS = {"30-80": (30, 80), "81-128": (81, 128)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.device if torch.cuda.is_available()
                          or cfg.device == "cpu" else "cpu")

    val_ds = ProteinFlowMonomerDataset(cfg, cfg.data.val_split,
                                        deterministic_crops=True)
    val_ds = attach_cache(val_ds, cfg, cfg.data.val_split)
    val_loader = build_val_loader(val_ds, cfg)

    model = MiniSimpleFoldDiT(cfg).to(device).eval()
    ckpt_path = args.checkpoint or str(
        Path(cfg.training.output_dir) / "best.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = strip_orig_mod(ckpt.get("ema_state") or ckpt["model_state"])
    with torch.no_grad():
        matched = 0
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.dtype))
                matched += 1
        for n, buf in model.named_buffers():
            if n in state:
                buf.copy_(state[n].to(buf.dtype))
    print(f"[SLICE] loaded {ckpt_path} (step {ckpt.get('step', '?')}, "
          f"val_tm {ckpt.get('val_tm', '?')}); {matched} params")

    # Per-protein TM via the shared validation pass, then bucket by the
    # TRUE valid length.
    metrics = validate_sampled(model, val_loader, cfg, device,
                               max_proteins=cfg.data.val_max_proteins,
                               seed=cfg.training.seed + 1000)
    print(f"[SLICE] aggregate: " +
          " ".join(f"{k}={v:.4f}" for k, v in metrics.items()
                   if isinstance(v, float)))

    # Bucketed pass: reuse validate_sampled per length-filtered subset.
    orig_records = list(val_ds.records)
    lengths = [val_ds.get_length(i) for i in range(len(orig_records))]
    for bname, (lo, hi) in BUCKETS.items():
        keep = [i for i, L in enumerate(lengths) if lo <= L <= hi]
        val_ds.records = [orig_records[i] for i in keep]
        loader_b = build_val_loader(val_ds, cfg)
        m = validate_sampled(model, loader_b, cfg, device,
                             max_proteins=None,
                             seed=cfg.training.seed + 1000)
        print(f"[SLICE] {bname} (n={len(keep)}): " +
              " ".join(f"{k}={v:.4f}" for k, v in m.items()
                       if isinstance(v, float)))
    val_ds.records = orig_records


if __name__ == "__main__":
    main()
