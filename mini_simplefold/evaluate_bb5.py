"""Probabilistic evaluation for the 5-atom backbone model (Phase-10 NE3).

``python -m mini_simplefold.evaluate_bb5 --config <cfg> [--checkpoint path]
    [--num-samples K] [--sampler sde|ode]``

Mirrors ``mini_simplefold.evaluate`` (K samples per protein, medoid /
oracle / mirror-flip diagnostics, aleatoric spread) on the CA channel
for apples-to-apples comparison with the C-alpha champions, PLUS
backbone local geometry on the medoid sample's full 5-atom structure:
N-CA / CA-C / C-O / peptide C-N bond errors and ``L_tetra_pct``
(% valid residues with ((N-CA) x (C-CA)) . (vCB-CA) > 0).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import Config, load_config
from .data_bb5 import ProteinFlowBB5Dataset, collate_fn_bb5
from .evaluate import _protein_metrics
from .flow_bb5 import sample_bb5
from .models.simplefold_bb5 import CA_IDX, N_ATOMS, SimpleFoldBB5
from .train import attach_cache, strip_orig_mod

BOND_N_CA, BOND_CA_C, BOND_C_O, BOND_C_N = 1.46, 1.52, 1.23, 1.33


def load_bb5_from_checkpoint(cfg: Config, checkpoint_path: str,
                             device: torch.device) -> SimpleFoldBB5:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = SimpleFoldBB5(cfg)
    model.load_state_dict(strip_orig_mod(ckpt["model_state"]))
    ema_state = ckpt.get("ema_state")
    if ema_state:
        from .train import EMA
        ema = EMA(model, decay=0.0)
        ema.load_state_dict(strip_orig_mod(ema_state))
        ema.copy_to(model)
        print(f"[EVAL] loaded EMA weights from {checkpoint_path} "
              f"(step {ckpt.get('step', '?')}).")
    else:
        print("[EVAL] checkpoint has no EMA state; using raw weights.")
    return model.to(device).eval()


def _backbone_metrics(bb5: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    """Local-geometry metrics on one 5-atom structure [L, 5, 3].

    valid: [L] bool. Returns the four bond errors (mean |d - canonical|
    over valid residues / valid peptide pairs) and L_tetra_pct.
    """
    v = valid > 0
    if v.sum() < 2:
        return {"bond_n_ca": float("nan"), "bond_ca_c": float("nan"),
                "bond_c_o": float("nan"), "bond_c_n": float("nan"),
                "l_tetra_pct": float("nan")}
    n, ca, c, o, vcb = (bb5[:, i] for i in range(5))
    d = lambda a, b: np.linalg.norm(a - b, axis=-1)
    pep = v[1:] & v[:-1]
    corn = np.einsum("...i,...i->...", np.cross(n - ca, c - ca), vcb - ca)
    return {
        "bond_n_ca": float(np.mean(np.abs(d(n, ca)[v] - BOND_N_CA))),
        "bond_ca_c": float(np.mean(np.abs(d(ca, c)[v] - BOND_CA_C))),
        "bond_c_o": float(np.mean(np.abs(d(c, o)[v] - BOND_C_O))),
        "bond_c_n": float(np.mean(np.abs(d(c[:-1], n[1:])[pep]
                                        - BOND_C_N))) if pep.any() else float("nan"),
        "l_tetra_pct": float((corn[v] > 0).mean() * 100.0),
    }


@torch.no_grad()
def evaluate_bb5(cfg: Config, checkpoint_path: Optional[str] = None,
                 num_samples: Optional[int] = None,
                 sampler: Optional[str] = None, tau: Optional[float] = None,
                 sample_steps: Optional[int] = None,
                 device: Optional[torch.device] = None,
                 max_proteins: Optional[int] = None,
                 output_dir: Optional[str] = None) -> Dict:
    device = device or torch.device(
        cfg.device if torch.cuda.is_available() or cfg.device == "cpu"
        else "cpu")
    K = int(num_samples if num_samples is not None
            else cfg.evaluation.num_samples)
    sampler = sampler or (cfg.evaluation.sampler or cfg.flow.sampler)
    tau = tau if tau is not None else (
        cfg.evaluation.tau if cfg.evaluation.tau >= 0 else cfg.flow.tau)
    steps = int(sample_steps if sample_steps is not None
                else cfg.flow.eval_sample_steps)
    ckpt_path = checkpoint_path or cfg.evaluation.checkpoint_path or \
        str(Path(cfg.training.output_dir) / "best.pt")

    model = load_bb5_from_checkpoint(cfg, ckpt_path, device)

    ds = ProteinFlowBB5Dataset(cfg, cfg.data.eval_split)
    ds = attach_cache(ds, cfg, cfg.data.eval_split)
    if max_proteins is None:
        max_proteins = cfg.evaluation.max_proteins
    if max_proteins is not None:
        ds.records = ds.records[:int(max_proteins)]

    tag = f"{sampler}_tau{tau:g}" if sampler == "sde" else sampler
    out_dir = Path(output_dir or cfg.evaluation.output_dir or
                   str(Path(cfg.training.output_dir) /
                       f"eval_{tag}_S{steps}_M{K}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EVAL] {len(ds)} proteins x K={K} samples, sampler={sampler}"
          + (f", tau={tau:g}" if sampler == "sde" else "")
          + f", steps={steps} -> {out_dir}")

    all_metrics: List[Dict] = []
    t_all = time.time()
    B = 8
    for start in range(0, len(ds), B):
        idxs = list(range(start, min(start + B, len(ds))))
        items = [ds[i] for i in idxs]
        batch = collate_fn_bb5(items, cfg.data.pad_multiple)
        esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
        valid = batch["mask_1d"].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            tokens = model.project_esm(esm_emb)
        pred = sample_bb5(model, tokens, valid, cfg, num_samples=K,
                         sampler=sampler, tau=tau, steps=steps,
                         segment_ids=batch["segment_ids"].to(device))
        pred = pred.float().cpu().numpy()               # [B, K, L, 5, 3]
        for b in range(pred.shape[0]):
            L = batch["lengths"][b]
            v = batch["mask_1d"][b, :L].numpy()
            true_full = batch["coords_bb5"][b, :L, CA_IDX].numpy()
            samples_full = [pred[b, k, :L, CA_IDX] for k in range(K)]
            m = _protein_metrics(samples_full, true_full, v, None)
            # Backbone local geometry on the medoid sample (the sample
            # whose TM matches tm_medoid; K = 1 -> sample 0).
            if K > 1:
                medoid = next(
                    k for k in range(K)
                    if abs(_tm_of(samples_full[k], true_full, v)
                           - m["tm_medoid"]) < 1e-9)
            else:
                medoid = 0
            m.update(_backbone_metrics(pred[b, medoid, :L], v))
            m["id"] = ds.records[start + b]["file"]
            m["chain"] = ds.records[start + b]["chain"]
            m["length"] = int(L)
            all_metrics.append(m)

    elapsed = time.time() - t_all
    keys = [k for k in all_metrics[0] if k not in ("id", "chain", "length")]
    summary = {k: float(np.nanmean([m[k] for m in all_metrics]))
               for k in keys}
    summary["n_proteins"] = len(all_metrics)
    summary["seconds_per_protein"] = elapsed / max(len(all_metrics), 1)

    print("[EVAL] summary (" + f"sampler={sampler}, tau={tau:g}, "
          f"K={K}, steps={steps}):")
    for k in sorted(summary):
        print(f"    {k:28s} {summary[k]:.4f}")

    with open(out_dir / "summary.json", "w") as fh:
        json.dump({"sampler": sampler, "tau": tau, "K": K, "steps": steps,
                   "checkpoint": str(ckpt_path), "summary": summary},
                  fh, indent=2)
    with open(out_dir / "per_protein.json", "w") as fh:
        json.dump(all_metrics, fh, indent=2)
    print(f"[EVAL] saved {out_dir/'summary.json'} and per_protein.json")
    return summary


def _tm_of(sample: np.ndarray, true: np.ndarray, valid: np.ndarray) -> float:
    from lora_baseline.evaluation.metrics import (
        calculate_tm_score, kabsch_align,
    )
    v = valid > 0
    return float(calculate_tm_score(kabsch_align(true[v], sample[v]),
                                    true[v]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--sampler", type=str, default=None,
                        choices=["sde", "ode"])
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate_bb5(cfg, checkpoint_path=args.checkpoint,
                 num_samples=args.num_samples, sampler=args.sampler,
                 tau=args.tau, sample_steps=args.sample_steps,
                 output_dir=args.output_dir)


if __name__ == "__main__":
    main()
