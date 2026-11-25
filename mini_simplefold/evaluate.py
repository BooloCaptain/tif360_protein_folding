"""Probabilistic evaluation for Mini-SimpleFold.

``python -m mini_simplefold.evaluate --config <cfg> [--checkpoint path]
    [--num-samples K] [--sampler sde|ode] [--tau T]``

Evaluates cached embeddings with batched ``num_samples = K`` trajectories
per protein (all B * K samples run in parallel). Reports:

  * single-sample mean TM, consensus/medoid TM (the sample with the
    highest average pairwise TM to the other K-1 samples), oracle
    best-of-K TM, GDT-TS, RMSD, bond error, clash, chirality R%,
  * within-model aleatoric spread: mean pairwise-distance std
    (sigma_bar_d) and Kabsch-aligned per-residue RMSF,
  * pLDDT calibration: Spearman rho between predicted confidence and the
    true per-residue lDDT-Ca of the best sample.

Per-protein JSON predictions/metrics are saved so multi-seed deep-ensemble
evaluation (aleatoric vs. epistemic Law of Total Variance) can aggregate
checkpoints WITHOUT re-running inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from lora_baseline.evaluation.metrics import (
    calculate_gdt_ts, calculate_steric_clashes, calculate_tm_score,
    kabsch_align, rmsd_after_alignment,
)

from .config import Config, load_config
from .data import ProteinFlowMonomerDataset, collate_fn
from .flow import per_residue_lddt, sample, zero_com
from .models.simplefold_dit import MiniSimpleFoldDiT, PLddtTransformer
from .train import (
    EMA, _bond_len_err, _chirality_right_pct, _helix_labels_from_ca,
    _pearson, _spearman, attach_cache, strip_orig_mod,
)


def load_plddt_module(plddt_checkpoint: str,
                      device: torch.device) -> PLddtTransformer:
    """Standalone frozen-trunk pLDDT head (train_plddt's plddt_best.pt)."""
    ckpt = torch.load(plddt_checkpoint, map_location="cpu",
                      weights_only=False)
    module = PLddtTransformer(d_model=int(ckpt["d_model"]),
                              n_heads=int(ckpt["n_heads"]),
                              n_layers=int(ckpt["n_layers"]),
                              n_bins=int(ckpt["n_bins"]))
    module.load_state_dict(ckpt["plddt_state"])
    return module.to(device).eval()


def load_model_from_checkpoint(cfg: Config, checkpoint_path: str,
                               device: torch.device) -> MiniSimpleFoldDiT:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MiniSimpleFoldDiT(cfg)
    model.load_state_dict(strip_orig_mod(ckpt["model_state"]))
    ema_state = ckpt.get("ema_state")
    if ema_state:
        ema = EMA(model, decay=0.0)
        ema.load_state_dict(strip_orig_mod(ema_state))
        ema.copy_to(model)
        print(f"[EVAL] loaded EMA weights from {checkpoint_path} "
              f"(step {ckpt.get('step', '?')}).")
    else:
        print(f"[EVAL] checkpoint has no EMA state; using raw weights.")
    return model.to(device).eval()


def _pairwise_tm(samples: List[np.ndarray]) -> np.ndarray:
    """K x K TM matrix between Kabsch-aligned sample structures."""
    K = len(samples)
    tm = np.zeros((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            aligned = kabsch_align(samples[j], samples[i])
            v = calculate_tm_score(aligned, samples[j])
            tm[i, j] = tm[j, i] = v
    return tm


def _aleatoric_spread(samples: List[np.ndarray]) -> Dict[str, float]:
    """Within-model spread: mean pairwise-distance std + Kabsch RMSF.

    samples: K arrays [N, 3] (valid residues only, already aligned to a
    common reference = sample 0 via Kabsch).
    """
    K = len(samples)
    if K < 2:
        return {"sigma_bar_d": float("nan"), "rmsf": float("nan")}
    D = np.stack([np.linalg.norm(s[:, None] - s[None], axis=-1)
                  for s in samples])          # [K, N, N]
    # Mean over pairs of the per-pair std across samples.
    sigma_bar_d = float(D.std(axis=0).mean())
    # Per-residue RMSF around the Kabsch-aligned ensemble mean.
    mean = np.stack(samples).mean(axis=0)
    rmsf = float(np.sqrt(((np.stack(samples) - mean[None]) ** 2)
                         .sum(-1).mean(axis=0)).mean())
    return {"sigma_bar_d": sigma_bar_d, "rmsf": rmsf}


def _protein_metrics(samples_full: List[np.ndarray], true_full: np.ndarray,
                     valid: np.ndarray, plddt_probs: Optional[np.ndarray],
                     ) -> Dict:
    """Per-protein metrics from K full-length samples (masks applied inside)."""
    v = valid > 0
    t = true_full[v]
    samples = [s[v] for s in samples_full]
    tms = []
    for s in samples:
        aligned = kabsch_align(t, s)
        tms.append(calculate_tm_score(aligned, t))
    tms = np.asarray(tms)
    tm_mat = _pairwise_tm(samples)
    medoid = int(np.argmax(tm_mat.sum(axis=1))) if len(samples) > 1 else 0

    out = {
        "tm_mean": float(tms.mean()),
        "tm_medoid": float(tms[medoid]),
        "tm_oracle": float(tms.max()),
        "tm_std": float(tms.std()) if len(samples) > 1 else 0.0,
    }

    # Mirror-flip diagnostics (SECONDARY fields: evaluate.py only --
    # NEVER used to select best.pt). kabsch_align is PROPER-rotation
    # (det = +1), so TM(-X) vs TM(X) cleanly separates a global mirror
    # flip of the whole structure from a genuinely wrong fold:
    #   tm_mirror_inv  = mean_k max(TM(X_k), TM(-X_k))  (mirror-invariant
    #                    fold quality -- what the trunk has memorized),
    #   mirror_flip_pct = % of samples where TM(-X) > TM(X) (a clean
    #                    handedness miss, not a geometry miss).
    mir_tms, flips = [], 0
    for k, s in enumerate(samples):
        tm_neg = calculate_tm_score(kabsch_align(t, -s), t)
        mir_tms.append(max(float(tms[k]), tm_neg))
        flips += int(tm_neg > float(tms[k]))
    out["tm_mirror_inv"] = float(np.mean(mir_tms))
    out["mirror_flip_pct"] = 100.0 * flips / len(samples)
    s0 = kabsch_align(t, samples[medoid])
    out["gdt_ts"] = calculate_gdt_ts(s0, t)
    out["rmsd"] = rmsd_after_alignment(s0, t)
    out["clash"] = calculate_steric_clashes(samples[medoid])
    out["bond_len_err"] = _bond_len_err(samples_full[medoid], valid)

    helix = _helix_labels_from_ca(true_full, v)
    out["chirality_right_pct"] = _chirality_right_pct(
        samples_full[medoid], v, helix)

    # Aleatoric spread: Kabsch-align all samples to the medoid first.
    aligned_samples = [kabsch_align(samples[medoid], s) for s in samples]
    out.update(_aleatoric_spread(aligned_samples))

    if plddt_probs is not None:
        pv = plddt_probs[medoid][v]                     # [N, bins]
        pred_conf = (pv * np.arange(pv.shape[1])[None]).sum(-1) / pv.shape[1]
        true_lr = per_residue_lddt(
            torch.as_tensor(samples_full[medoid][None],
                            dtype=torch.float32),
            torch.as_tensor(true_full[None], dtype=torch.float32),
            torch.as_tensor(valid[None], dtype=torch.float32)).numpy()[0][v]
        out["plddt_spearman"] = _spearman(pred_conf, true_lr)
    return out


@torch.no_grad()
def evaluate(cfg: Config, checkpoint_path: Optional[str] = None,
             num_samples: Optional[int] = None,
             sampler: Optional[str] = None, tau: Optional[float] = None,
             sample_steps: Optional[int] = None,
             plddt_checkpoint: Optional[str] = None,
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

    model = load_model_from_checkpoint(cfg, ckpt_path, device)
    plddt_module = None
    if plddt_checkpoint:
        plddt_module = load_plddt_module(plddt_checkpoint, device)
        print(f"[EVAL] standalone pLDDT head from {plddt_checkpoint}.")

    ds = ProteinFlowMonomerDataset(cfg, cfg.data.eval_split)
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
        batch = collate_fn(items, cfg.data.pad_multiple)
        esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
        valid = batch["mask_1d"].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            tokens = model.project_esm(
                esm_emb, restype=batch["restype"].to(device), valid=valid)
        want_plddt = model.use_plddt_head
        out = sample(model, tokens, valid, cfg, num_samples=K,
                     sampler=sampler, tau=tau, steps=steps,
                     return_plddt=want_plddt,
                     segment_ids=batch["segment_ids"].to(device),
                     apc=batch["apc"].to(device) if "apc" in batch else None,
                     residue_index=(batch["residue_index"].to(device)
                                    if "residue_index" in batch else None))
        if want_plddt:
            pred, plddt_logits = out
            plddt_probs = torch.softmax(plddt_logits.float(), dim=-1) \
                .cpu().numpy()
        else:
            pred, plddt_probs = out, None
        pred = pred.float().cpu().numpy()

        # Standalone frozen-trunk pLDDT head: score the medoid sample at
        # t = 1.0 through the trunk (SimpleFold Section 2.5).
        plddt_standalone = None
        if plddt_module is not None:
            with torch.autocast(device_type=device.type, enabled=False):
                # Medoid per protein from the first-pass metrics below is
                # not yet known here; score the FIRST sample's latents for
                # the whole batch (K > 1: per-protein medoid scoring is
                # done in eval_ensemble.py; here K is typically 1-5 and
                # the medoid == best sample by construction).
                x_gen = zero_com(
                    torch.as_tensor(pred[:, 0], dtype=torch.float32,
                                    device=valid.device)
                    / cfg.data.coord_scale, valid)
                t_one = torch.ones(pred.shape[0], device=device)
                latents = model(
                    tokens, x_gen, t_one, valid,
                    segment_ids=batch["segment_ids"].to(device))["latents"]
                logits = plddt_module(latents, valid)
                plddt_standalone = torch.softmax(logits.float(),
                                                  dim=-1).cpu().numpy()

        for b in range(pred.shape[0]):
            L = batch["lengths"][b]
            v = batch["mask_1d"][b, :L].numpy()
            true = batch["coords"][b, :L].numpy()
            samples_full = [pred[b, k, :L] for k in range(K)]
            probs = (plddt_probs[b, :, :L] if plddt_probs is not None
                     else None)
            m = _protein_metrics(samples_full, true, v, probs)
            if plddt_standalone is not None:
                pv = plddt_standalone[b, :L][v > 0]
                n_bins = pv.shape[1]
                conf = (pv * np.arange(n_bins)[None]).sum(-1) / n_bins
                true_lr = per_residue_lddt(
                    torch.as_tensor(pred[b, 0, :L][None],
                                    dtype=torch.float32),
                    torch.as_tensor(true[None], dtype=torch.float32),
                    torch.as_tensor(v[None], dtype=torch.float32)
                ).numpy()[0][v > 0]
                m["plddt_spearman_standalone"] = _spearman(conf, true_lr)
                m["plddt_pearson_standalone"] = _pearson(conf, true_lr)
                # Per-protein mean predicted confidence (selective
                # prediction / risk-coverage: sort proteins by this).
                m["plddt_conf_standalone"] = float(conf.mean())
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
        json.dump({"sampler": sampler, "tau": tau, "K": K,
                   "steps": steps,
                   "checkpoint": str(ckpt_path),
                   "plddt_checkpoint": plddt_checkpoint,
                   "summary": summary}, fh, indent=2)
    with open(out_dir / "per_protein.json", "w") as fh:
        json.dump(all_metrics, fh, indent=2)
    print(f"[EVAL] saved {out_dir/'summary.json'} and per_protein.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--sampler", type=str, default=None,
                        choices=["sde", "ode"])
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--sample-steps", type=int, default=None,
                        help="SDE/ODE steps (default: flow.eval_sample_steps).")
    parser.add_argument("--plddt-checkpoint", type=str, default=None,
                        help="Standalone frozen-trunk pLDDT head "
                             "(train_plddt plddt_best.pt) scored at t=1.")
    parser.add_argument("--max-proteins", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override the eval output directory "
                             "(default: <output_dir>/eval_<tag>).")
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate(cfg, checkpoint_path=args.checkpoint,
             num_samples=args.num_samples, sampler=args.sampler,
             tau=args.tau, sample_steps=args.sample_steps,
             plddt_checkpoint=args.plddt_checkpoint,
             max_proteins=args.max_proteins,
             output_dir=args.output_dir)


if __name__ == "__main__":
    main()
