"""Tune the L-BFGS refinement thresholds/hyperparameters for the LoRA-ESM2 head.

Stage 1 -- probabilistic heuristics:
    Cache model outputs (geometry means, log-variances, distogram expectation
    and entropy) on a length-stratified sample of the HELD-OUT validation pool,
    then read the distributions to derive principled starting points:
      * freeze the most confident ~30% of residues (per-angle percentiles)
      * admit only the low-entropy tail of distogram pairs (entropy percentile)

Stage 2 -- small coordinate search:
    Re-refine the cached proteins under candidate configs (refinement is cheap
    once outputs are cached; no repeated ESM forwards) and score each config
    by refined TM-Score with a clash-severity guardrail.

The test split is deliberately NOT used for tuning; validate there afterwards.

Usage:
    python -m lora_baseline.tune_refinement --config lora_baseline/configs/default.yaml \
        [--checkpoint lora_baseline/checkpoints/lora_esm2_best.pt] \
        [--n-proteins 24] [--clash-guard 0.30]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import Config, load_config
from .evaluation.metrics import (
    calculate_gdt_ts, calculate_steric_clashes, calculate_tm_score,
    kabsch_align, rmsd_after_alignment,
)
from .models import build_model
from .models.nerf import angles_to_coords
from .refinement.lbfgs import distogram_kinematics, refine_structure
from .train import build_val_loader, load_sidechainnet, resolve_device


def collect_cache(model, cfg: Config, device: torch.device, n_proteins: int) -> List[dict]:
    """One forward pass over the validation pool; keep per-protein outputs."""
    raw = load_sidechainnet(cfg)
    loader = build_val_loader(cfg, raw, cfg.data.validation_splits,
                              int(model.backbone.trunk_end))

    cache = []
    use_amp = bool(cfg.training.amp) and device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            tokens = batch["tokens"].to(device)
            mask = batch["mask_1d"].to(device).bool()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=use_amp):
                pred_1d, disto_logits = model(tokens)
            pred_1d = pred_1d.float()
            disto_logits = disto_logits.float()
            expected_dists, entropy = distogram_kinematics(
                disto_logits, cfg.model.disto_min, cfg.model.disto_max
            )

            for b in range(tokens.shape[0]):
                L = int(batch["lengths"][b])
                valid = mask[b, :L]
                if int(valid.sum()) < cfg.data.min_valid_len:
                    continue
                true_coords = batch["coords"][b, :L].to(device)
                if torch.isnan(true_coords[valid]).any():
                    continue
                cache.append({
                    # The whole cache lives on the CPU (it is the tuner's
                    # memory bottleneck, [L, L] tensors above all); run_config
                    # and base_metrics move tensors to the GPU per protein so
                    # the coordinate search never pins O(n * L^2) VRAM.
                    "pred_means": torch.cat(
                        [pred_1d[b, :L, 0:2], pred_1d[b, :L, 3:5], pred_1d[b, :L, 6:7]],
                        dim=-1,
                    ).cpu(),
                    "logvar_theta": pred_1d[b, :L, 2].cpu(),
                    "logvar_tau": pred_1d[b, :L, 5].cpu(),
                    "expected_dists": expected_dists[b, :L, :L].cpu(),
                    "entropy": entropy[b, :L, :L].cpu(),
                    "true_coords": true_coords.cpu(),
                    "valid": valid.cpu(),
                    "valid_len": int(valid.sum()),
                })

    # Length-stratified subsample: evenly spaced over the sorted length range.
    if n_proteins and len(cache) > n_proteins:
        cache.sort(key=lambda c: c["valid_len"])
        idx = np.linspace(0, len(cache) - 1, n_proteins).round().astype(int)
        cache = [cache[i] for i in idx]
    return cache


def _metrics_for(coords: torch.Tensor, item: dict) -> Dict[str, float]:
    valid = item["valid"]
    pred = coords[valid.to(coords.device)].cpu().numpy()
    true = item["true_coords"][valid].cpu().numpy()
    aligned = kabsch_align(true, pred)
    return {
        "tm": calculate_tm_score(aligned, true),
        "gdt": calculate_gdt_ts(aligned, true),
        "rmsd": rmsd_after_alignment(aligned, true),
        "clash": calculate_steric_clashes(pred),
    }


def base_metrics(cache: List[dict], device: torch.device) -> Dict[str, float]:
    """Unrefined (NeRF-only) reference metrics."""
    per = [_metrics_for(
        angles_to_coords(item["pred_means"].to(device).unsqueeze(0))[0], item)
        for item in cache]
    return {k: float(np.mean([m[k] for m in per])) for k in per[0]}


def run_config(cache: List[dict], ref_cfg, cfg: Config,
              device: torch.device) -> Dict[str, float]:
    """Refine every cached protein under `ref_cfg`; return mean metrics."""
    per = []
    for item in cache:
        refined = refine_structure(
            item["pred_means"].to(device), item["expected_dists"].to(device),
            item["logvar_theta"].to(device), item["logvar_tau"].to(device),
            item["entropy"].to(device),
            ref_cfg, cfg.model.disto_min, cfg.model.disto_max,
        )
        coords = angles_to_coords(refined.unsqueeze(0))[0]
        per.append(_metrics_for(coords, item))
    return {k: float(np.mean([m[k] for m in per])) for k in per[0]}


def _score(metrics: Dict[str, float], clash_guard: float) -> float:
    """TM-Score with a soft clash penalty above the guardrail."""
    penalty = 0.5 * max(0.0, metrics["clash"] - clash_guard)
    return metrics["tm"] - penalty


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Tune L-BFGS refinement")
    parser.add_argument("--config", default="lora_baseline/configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--n-proteins", type=int, default=24)
    parser.add_argument("--clash-guard", type=float, default=0.30)
    parser.add_argument("--out", default="lora_baseline/outputs/analysis/refinement_tuning.json")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ckpt_path = args.checkpoint or cfg.evaluation.checkpoint_path
    device = resolve_device(cfg.device)

    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    print(f"[TUNE] Loaded checkpoint step {ckpt.get('global_step', '?')} ({ckpt_path}).")

    print(f"[TUNE] Caching outputs on {args.n_proteins} stratified validation proteins...")
    t0 = time.time()
    cache = collect_cache(model, cfg, device, args.n_proteins)
    lengths = [c["valid_len"] for c in cache]
    print(f"[TUNE] Cached {len(cache)} proteins "
          f"(len {min(lengths)}..{max(lengths)}) in {time.time() - t0:.0f}s.")

    # ---------- Stage 1: probabilistic heuristics ----------
    lv_theta = torch.cat([c["logvar_theta"][c["valid"]] for c in cache]).cpu().numpy()
    lv_tau = torch.cat([c["logvar_tau"][c["valid"]] for c in cache]).cpu().numpy()
    ent = torch.cat([c["entropy"][c["valid"]][:, c["valid"]].ravel()
                     for c in cache]).cpu().numpy()

    def pct(arr, q):
        return float(np.percentile(arr, q))

    heur = {
        "theta_p30": pct(lv_theta, 30),
        "tau_p30": pct(lv_tau, 30),
        "entropy_p50": pct(ent, 50),
        "entropy_p25": pct(ent, 25),
        "entropy_p75": pct(ent, 75),
    }
    print("\n[TUNE] === Stage 1: confidence distributions (best checkpoint) ===")
    print(f"  logvar_theta: p5={pct(lv_theta, 5):+.2f} p30={heur['theta_p30']:+.2f} "
          f"p50={pct(lv_theta, 50):+.2f} p95={pct(lv_theta, 95):+.2f}")
    print(f"  logvar_tau:   p5={pct(lv_tau, 5):+.2f} p30={heur['tau_p30']:+.2f} "
          f"p50={pct(lv_tau, 50):+.2f} p95={pct(lv_tau, 95):+.2f}")
    print(f"  entropy:      p25={heur['entropy_p25']:.2f} p50={heur['entropy_p50']:.2f} "
          f"p75={heur['entropy_p75']:.2f}")
    print(f"  Current defaults freeze theta: "
          f"{100 * (lv_theta < -1.0).mean():.1f}%, tau: "
          f"{100 * (lv_tau < -2.0).mean():.1f}%; entropy<4 admits "
          f"{100 * (ent < 4.0).mean():.1f}% of pairs.")

    base = base_metrics(cache, device)
    print(f"\n[TUNE] Base (unrefined) reference: TM {base['tm']:.3f} | "
          f"GDT {base['gdt']:.3f} | RMSD {base['rmsd']:.1f} A | "
          f"clash {base['clash']:.2f}")

    # ---------- Stage 2: coordinate search ----------
    results = []

    def try_config(name: str, **overrides):
        ref_cfg = dataclasses.replace(cfg.refinement, **overrides)
        t = time.time()
        m = run_config(cache, ref_cfg, cfg, device)
        s = _score(m, args.clash_guard)
        results.append({"name": name, "overrides": overrides, "metrics": m, "score": s})
        print(f"  {name:<28} TM {m['tm']:.3f} | GDT {m['gdt']:.3f} | "
              f"RMSD {m['rmsd']:5.1f} | clash {m['clash']:5.2f} | "
              f"score {s:.3f} | {time.time() - t:4.0f}s")
        return m

    print("\n[TUNE] === Stage 2a: freeze thresholds + entropy cutoff ===")
    try_config("current defaults")
    try_config("heuristic (p30/p30/ent-p50)",
               logvar_threshold_theta=heur["theta_p30"],
               logvar_threshold_tau=heur["tau_p30"],
               entropy_cutoff=heur["entropy_p50"])
    try_config("tau p15", logvar_threshold_theta=heur["theta_p30"],
               logvar_threshold_tau=pct(lv_tau, 15),
               entropy_cutoff=heur["entropy_p50"])
    try_config("tau p50", logvar_threshold_theta=heur["theta_p30"],
               logvar_threshold_tau=pct(lv_tau, 50),
               entropy_cutoff=heur["entropy_p50"])
    try_config("entropy p25", logvar_threshold_theta=heur["theta_p30"],
               logvar_threshold_tau=heur["tau_p30"],
               entropy_cutoff=heur["entropy_p25"])
    try_config("entropy p75", logvar_threshold_theta=heur["theta_p30"],
               logvar_threshold_tau=heur["tau_p30"],
               entropy_cutoff=heur["entropy_p75"])
    try_config("theta freeze-all (-1.0)",
               logvar_threshold_theta=-1.0,
               logvar_threshold_tau=heur["tau_p30"],
               entropy_cutoff=heur["entropy_p50"])

    best_a = max(results, key=lambda r: r["score"])
    print(f"\n[TUNE] Stage 2a best: {best_a['name']} (score {best_a['score']:.3f})")

    print("\n[TUNE] === Stage 2b: clash weight + iterations around the best ===")
    base_overrides = best_a["overrides"]
    for cw in (5.0, 25.0):
        try_config(f"clash_weight {cw:.0f}", **{**base_overrides, "clash_weight": cw})
    try_config("steps 8", **{**base_overrides, "steps": 8})
    try_config("contact_cutoff 12", **{**base_overrides, "contact_cutoff": 12.0})

    best = max(results, key=lambda r: r["score"])
    print("\n" + "=" * 70)
    print(f"[TUNE] WINNER: {best['name']}")
    print(f"  overrides: {json.dumps(best['overrides'], indent=2)}")
    print(f"  metrics:   TM {best['metrics']['tm']:.3f} | GDT {best['metrics']['gdt']:.3f} | "
          f"RMSD {best['metrics']['rmsd']:.1f} A | clash {best['metrics']['clash']:.2f}")
    print(f"  vs current defaults: TM {results[0]['metrics']['tm']:.3f} | "
          f"clash {results[0]['metrics']['clash']:.2f}")
    print("=" * 70)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({
            "checkpoint": ckpt_path,
            "n_proteins": len(cache),
            "clash_guard": args.clash_guard,
            "heuristics": heur,
            "base_metrics": base,
            "results": results,
            "winner": best,
        }, fh, indent=2)
    print(f"[TUNE] Full results written to {args.out}")


if __name__ == "__main__":
    main()
