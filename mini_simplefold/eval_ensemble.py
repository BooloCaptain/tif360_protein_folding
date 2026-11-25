"""Deep-ensemble & probabilistic uncertainty evaluation (standalone).

``python -m mini_simplefold.eval_ensemble --config <cfg> \
    --checkpoints runs/s1/best.pt runs/s2/best.pt ... \
    [--plddt-checkpoints runs/s1/plddt/plddt_best.pt ...] \
    --num-samples 16 --sampler sde --tau 0.01 [--sample-steps 200] \
    [--save-samples] [--max-proteins N] [--output-dir DIR]``

For M ensemble members x K SDE samples per protein this computes the
exact SE(3)-invariant Law-of-Total-Variance decomposition:

  Pairwise distances d_ij (invariant, no alignment needed):
      Total(d)   = E_m[ Var_k(d^{(m,k)}_ij) ]      (aleatoric)
                 + Var_m[ E_k(d^{(m,k)}_ij) ]      (epistemic),
      identical to Var_{m,k}(d) (pinned by tests to < 1e-5).

  Per-residue Kabsch-aligned coordinates (proper rotations, det=+1):
      all M*K samples are aligned to the global consensus medoid; the
      per-residue squared displacement decomposes into aleatoric RMSF
      (within-model spread around each model mean) and epistemic RMSF
      (spread of the model means around the ensemble mean).

Plus uncertainty calibration (Spearman/Pearson of Total/Aleatoric/
Epistemic and pLDDT against the true per-residue error and per-protein
1 - TM), risk-coverage tables (mean TM at 100/80/60/40/20% coverage
ranked by epistemic, aleatoric, and pLDDT), and a structural
localization breakdown (aleatoric vs. epistemic RMSF inside CA-detected
alpha-helices vs. loops/termini).

``--save-samples`` writes one npz per checkpoint (coords
[N, K, L, 3] + valid + true + ids) so re-analysis/plotting is instant
without re-running inference.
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
    calculate_tm_score, kabsch_align,
)

from .config import Config, load_config
from .data import ProteinFlowMonomerDataset, collate_fn
from .flow import per_residue_lddt, sample, zero_com
from .train import (
    _helix_labels_from_ca, _pearson, _spearman, attach_cache,
)
from .evaluate import load_model_from_checkpoint, load_plddt_module

COVERAGES = (1.0, 0.8, 0.6, 0.4, 0.2)


# ---------------------------------------------------------------------------
# Core SE(3)-invariant decompositions (numpy; unit-tested)
# ---------------------------------------------------------------------------
def lotv_pairwise(D: np.ndarray) -> Dict[str, float]:
    """D: [M, K, N, N] pairwise distances of the M*K samples.

    Returns protein-mean aleatoric / epistemic / total variance of the
    pairwise distances (Law of Total Variance, ddof = 0).
    """
    aleatic = D.var(axis=1).mean()               # E_m[ Var_k(d) ]
    epistemic = D.mean(axis=1).var(axis=0).mean()  # Var_m[ E_k(d) ]
    total = D.reshape(-1, *D.shape[2:]).var(axis=0).mean()
    return {"aleatoric_d": float(aleatic),
            "epistemic_d": float(epistemic),
            "total_d": float(total)}


def lotv_per_residue(X: np.ndarray) -> Dict[str, np.ndarray]:
    """X: [M, K, N, 3] Kabsch-aligned samples (common frame).

    Returns per-residue [N] mean-squared decompositions:
      aleatoric = E_m[ E_k ||x - mu_m||^2 ]
      epistemic = E_m[ ||mu_m - mu||^2 ]  (mu = ensemble mean)
      total     = E_m[ E_k ||x - mu||^2 ]  (identity: A + E).
    """
    mu_m = X.mean(axis=1)                                  # [M, N, 3]
    mu = mu_m.mean(axis=0)                                 # [N, 3]
    aleatic = ((X - mu_m[:, None]) ** 2).sum(-1).mean(axis=(0, 1))
    epistemic = ((mu_m - mu[None]) ** 2).sum(-1).mean(axis=0)
    total = ((X - mu[None, None]) ** 2).sum(-1).mean(axis=(0, 1))
    return {"aleatoric_msd": aleatic, "epistemic_msd": epistemic,
            "total_msd": total}


def risk_coverage(tm: np.ndarray, conf_rank: np.ndarray,
                  coverages=COVERAGES) -> List[Dict]:
    """Mean TM when retaining the top-c most confident proteins.

    tm, conf_rank: [N] per-protein arrays; HIGHER conf_rank = more
    confident (callers pass -uncertainty or +pLDDT).
    """
    order = np.argsort(-conf_rank, kind="stable")
    out = []
    for c in coverages:
        n_keep = max(1, int(np.ceil(c * len(order))))
        out.append({"coverage": c,
                    "n_proteins": int(n_keep),
                    "mean_tm": float(tm[order[:n_keep]].mean())})
    return out


# ---------------------------------------------------------------------------
# Per-protein ensemble metrics
# ---------------------------------------------------------------------------
def _pairwise_tm_matrix(samples: List[np.ndarray]) -> np.ndarray:
    n = len(samples)
    tm = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            aligned = kabsch_align(samples[j], samples[i])
            tm[i, j] = tm[j, i] = calculate_tm_score(aligned, samples[j])
    return tm


def protein_ensemble_metrics(samples_mk: List[List[np.ndarray]],
                            true: np.ndarray,
                            helix_labels: Optional[np.ndarray] = None,
                            ) -> Dict:
    """All per-protein ensemble metrics.

    samples_mk: [M][K] arrays [N, 3] (valid residues only, unaligned).
    true: [N, 3].
    """
    M, K = len(samples_mk), len(samples_mk[0])
    flat = [s for m_list in samples_mk for s in m_list]

    # Per-(m,k) TM against the true structure.
    tms = np.array([[calculate_tm_score(kabsch_align(true, s), true)
                     for s in m_list] for m_list in samples_mk])
    tm_mat = _pairwise_tm_matrix(flat)
    medoid = int(np.argmax(tm_mat.sum(axis=1)))
    consensus = flat[medoid]

    # ---- pairwise-distance LoTV (SE(3)-invariant, no alignment) ----
    D = np.stack([[np.linalg.norm(s[:, None] - s[None], axis=-1)
                   for s in m_list] for m_list in samples_mk])
    lotv_d = lotv_pairwise(D)

    # ---- per-residue LoTV in the consensus frame ----
    aligned = np.stack([[kabsch_align(consensus, s) for s in m_list]
                        for m_list in samples_mk])          # [M, K, N, 3]
    res = lotv_per_residue(aligned)
    rmsf = {k: np.sqrt(v) for k, v in res.items()}

    # ---- true per-residue error of the consensus sample ----
    import torch as _torch
    err = 1.0 - per_residue_lddt(
        _torch.as_tensor(consensus[None], dtype=_torch.float32),
        _torch.as_tensor(true[None], dtype=_torch.float32),
        _torch.ones(1, len(true), dtype=_torch.float32)).numpy()[0]

    out = {
        "tm_mean": float(tms.mean()),
        "tm_std": float(tms.std()),
        "tm_oracle_mk": float(tms.max()),
        "tm_per_model_mean": [float(tms[m].mean()) for m in range(M)],
        "n_samples": M * K,
        **lotv_d,
        "aleatoric_rmsf_mean": float(rmsf["aleatoric_msd"].mean()),
        "epistemic_rmsf_mean": float(rmsf["epistemic_msd"].mean()),
        "total_rmsf_mean": float(rmsf["total_msd"].mean()),
        # Per-residue calibration (within this protein).
        "spearman_total_vs_err": _spearman(rmsf["total_msd"], err),
        "spearman_aleatoric_vs_err": _spearman(rmsf["aleatoric_msd"], err),
        "spearman_epistemic_vs_err": _spearman(rmsf["epistemic_msd"], err),
        "pearson_total_vs_err": _pearson(rmsf["total_msd"], err),
    }

    # ---- structural localization: helix vs. non-helix ----
    if helix_labels is not None:
        helix = helix_labels == 0
        loop = ~helix
        if helix.sum() >= 4:
            out["aleatoric_rmsf_helix"] = float(
                rmsf["aleatoric_msd"][helix].mean())
            out["epistemic_rmsf_helix"] = float(
                rmsf["epistemic_msd"][helix].mean())
        if loop.sum() >= 4:
            out["aleatoric_rmsf_loop"] = float(
                rmsf["aleatoric_msd"][loop].mean())
            out["epistemic_rmsf_loop"] = float(
                rmsf["epistemic_msd"][loop].mean())

    # Per-residue arrays for the global pooled calibration + pLDDT merge.
    out["_err"] = err
    out["_total_msd"] = res["total_msd"]
    out["_aleatoric_msd"] = res["aleatoric_msd"]
    out["_epistemic_msd"] = res["epistemic_msd"]
    return out


# ---------------------------------------------------------------------------
# Main evaluation driver
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_ensemble(cfg: Config, checkpoints: List[str],
                  plddt_checkpoints: Optional[List[str]] = None,
                  num_samples: int = 16, sampler: str = "sde",
                  tau: float = 0.01, sample_steps: Optional[int] = None,
                  max_proteins: Optional[int] = None,
                  save_samples: bool = False,
                  output_dir: Optional[str] = None,
                  device: Optional[torch.device] = None) -> Dict:
    device = device or torch.device(
        cfg.device if torch.cuda.is_available() or cfg.device == "cpu"
        else "cpu")
    M = len(checkpoints)
    K = int(num_samples)
    steps = int(sample_steps if sample_steps is not None
                else cfg.flow.eval_sample_steps)
    plddt_checkpoints = plddt_checkpoints or []

    models = [load_model_from_checkpoint(cfg, c, device)
              for c in checkpoints]
    heads = [load_plddt_module(c, device) for c in plddt_checkpoints]

    ds = ProteinFlowMonomerDataset(cfg, cfg.data.eval_split)
    ds = attach_cache(ds, cfg, cfg.data.eval_split)
    if max_proteins is not None:
        ds.records = ds.records[:int(max_proteins)]

    out_dir = Path(output_dir or
                   str(Path(cfg.training.output_dir) / "eval_ensemble"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ENS] {len(ds)} proteins x M={M} members x K={K} samples, "
          f"sampler={sampler}, tau={tau:g}, steps={steps} -> {out_dir}")

    saved = [[] for _ in range(M)] if save_samples else None
    per_protein: List[Dict] = []
    t_all = time.time()
    B = 8
    for start in range(0, len(ds), B):
        idxs = list(range(start, min(start + B, len(ds))))
        items = [ds[i] for i in idxs]
        batch = collate_fn(items, cfg.data.pad_multiple)
        esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
        valid = batch["mask_1d"].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            tokens_per_model = [m.project_esm(esm_emb) for m in models]

        # [M][B, K, L, 3] Angstrom samples.
        preds = []
        seg = batch["segment_ids"].to(device)
        for m, tokens in zip(models, tokens_per_model):
            preds.append(sample(m, tokens, valid, cfg, num_samples=K,
                                sampler=sampler, tau=tau, steps=steps,
                                segment_ids=seg)
                         .float().cpu().numpy())
        if save_samples:
            for m in range(M):
                saved[m].append(preds[m])

        # Standalone pLDDT heads: per-model confidence on the model's own
        # medoid sample (its own K-sample TM matrix), averaged over heads.
        plddt_conf = None
        if heads:
            plddt_conf = []
            for m in range(min(len(heads), M)):
                head = heads[m]
                # Model m's medoid sample index per protein (cheap K x K).
                conf_batch = np.full((len(idxs), batch["esm_emb"].shape[1]),
                                     np.nan, dtype=np.float32)
                for b in range(len(idxs)):
                    L = batch["lengths"][b]
                    v = batch["mask_1d"][b, :L].numpy() > 0
                    sb = [preds[m][b, k, :L][v] for k in range(K)]
                    if K > 1:
                        tmm = _pairwise_tm_matrix(sb)
                        k_med = int(np.argmax(tmm.sum(axis=1)))
                    else:
                        k_med = 0
                    s_med = preds[m][b, k_med, :L]
                    with torch.autocast(device_type=device.type,
                                        enabled=False):
                        x = zero_com(torch.as_tensor(
                            s_med[None], device=device).float()
                            / cfg.data.coord_scale,
                            valid[b:b + 1, :L].to(device))
                        t1 = torch.ones(1, device=device)
                        lat = models[m](tokens_per_model[m][b: b + 1, :L],
                                        x, t1,
                                        valid[b:b + 1, :L].to(device)
                                        )["latents"]
                        logits = head(lat, valid[b:b + 1, :L].to(device))
                        probs = torch.softmax(logits.float(), -1)
                        nb = probs.shape[-1]
                        conf = (probs * torch.arange(
                            nb, device=device)[None, None]).sum(-1) / nb
                    conf_batch[b, :L] = conf.cpu().numpy()[0]
                plddt_conf.append(conf_batch)
            plddt_conf = np.nanmean(np.stack(plddt_conf), axis=0)

        for b in range(len(idxs)):
            L = batch["lengths"][b]
            v = batch["mask_1d"][b, :L].numpy() > 0
            true_full = batch["coords"][b, :L].numpy()
            true = true_full[v]
            samples_mk = [[preds[m][b, k, :L][v] for k in range(K)]
                          for m in range(M)]
            if any(len(s) < 4 for s in samples_mk[0]):
                continue
            helix = _helix_labels_from_ca(true_full, v)
            met = protein_ensemble_metrics(samples_mk, true, helix)
            met["id"] = ds.records[start + b]["file"]
            met["chain"] = ds.records[start + b]["chain"]
            met["length"] = int(v.sum())
            if plddt_conf is not None:
                conf = plddt_conf[b, :L][v]
                met["plddt_mean"] = float(np.nanmean(conf))
                met["plddt_spearman_vs_err"] = _spearman(
                    conf, met["_err"])
                met["plddt_pearson_vs_err"] = _pearson(conf, met["_err"])
                met["_plddt"] = conf
            per_protein.append(met)
        print(f"[ENS] {min(start + B, len(ds))}/{len(ds)} proteins "
              f"({time.time() - t_all:.0f}s)")

    if save_samples:
        for m in range(M):
            coords = np.concatenate(saved[m], axis=0)      # [N, K, L, 3]
            np.savez_compressed(
                out_dir / f"samples_member{m}.npz",
                coords=coords.astype(np.float32),
                checkpoint=checkpoints[m])
        # Shared per-protein bookkeeping (ids/valid/true) once.
        np.savez_compressed(
            out_dir / "samples_meta.npz",
            ids=np.array([p["id"] for p in per_protein]),
            chains=np.array([p["chain"] for p in per_protein]),
            lengths=np.array([p["length"] for p in per_protein]))
        print(f"[ENS] saved per-member sample npz files to {out_dir}")

    # ------------------ global aggregation ------------------
    def _col(key):
        return np.array([p[key] for p in per_protein], dtype=float)

    tm = _col("tm_mean")
    summary = {
        "n_proteins": len(per_protein),
        "n_members": M, "n_samples_per_member": K,
        "sampler": sampler, "tau": tau, "steps": steps,
        "tm_mean": float(tm.mean()),
        "tm_oracle_mk_mean": float(_col("tm_oracle_mk").mean()),
        "aleatoric_d_mean": float(np.nanmean(_col("aleatoric_d"))),
        "epistemic_d_mean": float(np.nanmean(_col("epistemic_d"))),
        "total_d_mean": float(np.nanmean(_col("total_d"))),
        "aleatoric_rmsf_mean": float(np.nanmean(_col("aleatoric_rmsf_mean"))),
        "epistemic_rmsf_mean": float(np.nanmean(_col("epistemic_rmsf_mean"))),
        "total_rmsf_mean": float(np.nanmean(_col("total_rmsf_mean"))),
    }

    # Pooled per-residue calibration (all residues of all proteins).
    if per_protein:
        err_pool = np.concatenate([p["_err"] for p in per_protein])
        tot_pool = np.concatenate([p["_total_msd"] for p in per_protein])
        ale_pool = np.concatenate([p["_aleatoric_msd"] for p in per_protein])
        epi_pool = np.concatenate([p["_epistemic_msd"] for p in per_protein])
        summary["pooled_spearman_total_vs_err"] = _spearman(tot_pool, err_pool)
        summary["pooled_spearman_aleatoric_vs_err"] = _spearman(ale_pool,
                                                                err_pool)
        summary["pooled_spearman_epistemic_vs_err"] = _spearman(epi_pool,
                                                                 err_pool)
        summary["pooled_pearson_total_vs_err"] = _pearson(tot_pool, err_pool)
        # Per-protein uncertainty vs (1 - TM).
        summary["spearman_total_vs_1mtm"] = _spearman(
            _col("total_rmsf_mean"), 1.0 - tm)
        summary["spearman_epistemic_vs_1mtm"] = _spearman(
            _col("epistemic_rmsf_mean"), 1.0 - tm)
        summary["spearman_aleatoric_vs_1mtm"] = _spearman(
            _col("aleatoric_rmsf_mean"), 1.0 - tm)

    # Risk-coverage tables.
    summary["risk_coverage_epistemic"] = risk_coverage(
        tm, -_col("epistemic_rmsf_mean"))
    summary["risk_coverage_aleatoric"] = risk_coverage(
        tm, -_col("aleatoric_rmsf_mean"))
    if "plddt_mean" in per_protein[0]:
        summary["risk_coverage_plddt"] = risk_coverage(tm, _col("plddt_mean"))
        summary["plddt_spearman_vs_1mtm"] = _spearman(
            _col("plddt_mean"), 1.0 - tm)
        summary["plddt_pooled_spearman_vs_err"] = _spearman(
            np.concatenate([p["_plddt"] for p in per_protein]),
            err_pool)

    # Helix localization (proteins that have both classes).
    for key in ("aleatoric_rmsf_helix", "aleatoric_rmsf_loop",
                "epistemic_rmsf_helix", "epistemic_rmsf_loop"):
        vals = _col(key)
        ok = np.isfinite(vals)
        if ok.any():
            summary[f"{key}_mean"] = float(vals[ok].mean())

    # Strip private per-residue arrays from the per-protein dump.
    for p in per_protein:
        for k in [k for k in p if k.startswith("_")]:
            p.pop(k)

    print("[ENS] summary:")
    for k in sorted(summary):
        v = summary[k]
        if isinstance(v, float):
            print(f"    {k:36s} {v:.4f}")
    with open(out_dir / "ensemble_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(out_dir / "per_protein.json", "w") as fh:
        json.dump(per_protein, fh, indent=2)
    print(f"[ENS] saved {out_dir/'ensemble_summary.json'} + per_protein.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoints", type=str, nargs="+", required=True)
    parser.add_argument("--plddt-checkpoints", type=str, nargs="*",
                        default=None)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--sampler", type=str, default="sde",
                        choices=["sde", "ode"])
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument("--max-proteins", type=int, default=None)
    parser.add_argument("--save-samples", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    eval_ensemble(cfg, checkpoints=args.checkpoints,
                  plddt_checkpoints=args.plddt_checkpoints,
                  num_samples=args.num_samples, sampler=args.sampler,
                  tau=args.tau, sample_steps=args.sample_steps,
                  max_proteins=args.max_proteins,
                  save_samples=args.save_samples,
                  output_dir=args.output_dir)


if __name__ == "__main__":
    main()
