# Mini-SimpleFold

SOTA-aligned, C-alpha-only **Mini-SimpleFold** (SimpleFold's residue trunk +
velocity flow matching + multi-copy SO(3) training + Euler-Maruyama Langevin
SDE sampling + optional pLDDT confidence head) on **ProteinFlow** short
monomers (`max_len: 128`, configurable via YAML).

## Layout

| File | Purpose |
| --- | --- |
| `config.py` | Typed dataclass config (strict SimpleFold defaults) |
| `audit_proteinflow.py` | Phase 0 read-only data audit (sidecar-backed) |
| `audit_pools.py` | Competitive pool audit: dedup counts, cache GiB, extraction-time estimate, zero-leakage verification |
| `prepare_data.py` | One-time ProteinFlow parse -> compact sidecar (raw files untouched; `--store-max-len 512` for crop pools) |
| `data.py` | `ProteinFlowMonomerDataset` (contiguous valid-window cropping + dedup-cache ESM slicing), `ClusterBalancedSampler`, collate |
| `cache_esm.py` | Frozen ESM-2 650M Layer-33 caches: positional mini cache AND sequence-deduplicated pool caches (`--pool`) |
| `models/simplefold_dit.py` | DiT residue trunk (AdaLN-Zero, RoPE, SwiGLU, QK-norm, toggleable pair bias, joint pLDDT head, standalone `PLddtTransformer`) |
| `flow.py` | Multi-copy SO(3) batching, losses (incl. t^2-gated signed chirality), paper-aligned Langevin SDE / ODE sampler (log grid, w(t)=0 landing, per-step CoM) |
| `train.py` | Trainer (Karras EMA, sync-free hot path, val_tm-selected best.pt, `init_from` two-stage weight transfer) |
| `train_plddt.py` | Separate frozen-trunk pLDDT stage (SimpleFold Sec. 2.5: on-the-fly samples fed back at t=1, 4-layer head, trunk bit-identical) |
| `evaluate.py` | Batched K-sample probabilistic evaluation (medoid/oracle TM, aleatoric spread, optional standalone pLDDT scoring) |
| `eval_ensemble.py` | Deep-ensemble evaluation: exact SE(3)-invariant Law-of-Total-Variance (aleatoric vs epistemic), calibration, risk-coverage, helix localization |
| `bench_throughput.py` | ROCm throughput benchmark (incl. pair-bias torch.compile) |
| `tests/` | 64 pytest tests (score/SDE algebra, chirality, paper sampler, multi-copy SO(3), NaN safety, K-sample inference, two-stage, pools, ensemble LoTV, infrastructure) |

## Pipeline

```bash
# 0. dataset (once; ~6.6 GiB zip -> /mnt/d)
python scripts/download_proteinflow.py --dest /mnt/d/proteinflow_data

# 1. one-time parse into the sidecar (raw files never mutated)
python -m mini_simplefold.prepare_data --workers 8

# 2. data audit (read-only)
python -m mini_simplefold.audit_proteinflow

# 3. 32-protein mini cache (~5 MB)
python -m mini_simplefold.cache_esm --config mini_simplefold/configs/overfit_32_strict.yaml \
    --splits train --limit 32

# 4. overfit validation (strict vs pair-bias)
python -m mini_simplefold.train --config mini_simplefold/configs/overfit_32_strict.yaml
python -m mini_simplefold.train --config mini_simplefold/configs/overfit_32_pairbias.yaml

# 5. zero-retraining sampler / temperature sweep on the final EMA checkpoint
python -m mini_simplefold.evaluate --config mini_simplefold/configs/overfit_32_strict.yaml \
    --checkpoint mini_simplefold/runs/overfit_32_strict/last.pt \
    --num-samples 5 --sampler ode
python -m mini_simplefold.evaluate --config ... --sampler sde --tau 0.05

# 6. throughput benchmark
python -m mini_simplefold.bench_throughput
```

## Disk strategy (WSL C: is 95% full)

The raw dataset and any FULL ESM-2 cache live on `/mnt/d` (486 GiB free;
drvfs sequential read ~143 MB/s -- cache reads are large contiguous
per-protein blocks, overlapped by DataLoader workers). The tiny overfit
sidecar + mini cache stay on ext4 (repo). `check_disk_space` queries the
real Windows host drive backing any cache directory.
