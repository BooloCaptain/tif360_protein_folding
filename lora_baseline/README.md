# LoRA-ESM2 Baseline

Clean, self-contained single-sequence coarse-grained (Cα) protein structure
prediction baseline: **LoRA adaptation on the last N layers of ESM-2 (650M)**
replacing the legacy 6-layer 1D Transformer trunk and Spatial Attention Pooler.
Data pipeline, losses, NeRF reconstruction, L-BFGS refinement, and evaluation
protocol are kept strictly aligned with the legacy benchmark for direct
comparability.

## Layout

```
lora_baseline/
  configs/default.yaml     # single source of truth for all hyperparameters
  config.py                # typed dataclass config + YAML loader
  data/                    # SidechainNet dataset, token-budget sampler, targets
  models/                  # ESM-2+LoRA backbone, Gaussian head, distogram head, NeRF
  losses/                  # Gaussian NLL (+compass), distogram CE, windowed dRMSD
  refinement/              # confidence-masked L-BFGS torsion refinement
  evaluation/              # Kabsch/TM/GDT/SS-dRMSD/clash + stratified runner
  train.py  evaluate.py    # CLI entry points
  tests/                   # freezing/gradient, NeRF sanity, end-to-end smoke
```

## Usage

```bash
# Train (CASP12 30% thinning; ~20k tokens/step via 8 x 2500-token micro-batches)
python -m lora_baseline.train --config lora_baseline/configs/default.yaml

# Evaluate on the CASP12 test split (N=984 convention: max_len 1024, no subset)
python -m lora_baseline.evaluate --config lora_baseline/configs/default.yaml

# Quick smoke evaluation on 20 proteins
python -m lora_baseline.evaluate --subset 20

# Tests (loads cached ESM-2 650M once per session)
python -m pytest lora_baseline/tests -x -q

# Extract the frozen-trunk cache (train + validation pool; ~13.0 GiB for train, ~4-7 min)
python -m lora_baseline.cache_embeddings --config lora_baseline/configs/default.yaml
```

## Frozen-trunk embedding cache (optional)

`cache.enabled: true` skips the frozen trunk (layers 0–26) at train/val time:
the trunk output for each FULL sequence is precomputed once
(`lora_baseline.cache_embeddings`) and stored as bf16 memmap rows
(`{split}.bin` + `{split}.meta.json` under `cache.dir`). Training slices
`[BOS, crop, EOS]` windows out of the cached full-length rows and runs only
the LoRA tail live. Measured on the default 2500-token microbatches:
**1.52x** train throughput with gradient checkpointing on (1.65x with it
off, peak ~8.8 GiB -- fits 16 GB), and **2.12x** on validation-style long
chains. The trunk is only ~35% of a live train microbatch because the
grad-carrying, attention-retaining tail layers cost far more per pass than
the no-grad trunk layers.

Semantics (important):

* Cached training feeds the LoRA tail trunk features computed on the FULL
  sequence; live training computes them on the crop only. Checkpoints record
  a `cache_mode` flag and **cannot be resumed across modes** (train.py
  raises). Evaluation (`evaluate.py`) always runs live.
* Cached mode drops train proteins longer than `cache.max_len` (159 of
  24,789 = 0.64%); the count is logged loudly at startup.
* The cached trunk rows are one deterministic bf16 realization: under bf16
  autocast, results depend slightly on tensor shape/padding (fp32 is exactly
  invariant). Live training has the same batch-to-batch variation, and the
  measured downstream effect on losses is ~2e-5 relative -- negligible.
* The disk-space pre-check queries the REAL backing store: under WSL that is
  the Windows host drive (`/mnt/c`), not the virtual ext4 `df`. Note the
  WSL VHDX never auto-shrinks after the cache is deleted.
* `train-eval` / `test` are never cached (the extraction CLI refuses).

## Architecture

1. **Backbone**: frozen ESM-2 650M (`fair-esm`), LoRA (rank 8, α 16) on the
   attention `q/k/v/out_proj` of the last 6 layers (27–32, 0-indexed). The ESM
   forward runs *with* gradients enabled; only LoRA adapters and heads train.
   fair-esm computes attention eagerly, so the extracted attention maps
   (last 6 layers × 20 heads = 120 channels) are differentiable and the
   distogram loss backpropagates into the adapters.
2. **1D track**: final-layer reps → LayerNorm+MLP Gaussian geometry head →
   `[B, L, 8]` = (μ_θ unit vec, log σ²_θ, μ_τ unit vec, log σ²_τ, μ_d, log σ²_d)
   → differentiable NeRF → `[B, L, 3]` Cα coordinates.
3. **2D track**: reps → `h_left/h_right` (d_pair=128) →
   `z_ij = h_i^L + h_j^R + (h_i^L ⊙ h_j^R)/√d_pair`, **+** LayerNorm(Linear(attn))
   **+** clamped (±32) relative position embeddings → GELU MLP distogram head,
   64 bins over 2–22 Å, symmetrized logits.
4. **Loss**: `0.1·(NLL + 0.1·compass) + 0.66·distoCE + 1.0·windowed-dRMSD`
   (NeRF + 3D loss in fp32; rest under bf16 autocast). The distogram CE is
   a seq-weighted mean in nats; contacts are not upweighted by default
   (see `loss.disto_contact_weight`).
5. **Refinement (inference)**: L-BFGS on (μ_θ, μ_τ) with confidence-masked
   freezing (log σ²_θ < −1, log σ²_τ < −2), distogram-attraction (d < 16 Å,
   entropy < 4) + softened steric penalty (3.8 Å, |i−j| > 2, weight 10).

## Overfitting tracking & best-model checkpointing

Every `training.valid_interval` steps (default 500), the training loop runs
**one** validation pass over `data.val_split` — a single SidechainNet split
(e.g. `valid-10`) or a list of splits combined into one pool (default
`[valid-10, ..., valid-50]`, ~155 held-out proteins). The same pool is printed
and drives best-model selection, so the logged metric and the checkpoint
criterion always agree:

* Console: `[VALID valid-10+...+valid-50] Step ... | NLL ... | Disto ... | 3D ... | total ... | NEW BEST`
* `lora_baseline/outputs/validation_metrics.csv` — one row per pass
  (`step, val_nll, val_disto, val_3d_local, val_total, best_total, is_best`).
* `lora_baseline/checkpoints/lora_esm2_best.pt` — trainable weights saved
  atomically whenever `training.best_metric` (default `val_total`) improves
  on that pool (winning value stored inside; recovered on resume).

Validation proteins are never cropped and length-filtered to
`data.val_max_len`. Use a single small split (`val_split: valid-10`) if you
prefer a pure low-homology OOD gauge; the multi-split default keeps
best-model selection low-noise.

**Sampler note:** micro-batches are length-packed for padding efficiency and
then *shuffled* before yielding. Yielding them in sorted order (the original
bug) produced periodic ~1.4M-token sawtooth waves in tokens/step and distogram
loss, because each megabatch streamed longest-to-shortest and the distogram
loss upweights long-range pairs.

Compare train vs. validation curves in `outputs/training_metrics.csv` and
`outputs/validation_metrics.csv` to spot divergence; evaluate the best model
with `python -m lora_baseline.evaluate --checkpoint lora_baseline/checkpoints/lora_esm2_best.pt`.

## Refinement hyperparameters (tuned)

Tuned on the best checkpoint over 24 length-stratified held-out validation
proteins via `python -m lora_baseline.tune_refinement` (results in
`outputs/analysis/refinement_tuning.json`). Findings:

* **Absolute thresholds hold up; percentile-derived heuristics fail.**
  Freezing only the most confident 30% of angles or restricting attraction
  to the low-entropy tail of the distogram starves L-BFGS and sharply reduces
  TM (0.19 -> 0.07). The distogram attraction is the main refinement gain
  even when the distogram is noisy.
* **`clash_weight: 25`** beats 10 on both TM and clash severity (TM 0.197 vs
  0.194, clash 0.27 vs 0.32). `contact_cutoff: 12` hurts; `steps: 8` is
  marginal at twice the cost.
* Re-run the tuner after any retrain: the confidence distributions (logvar
  percentiles, distogram entropy) shift with training length and architecture
  changes.

## Notes for 16 GB GPUs

* Checkpoints store **only trainable weights** (LoRA + heads, ~50 MB).
* **AMP = bf16 only** (never fp16): bf16 shares fp32's exponent range, so the
  `exp(-logvar)` variance terms cannot overflow the way they can in fp16.
  The RX 9070 XT / ROCm stack supports bf16 cleanly.
* **fp32 islands under autocast** (verified by `test_amp_fp32_islands`):
  1. the geometry head disables autocast *before* unit-vector normalization
     and softplus, so `pred_1d` always leaves the head in fp32;
  2. the Gaussian NLL, distogram CE (0.31 A bin boundaries), differentiable
     NeRF, and sliding-window dRMSD all run inside an `enabled=False` block;
  3. `build_ca_coords_nerf` additionally guards itself with an internal
     `autocast(enabled=False)` — `torch.matmul` is an autocast-downcast op,
     so caller-side `.float()` alone cannot protect the prefix-scan products;
  4. `training.amp: false` genuinely disables AMP everywhere (train,
     validation, evaluation, diagnostics).
  bf16 is therefore confined to the ESM-2 trunk matmuls and the head MLPs.
* **Validation weighting:** `run_validation` weights each batch by its protein
  count, so token-budgeted batches (2-protein long chains vs 35-protein short
  chains) contribute per-protein, not per-batch.
* **No orphaned parameters:** the backbone applies no extra LayerNorm after
  ESM-2's `emb_layer_norm_after` (a trainable one there would be excluded
  from the optimizer and stack a third consecutive LayerNorm on the 1D track).
* **Gradient checkpointing** covers all LoRA-adapted layers including the
  first one (its input has `requires_grad=False`, which `use_reentrant=False`
  handles).
* `model.gradient_checkpointing: true` activates checkpointing on the
  LoRA-adapted ESM layers if memory is tight.
* fair-esm returns attention maps for all 33 layers (~0.6 GB at 2500 tokens);
  only the last 6 are consumed.

## Verified legacy conventions (audit)

* fair-esm 2.0.0; ESM-2 token mapping (A=5…X=24, pad=1); CA at atom index 1.
* `ca_to_internal_targets` dead-zone backfill; cascading NeRF mask (gap →
  itself + 3 following residues invalid).
* NLL logvar clamp ±4; compass λ_mse = 0.1; distogram CE: label smoothing 0.05,
  seq-sep weight `1+4·clamp(sep/100)`, i==j diagonal excluded, per-protein
  seq-weighted mean; contact upweight via `disto_contact_weight` (1.0 =
  calibrated probabilities). Windowed dRMSD supervises only unbroken pairs
  (no masked residue between endpoints). The dataset masks residues with
  non-finite coords or CA-CA bonds outside [2, 4.5] A, so no corrupt target
  is ever supervised.
* Metrics: Kabsch, TM (`d0=1.24·∛(L−15)−1.8`), GDT-TS (1/2/4/8 Å), contiguous
  SS dRMSD (blocks ≥4), clash severity (3.8 Å, |i−j|≥3, per-residue).
* Fixed legacy bugs: no silent split fallback to `train`; explicit split
  validation; the 2D track now **adds** projected attention maps to the
  outer-product pair features instead of replacing them.

## Benchmark-subset audit finding (important)

The legacy README table reports "CASP12 test split, N=984" — but the actual
SidechainNet CASP12-30 `test` split contains only **39 proteins**. The legacy
per-protein CSV contains **24,635 rows**, matching the **train-eval** split
(24,789 → 24,635 after the ≤1024 length filter), reached via the legacy
`split: casp12` config value that silently fell back to train. The N=984
stratification (Short 603 / Medium 335 / Long 46) corresponds to a seed-42
sklearn-stratified subset of that data.

To reproduce each convention with this baseline:

```yaml
# True CASP12 test split (matches legacy src/infer.py code path):
data:
  eval_split: test
  eval_subset_size: null

# The README-table convention (stratified 984 of length-filtered train-eval):
data:
  eval_split: train-eval
  eval_subset_size: 984
```

Both use identical filtering (length ≤ 1024, ≥15 valid residues) and identical
length buckets (Short <200, Medium 200–499, Long ≥500).

## Behavioral note: geometry head initialization

The Gaussian head's output layer keeps the legacy physical-prior bias
(θ,τ unit vectors, d=3.77 Å, logvar 0) but initializes weights with 1e-3
noise instead of exact zeros. The legacy model routed gradients around its
zero-initialized output layer via the SpatialAttentionPooler (removed here);
with exact zeros, no geometry/3D gradient would reach the backbone at step 0.
The tiny noise preserves the physical-prior start while letting all three
losses train the LoRA adapters immediately.
