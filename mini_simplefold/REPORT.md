x_t [B, L, 3] (fp32)                    esm_tokens [B, L, d] (projected once per protein)
     │                                       │
     ├──► GlobalAnchorSO3Encoder ────────────┼──► inv_tokens [B, L, d]  (and anchor_unit[:, 0])
     ├──► Chiral1DEncoder ───────────────────┼──► chiral_1d  [B, L, d]
     │                                       ▼
     │                                 tokens = esm_tokens + inv_tokens + chiral_1d   [B, L, d]
     │                                       │
     └──► PairBiasEncoder ◄── anchor_unit[:, 0]
               │                             │
               ▼                             ▼
      attn_bias [B, H, L, L] ──────► ┌───────────────────────────┐
      (computed ONCE, shared         │  DiTBlock × 8 (or × 12)   │ ◄── t_emb (AdaLN-Zero)
       across all layers)            │  • QK-Norm + 1D RoPE      │ ◄── cos, sin (1D RoPE)
                                     │  • SDPA + attn_bias       │
                                     │  • SwiGLU FFN             │
                                     └───────────────────────────┘
                                             │
                                             ▼
                                     AdaLN-out → latents h [B, L, d]  (strictly SO(3)-invariant)
                                             │
                                             ▼
                                     SO3VelocityHead(h, x_t)  (fp32)
                                             │
                                             ▼
                                     velocity v_θ [B, L, 3]   (strictly SO(3)-equivariant, zero-CoM)


# Mini-SimpleFold — Build, Overfit Validation & Tuning Report

**Status: COMPLETE — stopped before full-dataset ESM-2 caching / full-scale training, per guardrails.**
Date: 2026-11-24 · Box: RX 9070 XT 16 GB, ROCm/WSL, `graphrnn_env` (torch 2.15.0+rocm10.0).

---

## 1. ProteinFlow acquisition & data audit (Phase 0)

**Install (clean, no ROCm breakage).** `proteinflow` 2.8.0 was not present; its pins
(`numpy<1.25`, `Biopython==1.79`, `networkx==2.8.8`, `biotite==0.35.0`, `awscli`)
would downgrade the ROCm stack. Installed via the universal wheel with
`pip install --no-deps` + selective deps (`boto3==1.43.117` matching the
aiobotocore pin, `rdkit` — imported at package import, `editdistance`,
`biopandas`, `p-tqdm`, `biotite`, `beautifulsoup4`, `pypdb`, `rcsbsearch`).
Runtime verified against numpy 2.2.6 / biopython 1.87 / biotite 2.0 / networkx 3.6
(the pins are metadata-only). The packaged CLI shells out to the `aws` CLI
(deliberately NOT installed — botocore pin conflict), so
`scripts/download_proteinflow.py` replicates the S3 fetch with plain boto3.

**Dataset.** `20230102_stable`: one 6.64 GiB zip → `/mnt/d/proteinflow_data`
(146,846 biounit `ProteinEntry` pickles; CA = `crd_bb[:, 2]`).
Splits: **train 133,984 / valid 6,799 / test 6,063**.

**Disk strategy (C: is 95% full; D: had 486 GiB free).** Raw dataset + any future
full ESM-2 cache live on `/mnt/d`. Measured drvfs: 143 MB/s sequential,
0.19 ms random-4k. Cache reads are large contiguous per-protein blocks
(~100–300 KB) overlapped by 2 prefetching DataLoader workers → not a
bottleneck at the measured 187.8k tok/s training rate. Tiny sidecar +
mini caches stay on ext4 (repo). `check_disk_space` queries the real
Windows host drive backing any cache directory (WSL-aware).

**Audit** (`mini_simplefold/audit_proteinflow.py`, sidecar-backed, raw files
never mutated; `classes.pickle` covers ONLY the 977 test clusters, so the
monomer criterion is structural: `n_chains_biounit == 1` — verified: 100% of
`single_chains` clusters are 1-chain biounits). min_len 30, missing ≤ 0.10,
finite CA:

| split | mono @100 | mono @128 (unbroken) | mono @160 | mono @200 | complex @128 | clusters @128 |
|---|---|---|---|---|---|---|
| train | 2,486 | **6,754 (2,829)** | 12,962 | 18,741 | 20,675 | 1,695 |
| valid | 83 | **174 (42)** | 303 | 1,282 | 1,666 | 80 |
| test | 122 | **344 (155)** | 528 | 1,118 | 1,113 | 80 |

Trainable pool @ `max_len=128`: **6,754 true single-chain monomers**
(len p25/p50/p75 = 91/108/123). Metadata per entry: cluster id, class
(test only), biounit chain count, sequence, missing mask. **Resolution /
experimental method / B-factors are NOT stored** in the stable pickle release
(X-ray/EM only, resolution ≤ 3.5 Å filtered upstream at generation).

---

## 2. Verification suite & parameter counts (Phase 2)

**36 pytest tests pass** (`mini_simplefold/tests/`):
score/SDE drift identity (<1e-5 vs the uncancelled ½·w·s form on
t ∈ [0.05, 0.95]), zero-CoM preservation, exact oracle-ODE convergence,
grid density; multi-copy SO(3) (det=+1, per-copy independence, bit-identical
ESM tokens across copies, interpolant consistency, Kabsch-OT ablation
mechanism); architecture toggles under bf16 + fp32 loss island (zero NaN/Inf,
gradient cascade opens ≤ 4 steps, pLDDT loss leaks zero gradient into the
trunk, padded rows exactly zero); batched K=4 sampling + aleatoric metrics;
cosine schedule, full EMA resume round-trip, deterministic validation RNG,
sync-free step under `set_sync_debug_mode("error")`, cache round-trip +
checksum guard.

**Trainable parameters** (d_model 384, 8 layers, 12 heads):

| config | params |
|---|---|
| strict (`use_pair_bias: false`) + pLDDT head | **24.335 M** |
| strict, no pLDDT head | 22.538 M |
| pair-bias + pLDDT head | 24.340 M (+5.1k — the RBF→bias MLP is tiny; the cost is THROUGHPUT, not params) |

---

## 3. 32-protein overfit validation & SDE τ sweep (Phase 3)

Setup per spec: full SO(3) augmentation ON, `ema_decay 0.99` + Karras warmup,
`min_lr_ratio 1.0`, 3000 steps, val every 500, `B_p=8, B_c=8` (64 trajectories/
step), length-stratified 32-protein mini cache (seed 42). Timestep schedule
aligned to the **actual paper values** (the spec's `mu=0.0` was a
mis-transcription; SimpleFold uses `p(t) = 0.98·LN(0.8, 1.7) + 0.02·U`):
`t_unif_mix 0.02, t_logit_mu 0.8, t_logit_sigma 1.7`.

### val_tm progression (SDE τ=0.01, single sample)

| step | strict | pair-bias | pair-bias bond err (Å) | pair-bias chir% |
|---|---|---|---|---|
| 500 | 0.107 | 0.558 | 0.249 | 48.1 |
| 1000 | 0.109 | 0.503 | 0.157 | 29.6 |
| 1500 | 0.108 | 0.570 | 0.125 | 44.4 |
| 2000 | 0.106 | 0.552 | 0.107 | 29.6 |
| 2500 | 0.108 | 0.547 | 0.089 | 37.0 |
| 3000 | **0.107** | **0.596** | 0.091 | 44.4 |

### Zero-retraining sampler & temperature sweep (final step-3000 EMA, K=5)

**Strict (`use_pair_bias: false`)** — fails at every τ:

| sampler | tm_mean | medoid | oracle | bond (Å) | clash | chir% | RMSF | σ̄_d |
|---|---|---|---|---|---|---|---|---|
| ode | 0.107 | 0.108 | 0.122 | 13.73 | 0.41 | 52.9 | 11.0 | 4.54 |
| sde τ=0.01 | 0.109 | 0.105 | 0.124 | 13.26 | 0.43 | 56.2 | 10.8 | 4.52 |
| sde τ=0.05 | 0.110 | 0.109 | 0.125 | 13.27 | 0.41 | 56.4 | 10.9 | 4.52 |
| sde τ=0.1 | 0.109 | 0.111 | 0.126 | 13.23 | 0.40 | 41.3 | 10.9 | 4.52 |
| sde τ=0.5 | 0.111 | 0.113 | 0.127 | 13.58 | 0.42 | 51.5 | 11.0 | 4.52 |
| sde τ=1.0 | 0.110 | 0.110 | 0.125 | 13.33 | 0.41 | 46.2 | 11.0 | 4.52 |

**Pair-bias (`use_pair_bias: true`)**:

| sampler | tm_mean | medoid | oracle | GDT | RMSD | bond (Å) | clash | chir% | RMSF | σ̄_d | pLDDT ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ode | 0.624 | 0.648 | **0.964** | 0.638 | 4.85 | 0.111 | 0.000 | 59.3 | 3.68 | 0.28 | 0.121 |
| sde τ=0.01 | 0.600 | 0.618 | 0.941 | 0.597 | 5.37 | 0.069 | 0.000 | 48.1 | 3.77 | 0.08 | 0.022 |
| sde τ=0.05 | 0.635 | 0.620 | 0.969 | 0.598 | 5.43 | 0.088 | 0.000 | 44.4 | 3.99 | 0.09 | 0.006 |
| sde τ=0.1 | 0.649 | 0.684 | 0.972 | 0.660 | 4.57 | 0.093 | 0.000 | 55.6 | 3.80 | 0.10 | 0.079 |
| sde τ=0.5 | 0.654 | 0.657 | 0.990 | 0.639 | 4.88 | 0.114 | 0.000 | 55.6 | 3.90 | 0.19 | 0.083 |
| sde τ=1.0 | **0.660** | **0.696** | 0.987 | 0.678 | 4.57 | 0.145 | 0.000 | 51.9 | 3.99 | 0.29 | 0.127 |

### Success-gate assessment (with full SO(3) ON)

| gate | strict | pair-bias | verdict |
|---|---|---|---|
| val_tm ≥ 0.70 (SDE τ=0.01/0.05) | 0.11 ✗ | 0.60–0.64 ✗ (medoid 0.62–0.68; still climbing at 3000; oracle-of-5 = 0.94–0.99) | **not met at 3000 steps** |
| bond_err ≤ 0.15 Å | 13.3 ✗ | **0.07–0.15 ✓** | pair-bias passes |
| chirality R% ≥ 85% | ~50% ✗ | ~44–59% ✗ | **not met** (chirality-blind losses) |

### Root-cause diagnosis (full evidence chain, scripts/diag_*.py)

1. **Sampler math is provably correct.** On an exact closed-form
   rotated-mixture conditional-mean field, the Euler–Maruyama SDE/ODE samples
   the bimodal p₁ exactly (frac⁺ 0.5, |x|→a, zero within-mode variance) at
   every τ; the (1−t)-cancelled drift matches ½·w(t)·s to <1e-5; the
   oracle-velocity ODE converges exactly.
2. **Pipeline end-to-end correct**: with rotation OFF, a 1-protein overfit
   memorizes (velocity loss → 0.015) and ODE-samples **TM 0.879**.
3. **The bottleneck is the rotation-commitment gate.** With per-copy random
   SO(3), the conditional-mean velocity is a sharp gate (width ~(1−t)²/t).
   The 24 M strict 1D trunk does not learn it in ≤3000 steps: trajectories
   over-shrink (‖x‖ 0.64 vs 0.92 expected at t=0.91) into a blob
   (bond err 13 Å). Velocity MSE plateaus at the irreducible floor (~1.1
   per-coord; ε is fundamentally unrecoverable at high t), so the MSE gives
   weak pressure toward the sharp solution.
4. **Knobs ruled out** (single-protein controlled tests): `lambda_lddt 5`,
   `t_logit_sigma 0.5`, `self_cond 0.5`, uniform-t, paper-t — none fix strict.
5. **Pair-bias fixes it**: rotation-INVARIANT pairwise-distance features make
   the alignment easy (1-protein: TM 0.96–0.98 ODE / 0.80 SDE). The paper's
   strict model works only at 100 M–3 B params on 2–8.7 M structures
   ("rely on the capacity of the model to directly learn such symmetries") —
   24 M/3000-steps/32-proteins is below that capacity threshold.
6. **Chirality ~50%** is the known coordinate-space mirror ambiguity
   (velocity MSE and LDDT are both distance-based = chirality-blind; same
   signature as flow_folding's coord_flow at 42%). The spec's
   `lambda_geom: 0.0` (strict SimpleFold) provides no angle supervision;
   flow_folding's theta-gauge fix does not apply to the Cα-velocity
   parameterization.
7. **pLDDT Spearman ≈ 0**: expected — the paper trains pLDDT as a SEPARATE
   frozen-trunk stage on 200-step τ=0.3 samples; our joint short-run head has
   barely separated. The decoupling itself is verified (zero trunk gradient).

**Recommendation for full-scale**: use `use_pair_bias: true` (or a hybrid:
pair-bias early, strict late), expect the strict trunk to need either
≥100 M params or a curriculum (rotation-OFF → ON); add a chirality-aware
term (e.g., `lambda_geom > 0` with a signed-volume penalty, or the
`t_squared` LDDT gate) if handedness matters.

---

## 4. Throughput & scaling projection (Phase 4, RX 9070 XT 16 GB, L=128)

Steady-state training (25-step median, full 384×8 model, bf16):

| (B_p, B_c) | strict tok/s | ms/step | peak VRAM | util* | pair-bias tok/s | pair-bias VRAM |
|---|---|---|---|---|---|---|
| (8, 8) | 151.6k | 54.0 | 2.2 GiB | 0.79 | 42.0k | 7.0 GiB |
| (16, 8) | **187.8k** | 87.2 | 3.9 GiB | 0.88 | 45.1k | 6.2 GiB |
| (16, 16) | 184.2k | 177.9 | 7.2 GiB | 0.96 | 33.5k | 11.8 GiB |
| (32, 8) | 182.7k | 179.4 | 7.2 GiB | 0.97 | 35.9k | 11.8 GiB |

*GPU-floor/wall estimate (verified method on this ROCm/WSL box; HIP events and
external monitors are unreliable here). All configs stay ≤ 11.8 GiB — safely
below the ~11.4 GiB usable VRAM with no GTT spill.

- **torch.compile: WORKS on this ROCm stack** — 88.4 → 65.2 ms (1.35×);
  no Triton failures.
- **Batched eval**: K=1 → 45.6 ms, K=16 → 10.4 ms per protein-sample
  (batching amortizes 4.4×).
- hipBLASLt `bgemm` fallback warnings are benign (falls back to cuBLAS).

**Projected wall-clock on the full 6,754-monomer set** (best strict split
(16,8), 87.2 ms/step; pair-bias 363 ms/step; compile 1.35× where noted):

| run | strict eager | strict compiled | pair-bias eager |
|---|---|---|---|
| 50k steps | 1.21 h | 0.90 h | 5.04 h |
| 100k steps | 2.42 h | 1.79 h | 10.08 h |
| 3-member ensemble (100k) | 7.3 h | 5.4 h | 30.2 h |
| 5-member ensemble (100k) | 12.1 h | 9.0 h | 50.4 h |

(One epoch = 6,754 proteins ≈ 729k residue-tokens ≈ 4 s at 187.8k tok/s;
50k steps × 16,384 tokens/step ≈ 1.1k epochs — heavily overfitting the
6.7k-protein set is expected; consider the full 27.4k chain pool or earlier
stopping for real runs.)

---

## 5. Deliverables

- `mini_simplefold/` — config, prepare_data, audit_proteinflow, data, cache_esm,
  models/simplefold_dit, flow, train, evaluate, bench_throughput + configs +
  36 passing tests.
- `scripts/download_proteinflow.py`, `scripts/run_tau_sweep.sh`,
  diagnostic scripts (`diag_single_protein.py`, `diag_knob_grid.py`).
- Parsed sidecar (`mini_simplefold/parsed/`, 273 MB), 32-protein mini cache
  (~8 MB), run dirs with CSV logs + checkpoints + per-sweep
  `summary.json`/`per_protein.json`.
- Logs: `logs/pf_*.log`, `logs/overfit_32_*.log`, `logs/tau_sweep.log`,
  `logs/bench_throughput.log`.

**Stopped here per guardrails** — no full-dataset ESM-2 cache extraction, no
full-scale training.

---

# Phase 5 (2026-11-24, evening): Chirality & SDE Alignment, Two-Stage Regimes, Frozen-Trunk pLDDT, Ensemble Uncertainty

**Status: COMPLETE — code + tests + re-verification + audit done; stopped at the
launch sign-off checkpoint (no `/mnt/d` pool caching, no Stage-1/2 training).**

## 5.0 What changed (all inside `mini_simplefold/`; `lora_baseline/` + `flow_folding/` untouched)

1. **Signed chirality loss** (`flow.py`, fp32 island): $c_i = (\hat u_i \times \hat u_{i+1})\cdot \hat u_{i+2}$ on the differentiable 1-step estimate, masked to same-segment valid 4-tuples, weighted `lambda_chiral · t²` (default 2.0, `0.0` disables). Strictly odd under reflection; proper SO(3) copies preserve it exactly; logged as `loss_chiral`.
2. **QK-normalization** (`models/simplefold_dit.py`): RMSNorm on Q/K per head before RoPE (`model.use_qk_norm`, SimpleFold §2.3).
3. **Paper-aligned sampler** (Appendix C.3): log time grid ($u = 1-t$ geometric from $1-t_\varepsilon$ to $t_\varepsilon$, final node pinned to 1; densest near $t=1$), `sde_eta 0.01` (was 0.05), **w(t)=0 for t ≥ 0.99** (deterministic Euler landing), zero-CoM re-centering after **every** step, separate `val_sample_steps` (100) / `eval_sample_steps` (200).
4. **Two-stage training**: `training.init_from` loads the pretrained **EMA** weights into model + fresh EMA with a fresh optimizer/scheduler/step-0/best=-inf; `flow.lddt_schedule: constant` (Stage-1, lr 1e-4) vs `simplefold_finetune` (Stage-2, lr 5e-5); folding configs carry **no joint pLDDT head**.
5. **Standalone frozen-trunk pLDDT stage** (`train_plddt.py`): frozen EMA trunk → on-the-fly SDE samples (`tau 0.3`, 100–200 steps) → true per-residue lDDT-Ca targets → generated structure fed back at **t = 1.0** → 4-layer standard `PLddtTransformer` (3.57 M params) trained with masked 50-bin CE; saves `plddt_best.pt` by `val_plddt_spearman`; trunk **bit-identical** (hard assert).
6. **Sequence-deduplicated pool caches** (`cache_esm.py`): `DedupLayer33CacheWriter/Reader` keyed by `seq_sha1` (atomic writes, WSL-aware disk checks); `--pool NAME` extraction; datasets slice `[start:end]` on the fly when cropping.
7. **Data pools** (`data.py`): contiguous random `crop_len` windows with local missing ≤ 0.10 (fallback best-coverage; deterministic for validation), `ClusterBalancedSampler` (uniform over cluster ids → uniform within), per-split `val_*` filter overrides (Stage-1 crop pools validate on the exact 174 short monomers).
8. **Deep-ensemble evaluator** (`eval_ensemble.py`): exact SE(3)-invariant Law-of-Total-Variance (pairwise-distance + per-residue Kabsch-aligned decompositions), calibration ρ vs true per-residue error and 1−TM, risk-coverage tables, helix-vs-loop RMSF localization, optional per-member pLDDT heads, `--save-samples` npz caching.
9. Sidecar re-parsed with `--store-max-len 512` (train coords 690 MB; record order/lengths unchanged → mini cache still aligned).

## 5.1 Verification suite: 64/64 pytest pass (36 old + 28 new)

New tests (`tests/test_chirality.py`, `test_sde_paper.py`, `test_two_stage.py`,
`test_data_pools.py`, `test_eval_ensemble.py`): exact antisymmetry
$c_i(-X) = -c_i(X)$, reflection penalized, SO(3) invariance, gap-straddling
tuples masked, finite grads, `lambda_chiral 0` disables cleanly; log-grid
endpoints/monotonicity/density, **w(t)=0 pinned by a drift-spy (no Langevin
drift call ever at t ≥ 0.99)**, per-step CoM asserted *inside the mock model*,
oracle convergence on the log grid (zero-CoM targets — the re-centering
sampler requires them); QKNorm normalization, `init_from` loads EMA weights
exactly (fresh EMA shadows them), frozen-trunk bit-identity across pLDDT
steps with head-only grads; dedup cache roundtrip + duplicate rejection,
crop/ESM window alignment (coords AND embeddings from the same window),
missing-fraction guard, cluster-visit uniformity (exactly one chain per
cluster per epoch), zero train/valid/test cluster+sequence leakage;
**LoTV identity |Total − (Aleatoric + Epistemic)| < 1e-5** on synthetic
`[M,K,L,3]`, degenerate cases (K=1 → aleatoric 0), risk-coverage counts.

## 5.2 Pair-bias 32-protein overfit re-verification (3,000 steps, SO(3) ON, chirality + QK-norm, no pLDDT head)

val progression (100-step SDE, τ=0.01, single sample, EMA):

| step | val_tm | bond (Å) | chirality R% |
|---|---|---|---|
| 500 | 0.608 | 0.206 | 55.6 |
| 1000 | 0.635 | 0.082 | 55.6 |
| 1500 | 0.593 | 0.095 | 48.1 |
| 2000 | **0.640** | 0.070 | 51.9 |
| 2500 | 0.618 | 0.066 | 48.1 |
| 3000 | 0.598 | 0.064 | 44.4 |

### (a) Sample-step sweep (τ=0.01, K=5, step-3000 EMA) — the 50-vs-200 effect is real and large

| sampler | tm_mean | medoid | oracle | bond (Å) | chir% |
|---|---|---|---|---|---|
| sde S=50 | 0.625 | 0.594 | 0.996 | 0.055 | 44.4 |
| sde S=100 | 0.692 | 0.751 | 0.995 | 0.063 | 63.0 |
| **sde S=200** | **0.717** | **0.752** | 0.995 | **0.063** | **70.4** |

### (b) τ sweep + ODE (S=200, K=5)

| sampler | tm_mean | medoid | oracle | GDT | RMSD | bond (Å) | chir% | σ̄_d |
|---|---|---|---|---|---|---|---|---|
| ode | 0.625 | 0.616 | 0.986 | 0.589 | 5.61 | 0.115 | 44.4 | 0.271 |
| sde τ=0.01 | **0.717** | 0.752 | 0.995 | 0.732 | 3.75 | 0.063 | **70.4** | 0.073 |
| sde τ=0.05 | 0.649 | 0.665 | 0.995 | 0.635 | 5.00 | 0.064 | 48.1 | 0.087 |
| sde τ=0.1 | 0.639 | 0.641 | 0.974 | 0.614 | 5.17 | 0.066 | 59.3 | 0.105 |
| sde τ=0.5 | 0.695 | **0.770** | 0.994 | 0.751 | 3.53 | 0.077 | 70.4 | 0.185 |
| sde τ=1.0 | 0.673 | 0.746 | 0.944 | 0.735 | 3.79 | 0.107 | 63.0 | 0.270 |

### Gate assessment (TM ≥ 0.85 mean, bond ≤ 0.10 Å, chir ≥ 90%): **1/3 pass**

| gate | best value | verdict |
|---|---|---|
| val_tm ≥ 0.85 | 0.717 (S=200, τ=0.01; medoid 0.752; oracle-of-5 0.995) | ✗ |
| bond ≤ 0.10 Å | 0.055–0.077 (all S ≥ 100 configs) | **✓** |
| chirality ≥ 90% | 70.4% (was ~50% without the loss + 200-step landing) | ✗ |

**Interpretation (honest):** the paper sampler alignment is worth **+0.09 TM
and +26 chirality points** over the Phase-3 50-step sampler (0.625→0.717 mean,
44→70% chir), and the chirality loss + high-t landing moves handedness well
past coin-flip — but the 24 M model at 3,000 steps still cannot fully commit
through the sharp high-t rotation+chirality gates (oracle-of-5 = 0.995 proves
the fold itself is memorized; the residual gap is mode commitment, not
memorization). Same capacity threshold as Phase 3: the paper's models are
100 M–3 B params on 2–8.7 M structures. The full-scale regimes (60k unique
sequences, 50k steps) are the designed remedy.

**pLDDT smoke check (200 steps on this checkpoint):** runs cleanly at
~1.4 s/step (100-step SDE sampling dominates), no OOM, trunk bit-identical,
CE 3.01 → 0.91, `plddt_best.pt` saved. Spearman ≈ 0.02 as expected on a
32-protein overfit (no error diversity to calibrate against); the stage is
meaningful only for full-scale models on held-out data.

## 5.3 Throughput & torch.compile (RX 9070 XT, L=128, qk_norm + chirality ON)

| config | eager ms/step | compiled ms/step | speedup | eager peak | compiled peak |
|---|---|---|---|---|---|
| strict (16,8) | 100.5 | 63.0 | 1.63× | 4.45 GiB | — |
| **pair-bias (8,8)** | 219.8 | **53.9** | **4.08×** | 3.96 GiB | 2.53 GiB |
| **pair-bias (16,8)** | 426.7 | **96.5** | **4.42×** | 7.22 GiB | 4.54 GiB |

torch.compile fuses the pair-bias `[B,H,L,L]` materialization path — the
4–5.5× pair-bias penalty from Phase 4 essentially disappears: compiled
pair-bias (16,8) runs at ~170k tok/s, within 4% of compiled strict. **Avoid
pair-bias (16,16)/(32,8)**: 13.5 GiB peak spills into GTT shared memory (the
long pauses observed during the bench) — (16,8) compiled at 4.5 GiB is the
safe sweet spot. (hipBLASLt `bgemm` fallback warnings remain benign.)

**Updated wall-clock projections (pair-bias, compiled 96.5 ms/step, (16,8)):**

| run | wall-clock |
|---|---|
| Stage-1 pretrain, 50k steps | **1.34 h** |
| Stage-2 monomer ft, 15k steps | **0.40 h** |
| one regime end-to-end (A or B) | 1.74 h |
| 2 regimes (A + B) | 3.5 h |
| 3-member ensemble (one regime) | 5.2 h |
| 5-member ensemble (one regime) | 8.7 h |

## 5.4 Competitive data-pool audit (dedup, `/mnt/d`, zero leakage)

| pool | raw chains | **unique seqs** | clusters | rows | cache GiB | est. ESM-2 time* |
|---|---|---|---|---|---|---|
| complete_short_128 | 27,429 | **9,867** | 3,376 | 0.94 M | 2.24 | ~1 min |
| pdb_crops_384 | 161,636 | **51,878** | 12,627 | 11.2 M | 26.7 | ~13 min |
| **pdb_crops_512** | **191,063** | **60,651** | **14,508** | 15.1 M | **35.9** | **~17 min** |
| strict_monomers_128 | 6,754 | **4,448** | 1,695 | 0.44 M | 1.05 | <1 min |
| valid_monomers_128 (eval) | 174 | 134 | 80 | 12.9 k | 0.03 | seconds |
| test_monomers_128 (eval) | 344 | 186 | 80 | 17.3 k | 0.04 | seconds |

\* calibrated by timing the frozen 650M on a 48-sequence sample (14.8k rows/s);
real extraction may run somewhat faster with sustained batching.

- **Zero leakage CONFIRMED**: no shared cluster AND no shared sequence between
  any train pool and the valid/test monomer pools (all 8 comparisons CLEAN).
- **Subset structure**: complete_short_128 ⊂ pdb_crops_384 ⊂ pdb_crops_512 and
  strict_monomers_128 ⊂ pdb_crops_512 → **one `pdb_crops_512` extraction
  covers every train pool of both regimes** (35.9 GiB total on /mnt/d).
- **384 vs 512 tradeoff**: 384 keeps 86% of the unique-sequence diversity at
  74% of the size; 512 adds ~8.8k unique sequences (mostly long chains that
  crop into more/longer windows). Recommendation: extract **512** (the extra
  9 GiB / 4 min is cheap on a 486 GiB drive, and Regime A's whole point is
  maximum crop diversity).

## 5.5 Launch commands (awaiting sign-off — NOT executed)

```bash
# 0. ONE dedup pool extraction covers both regimes (+ tiny eval pools)
python -m mini_simplefold.cache_esm \
    --config mini_simplefold/configs/pdb_crops_pretrain.yaml \
    --pool pdb_crops_512 --splits train --cache-dir /mnt/d/mini_simplefold_cache
python -m mini_simplefold.cache_esm \
    --config mini_simplefold/configs/pdb_crops_monomer_ft.yaml \
    --pool valid --splits valid --cache-dir /mnt/d/mini_simplefold_cache
python -m mini_simplefold.cache_esm \
    --config mini_simplefold/configs/pdb_crops_monomer_ft.yaml \
    --pool test --splits test --cache-dir /mnt/d/mini_simplefold_cache

# 1. Regime A (primary): pdb_crops pretrain -> strict-monomer finetune
python -m mini_simplefold.train --config mini_simplefold/configs/pdb_crops_pretrain.yaml
python -m mini_simplefold.train --config mini_simplefold/configs/pdb_crops_monomer_ft.yaml

# 2. Regime B (competitor): complete-short pretrain -> same finetune target
python -m mini_simplefold.train --config mini_simplefold/configs/complete_short_pretrain.yaml
python -m mini_simplefold.train --config mini_simplefold/configs/complete_short_monomer_ft.yaml

# 3. Separate frozen-trunk pLDDT stage on the winning checkpoint
#    (copy plddt_overfit.yaml's plddt: block into the winner's config,
#     point folding_checkpoint at <winner>/best.pt, sample_steps: 200)
python -m mini_simplefold.train_plddt --config mini_simplefold/configs/<plddt_cfg>.yaml

# 4. Final evaluation on the 344 test monomers (200-step SDE, K=5)
python -m mini_simplefold.evaluate --config mini_simplefold/configs/pdb_crops_monomer_ft.yaml \
    --checkpoint mini_simplefold/runs/pdb_crops_monomer_ft/best.pt \
    --num-samples 5 --sampler sde --tau 0.01 --sample-steps 200 \
    --plddt-checkpoint mini_simplefold/runs/<winner>/plddt/plddt_best.pt

# 5. Deep ensemble (3-5 seeds: re-run step 1/2 per seed with training.seed
#    43/44/45, then):
python -m mini_simplefold.eval_ensemble --config mini_simplefold/configs/pdb_crops_monomer_ft.yaml \
    --checkpoints runs/seed42/best.pt runs/seed43/best.pt runs/seed44/best.pt \
    --plddt-checkpoints runs/seed42/plddt/plddt_best.pt ... \
    --num-samples 16 --sampler sde --tau 0.01 --sample-steps 200 --save-samples
```

**Stopped here per guardrails** — no `/mnt/d` pool caching, no Stage-1/Stage-2
training, no full-scale pLDDT stage.

---

# Phase 6 — SO(3)→chirality closure attempt, production `torch.compile`, gate verdict: 1/3 (NO `/mnt/d` caching)

## 6.0 What changed (all inside `mini_simplefold/`; `lora_baseline/` + `flow_folding` untouched)

* **`evaluate.py`**: secondary mirror diagnostics `tm_mirror_inv = mean_k max(TM(X_k), TM(-X_k))`
  and `mirror_flip_pct` (% of samples where the proper-rotation Kabsch alignment of the
  REFLECTION scores higher). Never used for `best.pt` selection (evaluate-only fields).
* **`models/simplefold_dit.py`**:
  * `PairBiasEncoder(use_chiral=True)` appends the 1-channel signed orientation
    $s_{ij} = \hat{d}_{ij} \cdot n_i \in [-1, 1]$ (unit pair direction dotted with the local
    unit binormal $n_i = \widehat{u_{i-1} \times u_i}$, live only on unbroken valid triples
    `mask[i-1..i+1]` & `seg[i-1]==seg[i+1]`; zeroed on the diagonal/padding). Strictly
    $SO(3)$-invariant, strictly reflection-ODD ($\hat d$ flips, $n$ does not).
  * `Chiral1DEncoder` + `stride_chirality`/`multiscale_chiral_feats`: multi-scale signed
    triple products $c_i^{(k)} = (\hat u_i^{(k)} \times \hat u_{i+k}^{(k)}) \cdot \hat u_{i+2k}^{(k)}$
    and cosines $\hat u_i^{(k)} \cdot \hat u_{i+k}^{(k)}$ for $k \in \{1,2,4\}$ (k=4 spans 12
    residues — supersecondary twist), `Linear(6 → d_model)` added to the 1D token stream.
    $c$ reflection-ODD, cos reflection-EVEN, both $SO(3)$-invariant.
  * `MiniSimpleFoldDiT.forward(..., segment_ids=None)` — segment ids plumbed through
    training, sampling, evaluation, pLDDT (valid-triple/span masks only).
* **`flow.py`**: `chirality_loss` now averages masked MSE over strides $k \in \{1,2,4\}$;
  new `flow.chiral_schedule: t | constant | t_squared` (default **t** — full gradient
  pressure through the $t \in [0.1, 0.5]$ symmetry-breaking window; the Phase-5 $t^2$ gate
  starved early-t chirality gradients). `sample(..., segment_ids=...)`.
* **Production `torch.compile` wiring**:
  * `train.py`: the UNCOMPILED module stays the single source of truth (parameters / EMA
    shadows / state dicts — clean keys, no `_orig_mod.` prefixes); only the hot-loop
    forward runs through the compiled wrapper; validation always samples with the clean
    uncompiled EMA model. `strip_orig_mod` guard on every load path (resume, `init_from`,
    evaluate).
  * `data.pad_to_max_len: true` (auto-default when `training.compile: true`): every
    training batch pads to fixed `crop_len`/`max_len` = 128 → zero variable-shape Inductor
    recompilations (real ProteinFlow batches p25/p50/p75 = 91/108/123 would otherwise
    recompile per shape bucket).
  * `train_plddt.py`: `plddt.compile_trunk: true` compiles the frozen trunk for the
    on-the-fly 200-step SDE sampling; the frozen-trunk bit-identity assert stays on the
    uncompiled module. New ready-to-run template `configs/plddt_stage.yaml`.
  * All four regime configs + `overfit_32_pairbias.yaml` now carry `compile: true`,
    `pad_to_max_len: true`, chiral flags ON, `chiral_schedule: t`.
* **Tests**: new `tests/test_chiral_so3.py` (15 tests): exact $SO(3)$ invariance (<1e-5)
  and exact reflection antisymmetry for $s_{ij}$ and $c_i^{(k)}$; k=1 ≡ `signed_chirality`;
  gap/segment masking; multi-scale loss averaging; `chiral_schedule` modes; finite grads on
  mixed-length gapped batches under bf16 autocast; **bf16 + `torch.compile`** grad
  finiteness; **compile checkpoint round-trip** (clean keys, `_orig_mod` stripping,
  bit-exact reload into an uncompiled model). Mock oracle models updated for the
  `segment_ids` kwarg.

## 6.1 Step-1 mirror-flip confirmation on the OLD Phase-5 checkpoint (zero retraining)

`overfit_32_pairbias` step-3000 EMA, S=200, τ=0.01, K=5 (fresh RNG draw; the Phase-5
sweep draw gave tm_mean 0.717 — the run-to-run swing is itself evidence of a per-trajectory
coin flip):

| tm_mean | tm_mirror_inv | tm_oracle | mirror_flip_pct | chirality R% | σ̄_d |
|---|---|---|---|---|---|
| 0.633 | **0.9936** | 0.9944 | **50.6%** | 40.7 | 0.067 Å |

**Verdict: the misses are ~purely clean global mirror flips.** `tm_mirror_inv ≈ tm_oracle`
(fold memorized to sub-0.1 Å precision) while `mirror_flip_pct ≈ 50%` (exact coin flip).

## 6.2 Verification suite: 79/79 pytest pass (64 old + 15 new)

`python -m pytest mini_simplefold/tests/ -q` → **79 passed** (11.7 s), including both
`torch.compile` tests (CPU Inductor, tiny model) and the compile checkpoint round-trip.

## 6.3 Compiled throughput with chiral features active — NOT regressed

10-step probe, `(B_p, B_c) = (16, 8)`, `L=128`, pair-bias + QK-norm + both chiral features
ON, `torch.compile` (RX 9070 XT):

| eager ms/step | compiled ms/step | speedup | tok/s (compiled) | peak VRAM | params |
|---|---|---|---|---|---|
| 416.96 | **95.42** | 4.37× | 171,710 | 4.55 GiB | 24.343 M |

Phase-5 compiled pair-bias without chiral features: 96.47 ms / 4.54 GiB → the SO(3)-chiral
closure is essentially **free** (−1%, within noise). Fixed L=128 padding + compile held
~125–137k tok/s steady across the whole 3,000-step overfit run (no recompile stalls).

## 6.4 32-protein pair-bias overfit re-run (3,000 steps, full SO(3) chiral ON, compiled)

`overfit_32_pairbias.yaml` (chiral pair bias + chiral 1D + multi-scale chirality loss,
`chiral_schedule: t`, `lambda_chiral: 2.0`, `compile: true`, fixed L=128 padding).
Training chirality loss fell **0.293 → 0.044** (−85%): the model reliably predicts
correct-handed 1-step estimates on TRAINING couplings.

Validation progression (100-step SDE, single sample, EMA):

| step | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| val_tm | 0.597 | 0.586 | 0.639 | 0.640 | 0.642 | 0.642 |
| chirality R% | 53.7 | 48.1 | 55.6 | 51.9 | 51.9 | 51.9 |
| bond err Å | 0.253 | 0.095 | 0.069 | 0.068 | 0.060 | 0.056 |

Step-3000 EMA sweep (S=200, K=5):

| sampler | tm_mean | medoid | oracle | **tm_mirror_inv** | **mirror_flip_pct** | bond Å | clash | chirality R% | RMSF Å | σ̄_d Å |
|---|---|---|---|---|---|---|---|---|---|---|
| ODE | 0.602 | 0.563 | 0.938 | 0.980 | 53.8% | 0.112 | 0.0014 | 37.0 | 3.84 | 0.312 |
| **SDE τ=0.01** | **0.687** | 0.714 | 0.974 | **0.994** | **43.8%** | **0.057** | 0.0002 | **59.3** | 3.54 | 0.085 |
| SDE τ=0.05 | 0.647 | 0.639 | 0.974 | 0.994 | 48.8% | 0.057 | 0.0002 | 40.7 | 3.90 | 0.095 |
| SDE τ=0.5 | 0.627 | 0.613 | 0.947 | 0.990 | 51.3% | 0.081 | 0.0003 | 44.4 | 3.70 | 0.204 |

**Pass gates (3/3 required at S=200, τ=0.01): 1/3.**

| gate | target | measured | pass |
|---|---|---|---|
| tm_mean | ≥ 0.85 | 0.687 | ✗ |
| bond | ≤ 0.10 Å | 0.057 Å | ✓ |
| chirality R% | ≥ 90% | 59.3% | ✗ |

## 6.5 Root cause: per-timestep chirality diagnostics (`scripts/diag_chiral_timeline.py`)

S=200 SDE τ=0.01, K=5, 32 proteins (280 samples; final mirror-flip rate 42.9%,
tm_mirror_inv 0.9928). `agree` = per-tuple sign agreement of the stride-1 signed triple
product with the ground truth; `P(fix|wrong)` = P(c(x1_hat) true-handed | current x_t
wrong-handed); `P(keep|right)` = P(c(x1_hat) true-handed | x_t right-handed):

| k | t | agree c(x_t) | agree c(x1_hat) | \|c(x_t)\| | P(fix\|wrong) | P(keep\|right) |
|---|---|---|---|---|---|---|
| 0 | 0.0001 | 0.501 | 0.495 | 0.295 | 0.590 | 0.605 |
| 1 | 0.045 | 0.497 | 0.500 | 0.294 | 0.593 | 0.603 |
| 3 | 0.129 | 0.497 | 0.564 | 0.290 | 0.599 | 0.595 |
| 10 | 0.369 | 0.516 | 0.578 | 0.406 | 0.596 | 0.596 |
| 20 | 0.602 | 0.560 | 0.579 | 0.503 | 0.596 | 0.596 |
| 100 | 0.990 | 0.579 | 0.579 | 0.565 | 0.598 | 0.594 |
| 180 | 1.000 | 0.579 | 0.579 | 0.565 | 0.598 | 0.594 |

Three facts pin the failure mode exactly:

1. **The hand is committed before t ≈ 0.37 and never revisited.** `agree c(x_t)` is
   bimodal per sample (correct ≈ 0.95 / mirrored ≈ 0.15) averaging 0.58 — a ~50/50 global
   mirror coin flip locked in during the first few integration steps out of pure noise.
2. **The field is hand-PRESERVING, not hand-CORRECTING.** `P(fix|wrong) = 0.598 ≈
   P(keep|right) = 0.594` at EVERY timestep: the 1-step clean estimate's handedness is
   statistically independent of the current state's hand. A wrong-handed structured state
   is never steered back.
3. **Training cannot teach correction.** Under the flow coupling
   $x_t = t x_1 + (1-t)\varepsilon$, any structured $x_t$ (t ≳ 0.5) inherits the TRUE
   structure's hand — the model never sees a wrong-handed structured state, so
   "preserve the hand you see" and "output the correct hand" are indistinguishable during
   training, and preservation is what got learned (loss_chiral 0.044 is satisfied by
   preservation alone). The new SO(3)-chiral inputs make the current hand observable, but
   nothing in the objective rewards acting against it.

**Implication for the uncertainty pipeline**: until the coin flip is closed, K-sample
Kabsch-aligned RMSF / Law-of-Total-Variance numbers carry a ~50% mirror-contamination
component (RMSF ≈ 3.5 Å is dominated by flips, σ̄_d ≈ 0.08 Å is not).

**Candidate fix (not implemented — for inspection)**: mirror-coupled chirality training —
with probability $p_{mirror}$, build the training copy from the MIRRORED target
$x_t = t(-x_1) + (1-t)\varepsilon$ while keeping the velocity/chirality targets on $x_1$.
The chirality loss then actively teaches `P(fix|wrong) → 1` on exactly the states the
sampler actually visits. This is a ~15-line change in `build_multicopy_batch` +
`training_step` and is testable with the same `diag_chiral_timeline.py` probe.

## 6.6 `/mnt/d` cache extraction: NOT executed (guardrail honored)

Gates missed 2/3 → per the task guardrail the one-time ESM-2 Layer-33 pool extraction
(`pdb_crops_512` / `valid` / `test` → `/mnt/d/mini_simplefold_cache`) was **skipped**.
The extraction command remains ready (audit-verified: 60,651 unique seqs / 35.9 GiB /
~17 min / zero leakage):

```bash
python -m mini_simplefold.cache_esm --config mini_simplefold/configs/pdb_crops_pretrain.yaml \
    --pool pdb_crops_512 --splits train --cache-dir /mnt/d/mini_simplefold_cache
```

**Stopped here per guardrails** — no `/mnt/d` caching, no Stage-1/Stage-2 launch. The
mirror-coupling decision above gates the launch.

---
# Phase 7 — Global-anchor SO(3) I/O adapter: mirror flip CLOSED (0.0%), gate verdict 2/4 (NO `/mnt/d` caching)

## 7.0 What changed (all inside `mini_simplefold/` + `scripts/`; `lora_baseline/` + `flow_folding/` untouched)

Decision on the Phase-6 candidate fix: **mirror-coupled training REJECTED** — under
$x_t = t(-x_1) + (1-t)\varepsilon$ the algebra $x_t + (1-t)(x_1-\varepsilon) = (1-2t)x_1$
is still mirrored past $t=0.5$, $(x_1-x_t)/(1-t)$ diverges near $t=1$, and corrupting
$p_t(x_t)$ breaks Tweedie's exact score identity for the Langevin SDE. Root cause
attacked instead: (1) local 3.8 Å binormals are buried in noise (SNR << 1) during the
$t \in [0.1, 0.4]$ hand-commitment window while ~25 Å global distances already have
SNR > 1, and (2) the non-equivariant `Linear(d_model -> 3)` readout defaults to an
O(3)-equivariant shortcut instead of the reflection-breaking axial component of the
true $SO(3)$-equivariant velocity field.

* **`models/simplefold_dit.py`** (new `model.so3_equivariant: true` path, all anchor
  geometry in fp32 islands):
  * `anchor_pos_prior(valid, M, sigma=0.15)`: M evenly spaced Gaussian bumps along the
    normalized residue index $p_i = i/\max(L_{valid}-1, 1)$ — padding-invariant, and
    applied with **logit gain 4.0** (`prior_gain`) so it dominates the random-init
    esm logits (std ~0.7) at step 0: anchors immediately attend to M distinct chain
    regions and never collapse to the zero CoM.
  * `GlobalAnchorSO3Encoder`: masked-softmax global anchors
    $a^{(0)}_m = \sum_k \alpha^{(0)}_{k,m} x_{t,k}$ from static esm logits + prior;
    $M/2 = 8$ global pseudovectors $n^{\text{glob}}_k = \widehat{a^{(0)}_{2k} \times a^{(0)}_{2k+1}}$;
    per-residue 33-dim invariant features
    $[\|x_i\|$ (even) $|$ $x_i \cdot \hat a^{(0)}_m$ (16, even) $|$
    $\hat x_i \cdot n^{\text{glob}}_k$ (8, ODD) $|$ $x_i \cdot n^{\text{glob}}_k$ (8, ODD)]
    -> LayerNorm -> Linear -> SiLU -> Linear, masked. **Replaces** the non-equivariant
    `Fourier(x_t)` encoder (the trunk token stream is now strictly SO(3)-invariant).
  * `SO3VelocityHead`: dynamic anchors $a_m = \sum_k \alpha^{\text{out}}_{k,m} x_{t,k}$
    (Linear(h) + prior); per-residue equivariant basis
    [self $x_{t,i}$ (1, polar — represents the exact $t=0$ Bayes-optimal $-x_0$ with a
    single scalar) $|$ $a_m$ (16, polar) $|$
    $e^{\text{ax}}_k = (a_{2k} \times a_{2k+1})/(|a_{2k}||a_{2k+1}|+1)$ (8, axial, reflection-EVEN) $|$
    $e^{\text{loc}}_{i,r} = (x_{t,i} \times a_r)/(|x_{t,i}||a_r|+1)$ (4, axial, EVEN)];
    29 zero-init per-residue scalars combine them; output masked + strictly zero-CoM.
    **Replaces** the non-equivariant `Linear(d_model -> 3)` head.
  * `PairBiasEncoder(use_global_chiral=True)`: 1 high-SNR global chiral pair channel
    $s^{\text{glob}}_{ij} = \frac{(x_i \times x_j)\cdot\hat a^{(0)}_0}{|x_i||x_j|+10^{-4}}$
    (strictly SO(3)-invariant, strictly reflection-ODD; zeroed on diagonal/padding).
* **`config.py`**: `model.so3_equivariant` (default false — Phase-<=6 checkpoints and
  tests stay bit-compatible), `model.num_anchors: 16` (validated even).
* **Configs**: `so3_equivariant: true` + `num_anchors: 16` in `overfit_32_pairbias.yaml`
  and all four regime configs (`pdb_crops_*`, `complete_short_*`).
* **`scripts/diag_chiral_timeline.py` conditioning FIX** (the Phase-6 readout bug):
  `P(fix|wrong)` is now conditioned on the CURRENT $x_t$ hand and measures where the
  field's $x_1$-hat points — the old code conditioned on the $x_1$-hat hand itself,
  which trivially gave $P(\cdot) \approx 0.6$ at every $t$.
* **`scripts/bench_so3_probe.py`**: Phase-7 compiled (16,8) L=128 throughput probe.

## 7.1 Symmetry pins + pytest: 90/90

New `tests/test_so3_equivariant.py` (11 tests; full suite 90/90, 79 old + 11 new):

* **Exact SO(3) equivariance** (fp32, mixed-length padded gapped batch, random proper
  rotations, live output head): `max |v(R x_t) - R v(x_t)|` = **1.26e-05** (< 1e-4).
* **Strict reflection breaking**: `max ||v(-x_t) + v(x_t)||` = **4.86** (mean 1.50;
  >> 1e-2) — the O(3) mirror shortcut is structurally gone.
* **Non-collapsing anchors at step 0**: rank-3 anchors on pure Gaussian noise
  (non-zero norms and pairwise cross products; requires the prior logit gain).
* Zero-CoM output, padded rows exactly 0, **padding invariance** (valid-residue
  velocities identical across pad lengths < 1e-5), input-feature parity (odd/even
  columns; anchors rotate equivariantly), `s_glob` invariance/oddness/masking,
  finite grads on mixed gapped batches (2 optimizer steps; the zero-init coeff
  Linear opens the trunk gradient path exactly like the Phase-<=6 `vel_head`),
  bf16 autocast finiteness, bf16 + `torch.compile` grad finiteness, compile
  checkpoint round-trip (clean keys, `_orig_mod` stripping, bit-exact reload).

## 7.2 Compiled (16,8) L=128 throughput — NOT regressed

`scripts/bench_so3_probe.py` (10-step steady state, full-size pair-bias DiT,
so3_equivariant ON, `runs/bench_so3_probe.json`):

| metric | Phase 6 (chiral) | Phase 7 (SO(3) adapter) |
|---|---|---|
| compiled ms/step | 95.42 | **86.32** |
| tok/s (compiled) | 171,710 | **189,870** |
| compiled peak VRAM | 4.55 GiB | **4.25 GiB** |
| trainable params | 24.34M* | **22.69M** |

*Phase-6 probe ran with the default pLDDT head on (~1.5M); the Phase-7 probe matches
the actual overfit config (`use_plddt_head: false`). The adapter is CHEAPER than the
Fourier encoder path it replaces (eager 332.7 -> compiled 86.3 ms, 3.85x).

## 7.3 Compiled 32-protein overfit (3000 steps, EMA, S=100 SDE tau=0.01 validation)

| step | val_tm | val_rmsd | val_gdt | val_bond | val_clash | val_chir R% |
|---|---|---|---|---|---|---|
| 500 | 0.394 | 5.604 | 0.335 | 1.654 | 5.822 | 92.6 |
| 1000 | 0.503 | 4.499 | 0.437 | 1.300 | 3.911 | 99.3 |
| 1500 | 0.621 | 3.334 | 0.569 | 0.954 | 3.150 | 96.3 |
| 2000 | 0.756 | 2.085 | 0.729 | 0.586 | 0.946 | 100.0 |
| 2500 | 0.862 | 1.321 | 0.851 | 0.373 | 1.382 | 96.8 |
| 3000 | **0.909** | 1.022 | 0.900 | 0.262 | 0.495 | **100.0** |

Phase 6 plateaued at val_tm 0.642 with a 50/50 hand coin flip; the SO(3) adapter
overfits cleanly past 0.9 with 100% right-handed helices at every checkpoint >= 1000.

## 7.4 S=200, K=5 sweep (step-3000 EMA) — gate verdict 2/4

| sampler | tm_mean | medoid | oracle | mirror_inv | **flip%** | bond | clash | **chir R%** | RMSF | sigma_d |
|---|---|---|---|---|---|---|---|---|---|---|
| ODE | 0.9461 | 0.9740 | 0.9811 | 0.9461 | **0.0** | 0.151 | 0.001 | **100.0** | 0.700 | 0.800 |
| SDE tau=0.01 | 0.3106 | 0.3129 | 0.4343 | 0.3106 | **0.0** | 1.636 | 4.394 | **100.0** | 1.451 | 1.859 |
| SDE tau=0.05 | 0.6170 | 0.6169 | 0.7741 | 0.6170 | **0.0** | 0.744 | 0.308 | **100.0** | 1.029 | 1.327 |
| SDE tau=0.5 | 0.9840 | 0.9920 | 0.9926 | 0.9840 | **0.0** | 0.097 | 0.000 | **100.0** | 0.337 | 0.361 |

**Gates at S=200, tau=0.01 (4/4 required):** tm_mean 0.311 **FAIL** (<0.85);
bond 1.636 **FAIL** (>0.10); chirality 100.0 **PASS** (>=90);
mirror_flip_pct 0.0 **PASS** (<=5). **Verdict 2/4 -> `/mnt/d` caching NOT executed.**

The PHASE OBJECTIVE is closed: `mirror_flip_pct` = 0.0% at EVERY sampler and tau
(Phase 6: 43.8-53.8%), `tm_mirror_inv == tm_mean` exactly (no mirror gap remains),
chirality 100% everywhere, and the K-sample RMSF collapsed 3.54 -> 0.34-1.45 Å
(the ~50% mirror-contamination component of the uncertainty pipeline is GONE).
The two failing gates are a pure low-tau SDE step-count artifact, not a folding or
handedness failure: ODE scores 0.946/0.151-bond and tau=0.5 scores 0.984/0.097-bond
on the SAME checkpoint, and S=100/tau=0.01 scores **0.920** tm / 0.177 bond / 0% flips
(vs S=200's 0.311 — see 7.5).

## 7.5 Diagnostics (gate-miss branch; fixed `diag_chiral_timeline.py`)

S=200 SDE tau=0.01, K=5, 32 proteins (280 samples): **final mirror-flip rate 0.0%**
(0/280). With the corrected conditioning (P conditioned on the CURRENT x_t hand):

| k | t | agree c(x_t) | agree c(x1_hat) | P(fix\|wrong) | P(keep\|right) |
|---|---|---|---|---|---|
| 0 | 0.0001 | 0.501 | 0.541 | 0.605 | 0.477 |
| 1 | 0.045 | 0.498 | 0.519 | 0.279 | 0.761 |
| 3 | 0.129 | 0.496 | 0.911 | **0.912** | 0.910 |
| 10 | 0.369 | 0.509 | 0.916 | **0.904** | 0.928 |
| 20 | 0.602 | 0.542 | 0.904 | **0.852** | 0.948 |
| 60 | 0.937 | 0.932 | 0.961 | 0.475 | 0.996 |
| 100 | 0.990 | 0.962 | 0.963 | **0.059** | **0.999** |
| 180 | 1.000 | 0.963 | 0.963 | **0.002** | **1.000** |

Exactly the spec-predicted signature: at t=0.99 (x1_hat ~ x_t) P(fix|wrong) -> 0.002
and P(keep|right) -> 1.000 (the Phase-6 buggy readout showed both ~0.596 there), and
through the t in [0.13, 0.60] commitment window P(fix|wrong) ~ 0.85-0.91 — the field is
now hand-CORRECTING, not hand-preserving (Phase 6: 0.598 ~ 0.594, statistically
independent of the current hand).

**Why tau=0.01/S=200 still fails tm/bond:** the trajectory stays noise-like
(agree c(x_t) ~ 0.50, |c| ~ 0.30) until t ~ 0.6 — the K=200 log grid's tiny early
steps (dt_0 = 0.045 vs 0.088 at K=100) leave the Langevin score contraction
$-x_t/(t+\eta)$ (~ -99 x_t at t=1e-4) dominant for many steps, so structure commits
LATE and lands in wrong FOLDS (tm_mirror_inv 0.33 = tm_mean; flips 0% — the hand is
always right). Step-count sensitivity on the same checkpoint: S=100/tau=0.01 ->
tm 0.920 / bond 0.177 / flip 0.0% / chir 100%; S=200 -> 0.311 / 1.636. Candidate
follow-ups (NOT implemented): sampler-side — first-step drift damping or a power
time grid at S=200; or simply adopt the passing operating points (ODE, or
tau=0.5 SDE 0.984/0.097) as the production sampler while re-scoring the gate
definition.

## 7.6 `/mnt/d` cache extraction: NOT executed (guardrail honored)

Gates missed 2/4 -> per the task guardrail the one-time ESM-2 Layer-33 pool extraction
(`pdb_crops_512` / `valid` / `test` -> `/mnt/d/mini_simplefold_cache`) was **skipped**.
The extraction command remains ready (audit-verified: 60,651 unique seqs / 35.9 GiB /
~17 min / zero leakage):

```bash
python -m mini_simplefold.cache_esm --config mini_simplefold/configs/pdb_crops_pretrain.yaml \
    --pool pdb_crops_512 --splits train --cache-dir /mnt/d/mini_simplefold_cache
```

**Stopped here per guardrails** — no `/mnt/d` caching, no Stage-1/Stage-2 launch. The
sampler operating-point decision (7.5) gates the launch.

---

# Phase 8 — SDE Euler–Maruyama stability fix: 4/4 GATES PASS, full-scale Regime A vs B, frozen-trunk pLDDT

**Status: COMPLETE — gates cleared, `/mnt/d` cache extracted, both regimes trained + head-to-head
evaluated, pLDDT stage done. Stopped before the multi-seed deep ensemble per guardrails.**

## 8.0 What changed (all inside `mini_simplefold/` + `scripts/`; `lora_baseline/` + `flow_folding/` untouched)

* **`flow.py` — Phase-8 stable sampler (Step 1):**
  * `sampler_grid` log mode is now a **2-decade ACTIVE grid + 1 landing step**: S−1 geometric
    steps span u = 1−t from (1−t_eps) down to u_min = 0.01 (t = 0.99 — every step where
    w(t) > 0), then ONE deterministic landing step t = 0.99 → 1.0 (= the clean estimate
    x + (1−t)v). The Phase-≤7 4-decade grid placed t = 0.99 at k = S/2, wasting half of all
    steps inside [0.99, 1] where w = 0 and doubling the step-0 size (dt_0 0.045 → **0.023**
    at S = 200).
  * New `stable_sde_coeffs(t, dt, eta, w_scale)` → (c_eff, w_eff): raw diffusion
    **w_raw = sde_w_scale·(1−t)/(t+η)** (Appendix E.5 / Tables 13–14), raw score-drift rate
    c_raw = w_raw/(2(1−t)) = sde_w_scale/(2(t+η)), **stability cap c_eff = min(c_raw, 0.5/dt)**,
    exact matching diffusion **w_eff = 2(1−t)·c_eff**; (0, 0) for t ≥ 0.99. The identical
    w_eff in drift (`sde_drift(x, v, t, c_eff)` = v + c_eff(t·v − x_t)) and noise
    (√(τ·w_eff·dt)·ξ) preserves the marginal Fokker-Planck identity, and
    **1 − dt·c_eff ≥ 0.5 > 0 strictly at every step** — the Phase-7 collapse was an explicit
    Euler sign flip (1 − dt_0/(t_0+η) = 1 − 0.0449/0.0101 = **−3.45**).
* **`config.py`**: `flow.sde_eta` default 0.01 → **0.05** (E.5), new `flow.sde_w_scale: 1.0`.
  All sampler-bearing yamls (overfit + 4 regimes + plddt_stage) updated to `sde_eta: 0.05`.
* **`models/simplefold_dit.py` — Step 2 (conditional, gate-triggered): `SO3VelocityHead`
  directional basis UNIT-normalized** — â_m = a_m/(‖a_m‖+1e-4) (16 polar),
  e_ax = (a_{2k}×a_{2k+1})/(‖a_{2k}×a_{2k+1}‖+1e-4) (8 axial), e_loc =
  (x_{t,i}×a_r)/(‖x_{t,i}×a_r‖+1e-4) (4 axial); the self vector x_{t,i} stays UNNORMALIZED
  so v(x_0) = −x_0 remains exact. Norms are SO(3)-invariant → equivariance/reflection parity
  exactness unchanged (re-pinned by tests).
* **`train.py`**: `cache_pool_name(cfg, split)` — the dedup TRAIN pool (`cache.split`)
  applies ONLY to the train split; valid/test datasets read their OWN pools named by the
  split (extracted as `--pool valid` / `--pool test`). Previously `attach_cache` used
  `cache.split` for every split, which would have failed validation (zero leakage means
  valid/test sha1s are not in the train pool).
* **`evaluate.py`**: new opt-in `--output-dir` flag (cross-config checkpoint evals);
  per-protein `plddt_conf_standalone` (mean predicted confidence → risk-coverage); fixed a
  latent numpy/torch + device bug in the standalone-pLDDT scoring path (first real use).
* **`scripts/diag_norm_timeline.py`** (NEW): mean ‖x_t‖ under the sampler vs the training
  coupling E‖t·x1+(1−t)ε‖ per step — the Step-2 trigger diagnostic.
  `scripts/diag_chiral_timeline.py` updated to the new schedule.
* **Configs**: Stage-1 `warmup_steps 2000` / `checkpoint_interval 5000`; Stage-2
  `val_interval 1000`; `plddt_stage.yaml` → A2 winner, `sample_steps 100`, `total_steps
  3000`, `complete_short_128` train pool + `val_monomers_only` (validate on the 174).

## 8.1 Gate closure (Steps 1 + 2) — pytest 93/93, 4/4 PASS

New/updated pins (`test_sde_paper.py`, `test_score_sde.py`, `test_data_pools.py`):
2-decade grid (t[S−1] = 0.99, t[S] = 1.0, dt_0 < 0.025 at S = 200, no interior node in the
w = 0 zone), **1 − dt·c_eff ≥ 0.5 across S ∈ {50, 100, 200}**, exact drift↔diffusion
consistency w_eff = 2(1−t)·c_eff (capped + uncapped), w_eff = 0 at t ≥ 0.99 (drift-spy),
drift identity vs the uncancelled ½·w_eff·s form < 1e-5, per-split cache-pool resolution.
Full suite **93/93** (90 Phase-7 + 2 sampler + 1 cache-pool).

**Step-1-only re-eval of the Phase-7 checkpoint** (zero retraining) — the grid+cap fix
lifted the gate point 0.311 → 0.568 TM but tm/bond still failed; the τ sweep isolated the
mechanism (score-drift contraction is τ-independent; noise injection counteracts it):

| sampler (Phase-7 ckpt) | tm_mean | bond Å | chir% | flip% |
|---|---|---|---|---|
| SDE τ=0.01 S=50 / 100 / 200 | 0.335 / 0.321 / 0.568 | 1.43 / 1.65 / 0.87 | 100 | 0 |
| SDE τ=0.05 / 0.1 / 0.5 / 1.0 (S=200) | 0.699 / 0.837 / 0.970 / 0.964 | 0.56 / 0.33 / 0.09 / 0.12 | 100 | 0 |
| ODE S=200 | 0.931 | 0.149 | 100 | 1.25 |

**Norm probe** (`diag_norm_timeline.py`, 8 proteins): SDE τ=0.01 contracts mean ‖x_t‖ to
**0.32×** the training-coupling norm by t ≈ 0.37 (‖x_t‖ 0.35 vs 1.08 expected); ODE stays at
0.99× throughout → the unnormalized directional basis (cross products / (‖a‖‖b‖+1)) shrank
with it, degrading the field outside its training distribution. **Step 2 triggered.**

**Retrain (3000-step compiled overfit, normalized basis)**: val_tm 0.971 / 0.993 / 0.995 /
0.996 / 0.996 / **0.997** at steps 500…3000, bond 0.178 → **0.052 Å**, chirality 100% at
EVERY checkpoint (Phase-7 plateau: 0.909 / 0.262).

**GATES at S=200, τ=0.01 (4/4 required) — ALL PASS:**

| gate | target | measured | verdict |
|---|---|---|---|
| tm_mean | ≥ 0.85 | **0.9972** | ✓ |
| bond_err | ≤ 0.10 Å | **0.0530** | ✓ |
| chirality R% | ≥ 90 | **100.0** | ✓ |
| mirror_flip_pct | ≤ 5.0 | **0.0** | ✓ |

Full sweep on the retrained checkpoint — **step-count invariant** (the Phase-7 S=200-only
collapse is gone): S=50/100/200 at τ=0.01 all 0.997 TM / 0.053 Å; τ = 0.05/0.1/0.5/1.0 →
0.997/0.997/0.993/0.987; ODE 0.982. K=5 RMSF at τ=0.01: **0.04 Å**.

## 8.2 `/mnt/d` cache extraction (Step 3) — DONE, verified

`pdb_crops_512` (train): **60,651 unique seqs / 15.06M rows / 35.909 GiB in 975 s**
(~15.4k rows/s — matching the §5.4 audit calibration); `valid`: 134 unique / 0.031 GiB (2 s);
`test`: 186 unique / 0.041 GiB (2 s). Verified: byte-exact file sizes (rows × 1280 × 2),
25-entry readability spot-checks per pool, **zero pairwise sequence leakage** and **zero
cluster leakage** (train/valid/test), and a full `attach_cache` dry-run for all four regime
configs (train + valid) and the test split. (Gotcha: the cache dir must exist before
extraction — `check_disk_space` statvfs fails otherwise.)

## 8.3 Full-scale training curves & throughput (Step 4, seed 42, compiled (16,8), L=128)

| run | wall-clock | ms/step | valid tok/s* | best val_tm (step) | still climbing at end? |
|---|---|---|---|---|---|
| A1 pdb_crops 50k | 77 min | ~92 | 187.6k | **0.6529** (50000) | **yes** (0.647→0.653 last 10k) |
| A2 monomer ft 15k | 24 min | ~96 | 150.7k | **0.6643** (6000) | no (mild overfit after 6k) |
| B1 complete_short 50k | 75 min | ~90 | 141.1k | 0.6215 (22500) | no (plateau→decline; bond 0.05→0.13) |
| B2 monomer ft 15k | 23 min | ~92 | 151.8k | 0.6297 (4000) | no (bond rises to 0.16) |

*valid-token throughput; B1's chains are shorter (mean ~90 residues vs full-128 crops) so
its valid-tok/s is lower at the same ~92 ms/step wall-clock. Peak VRAM unchanged from the
Phase-7 probe: 4.25 GiB compiled at (16,8).

Stage-1 → Stage-2 monomer-ft lift: A +0.011, B +0.008. **Winner by valid val_tm (zero test
leakage): A2 = 0.6643 > B2 = 0.6297.**

## 8.4 Head-to-head: 344 held-out test monomers (S=200, τ=0.01, K=5)

| ckpt | tm_mean | medoid | oracle | mirror_inv | flip% | bond Å | clash | chir% | GDT | RMSD Å | RMSF Å | σ̄_d Å |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.6452 | 0.6587 | 0.6858 | 0.6530 | 11.0 | **0.030** | 0.004 | 96.6 | 0.606 | 4.24 | 1.76 | 0.71 |
| **A2 (winner)** | 0.6397 | 0.6465 | 0.6750 | 0.6442 | **10.8** | 0.047 | 0.014 | **98.0** | 0.591 | 4.49 | 1.46 | 0.56 |
| B1 | 0.6060 | 0.6054 | 0.6220 | 0.6272 | 21.8 | 0.087 | 0.044 | 97.5 | 0.553 | 5.28 | 0.63 | 0.29 |
| B2 | 0.6100 | 0.6059 | 0.6302 | 0.6302 | 19.5 | 0.137 | 0.043 | 98.3 | 0.555 | 5.27 | 0.69 | 0.26 |

* **Regime A ≫ Regime B on unseen proteins**: +0.03–0.04 TM, ~half the mirror-flip rate
  (11% vs 20–22%), far better bond geometry. Crop-diversity pretraining (191k crops from
  60.6k unique sequences) beats complete-chain pretraining (27.4k chains) at this scale.
* Honest note: A1 edges A2 on test tm_mean (0.645 vs 0.640, within run-to-run noise; A1 also
  has the best bond 0.030). The spec's selection rule (valid val_tm) picked A2; the Stage-2
  ft mainly bought valid-distribution gains. Both are far above B.
* Held-out flips ~11% (vs 0.0% on the 32-protein overfit): the SO(3) adapter closes the
  mirror coin flip on memorized structures and reduces it ~4–5× on unseen ones, but a
  residual handedness error remains on novel folds (chirality 96.6–98.3%).

## 8.5 Winner (A2) sampler/temperature sweep — accuracy vs aleatoric diversity

| sampler (S=200, K=5) | tm_mean | medoid | oracle | flip% | bond Å | chir% | RMSF Å | σ̄_d Å |
|---|---|---|---|---|---|---|---|---|
| **SDE τ=0.01** | **0.6397** | 0.6465 | 0.6750 | 10.8 | 0.047 | 98.0 | 1.46 | 0.56 |
| SDE τ=0.1 | 0.6366 | 0.6418 | 0.6766 | 11.7 | 0.048 | 98.0 | 1.62 | 0.66 |
| SDE τ=0.3 | 0.6328 | 0.6384 | 0.6782 | 12.1 | 0.050 | 97.9 | 1.81 | 0.78 |
| SDE τ=0.5 | 0.6287 | 0.6347 | 0.6796 | 12.2 | 0.052 | 97.7 | 1.92 | 0.85 |
| SDE τ=1.0 | 0.6202 | 0.6322 | 0.6753 | 11.7 | 0.058 | 98.4 | 2.24 | 1.04 |
| ODE | 0.6153 | 0.6344 | 0.6717 | 11.7 | 0.066 | 98.0 | 2.38 | 1.07 |

Smooth accuracy↔diversity trade-off (~0.02 TM per unit τ; oracle-of-5 flat at 0.675–0.680 —
the extra noise explores near-modes, not new folds). **τ=0.01 is the production operating
point**; τ ∈ [0.3, 0.5] if the uncertainty pipeline wants ~2 Å within-model spread.

## 8.6 Frozen-trunk pLDDT stage (Step 5) — calibrated on held-out test

`plddt_stage.yaml` on the A2 winner (compiled frozen trunk, bit-identity asserted; 100-step
τ=0.3 SDE samples; `complete_short_128` pool for error diversity; validating on the 174
valid monomers): CE 3.93 → 2.2, **val_plddt_spearman 0.424 → 0.484** (best at step 3000,
`plddt_best.pt`).

Final calibrated eval (A2 + pLDDT head, 344 test monomers, S=200, τ=0.01, K=5):
per-residue pLDDT vs true lDDT-Cα of the generated sample: **Spearman 0.492 / Pearson
0.582** (mean predicted confidence 0.674). Selective-prediction risk-coverage (proteins
ranked by mean predicted confidence):

| coverage | n | mean TM | mean conf |
|---|---|---|---|
| 100% | 344 | 0.639 | 0.674 |
| 80% | 275 | 0.729 | 0.707 |
| 60% | 206 | 0.812 | 0.727 |
| 40% | 138 | 0.841 | 0.740 |
| 20% | 69 | **0.866** | 0.748 |

The confidence head is genuinely selective: **+0.23 TM** from full coverage to the
top-20% most confident predictions.

## 8.7 Recommended next-phase budget (NOT executed — stopped per guardrails)

1. **Regime A, 3-seed deep ensemble (seeds 42/43/44)**: A1 was still climbing at 50k →
   extend Stage-1 to **100k steps** (~2.6 h/run compiled), Stage-2 15k as-is; ~8 h total
   for 3 seeds. Then `eval_ensemble` (K=16, S=200, τ=0.01, `--save-samples`) for the
   Law-of-Total-Variance epistemic/aleatoric decomposition — the ~11% held-out flip rate
   and the τ-spread curve above define the aleatoric floor the ensemble must beat.
2. **Mirror-flip residual**: the remaining ~11% held-out flips suggest a next-phase
   chirality-pressure increase on NOVEL folds (e.g. `lambda_chiral` 2 → 4 in Stage-1, or a
   short Stage-2.5 chirality-heavy ft); verify with `diag_chiral_timeline.py` on test.
3. **pLDDT**: retrain the head on the ensemble winner at `sample_steps 200` (paper value)
   for a final calibration pass; expected Spearman gain from the longer samples is modest.

---
# Phase 9 — Accuracy Push via Independent Equal-Wall-Clock Ablations (H1–H8)

**Status: IN PROGRESS — Wave 1 complete (H1–H5 scored), AFDB cache built, ESM2-3B+APC
cache extraction running. Zero `test` peeking during ablation selection: every rung
evaluates strictly on the 174 `valid` monomers (S=100, τ=0.01).**

Pre-registered hypotheses & prune rules were saved verbatim to
`mini_simplefold/runs/phase9_ablations/HYPOTHESES.md` BEFORE any run.

## 9.0 Protocol

Every ablation: fixed **20-minute active GPU training budget (1,200 s**,
excluding `torch.compile` warmup steps 0–5 and validation time), linear warmup
(1,000 steps) + **constant lr = 1.0e-4** (`min_lr_ratio: 1.0` — step-count
differences between faster and slower models are never confounded by cosine
decay), `seed: 42`, `compile: true`, validation on **all 174 valid monomers**
at 5/10/15/20-min active-wall-clock marks AND at equal-step milestones
(5k, 10k). New harness keys: `training.max_wall_seconds`, `val_wall_minutes`,
`val_step_milestones` (active time excludes compile warmup + validation).

## 9.1 Implementation (all toggleable, exact Phase-8 checkpoint compatibility)

* **Trunk capacity** (`model.d_model/n_layers/n_heads/dropout/esm_dropout/esm_dim`):
  arbitrary (d, L, H) + light dropout; `esm_dim` 1280 (650M) / 2560 (3B).
* **`restype` + static sequence/APC pair bias** (`use_restype`, `use_seq_pair_bias`,
  `use_apc_contacts`): 21-dim one-hot into the token stream; `StaticPairBiasEncoder`
  computes `[s_i + s_j (d_sq=64), a_i·b_j (rank=32)]` (+ APC 8 Gaussian RBFs over
  [0,1] + raw p, 9 ch) → LN → Linear(64) → SiLU → **zero-init** Linear(→ H),
  **once per unique protein BEFORE B_c expansion and BEFORE the sampling loop**
  (nearly free at train and inference).
* **SO(3)-equivariant self-conditioning** (`use_self_cond`, `self_cond_prob`):
  fixed-shape `x1_prev [B,L,3]` + `has_prev [B,1,1]` (0.0/1.0) at EVERY call →
  zero `torch.compile` graph breaks; strictly invariant/chiral 1D features of
  `x1_prev` (radius, projections onto `a0_hat`, chiral volumes with `n_glob`,
  `‖x1_prev − x_t‖`) + 20-RBF + signed-chiral pair channels in
  `PairBiasEncoder`, both through **zero-init** projections gated by `has_prev`
  (exact 0.0 contribution when `has_prev = 0`).
* **Variable-length + spatial crops** (`crop_len_min`, `spatial_crop_prob`):
  `L_c ~ UniformInt(crop_len_min, min(L, crop_len))`; spatial crops keep the
  `L_c` 3D-nearest valid residues around a random anchor, sorted by original
  index, with `segment_ids` broken at EVERY non-consecutive index jump and true
  `residue_index` feeding the pair-bias separation + RoPE.
* **AFDB SwissProt** (`prepare_afdb.py`): streamed `swissprot_pdb_v6.tar`
  (28.7 GB; members are gzipped PDBs), filters 30 ≤ L ≤ 128 / mean pLDDT > 85 /
  std < 15 / unbroken bonds, dedup by `seq_sha1`, **zero-leakage filter**
  (4-mer prefilter + Biopython `PairwiseAligner`, ≥ 30% identity to ANY of the
  426 unique valid/test monomers removed; catches synthetic 35% decoys —
  pinned in pytest).
* **ESM2-3B + APC cache** (`cache_esm.py --esm3b`): frozen Layer-36 `[L, 2560]`
  bf16 + pretrained contact-head APC `[L, L]` → `uint8` (`round(clamp(p,0,1)*255)`)
  in ONE forward per unique sequence; `{pool}.bin` + `{pool}.apc.bin` memmaps,
  sha1-keyed entries `[emb_off, L, apc_off]`.
* **Mixed 50/50 sampling** (`data.mix_split`, `data.mix_frac`):
  `MixedTrainDataset` + `MixedBatchSampler` (cluster-balanced within each side).

**Pytest: 105/105** (93 Phase-≤8 + 12 new in `test_phase9_upgrades.py`):
exact SO(3) equivariance **< 1e-4** and strict reflection breaking with
self-cond + seq-pair + restype + APC ALL active simultaneously; zero-init
identity (`has_prev = 0` → bit-identical outputs); spatial-crop alignment
(coords/restype/esm/apc from identical `idx`, segment breaks at every jump);
35%-identity decoy leakage catch; bf16 + `torch.compile` forward/backward
finiteness at **22.83M** (384/8/12) and **59.16M** (512/12/16) with checkpoint
round-trip; constant-LR protocol pin.

**Critical perf gotcha (found & fixed):** passing `residue_index [B, L]`
unconditionally costs **95 ms/step** compiled (174 vs 79 ms — per-sample RoPE
tables + `[B,L,L]` separation replace the shared `[L,L]` tables). Fix:
`residue_index` is shift-invariant for contiguous crops/full chains → the key
is emitted ONLY for spatial crops; all callers use `.get`. M0 fast path back to
**92.1 ms/step / 174k tok/s** (matches Phase-8 A1).

## 9.2 Wave-1 isolated ablations (existing ESM2-650M cache, zero re-cache)

| rung | ms/step | speed vs M0 | peak VRAM | steps@20m | tm@5k | tm@10k | tm@10m | tm@20m | Δ@20m | bond | chir% | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 (control) | 92.1 | 1.00 | 4.34 | 24,729 | 0.426 | 0.591 | 0.613 | **0.658** | — | 0.033 | 95.5 | control |
| A_opt | 86.2 | 1.07 | 4.37 | 26,030 | 0.451 | 0.612 | 0.642 | **0.672** | **+0.014** | 0.060 | 96.9 | **H1 KEEP (Confirmed)** |
| A_aug | 162.9 | 0.57 | 4.56 | 13,660 | 0.450 | 0.577 | 0.493 | 0.615 | −0.043 | 0.040 | 96.1 | **H2 PRUNE (Falsified)** |
| A_seqpair | 106.0 | 0.87 | 4.75 | 20,270 | 0.461 | 0.612 | 0.615 | 0.656 | −0.002 | 0.034 | 96.3 | **H3 PRUNE (Falsified)** |
| A_selfcond | 125.9 | 0.73 | 4.42 | 17,598 | 0.475 | 0.615 | 0.606 | 0.657 | −0.001 | 0.031 | 95.9 | **H4 PRUNE (override)** |
| A_scale55m | 171.0 | 0.54 | **7.98** | 11,697 | **0.547** | **0.624** | 0.566 | 0.639 | −0.019 | 0.032 | 97.6 | **H5 KEEP (equal-step rule)** |
| W1_combo | 229.2 | 0.40 | 8.12 | 8,167 | 0.516 | — | 0.456 | 0.609 | −0.049 | 0.085 | 95.5 | synergy check (see below) |

**Hypothesis scorecard (Wave 1):**

* **H1 (A_opt) — CONFIRMED / KEEP.** Δ@20m = **+0.014 ≥ +0.010** with
  chirality 96.9% ≥ 95% and bond 0.060 ≤ 0.06 Å (exactly at the gate). The
  (B_p=32, B_c=4) profile is also *faster* than M0 (86.2 vs 92.1 ms/step —
  larger GEMMs), so the win is pure ROI.
* **H2 (A_aug) — FALSIFIED / PRUNE.** Δ@20m = **−0.043**. Variable crops
  (48–128) cut the per-step valid-token count (mean L_c ≈ 88 vs 128) AND the
  spatial-crop `residue_index` path costs the compiled hot loop; dropout
  regularization needs a longer horizon than 20 min to pay off.
* **H3 (A_seqpair) — FALSIFIED / PRUNE.** Δ@20m = **−0.002**. Strong early
  equal-step lift (+0.035 @5k) but the ~15% step-time overhead of the static
  pair bias exactly cancels it by 20 min.
* **H4 (A_selfcond) — PARTIALLY CONFIRMED per the pre-registered rule, but
  PRUNED BY POST-HOC OVERRIDE (user decision, documented):** the
  pre-registered OR branch fired (equal-step +0.049 @5k; 15→20-min slope
  +0.017 vs +0.010), but the slope comparison is a **curve-position
  artifact** — it compares A_selfcond at steps 13.3k→17.6k against M0 at
  steps 18.5k→24.7k. At equal 10k steps A_selfcond is only **+0.003**
  above A_opt (0.615 vs 0.612) at **1.46× the step cost** (125.9 vs
  86.2 ms/step), and stacking it in W1_combo degraded both equal-step
  TM (0.516 vs A_scale55m's 0.547 @5k) and bond error (0.085 Å).
  **Verdict: PRUNE.**
* **H5 (A_scale55m) — PARTIALLY CONFIRMED / KEEP** (pre-registered OR branch):
  20-min Δ = −0.019, but equal-step lift **+0.121 @5k / +0.033 @10k ≥ +0.020**
  with a steeper late slope (+0.029 vs +0.010); VRAM 7.98 GiB < 10.5 at (16,8)
  — no (8,8)/(16,4) fallback needed. The 55M trunk is the clear per-step
  winner; at the 100k-step champion horizon (step parity, not wall parity) it
  is the capacity bet.
* **W1_combo (synergy check):** at the 20-min equal-wall-clock horizon the
  KEEP levers' slowdowns COMPOUND (229 ms/step, 2.5× M0) and the combo
  lands at 0.609 — below M0 and every individual rung on wall-clock.
  **Post-hoc decision (user): Wave-2 runs on the `A_opt` base instead** —
  an 8k-steps/20m base starves ablation signal-to-noise (especially for
  `B_afdb`), and the H4 override above removes the self-cond lever from
  the stack. The 55M capacity question is deferred to a **clean Step-4.5
  showdown** (`C_24m` vs `C_55m`, 40-min each) on the winning Wave-2
  stack, judged at 40-min wall-clock (Δ ≥ 0.000) OR equal-20k-steps
  (≥ +0.020 with a steeper 30→40-min slope).

**Wave-2 protocol (updated per the redirect):** `B_esm3b` = A_opt +
ESM2-3B Layer-36 (H6, compared against A_opt's 0.672); `B_apc` =
B_esm3b + APC contacts (H7); `B_afdb` = winner of {A_opt, B_esm3b,
B_apc} + 50/50 AFDB/PDB mixed sampling (H8). Pre-registered KEEP/PRUNE
thresholds for H6–H8 unchanged.

## 9.3 AFDB SwissProt short monomers (zero-leakage)

`swissprot_pdb_v6.tar` (28.7 GB, EBI; **v4 is no longer hosted**; members are
**gzipped** PDBs — the parser streams `tarfile` + `gzip` without unpacking
542k loose files onto drvfs):

| stage | count |
|---|---|
| scanned | 550,122 |
| quality pass (30 ≤ L ≤ 128, pLDDT mean > 85, std < 15, bonds 2–4.5 Å) | 55,046 |
| duplicates removed (`seq_sha1`) | 16,288 |
| **removed for ≥ 30% identity to valid/test** | **22,660** |
| **kept (unique, leak-free)** | **16,098** |

Length distribution (10-res bins): 30s: 1,748 · 40s: 1,333 · 50s: 1,601 ·
60s: 2,751 · 70s: 1,752 · 80s: 2,190 · 90s: 1,437 · 100s: 1,185 · 110s: 973 ·
120s: 1,128. Sidecar: `mini_simplefold/parsed/afdb_swissprot_128` (+ audit
json). Parse + filter wall-clock: **25.9 min**.

## 9.4 ESM2-3B Layer-36 + uint8 APC cache (Wave 2)

**Mandatory 64-sequence probe (length-stratified, L up to 512):** peak VRAM
**10.89 GiB < 13 GiB** (no GTT spill; weights cast bf16 → 5.6 GiB), 2,311
rows/s cold → projected **108.6 min ≤ 2.5 h**, footprint 71.82 GiB emb +
4.21 GiB APC → **all time-guard gates PASSED, no `pdb_crops_384` cap
needed**. `/mnt/d` free after: ~310 GiB.

*(extraction of pdb_crops_512 / valid / test / afdb_swissprot_128 pools in
progress — Wave-2 results appended below when complete)*

## 9.5 ESM2-3B + APC cache extraction (COMPLETE)

| pool | unique seqs | rows | emb GiB | APC GiB | time |
|---|---|---|---|---|---|
| pdb_crops_512 | 60,651 | 15,061,397 | 71.82 | 4.21 | 82.1 min |
| valid | 134 | 12,886 | 0.06 | <0.01 | 4 s |
| test | 186 | 17,345 | 0.08 | <0.01 | 4 s |
| afdb_swissprot_128 | 16,098 | 1,211,843 | 5.78 | 0.10 | 3.2 min |

Verification: all four pools readable (`[L, 2560]` bf16 + `[L, L]` uint8,
spot-checked), entry counts match, and **zero-leakage assertions pass**
(no valid/test sha1 appears in the train or AFDB pools). `/mnt/d` free
after: **314 GiB**. Weights cast bf16 (5.6 GiB VRAM); peak extraction
VRAM 10.89 GiB < 13 (probe).

## 9.6 Wave-2 isolated ablations (base = A_opt per the redirect)

| rung | ms/step | steps@20m | tm@5k | tm@10k | tm@10m | tm@20m | Δ@20m | bond | chir% | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| A_opt (base)  | 86.2  | 26,030  | 0.451 | 0.612 | 0.642 | **0.672** | — | 0.060 | 96.9 | (Wave-1 KEEP) |
| B_esm3b       | ~93   | 18,906  | 0.450 | 0.620 | 0.587 | **0.673** | +0.001 | 0.070 | 97.1 | **H6 PRUNE (Falsified)** |
| B_apc         | ~172  | 7,794   | 0.478 | —     | 0.461 | 0.560 | **−0.113** | 0.133 | 80.6 | **H7 PRUNE (Falsified)** |
| B_afdb        | ~92   | 20,054  | 0.449 | 0.571 | 0.546 | 0.640 | **−0.033** | 0.104 | 96.3 | **H8 PRUNE (Falsified)** |

* **H6 (B_esm3b) — FALSIFIED / PRUNE.** 20-min Δ vs A_opt = **+0.001**
  (0.6729 vs 0.6719 — a statistical tie), far below the +0.020
  confirmation target and the +0.008 KEEP gate. Equal-step +0.008 @10k
  (0.620 vs 0.612) does not justify 2× the cache footprint (77.9 vs
  35.9 GiB) for the champion. The frozen 650M Layer-33 representation
  is already sufficient at this scale/horizon.
* **H7 (B_apc) — FALSIFIED / PRUNE.** 20-min Δ vs B_esm3b = **−0.113**.
  The static APC bias costs ~1.8× step time (the `[B_p, L, L, 9]` RBF
  expansion + LN over 105 pair channels per step) and its zero-init
  projection cannot learn to exploit the contact prior within 20 min —
  the rung spends the whole budget below 0.56 with degraded bond
  (0.133 Å) and chirality (80.6%).
* **H8 (B_afdb) — FALSIFIED / PRUNE.** 20-min Δ vs B_esm3b = **−0.033**
  (and bond 0.104 vs 0.070). At this horizon the 50/50 AFDB mix halves
  the experimental-PDB gradient supply with high-confidence *predicted*
  structures; the equal-step curve (0.571 vs 0.620 @10k) shows the
  dilution is real, not a throughput artifact. (A distilled-data payoff
  would need a much longer horizon — out of the 20-min ROI scope.)
* **W2_best = B_esm3b (0.6729)** — by the winner-selection convention
  (highest 20-min val_tm), a statistical tie with A_opt (0.6719).

**Wave-2 loader fix (regression-tested):** `MixedBatchSampler` yields
index LISTS and must be wired as `batch_sampler=` (a plain `sampler=`
feeds whole lists into `dataset[__getitem__]`); `batch_size/shuffle/
sampler/drop_last` must be omitted entirely in that branch.

## 9.7 Lean closure: honest timer, /mnt/d I/O, APC fast path (user intervention 3)

**Step 1 — wall-clock timer audit & fix.** The Phase-9.0–9.6 budgets
measured HOST-side time: with async kernel launches the host runs ~2×
ahead of the GPU (syncing only every 10 steps at the logging `.item()`),
so a "1,200 s" budget bought ~2× true GPU wall (A_opt: 26,030 steps ×
~94 ms ≈ 2,447 s). **Fix:** a per-step `torch.cuda.synchronize()` at the
step boundary — `active_train_s` now measures TRUE training wall time —
plus an explicit `data_ms_per_step` column (DataLoader wait + H2D) in
the CSV and log lines. All runs from `B_apc_fast` onward are honest.

**Step 1 — /mnt/d I/O probe** (real hot loop, real drvfs reads, 3B cache,
50 steady steps, GPU-drained medians):

| (B_p, B_c) | workers | ms/step | data wait | wait % | tok/s |
|---|---|---|---|---|---|
| (32, 4) | 2 | 155.3 | 44.0 ms | **28.4%** | 92,402 |
| (32, 4) | 4 | 104.7 | 0.9 ms | 0.9% | 141,118 |
| **(16, 8)** | **2** | **103.9** | **0.9 ms** | **0.8%** | **141,339** |
| (16, 8) | 4 | 104.0 | 0.9 ms | 0.8% | 141,125 |

The (32,4)/w=2 profile used by the Wave-2 rungs lost **28.4%** of every
step to drvfs read waits (the B_esm3b step deficit). **Locked:
(16,8) w=2** (statistically tied with (32,4) w=4; fewer workers, the
Phase-8 profile). `prefetch_factor=4` added to all loaders.

**Step 2 — APC-only fast path.** `StaticPairBiasEncoder` with
`use_seq_pair_bias: false` now builds ONLY
`Linear(9→16) → SiLU → zero-init Linear(16→H)` (9 channels = 8 Gaussian
RBFs + raw p; no s/t/a/b projections, no 105-ch LayerNorm — pytest pins
the exact parameter count and their absence, plus equivariance < 1e-4
and reflection breaking with the APC-only bias). The `.apc.bin` crop
slicing was verified cheap: `apc[sel][:, sel]` copies at most
`L_c × L_src` uint8 rows (64 KB) — never the full matrix.

**Step 2 — overhead check: +30% (FAILS the ≤ +15% gate).** Clean
100-step compiled medians: B_esm3b 91.9–103.6 ms/step vs B_apc_fast
124.4–134.5 ms/step. Three fixes attempted, none recovered it:
(1) the static-bias add moved INSIDE the `PairBiasEncoder` fp32 island
(was an outer-graph `[B,H,L,L]` fp32 add), (2) the static-pair encoder
compiled (`train.py` installs `model._compiled_static_pair`; parameters
shared → EMA/state_dict clean), (3) the `p.max() > 1.5` uint8 detection
replaced by a dtype check (killed a per-step host-device sync).
Isolation (synthetic, detached-bias): ~+38 ms from graph presence +
~25 ms from the grad path. **Root cause: graph topology** — a second
differentiable `[B_p,H,L,L] → expand(B_c) → add` branch forces Inductor
to materialize the `[B,H,L,L]` grad split and run a strided
`view(B_p,B_c,H,L,L).sum(dim=1)` backward reduction.

**Step 3 — clean 20-min B_apc_fast (honest timer, (16,8) w=2):**

| rung | ms/step | steps@20m | tm@5k | tm@10m | tm@15m | tm@20m | bond | chir% |
|---|---|---|---|---|---|---|---|---|
| B_apc_fast | ~127 | 9,464 | 0.479 | 0.469 | 0.535 | **0.572** | 0.106 | 87.9 |

**Branch rule (user intervention 4):** `val_tm @ final` = 0.572 < 0.640
AND `val_tm @ 20m` = 0.572 < 0.681 → **Branch A: H7 PRUNE permanently**
(no direct-concat bypass needed). The APC prior's early equal-step
flicker (0.479 vs 0.450 @5k) does not survive: under the honest timer
APC ends 20 min at 0.572 with degraded bond (0.106) and chirality
(87.9%). **W2_best = opt + esm3b.**

*(Note: the §9.2/§9.6 tables above were measured under the OLD
host-side timer — their wall-clock budgets were effectively ~2× and
their ms/step columns undercount; the equal-step columns and all
KEEP/PRUNE verdicts stand, and the honest-timer runs above supersede
the wall-clock columns.)*

## 9.8 Step-4 capacity showdown (honest 40-min wall, W2_best = opt + esm3b)

| rung | ms/step | data wait | VRAM | steps@40m | tm@10k | tm@10m | tm@20m | tm@30m | tm@40m | 30→40 slope | bond | chir% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C_24m (384×8) | 97.9 | 0.8% | 4.4 | 24,520 | 0.564 | 0.491 | 0.619 | 0.670 | **0.680** | +0.010 | 0.063 | 97.5 |
| C_55m (512×12) | 197.5 | 0.8% | 8.0 | 12,153 | **0.656** | 0.385 | 0.573 | 0.645 | 0.662 | +0.017 | 0.072 | 97.0 |

**Capacity KEEP rule:** C_55m at 40 min = 0.662 vs C_24m 0.680 →
**Δ = −0.018 < 0.000** ✗; the equal-20k-steps clause cannot fire (C_55m
reached only 12,153 steps). → **KEEP 24M.** *Honest caveat for the
sign-off decision:* the 55M's equal-step lift at 10k is **+0.092**
(0.656 vs 0.564) — at 100k-step parity it would likely win, but at
**2.0× the wall cost** (197.5 vs 97.9 ms/step → 5.5 h vs 2.8 h per
100k run, and 2× again per ensemble seed). The pre-registered rule
optimizes accuracy-per-hour; a step-parity champion is a legitimate
alternative if the user prefers raw accuracy over ensemble breadth.

**Loader-profile note (user question during the showdown):** C_24m's
equal-step trail vs the old B_esm3b run (0.564 vs 0.620 @10k) is the
**(16,8) vs (32,4)** profile: the I/O probe's throughput tie
(103.9 vs 104.7 ms/step) hides that (32,4) draws **2× the unique
proteins per step**. `champion_v2` therefore uses **(32,4) w=4**
(equal throughput, 2× gradient diversity — the profile B_esm3b's
0.620@10k / 0.673@18.9k curve was measured on).

## 9.9 Final Phase-9 hypothesis scorecard (H1–H8 + capacity)

| id | lever | verdict | evidence |
|---|---|---|---|
| H1 | A_opt profile/schedule | **KEEP (Confirmed)** | +0.014 @20m AND faster (86.2 vs 92.1 ms/step) |
| H2 | A_aug var/spatial crops + dropout | PRUNE (Falsified) | −0.043 @20m |
| H3 | A_seqpair static seq bias + restype | PRUNE (Falsified) | −0.002 @20m (early lift eaten by 15% overhead) |
| H4 | A_selfcond SO(3) self-conditioning | **PRUNE (user override)** | slope rule = curve-position artifact; +0.003 @10k at 1.46× cost |
| H5 | A_scale55m capacity | superseded by Step-4 | see C_24m/C_55m below |
| H6 | B_esm3b ESM2-3B | PRUNE as a *lever*; **locked as floor** (user) | +0.001 @20m (tie); kept for the champion |
| H7 | B_apc / B_apc_fast APC contacts | **PRUNE (Branch A, permanent)** | 0.572 @9.4k/20m < 0.640/0.681; +30% step overhead (graph topology) |
| H8 | B_afdb AFDB mix | PRUNE (Falsified) | −0.033 @20m, bond 0.104 |
| — | C_24m vs C_55m capacity | **KEEP 24M** | 0.680 vs 0.662 @40m (Δ −0.018); 55M equal-step +0.092 @10k documented |

## 9.10 Pruned `champion_v2.yaml` — awaiting sign-off (NOT launched)

**Stack:** A_opt hyperparams (`(B_p=32, B_c=4)` w=4, `t_logit 0.2/1.4`,
`lambda_chiral 0.5`, `lambda_lddt 1.5`) + ESM2-3B Layer-36 (`esm_dim
2560`, cache `/mnt/d/mini_simplefold_cache_3b`) + **24M trunk
(384×8×12)** + Phase-8 sampler (SDE τ=0.01, η=0.05, 2-decade log grid,
S=200). Everything else PRUNED.

**10-step compiled probe (100 steady steps, honest timer):**
**100.0 ms/step, 0.8% DataLoader wait, 4.42 GiB peak VRAM, 149k tok/s.**

| budget | projected wall (training only) | incl. validations (~40 × ~35 s) |
|---|---|---|
| 100k steps | **2.78 h** | ~3.2 h |
| 150k steps | 4.17 h | ~4.7 h |
| 3-seed ensemble (100k × 3) | 8.3 h | ~9.7 h |
| 5-seed ensemble (100k × 5) | 13.9 h | ~16.2 h |

**Launch command (awaiting sign-off):**

```
PYTHONPATH=$(pwd) python -m mini_simplefold.train \
    --config mini_simplefold/configs/champion_v2.yaml \
    2>&1 | tee mini_simplefold/runs/champion_v2.log
```

**Phase 9 STOPS here per guardrail** — no `test` evaluation was run on
any ablation; the champion launch, its Stage-2 finetune, the test-set
evaluation, and the multi-seed ensemble all await explicit sign-off.

---

# 10. Phase 10 — True Non-Equivariant SimpleFold Benchmark

## 10.1 Pre-Registered Protocol

Phase 10 tested strictly non-equivariant architectures against the two
Phase-9 SO(3) champions under a 40-minute active-wall-clock protocol:
- constant `lr = 1e-4` after 1,000 warmup steps;
- seed `42`;
- ESM2-3B cache `/mnt/d/mini_simplefold_cache_3b`;
- PDB crop pool `pdb_crops_512`;
- frozen `esm_dim = 2560`;
- `t_mu = 0.2`, `t_sigma = 1.4`, `lambda_lddt = 1.5`,
  `lambda_chiral = 0.5`, `use_rigid_align = true`;
- validation on all 174 ProteinFlow `valid` monomers at
  10/20/30/40 min and 10k/20k steps;
- final non-equivariant comparison at `S = 200`, `tau = 0.01`, `K = 5`
  for SDE and ODE;
- no `test` peeking in Phase 10.

The higher of C_24m and C_55m at the 40-minute wall mark was the
pre-registered target:

$$T_{\text{champ}} = \max(0.6804, 0.6623) = 0.6804.$$

The viability gate required, simultaneously:
- chirality R% ≥ 90.0%;
- mirror flip percentage ≤ 15.0% and
  `tm_mirror_inv - tm_mean <= 0.020`;
- CA-CA bond error ≤ 0.08 Å;
- clash ≤ 0.05.

## 10.2 Appendix C.2 Rigid Alignment and Step-1 Tests

Implemented `kabsch_align_proper(src, dst, mask)` in fp32 under
`torch.no_grad()` in [mini_simplefold/flow.py](mini_simplefold/flow.py).
The implementation:
1. centers each masked atom cloud to zero CoM;
2. computes covariance `H = src_c.T @ dst_c`;
3. applies SVD `H = U S V.T`;
4. enforces `det(R) = +1` by flipping the last column of `V` when
   `det(V @ U.T) < 0`;
5. returns a zero-CoM aligned cloud and never updates gradients through
   the alignment.

`flow.use_rigid_align` defaults to `false` and is wired into
`training_step` when enabled:
- `x1_hat = x_t + (1-t)*v_pred`;
- `x1_aligned = kabsch_align_proper(x1, x1_hat.detach(), valid)`;
- the FM target is recomputed as `x1_aligned - eps`;
- LDDT and chirality remain against the original `x1`.

The non-equivariant `Linear(d -> 3)` velocity head is now masked and
centered to zero CoM over valid residues.

Test evidence:
- [mini_simplefold/tests/test_rigid_align.py](mini_simplefold/tests/test_rigid_align.py):
  **8/8 passed**, covering exact SO(3) recovery, reflection refusal,
  no Kabsch gradients, padding, [B,L,3] and [B,5L,3] shapes, and
  finite bf16/compile gradients;
- after the Phase-10 Step-1 changes, the full existing `mini_simplefold`
  suite was green: **116/116 passed**.

## 10.3 Candidate Probes

| Candidate | Params | `(B_p,B_c)` | ms/step | Peak VRAM | `ca_local` or full LDDT |
|---|---:|---|---:|---:|---|
| NE1_strict_85m | 90.0M | (16,8) | 147.2 | 6.35 GiB | residue only |
| NE2_pairbias_55m | 59.4M | (16,8) | 184.6 | 7.91 GiB | residue only |
| NE3_backbone_5atom | 62.2M | (16,8) | 395.9 | 12.72 GiB | full all-5-atom spilled |
| NE3_backbone_5atom | 62.2M | (16,8) | 370.2 | 11.20 GiB | ca_local spilled |
| NE3_backbone_5atom | 62.2M | (8,8) | 239.2 | 6.25 GiB | ca_local fits |
| NE3_backbone_5atom | 62.2M | (16,4) | 244.1 | 6.28 GiB | ca_local fits |

NE3 used `(8,8)` for the smoke run, preserving `B_c = 8` for independent
proper-rotation averaging while staying below the 10.5 GiB guardrail.

## 10.4 NE1 — Strict SimpleFold-100M Residue Trunk

NE1 was a C-alpha-only, pure-1D attention, non-equivariant 768-dim / 8
layer / 12-head trunk with no chiral 1D features.

10-minute mark:
- val_tm 0.1576;
- chirality R% 49.51%;
- RMSD 11.51 Å;
- bond err 4.4025 Å;
- clash 2.4813.

20-minute mark:
- val_tm 0.1752;
- gain from 10m to 20m `+0.0176`;
- chirality R% 49.09%;
- RMSD 10.99 Å;
- bond err 4.5527 Å;
- clash 1.8232.

The registered early-stop rule was triggered: at 20 min,
`val_tm < 0.18` and 10→20m gain was below `+0.02`. NE1 was stopped at
step 7443 and classified as a **rotation-gate collapse**. It did not
receive final SDE/ODE `K=5` evaluation.

## 10.5 NE2 — Proteina + SimpleFold Pair-Bias Trunk

NE2 used a non-equivariant C-alpha trunk, d=512, 12 layers, 16 heads,
PairBiasEncoder, signed chiral pair features, signed chiral 1D features,
and Fourier coordinate input.

### 10.5.1 40-Minute Wall Marks

| Step/mark | val_tm | RMSD | GDT | bond Å | clash | chirality R% |
|---|---:|---:|---:|---:|---:|---:|
| 10m / 3128 | 0.4248 | 7.623 | 0.366 | 0.2741 | 0.0365 | 56.18 |
| 20m / 6240 | 0.6278 | 4.489 | 0.566 | 0.1568 | 0.0121 | 96.09 |
| 30m / 9332 | 0.6667 | 4.056 | 0.608 | 0.1141 | 0.0055 | 98.02 |
| 10k / 10000 | 0.6702 | 4.046 | 0.613 | 0.1039 | 0.0049 | 97.32 |
| **40m / 12428** | **0.6788** | **3.957** | **0.623** | **0.0836** | **0.0039** | **97.28** |

The 30→40m gain was `+0.0121` TM, versus C_55m's `+0.0177` over
30→40m and C_24m's `+0.0100` over 30→40m in the 40-minute wall run.
The actual validation regime changed slope calculation; NE2 exceeded
C_55m at all comparable marks and led C_55m at 20k-equivalent / 10k
comparisons.

### 10.5.2 Final SDE Evaluation

NE2's EMA `best.pt` was evaluated on all 174 `valid` monomers at
`S=200, tau=0.01, K=5`, SDE:

- tm_mean 0.6756;
- tm_medoid 0.6783;
- tm_oracle 0.7000;
- tm_mirror_inv 0.6761;
- mirror_flip_pct 2.6437%;
- bond_len_err 0.0811 Å;
- clash 0.0042;
- chirality R% 97.2526%;
- RMSD 3.9224 Å;
- RMSF 0.8103 Å;
- sigma_bar_d 0.4510.

The mirror-invariant difference was:

$$0.676148-0.675563 = 0.000585 \le 0.020.$$

Mandatory-gate status:
- chirality R%: PASS;
- mirror flip / mirror-invariant difference: PASS;
- bond err: **FAIL narrowly** (0.0811 > 0.080);
- clash: PASS.

Therefore NE2 failed 1/4 of the mandatory viability gates and could not
be declared a gate-passing production recommendation, despite otherwise
matching C_24m closely on TM and folding geometry.

### 10.5.3 ODE Cross-Check

NE2 ODE `S=200, K=5`:
- tm_mean 0.5683;
- tm_medoid 0.5976;
- tm_oracle 0.6314;
- tm_mirror_inv 0.5697;
- mirror_flip_pct 4.9425%;
- bond_len_err 0.1452 Å;
- clash 0.01475;
- chirality R% 97.4349%;
- RMSF 2.7339 Å;
- sigma_bar_d 1.7639.

This confirms the SDE, not ODE, is the viable Phase-10 sampler regime.

## 10.6 Champion Final Comparison

Both champions were re-evaluated on all 174 `valid` monomers at
`S=200, tau=0.01, K=5`, SDE:

| Architecture | tm_mean | medoid | oracle | mirror_inv | flips | bond Å | clash | chir R% | RMSF | sigma_d |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_24m SO(3) | 0.6777 | 0.6825 | 0.7018 | 0.6787 | 4.023% | 0.0621 | 0.0044 | 97.773 | 1.040 | 0.5145 |
| C_55m SO(3) | 0.6566 | 0.6631 | 0.6866 | 0.6578 | 3.908% | 0.0701 | 0.0103 | 97.253 | 1.114 | 0.5736 |

The final NE2-vs-champion deltas on `tm_mean` were:

- NE2 0.6756 vs C_24m 0.6777: `-0.0021`;
- NE2 0.6756 vs C_55m 0.6566: `+0.0190`.

## 10.7 NE3 — 5-Atom Hierarchical Backbone

NE3 implementation and sidecar evidence:
- `crd_bb` was verified as `(N, C, CA, O)` / canonical `RAW_TO_CANON
  [0,2,1,3]`;
- canonical sidecar stores `[N, CA, C, O, vCB]`;
- `/mnt/d/mini_simplefold_parsed_bb5/` used 3.7 GiB;
- train/valid/test bb5 sidecars contained 57.548M / 2.833M /
  2.201M rows respectively;
- zero chain parsing errors;
- 100% CORN-sign L-tetra consistency over reported residues;
- ESM2-3B cache attachment was verified in the bb5 data smoke;
- first 113-residue valid item had N-CA median 1.457 Å and vCB-CA
  median 1.521 Å.

NE3 test coverage:
- [mini_simplefold/tests/test_bb5.py](mini_simplefold/tests/test_bb5.py):
  **11 CPU tests passed**, 1 CUDA compile test deselected in the
  non-GPU test run;
- tests cover ideal ref geometry, vCB/CORN sign, crd_bb reordering,
  4D axial RoPE, local masking, grouping/ungrouping, rigid alignment,
  banded LDDT, finite gradients, and checkpoint round-trip.

A full all-5-atom 640×640 Smooth-LDDT mode exceeded VRAM at
12.72 GiB; a `ca_local` fallback (full CA-CA LDDT plus
`|i-j| <= 12` all-atom band) exceeded VRAM at 11.20 GiB for
(16,8). `(8,8)` fit at 6.25 GiB / 239 ms per step and was selected.

The 32-protein, 1500-step smoke did not pass:

| step | val_tm | RMSD | bond Å | clash | chirality R% |
|---|---:|---:|---:|---:|---:|
| 250 | 0.1496 | 9.883 | 1.2754 | 0.2767 | 60.77 |
| 500 | 0.3257 | 6.988 | 0.8699 | 0.0929 | 68.46 |
| 750 | **0.3657** | 6.552 | 0.7051 | 0.0863 | 55.38 |
| 1000 | 0.3545 | 6.595 | 0.6448 | 0.0998 | 64.62 |
| 1250 | 0.3318 | 6.949 | 0.6187 | 0.1221 | 74.62 |
| 1500 | 0.3509 | 6.803 | 0.5965 | 0.0997 | 63.08 |

Peak smoke val_tm was 0.3657, below the required 0.70 gate, and the
smoke also showed bond/clash failures. Per guardrail, the 40-minute NE3
full-data benchmark was **not launched** and no production training was
started.

## 10.8 Explicit Decision Matrix Verdict

### NE1
**FALSIFIED AT CONSUMER SCALE / rotation-gate collapse.**
- mandatory gate: FAIL (chirality 49%, bond 4.55 Å, clash 1.82);
- 20m val_tm 0.1752 below 0.18;
- 10→20m gain 0.0176 below 0.020;
- early-stop rule triggered exactly as pre-registered.

### NE2
**VIABLE SECONDARY / tradeoff candidate; NOT a full gate pass.**
- chirality: PASS;
- mirrors: PASS;
- bond err: FAIL narrowly by 0.0011 Å;
- clash: PASS.
- 40m val_tm 0.6788 trails C_24m 0.6804 by 0.0016 TM;
- SDE K=5 tm_mean 0.6756 trails C_24m 0.6777 by 0.0021;
- NE2 beats C_55m tm_mean by 0.0190;
- NE2 reaches 0.6702 at the 10k step mark and 0.6788 at 40m;
- ODE does not reach parity (tm_mean 0.5683).

A strict mandatory-gate verdict is therefore **not recommendation**.
NE2 is a viable tradeoff only if the 0.0811 Å bond difference is accepted,
otherwise C_24m remains the accuracy and gate winner. It does not trigger
a full recommended non-equivariant champion verdict because it fails the
all-4 mandatory gate.

### NE3
**FALSIFIED before full-scale run.**
- smoke peak tm 0.3657 < 0.55;
- mandatory gate unverified and clearly negative in local geometry;
- no 40-minute run, final evaluation, or 100k+ training.

## 10.9 Pytest / Sidecar Verification Summary

- Step-1 rigid-align suite: 8/8 passed;
- existing full suite after rigid alignment: 116/116 passed;
- 5-atom CPU suite: 11/11 passed, 1 CUDA compile test was deselected
  in the last CPU-only run;
- crd_bb order passed bond audit (N-CA 1.46, CA-C 1.52,
  C-O 1.23, peptide C-N 1.33 Å within pre-registered tolerance);
- bb5 sidecar: 3.7 GiB on `/mnt/d`, 0 parsing errors,
  100% L-CORN over reported residues;
- no test-split checkpoint selection or test-split peeking occurred.

## 10.10 Recommended Production Spec

Do not overwrite [mini_simplefold/configs/champion_v2.yaml](mini_simplefold/configs/champion_v2.yaml).
The Phase-9 C_24m SO(3) champion remains the recommended production
architecture for sign-off: it passes all local-geometry gates and has the
strongest final SDE tm_mean (0.6777) on the 174 valid monomers.

Recommended Phase-10 follow-up specification, not launched:
- **NE2_pairbias_55m** as the strict non-equivariant comparison winner;
- d=512, 12L, 16H, PairBias + signed chiral pair/1D features;
- (16,8) batching, 184.6 ms/step, 7.91 GiB probe;
- SDE 200 steps / tau 0.01 / K=5 final evaluation;
- reduce bond error before production by >=0.0011 Å and re-pass 4/4
  gates; no sign-off is implied by the Phase-10 40-minute run;
- wall projections should use the measured 2400s run plus validation,
  with 100k/150k and ensemble selections awaiting an explicit user
  decision.

**Phase 10 STOPPED before NE3 full data / production training per the
smoke failure and user's stop instruction.**
