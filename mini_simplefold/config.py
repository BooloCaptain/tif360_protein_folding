"""Typed configuration for the Mini-SimpleFold experiment.

A single YAML file maps onto nested dataclasses (same convention as
``flow_folding.config`` / ``lora_baseline.config``). Unknown keys are
rejected loudly.

Defaults implement strict SimpleFold: pure 1D attention (no pair bias),
independent Gaussian coupling (no Kabsch OT), logit-normal t schedule,
Langevin SDE sampling at tau = 0.01.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class DataConfig:
    dataset_dir: str = "/mnt/d/proteinflow_data/proteinflow_20230102_stable"
    train_split: str = "train"
    val_split: str = "valid"
    eval_split: str = "test"
    min_len: int = 30
    max_len: int = 128
    monomers_only: bool = True          # true single-chain biounits only
    max_missing_frac: float = 0.10      # per-chain missing-residue fraction
    min_bond_len: float = 2.0          # A; outside -> internal gap
    max_bond_len: float = 4.5          # A
    coord_scale: float = 10.0          # A per unit of normalized space
    pad_multiple: int = 32             # collate pads L_max to this grid
    num_workers: int = 2
    # Contiguous random crop for long chains (Regime A pdb_crops pools):
    # when set and L > crop_len, a random crop_len window with local
    # missing fraction <= max_missing_frac is emitted (fallback: the
    # best-coverage window). None disables cropping.
    crop_len: Optional[int] = None
    # Phase-9 A_aug: variable crop lengths. When > 0 and L > crop_len,
    # the contiguous window length is sampled UniformInt(crop_len_min,
    # min(L, crop_len)) instead of fixed crop_len (0 -> fixed crop_len,
    # backwards compatible).
    crop_len_min: int = 0
    # Phase-9 A_aug: spatial (SimpleFold App. A / Boltz-1) crop
    # probability when L > crop_len: pick a random valid anchor residue
    # and keep the L_c 3D-nearest valid residues (sequence order
    # preserved via sorted original indices; segment_ids break at every
    # non-consecutive index jump; true residue_index is passed to the
    # pair-bias relative separation and RoPE).
    spatial_crop_prob: float = 0.0
    # Sample uniformly over ProteinFlow cluster ids (then uniformly a
    # chain inside the cluster) so over-represented families do not
    # dominate gradients.
    cluster_balanced: bool = False
    # Informational pool name (e.g. pdb_crops_512); the cache pool is
    # selected by cache.split.
    pool: str = ""
    # Per-split VALIDATION filter overrides (None -> inherit). Stage-1
    # crop pools train on all-chain crops but validate on the exact
    # short-monomer target distribution (174 valid monomers).
    val_monomers_only: Optional[bool] = None
    val_max_len: Optional[int] = None
    val_crop_len: Optional[int] = None      # 0 disables cropping for val
    # Parsed sidecar (compact per-split arrays; raw ProteinFlow files are
    # never mutated). Built by ``python -m mini_simplefold.prepare_data``.
    parsed_dir: str = "mini_simplefold/parsed"
    val_max_proteins: int = 32          # fixed validation subset size
    # Fixed-length padding for zero-recompile torch.compile: pad every
    # TRAINING batch to crop_len (or max_len when crop_len is unset) so
    # Inductor never sees variable shapes (defaults to true when
    # training.compile: true -- see load_config).
    pad_to_max_len: bool = False
    # Phase-9 B_afdb: optional SECOND training split (e.g. the leak-
    # filtered AFDB SwissProt sidecar 'afdb_swissprot_128') mixed into
    # every batch at ``mix_frac`` (0.5 = 50/50 with the primary split;
    # cluster-balanced within each side).
    mix_split: str = ""
    mix_frac: float = 0.5
    # Phase-10 NE3: 5-atom backbone sidecar (N, CA, C, O, vCB) built by
    # mini_simplefold.prepare_backbone (v1 offsets reused verbatim ->
    # the ESM2-3B cache attaches with zero re-extraction).
    bb5: bool = False
    parsed_bb5_dir: str = "/mnt/d/mini_simplefold_parsed_bb5"
    # Phase-10 NE3 smoke check: restrict the TRAIN dataset to the first
    # N filtered records (0 = off; mechanical overfit test only -- the
    # 40-min benchmark runs keep the full split).
    max_train_proteins: int = 0


@dataclass
class CacheConfig:
    enabled: bool = True
    dir: str = "mini_simplefold/cache_mini"
    min_free_gb: float = 8.0            # host-disk safety margin (WSL-aware)
    # Cache pool name (file stem). Empty -> the dataset split name.
    # Regime pools share ONE sequence-deduplicated cache, e.g.
    # cache.split: pdb_crops_512 covers complete_short_128 and
    # strict_monomers_128 lookups as subsets.
    split: str = ""


@dataclass
class ModelConfig:
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 12
    ffn_mult: float = 2.667             # SwiGLU hidden = ffn_mult * d_model
    dropout: float = 0.0
    rope_base: float = 10000.0
    # 3D Fourier coordinate encoder
    n_freqs: int = 16                   # log-spaced sinusoidal frequencies
    # Pair-bias encoder (use_pair_bias: true only)
    use_pair_bias: bool = False          # strict SimpleFold default
    rbf_bins: int = 20
    rbf_max_dist: float = 30.0          # A
    rel_sep_clamp: int = 32
    pair_hidden: int = 64
    # QK-normalization (RMSNorm on Q/K per head before RoPE; SimpleFold
    # Section 2.3) for full-scale training stability.
    use_qk_norm: bool = False
    # SO(3)-chiral inputs (close the mirror-flip gap): signed local-
    # binormal pair orientation s_ij inside PairBiasEncoder (only when
    # use_pair_bias: true) and multi-scale signed triple products
    # c_i^(k), k in {1,2,4}, added to the 1D coordinate embedding.
    use_chiral_pair_bias: bool = True
    use_chiral_1d: bool = True
    # Global-anchor SO(3) I/O adapter: strictly SO(3)-equivariant,
    # reflection-breaking input encoder + polar/axial velocity head
    # (replaces the non-equivariant Fourier(x_t) encoder and the
    # Linear(d_model -> 3) readout). False keeps the Phase-<=6
    # architecture bit-compatible with existing tests/checkpoints.
    so3_equivariant: bool = False
    num_anchors: int = 16              # must be even (paired pseudovectors)
    # Decoupled pLDDT confidence head
    use_plddt_head: bool = True
    plddt_bins: int = 50
    plddt_heads: int = 4
    # Frozen ESM input width (1280 = ESM2-650M Layer-33, 2560 = ESM2-3B
    # Layer-36; Phase-9 B_esm3b).
    esm_dim: int = 1280
    # Light dropout on the projected ESM token stream (Phase-9 A_aug;
    # model.dropout covers residual/attention/FFN dropout).
    esm_dropout: float = 0.0
    # Phase-9 A_seqpair: 21-dim restype one-hot (20 standard AAs + UNK)
    # projected Linear(21 -> d) and summed into the ESM token stream
    # once per unique protein.
    use_restype: bool = False
    # Phase-9 A_seqpair: static sequence-pair bias -- project esm_feat
    # into s_i, s_j (d_sq) + low-rank bilinear a_i, b_j (rank), form
    # [s_i + s_j, a_i * b_j] -> [B_p, L, L, n_heads] ONCE per unique
    # protein BEFORE B_c expansion (nearly free at train + inference).
    use_seq_pair_bias: bool = False
    seq_pair_dim: int = 64
    seq_pair_rank: int = 32
    # Phase-9 B_apc: pretrained ESM2-3B APC contact probabilities
    # ([L, L] uint8-cached) embedded with 8 Gaussian RBFs over [0, 1] +
    # raw probability (9 channels) and concatenated into the static
    # pair feature tensor.
    use_apc_contacts: bool = False
    apc_rbf_bins: int = 8
    # Phase-9 A_selfcond: SO(3)-equivariant self-conditioning. forward()
    # always accepts fixed-shape x1_prev [B, L, 3] + has_prev [B, 1, 1]
    # (0.0/1.0) so torch.compile sees zero graph breaks; the previous
    # clean estimate feeds strictly invariant/chiral 1D features and
    # RBF + signed-chiral pair channels through ZERO-init projections.
    use_self_cond: bool = False
    # Phase-10 NE3 (SimpleFold Section 2.3 / Table 5): 1-block local-
    # attention Atom Encoder / Decoder around the residue trunk.
    atom_dim: int = 256               # d_a
    atom_heads: int = 4               # head_dim = 64 -> 4D axial RoPE
    atom_window: int = 16             # local mask: |i - j| <= 16 residues


@dataclass
class FlowConfig:
    # Timestep distribution. SimpleFold paper (arXiv:2509.18480, Eq. C.2):
    # p(t) = 0.98 * logistic-normal(mu=0.8, sigma=1.7) + 0.02 * U(0,1) --
    # shifted toward CLEAN data (t=1, ~21% mass above t=0.9) because
    # protein generation is coarse-to-fine; oversampling near the data
    # manifold drives refined structures.
    t_dist: str = "logit_normal"        # logit_normal | beta
    t_unif_mix: float = 0.02
    t_logit_mu: float = 0.8
    t_logit_sigma: float = 1.7
    t_beta_a: float = 1.9
    t_beta_b: float = 1.0
    t_eps: float = 1e-4                 # clamp to [t_eps, 1 - t_eps]
    # Coupling
    use_kabsch_ot: bool = False          # ablation only; independent eps is
    # required for the exact Tweedie score identity.
    # SimpleFold Appendix C.2: recompute the flow-matching velocity
    # target against the properly-rotated (det R = +1) rigid alignment
    # of x_1 onto the 1-step clean estimate x1_hat (Phase-10
    # non-equivariant benchmark; loss_lddt / loss_chiral stay against
    # x_1 -- both strictly SO(3)-invariant).
    use_rigid_align: bool = False
    self_cond_prob: float = 0.0          # strict SimpleFold default
    # Losses
    lambda_lddt: float = 1.0
    # alpha(t) weighting of the smooth-LDDT loss:
    # constant (Stage-1 pretraining, paper) | simplefold_finetune
    # (1 + 8 relu(t - 0.5), Stage-2) | t_squared.
    lddt_schedule: str = "simplefold_finetune"
    lambda_geom: float = 0.0            # strict SimpleFold default
    # Multi-scale signed chirality loss on the 1-step clean estimate
    # (strides k in {1, 2, 4}; breaks the O(3)-reflection mirror
    # ambiguity of C-alpha velocity MSE / pair-bias / LDDT; 0.0
    # disables cleanly).
    lambda_chiral: float = 2.0
    # Time gating of the chirality loss: t (default -- full gradient
    # pressure through the t in [0.1, 0.5] symmetry-breaking window;
    # the Phase-5 t^2 gate starved early-t chirality gradients) |
    # constant | t_squared.
    chiral_schedule: str = "t"
    lambda_plddt: float = 0.1
    plddt_weight_mode: str = "high_t"   # high_t (t >= 0.5) | t_squared
    lddt_cutoff: float = 15.0           # A
    lddt_thresholds: List[float] = field(
        default_factory=lambda: [0.5, 1.0, 2.0, 4.0])
    bond_target: float = 3.80           # A
    clash_threshold: float = 3.5        # A
    # Sampler (SimpleFold Appendix C.3 alignment)
    sampler: str = "sde"                # sde | ode
    sample_steps: int = 200             # 50 collapses; paper uses 200
    # Time-grid discretization: log (default; t_eps..1 log-spaced in
    # (1 - t), denser near t = 1) | power (t_k = 1 - (1 - k/K)^power).
    time_grid: str = "log"
    sample_grid_power: float = 1.5      # power mode only
    tau: float = 0.01                   # Langevin folding temperature
    # Raw diffusion schedule (Appendix E.5 / Tables 13-14):
    # w_raw(t) = sde_w_scale * (1 - t) / (t + sde_eta), stability-capped
    # in the sampler so explicit Euler NEVER overshoots (1 - dt*c >= 0.5
    # strictly at every step; the Phase-7 S=200 tau=0.01 collapse was an
    # Euler sign flip: 1 - dt_0/(t_0+eta) = -3.45).
    sde_eta: float = 0.05               # score-drift regularizer (E.5)
    sde_w_scale: float = 1.0            # w_raw = sde_w_scale*(1-t)/(t+eta)
    # w(t) = 0 for t >= 0.99: clean deterministic landing on the data
    # manifold (hard-coded in the sampler, not configurable).
    # Separate step counts: fast periodic validation vs final evaluation.
    val_sample_steps: int = 100
    eval_sample_steps: int = 200
    # Phase-10 NE3 smooth-LDDT mode: "full" = all-5-atom [B, 5L, 5L]
    # (probe first: must stay under the VRAM budget) | "ca_local" =
    # full CA-CA [B, L, L] + banded (|i-j| <= 12) all-5-atom LDDT.
    bb5_lddt_mode: str = "full"


@dataclass
class TrainConfig:
    seed: int = 42
    total_steps: int = 100000
    warmup_steps: int = 1000
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    min_lr_ratio: float = 0.05          # 1.0 for overfit presets
    batch_size: int = 8                  # B_p unique proteins per step
    num_copies: int = 8                  # B_c SO(3)/noise copies per protein
    amp: bool = True                     # bf16 autocast for the DiT only
    log_interval: int = 10
    val_interval: int = 500
    checkpoint_interval: int = 500
    best_metric: str = "val_tm"
    output_dir: str = "mini_simplefold/runs/strict"
    resume: bool = False
    # Phase-9 equal-WALL-CLOCK ablation budget: stop training after this
    # many seconds of ACTIVE training time (torch.compile warmup steps
    # 0-5 and validation passes are EXCLUDED). 0 = step-count budget
    # only (backwards compatible).
    max_wall_seconds: int = 0
    # Wall-clock validation marks (minutes of active training time).
    val_wall_minutes: List[int] = field(
        default_factory=lambda: [5, 10, 15, 20])
    # Equal-STEP validation milestones (logged when reached inside the
    # wall-clock budget; enables equal-step ROI comparison between
    # faster and slower rungs).
    val_step_milestones: List[int] = field(
        default_factory=lambda: [5000, 10000])
    # Stage-2 finetuning: load the PRETRAINED checkpoint's EMA weights
    # into model + a fresh EMA, but start a FRESH optimizer / cosine
    # scheduler / step counter / best_val_tm (distinct from `resume`).
    init_from: str = ""
    compile: bool = False                # torch.compile (ROCm: best effort)


@dataclass
class PLddtConfig:
    """Separate frozen-trunk pLDDT stage (SimpleFold Section 2.5 / Fig. 8)."""
    folding_checkpoint: str = ""        # trained folding ckpt (EMA weights)
    sample_steps: int = 200            # SDE steps for on-the-fly samples
    tau: float = 0.3                   # paper folding temperature for pLDDT
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-2
    total_steps: int = 5000
    warmup_steps: int = 100
    batch_size: int = 8                 # proteins per step (K = 1 sample each)
    n_layers: int = 4                  # standard transformer pLDDT module
    n_heads: int = 4
    # torch.compile the frozen trunk (accelerates the on-the-fly
    # 200-step SDE sampling; the trunk hash/assert stays on the
    # uncompiled module).
    compile_trunk: bool = False
    val_interval: int = 500
    log_interval: int = 10
    output_dir: str = "mini_simplefold/runs/plddt"


@dataclass
class EvalConfig:
    checkpoint_path: str = ""            # defaults to <output_dir>/best.pt
    num_samples: int = 1                 # K samples per protein
    sampler: str = ""                    # override flow.sampler when non-empty
    tau: float = -1.0                    # override flow.tau when >= 0
    output_dir: str = ""                 # defaults to <output_dir>/eval
    max_proteins: Optional[int] = None


@dataclass
class Config:
    device: str = "cuda"
    data: DataConfig = field(default_factory=DataConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    plddt: PLddtConfig = field(default_factory=PLddtConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        if self.flow.t_dist not in ("logit_normal", "beta"):
            raise ValueError(
                f"flow.t_dist must be 'logit_normal' | 'beta', "
                f"got '{self.flow.t_dist}'")
        if self.flow.lddt_schedule not in ("constant", "simplefold_finetune",
                                           "t_squared"):
            raise ValueError(
                f"flow.lddt_schedule must be 'constant' | 'simplefold_finetune' "
                f"| 't_squared', got '{self.flow.lddt_schedule}'")
        if self.flow.time_grid not in ("log", "power"):
            raise ValueError(
                f"flow.time_grid must be 'log' | 'power', "
                f"got '{self.flow.time_grid}'")
        if self.flow.lambda_chiral < 0.0:
            raise ValueError("flow.lambda_chiral must be >= 0")
        if self.flow.chiral_schedule not in ("t", "constant", "t_squared"):
            raise ValueError(
                f"flow.chiral_schedule must be 't' | 'constant' | "
                f"'t_squared', got '{self.flow.chiral_schedule}'")
        if self.flow.sampler not in ("sde", "ode"):
            raise ValueError(
                f"flow.sampler must be 'sde' | 'ode', got '{self.flow.sampler}'")
        if self.flow.bb5_lddt_mode not in ("full", "ca_local"):
            raise ValueError(
                f"flow.bb5_lddt_mode must be 'full' | 'ca_local', got "
                f"'{self.flow.bb5_lddt_mode}'")
        if self.flow.plddt_weight_mode not in ("high_t", "t_squared"):
            raise ValueError(
                f"flow.plddt_weight_mode must be 'high_t' | 't_squared', "
                f"got '{self.flow.plddt_weight_mode}'")
        if self.training.best_metric != "val_tm":
            raise ValueError("training.best_metric must be 'val_tm'")
        if self.model.use_plddt_head and self.flow.lambda_plddt <= 0:
            raise ValueError(
                "model.use_plddt_head requires flow.lambda_plddt > 0")
        if self.model.so3_equivariant and self.model.num_anchors % 2 != 0:
            raise ValueError(
                "model.num_anchors must be even (anchors are paired into "
                "global pseudovectors); got "
                f"{self.model.num_anchors}")


_SECTION_TYPES = {
    "data": DataConfig,
    "cache": CacheConfig,
    "model": ModelConfig,
    "flow": FlowConfig,
    "training": TrainConfig,
    "plddt": PLddtConfig,
    "evaluation": EvalConfig,
}


def _build_section(cls: type, raw: Dict[str, Any], name: str) -> Any:
    valid_fields = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - valid_fields
    if unknown:
        raise ValueError(
            f"Unknown config key(s) in section '{name}': {sorted(unknown)}")
    return cls(**raw)


def load_config(path: Union[str, Path]) -> Config:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must map onto sections.")
    cfg = Config()
    for name, section in raw.items():
        if name == "device":
            cfg.device = str(section)
            continue
        if name not in _SECTION_TYPES:
            raise ValueError(f"Unknown config section '{name}'. "
                             f"Valid: {sorted(_SECTION_TYPES)}")
        if not isinstance(section, dict):
            raise ValueError(f"Section '{name}' must be a mapping.")
        setattr(cfg, name, _build_section(_SECTION_TYPES[name], section, name))
    # Fixed-length padding defaults ON for compiled training (zero
    # variable-shape Inductor recompilations) unless explicitly set.
    if cfg.training.compile and "pad_to_max_len" not in raw.get("data", {}):
        cfg.data.pad_to_max_len = True
    return cfg
