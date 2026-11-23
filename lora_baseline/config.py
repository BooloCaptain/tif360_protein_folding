"""Typed configuration system for the LoRA-ESM2 baseline.

A single YAML file maps onto nested dataclasses. Unknown keys are rejected so
that stale config entries fail loudly instead of silently changing behavior.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml


@dataclass
class LoRAConfig:
    """Low-Rank Adaptation of the last N ESM-2 transformer layers."""

    num_layers: int = 6              # adapt the last N layers (27..32 for N=6, 0-indexed)
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")


@dataclass
class ModelConfig:
    d_pair: int = 128                 # 2D pair track width
    disto_bins: int = 64              # distance bins over [disto_min, disto_max] Angstrom
    disto_min: float = 2.0
    disto_max: float = 22.0
    geom_hidden: int = 128           # Gaussian geometry head hidden width
    attn_extract_layers: int = 6      # ESM-2 layers whose attention maps feed the 2D track (0 = off)
    rel_pos_clamp: int = 32           # clamped relative positional offsets (+/-)
    gradient_checkpointing: bool = False


@dataclass
class DataConfig:
    casp_version: int = 12
    thinning: int = 30
    scn_dir: str = "./sidechainnet_data"
    train_split: str = "train"
    eval_split: str = "test"
    # Validation pool: evaluated, printed, AND used for best-model selection.
    # Accepts a single split ("valid-10") or several combined for lower noise.
    val_split: Union[str, List[str]] = field(
        default_factory=lambda: ["valid-10", "valid-20", "valid-30",
                                 "valid-40", "valid-50"]
    )
    val_max_len: int = 1024           # length filter for validation proteins

    @property
    def validation_splits(self) -> List[str]:
        return [self.val_split] if isinstance(self.val_split, str) else list(self.val_split)
    crop_len: int = 200               # random sliding-window crop for train sequences
    max_len_eval: int = 1024          # hard length filter for evaluation proteins
    min_valid_len: int = 15           # skip proteins with fewer valid residues
    eval_subset_size: Optional[int] = None


@dataclass
class LossConfig:
    lambda_geom: float = 0.1
    lambda_mse: float = 0.1           # "compass" angular MSE weight inside the NLL
    lambda_disto: float = 0.2
    lambda_3d: float = 1.0
    logvar_clamp: float = 4.0         # log-variances clamped to +/- this value
    disto_label_smoothing: float = 0.05
    disto_contact_threshold: float = 8.0   # pairs closer than this get contact_weight x CE
    disto_contact_weight: float = 1.0     # 1.0 = calibrated probabilities; values above
                                         # 1.0 inflate predicted contact odds
    disto_seq_weight_scale: float = 4.0    # long-range pair upweighting scale
    disto_seq_weight_ref: float = 100.0    # separation (in residues) at full weight
    window_3d: int = 16               # sliding-window dRMSD max sequence separation


@dataclass
class TrainConfig:
    seed: int = 42
    total_steps: int = 10000
    warmup_steps: int = 1000
    decay_steps: int = 10000
    min_lr_ratio: float = 0.01
    lr_lora: float = 5e-4
    lr_head: float = 5e-4
    weight_decay: float = 1e-4
    max_tokens: int = 2500            # token budget per micro-batch
    val_pair_budget: int = 1_100_000  # caps B*max(L)^2 per validation batch;
                                      # bounds the O(B*L^2) distogram tensors
    accumulation_steps: int = 8       # ~20k tokens per optimizer step
    megabatch_size: int = 10000
    grad_clip: float = 1.0
    log_interval: int = 10
    checkpoint_interval: int = 500
    checkpoint_path: str = "lora_baseline/checkpoints/lora_esm2.pt"
    valid_interval: int = 500              # run validation every N optimizer steps
    best_metric: str = "val_total"          # val_nll | val_disto | val_3d_local | val_total
    best_checkpoint_path: str = "lora_baseline/checkpoints/lora_esm2_best.pt"
    resume: bool = True
    amp: bool = True                  # bf16 autocast (NeRF/losses stay fp32)
    utilization_warn_threshold: float = 0.75  # startup GPU-utilization probe
    output_dir: str = "lora_baseline/outputs"


@dataclass
class RefinementConfig:
    steps: int = 5                    # outer L-BFGS restarts
    lr: float = 1.0
    max_iter: int = 20
    line_search: str = "strong_wolfe"
    contact_cutoff: float = 16.0      # only distogram pairs closer than this attract
    entropy_cutoff: float = 4.0       # only low-entropy (confident) pairs attract
    logvar_threshold_theta: float = -1.0   # residues below this are rigid (theta)
    logvar_threshold_tau: float = -2.0      # residues below this are rigid (tau)
    clash_cutoff: float = 3.8
    clash_exclusion: int = 2          # ignore |i - j| <= this in steric term
    clash_weight: float = 25.0
    early_stop_loss: float = 0.1


@dataclass
class CacheConfig:
    """Full-length frozen-trunk embedding cache (see data/trunk_cache.py).

    Cached training feeds the LoRA tail trunk features computed on the FULL
    sequence (cropped windows are sliced out of the cached full-length
    embedding), whereas live training computes the trunk on the crop only.
    These are different training semantics: checkpoints must not be resumed
    across cache modes (train.py enforces this via the `cache_mode` flag).
    """
    enabled: bool = False
    dir: str = "lora_baseline/cache"
    max_len: int = 1024              # proteins longer than this are excluded in cached mode
    min_free_gb: float = 8.0        # abort extraction if free space would drop below this
    # Opt-in: when a cached split is missing or stale (e.g. after changing
    # lora.num_layers, which moves the frozen-trunk boundary), re-extract it
    # in-process BEFORE training starts instead of failing fast. The rebuild
    # is a distinct, loudly-bannerred phase; the disk-space margin above is
    # still enforced. false = fail with the exact rebuild command.
    rebuild_on_mismatch: bool = False


@dataclass
class EvalConfig:
    output_dir: str = "lora_baseline/eval_results"
    checkpoint_path: str = "lora_baseline/checkpoints/lora_esm2.pt"
    short_max: int = 200              # Short: valid length < short_max
    medium_max: int = 500             # Medium: short_max <= length < medium_max; Long: >=


@dataclass
class Config:
    device: str = "cuda"
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    refinement: RefinementConfig = field(default_factory=RefinementConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)

    def __post_init__(self) -> None:
        if self.model.disto_bins <= 1:
            raise ValueError("disto_bins must be > 1")
        if not (self.model.disto_min < self.model.disto_max):
            raise ValueError("disto_min must be < disto_max")
        allowed_metrics = {"val_nll", "val_disto", "val_3d_local", "val_total"}
        if self.training.best_metric not in allowed_metrics:
            raise ValueError(
                f"training.best_metric must be one of {sorted(allowed_metrics)}, "
                f"got '{self.training.best_metric}'"
            )
        if self.training.valid_interval <= 0 and self.training.best_checkpoint_path:
            # Best-model tracking is meaningless without validation runs.
            print("[WARN] training.valid_interval <= 0: best-model checkpointing disabled.")


_SECTION_TYPES = {
    "lora": LoRAConfig,
    "model": ModelConfig,
    "data": DataConfig,
    "loss": LossConfig,
    "training": TrainConfig,
    "refinement": RefinementConfig,
    "evaluation": EvalConfig,
    "cache": CacheConfig,
}


def _build_section(cls: type, raw: Dict[str, Any], name: str) -> Any:
    valid_fields = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config key(s) in section '{name}': {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | Path) -> Config:
    """Load a YAML config file over the defaults. Top-level `device`/`seed` optional."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh) or {}

    cfg = Config()
    if "device" in raw:
        cfg.device = str(raw["device"])

    for section, cls in _SECTION_TYPES.items():
        if section in raw:
            cfg_section = getattr(cfg, section)
            merged = {
                **dataclasses.asdict(cfg_section),
                **{k: v for k, v in raw[section].items()},
            }
            setattr(cfg, section, _build_section(cls, merged, section))

    # `seed` may live under training (canonical) or top level (legacy convenience).
    if "seed" in raw:
        cfg.training.seed = int(raw["seed"])

    cfg.__post_init__()
    return cfg


def lr_multiplier_at(step: int, warmup: int, decay: int, min_ratio: float) -> float:
    """Linear warmup then cosine decay to `min_ratio` (matches the legacy schedule)."""
    if step < warmup:
        return step / max(1, warmup)
    if step >= decay:
        return min_ratio
    progress = (step - warmup) / max(1, decay - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine
