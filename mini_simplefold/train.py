"""Mini-SimpleFold trainer (EMA + val_tm-selected checkpoints).

``python -m mini_simplefold.train --config mini_simplefold/configs/<cfg>.yaml``

Carries over every verified infrastructure feature from ``flow_folding``:
  * AdamW + linear warmup -> cosine LR decay (min_lr_ratio; 1.0 for
    overfit presets reproduces constant-after-warmup).
  * Karras EMA warmup: effective decay = min(decay, (1+step)/(10+step)).
  * Full EMA checkpoint resume (model, ema, opt, scheduler, step,
    tokens_seen, best_val_tm).
  * Sync-free hot path: pin_memory, non_blocking H2D, on-GPU loss/token
    accumulation with host reads only at log_interval.
  * Deterministic validation RNG: global CPU/GPU RNG states saved and
    restored around validation; fixed local seed for SDE draws.
  * ``best.pt`` selected strictly by ``val_tm``; validation logs val_tm,
    val_rmsd, val_gdt, val_bond_len_err, val_clash,
    val_chirality_right_pct (CA-trace helix detection) and
    val_plddt_spearman (pLDDT head).

CSV logs: ``train_metrics.csv`` and ``val_metrics.csv`` per run directory.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from lora_baseline.evaluation.metrics import (
    calculate_gdt_ts, calculate_steric_clashes, calculate_tm_score,
    kabsch_align, rmsd_after_alignment,
)
from lora_baseline.data.dataset import _dihedral
from lora_baseline.data.trunk_cache import sequence_checksum

from .config import Config, load_config
from .data import (
    MixedTrainDataset, ProteinFlowMonomerDataset, build_train_loader,
    build_val_loader,
)
from .cache_esm import DedupLayer33CacheReader, Layer33CacheReader, \
    open_cache_reader
from .flow import build_multicopy_batch, per_residue_lddt, sample, training_step
from .models.simplefold_dit import MiniSimpleFoldDiT, count_parameters


# ---------------------------------------------------------------------------
# EMA (Karras warmup)
# ---------------------------------------------------------------------------
class EMA:
    """Exponential moving average of trainable parameters (fp32 shadows).

    Warmup ramp: effective decay = min(decay, (1 + step) / (10 + step)) so
    short runs are not dominated by early garbage weights (measured on the
    flow_folding 32-protein overfit: 0.999-EMA lagged 3.1 A behind live
    weights that had memorized to 0.86 A).
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {n: p.detach().clone().float()
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int = 0) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.shadow.items()}

    def load_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.clone().float() for k, v in sd.items()}

    def copy_to(self, model: torch.nn.Module) -> None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    p.copy_(self.shadow[n].to(p.dtype))


def build_ema_eval_model(model, ema: EMA, device) -> torch.nn.Module:
    eval_model = copy.deepcopy(model)
    ema.copy_to(eval_model)
    return eval_model.to(device).eval()


# ---------------------------------------------------------------------------
# Structure metrics (numpy; lora_baseline metrics + CA-trace chirality)
# ---------------------------------------------------------------------------
def _bond_len_err(pred: np.ndarray, valid: np.ndarray) -> float:
    if len(pred) < 2:
        return float("nan")
    d = np.linalg.norm(pred[1:] - pred[:-1], axis=-1)
    m = valid[1:] * valid[:-1] > 0
    if not m.any():
        return float("nan")
    return float(np.mean(np.abs(d[m] - 3.80)))


def _chirality_right_pct(pred: np.ndarray, valid: np.ndarray,
                          helix_labels: Optional[np.ndarray]) -> float:
    """% of contiguous helix blocks (>= 4 res) with right-handed CA twist."""
    if helix_labels is None or len(pred) < 4:
        return float("nan")
    blocks, current = [], []
    for i, label in enumerate(helix_labels):
        if label == 0 and valid[i] > 0:
            current.append(i)
        else:
            if len(current) >= 4:
                blocks.append(current)
            current = []
    if len(current) >= 4:
        blocks.append(current)
    if not blocks:
        return float("nan")
    right = 0
    for block in blocks:
        taus = []
        for i in range(3, len(block)):
            a, b, c, d = (pred[block[i - 3]], pred[block[i - 2]],
                          pred[block[i - 1]], pred[block[i]])
            taus.append(_dihedral(a, b, c, d))
        if taus and float(np.mean(taus)) > 0:
            right += 1
    return 100.0 * right / len(blocks)


def _helix_labels_from_ca(true_coords: np.ndarray,
                          valid: np.ndarray) -> np.ndarray:
    """Per-residue helix labels (0 = helix, 2 = coil) from TRUE CA geometry.

    A residue is helical when its CA-trace pseudo-dihedral tau(i-3..i)
    lies in [+30, +80] deg (right-handed alpha-helix CA traces sit at
    ~ +50 deg). Block POSITIONS come from the true structure; HANDEDNESS
    is measured on the prediction at those positions (not circular).
    """
    L = len(true_coords)
    labels = np.full(L, 2, dtype=np.int64)
    if L < 4:
        return labels
    for i in range(3, L):
        if valid[i - 3:i + 1].all():
            tau = np.degrees(_dihedral(true_coords[i - 3], true_coords[i - 2],
                                       true_coords[i - 1], true_coords[i]))
            if 30.0 <= tau <= 80.0:
                labels[i] = 0
    return labels


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m], b[m]
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m], b[m]
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# Validation: SDE/ODE sampling + structure metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate_sampled(model, loader, cfg: Config, device,
                     max_proteins: Optional[int] = None,
                     seed: Optional[int] = None) -> Dict[str, float]:
    """Sample structures with the (EMA) model on the validation loader.

    RNG isolation: global CPU + CUDA/ROCm RNG states are saved and
    restored around the pass; with ``seed`` set, a fresh local generator
    is seeded per call -> deterministic val_tm drives best.pt.
    """
    model.eval()
    g = None
    if seed is not None:
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if device.type == "cuda" else None
    try:
        tms, rmsds, gdts, bonds, clashes, chir = [], [], [], [], [], []
        plddt_rhos = []
        n = 0
        for batch in loader:
            esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
            valid = batch["mask_1d"].to(device)
            coords = batch["coords"].to(device)
            restype = batch["restype"].to(device)
            ridx = batch.get("residue_index")
            ridx = ridx.to(device) if ridx is not None else None
            apc = batch["apc"].to(device) if "apc" in batch else None
            with torch.autocast(device_type=device.type, enabled=False):
                tokens = model.project_esm(esm_emb, restype=restype,
                                           valid=valid)
            want_plddt = model.use_plddt_head
            out = sample(model, tokens, valid, cfg, num_samples=1,
                          steps=cfg.flow.val_sample_steps,
                          generator=g, return_plddt=want_plddt,
                          segment_ids=batch["segment_ids"].to(device),
                          apc=apc, residue_index=ridx)
            if want_plddt:
                pred, plddt_logits = out
            else:
                pred = out
                plddt_logits = None
            pred = pred[:, 0].float().cpu().numpy()
            if plddt_logits is not None:
                plddt_probs = torch.softmax(
                    plddt_logits[:, 0].float(), dim=-1).cpu().numpy()
            for b in range(pred.shape[0]):
                L = batch["lengths"][b]
                v = batch["mask_1d"][b, :L].numpy() > 0
                true = batch["coords"][b, :L].numpy()
                p = pred[b, :L][v]
                t = true[v]
                if len(p) < 4 or not np.isfinite(p).all():
                    continue
                aligned = kabsch_align(t, p)
                tms.append(calculate_tm_score(aligned, t))
                rmsds.append(rmsd_after_alignment(aligned, t))
                gdts.append(calculate_gdt_ts(aligned, t))
                bonds.append(_bond_len_err(pred[b, :L], v))
                clashes.append(calculate_steric_clashes(p))
                helix = _helix_labels_from_ca(true, v)
                chir.append(_chirality_right_pct(pred[b, :L], v, helix))
                if plddt_logits is not None:
                    # Calibration: predicted mean-bin lDDT vs true
                    # per-residue lDDT-Ca of the SAMPLED structure.
                    pv = plddt_probs[b, :L][v]
                    pred_conf = (pv * np.arange(pv.shape[1])[None]).sum(-1) \
                        / pv.shape[1]
                    true_lr = per_residue_lddt(
                        torch.as_tensor(pred[b, :L][None],
                                        dtype=torch.float32),
                        torch.as_tensor(true[None], dtype=torch.float32),
                        torch.as_tensor(v[None], dtype=torch.float32)
                    ).numpy()[0][v]
                    plddt_rhos.append(_spearman(pred_conf, true_lr))
                n += 1
                if max_proteins is not None and n >= max_proteins:
                    break
            if max_proteins is not None and n >= max_proteins:
                break
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)

    def _m(x):
        x = [v for v in x if v == v]
        return float(np.mean(x)) if x else float("nan")

    metrics = {"val_tm": _m(tms), "val_rmsd": _m(rmsds),
               "val_gdt": _m(gdts), "val_bond_len_err": _m(bonds),
               "val_clash": _m(clashes),
               "val_chirality_right_pct": _m(chir), "val_n_proteins": n}
    if plddt_rhos:
        metrics["val_plddt_spearman"] = _m(plddt_rhos)
    return metrics


# ---------------------------------------------------------------------------
# CSV logging
# ---------------------------------------------------------------------------
class CsvLogger:
    """Append-only CSV writer with schema/run-boundary hygiene.

    A mismatched header archives the old file; a fresh run archives the
    previous run's log so each run's history stays contiguous.
    """

    def __init__(self, path: str, fieldnames: List[str], append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        if self.path.exists():
            if not self._header_matches() or not append:
                self._archive()
        if not self.path.exists():
            with open(self.path, "w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=self.fieldnames).writeheader()

    def _header_matches(self) -> bool:
        try:
            with open(self.path, newline="") as fh:
                first = fh.readline().strip()
        except OSError:
            return False
        return first.split(",") == self.fieldnames

    def _archive(self) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        archived = self.path.with_name(
            f"{self.path.stem}_archived_{stamp}{self.path.suffix}")
        k = 0
        while archived.exists():
            k += 1
            archived = self.path.with_name(
                f"{self.path.stem}_archived_{stamp}_{k}{self.path.suffix}")
        self.path.rename(archived)
        print(f"[LOG] archived previous {self.path.name} -> {archived.name}")

    def log(self, row: Dict) -> None:
        with open(self.path, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=self.fieldnames).writerow(row)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------
def lr_multiplier_at(step: int, warmup: int, total: int,
                     min_ratio: float) -> float:
    if step < warmup:
        return step / max(1, warmup)
    if step >= total:
        return min_ratio
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_lr_scheduler(opt, cfg: Config):
    fn = lambda s: lr_multiplier_at(
        s, cfg.training.warmup_steps, cfg.training.total_steps,
        cfg.training.min_lr_ratio)
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def strip_orig_mod(state_dict: Dict[str, torch.Tensor]) \
        -> Dict[str, torch.Tensor]:
    """Remove torch.compile '_orig_mod.' prefixes (compiled-save compat).

    train.py always saves from the UNCOMPILED module (clean keys); this
    guard makes checkpoints saved by any legacy/external compiled path
    loadable into a plain model bit-exactly.
    """
    prefix = "_orig_mod."
    return {k[len(prefix):] if k.startswith(prefix) else k: v
            for k, v in state_dict.items()}


def save_resume_checkpoint(path, model, ema, opt, scheduler, step: int,
                           tokens_seen: int, best_val_tm: float) -> None:
    torch.save({"model_state": model.state_dict(),
                "ema_state": ema.state_dict(),
                "opt_state": opt.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "step": int(step), "tokens_seen": int(tokens_seen),
                "best_val_tm": float(best_val_tm)}, path)


def load_resume_checkpoint(path, model, ema, opt, scheduler) -> Dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(strip_orig_mod(ckpt["model_state"]))
    ema.load_state_dict(strip_orig_mod(ckpt["ema_state"]))
    dev = next(model.parameters()).device
    ema.shadow = {k: v.to(dev) for k, v in ema.shadow.items()}
    opt.load_state_dict(ckpt["opt_state"])
    if scheduler is not None and ckpt.get("scheduler_state"):
        scheduler.load_state_dict(ckpt["scheduler_state"])
    return {"step": int(ckpt["step"]),
            "tokens_seen": int(ckpt.get("tokens_seen", 0)),
            "best_val_tm": float(ckpt.get("best_val_tm", float("-inf")))}


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def cache_pool_name(cfg: Config, split: str) -> str:
    """Cache pool name for a split.

    ``cache.split`` (the dedup TRAIN pool, e.g. pdb_crops_512) applies
    ONLY to the train split; every other split reads its OWN pool named
    by the split itself ("valid", "test" -- extracted once by
    cache_esm --pool valid/test). Otherwise the valid/test datasets
    would look up their sha1s in the train pool and fail (zero leakage
    by construction).
    """
    if split == cfg.data.train_split:
        return cfg.cache.split or split
    return split


def attach_cache(dataset: ProteinFlowMonomerDataset, cfg: Config,
                 split: str, cache_dir: Optional[str] = None
                 ) -> ProteinFlowMonomerDataset:
    """Attach the Layer-33 cache; return the (possibly restricted) dataset.

    Two cache protocols:
      * positional mini caches (--limit N, ``limit_indices``): the dataset
        is restricted to exactly those records with a hard
        length-alignment guard;
      * sequence-deduplicated pool caches (Regime A/B, cache.split set):
        every dataset sequence's sha1 must be present in the pool.
    """
    if not cfg.cache.enabled:
        raise RuntimeError(
            "mini_simplefold requires the Layer-33 cache (frozen ESM-2 is "
            "never run during training). Extract it first: "
            "python -m mini_simplefold.cache_esm --config <cfg>")
    cache_name = cache_pool_name(cfg, split)
    reader = open_cache_reader(cache_dir or cfg.cache.dir, cache_name)
    if isinstance(reader, DedupLayer33CacheReader):
        missing = [i for i in range(len(dataset))
                   if sequence_checksum(dataset.sequence(i)) not in reader]
        if missing:
            raise RuntimeError(
                f"Dedup cache '{cache_name}' is missing {len(missing)}/"
                f"{len(dataset)} dataset sequences (first at position "
                f"{missing[0]}). Extract the covering pool first.")
        dataset.cache = reader
        return dataset
    if reader.num_records > len(dataset):
        raise RuntimeError(
            f"Cache size mismatch for '{cache_name}': dataset has "
            f"{len(dataset)} chains, cache has {reader.num_records}.")
    if reader.num_records < len(dataset):
        indices = reader.meta.get("limit_indices")
        if indices is None:
            raise RuntimeError(
                f"Cache smaller than dataset for '{cache_name}' without "
                f"limit_indices; re-extract the cache.")
        print(f"[CACHE] mini cache: selecting {len(indices)} stratified "
              f"chains of '{split}' (seed 42 convention).")
        dataset.records = [dataset.records[i] for i in indices]
        for p in range(len(dataset.records)):
            if dataset.get_length(p) != reader.length(p):
                raise RuntimeError(
                    f"Mini cache misalignment for '{cache_name}' at "
                    f"position {p}: dataset length {dataset.get_length(p)} "
                    f"!= cached length {reader.length(p)}. Re-extract.")
    dataset.cache = reader
    return dataset


def make_datasets(cfg: Config, cache_dir: Optional[str] = None):
    train_ds = ProteinFlowMonomerDataset(cfg, cfg.data.train_split)
    train_ds = attach_cache(train_ds, cfg, cfg.data.train_split, cache_dir)
    # Phase-9 B_afdb: optional second training split (leak-filtered
    # AFDB SwissProt sidecar) mixed into every batch at data.mix_frac.
    if getattr(cfg.data, "mix_split", ""):
        mix_ds = ProteinFlowMonomerDataset(cfg, cfg.data.mix_split)
        mix_ds = attach_cache(mix_ds, cfg, cfg.data.mix_split, cache_dir)
        train_ds = MixedTrainDataset(train_ds, mix_ds)
        print(f"[DATA] mixed training: {cfg.data.train_split} + "
              f"{cfg.data.mix_split} (frac "
              f"{float(getattr(cfg.data, 'mix_frac', 0.5)):.2f}).")
    # Deterministic crops on validation so val_tm drives best.pt
    # reproducibly.
    val_ds = ProteinFlowMonomerDataset(cfg, cfg.data.val_split,
                                        deterministic_crops=True)
    val_ds = attach_cache(val_ds, cfg, cfg.data.val_split, cache_dir)
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def apply_init_from(cfg: Config, model: torch.nn.Module) -> str:
    """Stage-2 finetuning: load the PRETRAINED checkpoint's EMA weights
    into ``model`` (a fresh EMA constructed afterwards shadows exactly
    these weights). Returns a description of what was loaded. The
    optimizer / cosine scheduler / step counter / best_val_tm stay FRESH
    -- this is NOT a resume.
    """
    ckpt = torch.load(cfg.training.init_from, map_location="cpu",
                      weights_only=False)
    state = strip_orig_mod(ckpt.get("ema_state") or ckpt["model_state"])
    # EMA states contain ONLY parameters (no buffers); copy param-wise so
    # both full model states and EMA shadows load cleanly (buffers keep
    # their constructed values -- they are static tables).
    with torch.no_grad():
        matched = 0
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.dtype))
                matched += 1
        for n, buf in model.named_buffers():
            if n in state:
                buf.copy_(state[n].to(buf.dtype))
        n_params = len(list(model.named_parameters()))
        if matched != n_params:
            raise RuntimeError(
                f"init_from: matched {matched}/{n_params} parameters -- "
                f"checkpoint architecture mismatch.")
    what = "EMA" if ckpt.get("ema_state") else "raw"
    print(f"[TRAIN] init_from {cfg.training.init_from}: loaded {what} "
          f"weights (step {ckpt.get('step', '?')}); fresh optimizer/"
          f"scheduler, step counter reset to 0.")
    return what


def train(cfg: Config, cache_dir: Optional[str] = None) -> Path:
    device = torch.device(cfg.device if torch.cuda.is_available()
                          or cfg.device == "cpu" else "cpu")
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)

    out_dir = Path(cfg.training.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = make_datasets(cfg, cache_dir)

    model = MiniSimpleFoldDiT(cfg).to(device)
    n_params = count_parameters(model)
    print(f"[TRAIN] MiniSimpleFoldDiT (pair_bias={cfg.model.use_pair_bias}, "
          f"plddt={cfg.model.use_plddt_head}, "
          f"qk_norm={cfg.model.use_qk_norm}, "
          f"chiral_1d={cfg.model.use_chiral_1d}, "
          f"chiral_pair={cfg.model.use_chiral_pair_bias}, "
          f"so3_equivariant={cfg.model.so3_equivariant}): "
          f"{n_params / 1e6:.2f}M trainable parameters on {device}.")

    if cfg.training.init_from:
        apply_init_from(cfg, model)

    # torch.compile wiring: the UNCOMPILED ``model`` stays the single
    # source of truth for parameters / EMA shadows / state_dicts (clean
    # keys, no '_orig_mod.' prefixes, full EMA compatibility); only the
    # hot-loop forward runs through the compiled wrapper. Validation
    # always samples with the clean uncompiled EMA model.
    run_model = model
    if cfg.training.compile:
        try:
            run_model = torch.compile(model)
            # Compile the static sequence/APC pair-bias encoder as well
            # (parameters SHARED with the uncompiled module -> EMA /
            # state_dict keys unaffected): eager per-step launches of
            # the RBF/head/mask chain stalled the GPU after the old
            # p.max() sync (measured ~30 ms/step).
            if hasattr(model, "static_pair"):
                model._compiled_static_pair = torch.compile(model.static_pair)
            print("[TRAIN] torch.compile enabled (DiT forward; "
                  "checkpoints saved from the uncompiled module).")
        except Exception as e:      # ROCm/Triton issues: report, don't crash
            print(f"[TRAIN] torch.compile FAILED ({repr(e)[:120]}); "
                  f"continuing eager.")

    train_loader = build_train_loader(train_ds, cfg)
    val_loader = build_val_loader(val_ds, cfg)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr,
                            weight_decay=cfg.training.weight_decay)
    scheduler = build_lr_scheduler(opt, cfg)
    ema = EMA(model, cfg.training.ema_decay)

    train_logger = CsvLogger(
        str(out_dir / "train_metrics.csv"),
        ["step", "tokens", "tok_s", "peak_vram_gb", "active_train_s",
         "ms_per_step", "data_ms_per_step", "loss", "grad_norm",
         "loss_vel", "loss_lddt", "loss_chiral", "loss_bond", "loss_clash",
         "loss_plddt", "t_mean", "lr"],
        append=cfg.training.resume)
    val_logger = CsvLogger(
        str(out_dir / "val_metrics.csv"),
        ["step", "val_tm", "val_rmsd", "val_gdt", "val_bond_len_err",
         "val_clash", "val_chirality_right_pct", "val_plddt_spearman",
         "val_n_proteins"],
        append=cfg.training.resume)

    best_tm = -float("inf")
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"

    model.train()
    step = 0
    tokens_seen = 0
    if cfg.training.resume and last_path.exists():
        state = load_resume_checkpoint(last_path, model, ema, opt, scheduler)
        step = state["step"]
        tokens_seen = state["tokens_seen"]
        best_tm = state["best_val_tm"]
        print(f"[TRAIN] resumed from {last_path}: step {step}, "
              f"tokens {tokens_seen}, best val_tm {best_tm:.4f}.")
        if step >= cfg.training.total_steps:
            print("[TRAIN] checkpoint already at/after total_steps; done.")
            return best_path

    val_seed = cfg.training.seed + 1000

    t_start = time.time()
    time_acc = 0.0
    data_wait_acc = 0.0
    steps_since_log = 0
    # Phase-9 equal-WALL-CLOCK budget: active training GPU time only
    # (torch.compile warmup steps 0-5 and validation passes EXCLUDED).
    max_wall = int(getattr(cfg.training, "max_wall_seconds", 0) or 0)
    wall_marks = ([m * 60 for m in cfg.training.val_wall_minutes]
                  if max_wall > 0 else [])
    step_marks = (list(cfg.training.val_step_milestones)
                 if max_wall > 0 else [])
    active_train_s = 0.0
    COMPILE_WARMUP_STEPS = 5
    # On-GPU accumulators: the hot path NEVER syncs the host.
    tok_acc = torch.zeros((), device=device)
    zero = torch.zeros((), device=device)
    acc: Dict[str, torch.Tensor] = {}
    batch_iter = iter(train_loader)

    def to_device(batch: Dict) -> Dict:
        return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v)
                     else v) for k, v in batch.items()}

    def next_batch():
        """Infinite batch stream: re-create the loader iterator on exhaust."""
        nonlocal batch_iter
        try:
            return next(batch_iter)
        except StopIteration:
            batch_iter = iter(train_loader)
            return next(batch_iter)

    LOG_KEYS = ("loss", "grad_norm", "loss_vel", "loss_lddt", "loss_chiral",
                "loss_bond", "loss_clash", "loss_plddt", "t_mean")

    while step < cfg.training.total_steps:
        # Honest per-step timing (Phase-9 Step-1 fix): with async
        # kernel launches the host runs AHEAD of the GPU (measured ~2x
        # on this ROCm stack), so a host-only clock undercounts the true
        # training wall time (A_opt: 26,030 steps x ~94 ms true = 2,447 s
        # under a 1,200 s budget). A torch.cuda.synchronize() at the
        # step boundary drains the GPU queue -> active_train_s measures
        # TRUE wall time; t_data isolates the DataLoader wait + H2D.
        t_step0 = time.time()
        batch = to_device(next_batch())
        t_data = time.time() - t_step0
        esm_emb = batch["esm_emb"].view(torch.bfloat16)
        coords = batch["coords"]
        valid = batch["mask_1d"]

        # Multi-copy expansion: B_p proteins -> B_p * B_c flow copies.
        # Static restype/APC/residue_index inputs ride along (Phase-9).
        mc = build_multicopy_batch(
            run_model, coords, valid, esm_emb, cfg,
            restype=batch["restype"],
            apc=batch.get("apc"),
            residue_index=batch.get("residue_index"))
        out = training_step(run_model, mc, coords, batch["segment_ids"], cfg)
        loss = out["loss"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                  cfg.training.grad_clip)
        opt.step()
        scheduler.step()
        ema.update(model, step)

        # Drain the GPU queue: the step is DONE when its kernels are.
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_wall = time.time() - t_step0
        # Active training time (compile warmup steps 0-5 excluded).
        if step >= COMPILE_WARMUP_STEPS:
            active_train_s += step_wall
            data_wait_acc += t_data

        # ---- on-GPU accumulation: no host sync on non-logging steps ----
        tok_acc = tok_acc + valid.sum() * cfg.training.num_copies
        with torch.no_grad():
            acc["loss"] = acc.get("loss", zero) + loss.detach()
            acc["grad_norm"] = acc.get("grad_norm", zero) + grad_norm.detach()
            for k in LOG_KEYS[2:]:
                if k in out:
                    acc[k] = acc.get(k, zero) + out[k]
        steps_since_log += 1
        time_acc += step_wall

        if (step + 1) % cfg.training.log_interval == 0:
            n_tok = int(tok_acc.item())
            tokens_seen += n_tok
            tok_s = n_tok / max(time_acc, 1e-6)
            peak = (torch.cuda.max_memory_allocated() / 2**30
                    if device.type == "cuda" else 0.0)
            bad = {k: float(v.item()) for k, v in acc.items()
                   if not bool(torch.isfinite(v))}
            assert not bad, f"non-finite loss/grad at step {step + 1}: {bad}"
            row = {"step": step + 1, "tokens": n_tok,
                   "tok_s": round(tok_s, 1), "peak_vram_gb": round(peak, 2),
                   "active_train_s": round(active_train_s, 1),
                   "ms_per_step": round(1000.0 * time_acc
                                        / max(steps_since_log, 1), 2),
                   "data_ms_per_step": round(1000.0 * data_wait_acc
                                              / max(steps_since_log, 1), 2)}
            for k in LOG_KEYS:
                if k in acc:
                    row[k] = round(float(acc[k].item()) / steps_since_log, 5)
            row["lr"] = scheduler.get_last_lr()[0]
            train_logger.log(row)
            print(f"[TRAIN] step {step + 1}/{cfg.training.total_steps} "
                  f"loss {row['loss']:.4f} tok/s {tok_s:.0f} "
                  f"active {active_train_s:.0f}s "
                  f"data {row['data_ms_per_step']:.0f}ms")
            tok_acc = torch.zeros((), device=device)
            acc = {}
            steps_since_log = 0
            time_acc = 0.0
            data_wait_acc = 0.0

        do_val = ((step + 1) % cfg.training.val_interval == 0
                  or (step + 1) == cfg.training.total_steps)
        val_tag = ""
        if max_wall > 0:
            # Equal-STEP milestone validation (equal-step ROI columns).
            if (step + 1) in step_marks:
                do_val = True
                val_tag = f" stepmark={step + 1}"
            # Equal-WALL-CLOCK milestone validation (5/10/15/20 min of
            # ACTIVE training time, compile warmup + validation
            # excluded).
            elif wall_marks and active_train_s >= wall_marks[0]:
                do_val = True
                val_tag = f" wallmark={wall_marks[0] // 60}min"
                wall_marks = wall_marks[1:]
        if do_val:
            eval_model = build_ema_eval_model(model, ema, device)
            val_metrics = validate_sampled(eval_model, val_loader, cfg, device,
                                           max_proteins=cfg.data.val_max_proteins,
                                           seed=val_seed)
            val_metrics["step"] = step + 1
            val_logger.log({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in val_metrics.items()})
            print(f"[VAL] step {step + 1} (active {active_train_s:.0f}s"
                  f"{val_tag}): " +
                  " ".join(f"{k}={v:.3f}" for k, v in val_metrics.items()
                           if isinstance(v, float)))
            # Release eval-time transient blocks so the training allocator
            # does not fragment afterwards (verified fix).
            if device.type == "cuda":
                torch.cuda.empty_cache()
            tm = val_metrics["val_tm"]
            if tm == tm and tm > best_tm:
                best_tm = tm
                torch.save({"model_state": model.state_dict(),
                            "ema_state": ema.state_dict(),
                            "step": step + 1, "val_tm": tm}, best_path)
                print(f"[VAL] new best val_tm={tm:.4f} -> {best_path}")
            del eval_model

        if (step + 1) % cfg.training.checkpoint_interval == 0:
            tokens_seen += int(tok_acc.item())
            tok_acc = torch.zeros((), device=device)
            save_resume_checkpoint(last_path, model, ema, opt, scheduler,
                                   step + 1, tokens_seen, best_tm)

        step += 1

        # Phase-9 equal-wall-clock budget exhausted -> stop (the final
        # validation at the last wall mark has already run).
        if max_wall > 0 and active_train_s >= max_wall:
            print(f"[TRAIN] max_wall_seconds={max_wall} reached at step "
                  f"{step} (active {active_train_s:.0f}s); stopping.")
            break

    tokens_seen += int(tok_acc.item())
    save_resume_checkpoint(last_path, model, ema, opt, scheduler, step,
                           tokens_seen, best_tm)
    print(f"[TRAIN] done. best val_tm={best_tm:.4f}; best -> {best_path}")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Override the Layer-33 cache directory.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
