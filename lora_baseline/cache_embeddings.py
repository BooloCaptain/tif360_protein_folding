"""Extract full-length frozen-trunk embeddings to the disk cache.

Usage:
    python -m lora_baseline.cache_embeddings --config lora_baseline/configs/default.yaml \
        [--splits train valid-10 valid-20 ...] [--overwrite] [--max-batch-tokens 16384]

Default splits: the configured train split + the validation pool. The
evaluation splits (`train-eval`, `test`) are intentionally NEVER cached --
`evaluate.py` always runs live.

Extraction runs the frozen trunk (embedding + layers [0, trunk_end)) on the
FULL uncropped sequence under `torch.inference_mode()` + bf16 autocast, and
stores one `[L + 2, 1280]` bf16 row block per protein (BOS at 0, residues
1..L, EOS at L + 1). Proteins longer than `cache.max_len` are skipped and
must also be excluded from cached training (train.py does this and logs the
count loudly).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from .config import Config, load_config
from .data import ProteinDataset
from .data.dataset import _rec_get, _seq_to_tokens
from .data.trunk_cache import EMBED_DIM, TrunkCacheWriter, check_disk_space
from .models.esm2_lora import (ESM2LoRABackbone, ESM2_650M_HEADS,
                               ESM2_650M_LAYERS)

# Attention-footprint budget for extraction batches. fair-esm has no flash/
# SDPA path: every trunk layer materializes [B*heads, T, T] attention with
# fp32 softmax copies (~5 bytes per element at peak), so batch memory grows
# QUADRATICALLY with sequence length while a token budget only sees the
# linear term. Measured on the 16 GB RX 9070 XT (WSL, ~11.4 GB actually
# free): a 16384-token batch of 16 x 1024-mers peaks at ~5.9 GB allocated.
# This cap bounds the attention term at ~4 x 1024-mers per batch.
DEFAULT_MAX_ATTN_ELEMS = 4 * ESM2_650M_HEADS * (1024 + 2) ** 2  # ~84M elements

# Padded-length bucket for extraction batches (residues, before BOS/EOS).
# CRITICAL for VRAM: batches are length-sorted ASCENDING, so with raw lengths
# every batch is a slightly larger shape than the last and the caching
# allocator can never reuse freed blocks -- reserved segments accumulate
# (~0.4 GB/batch around length 200, growing with T^2) until the driver
# spills into GTT shared memory and WSL dies (measured: reserved 2.6 ->
# 9.2 GB by sample 16k while `allocated` stayed flat at 2.5 GB -- which is
# why max_memory_allocated telemetry looked "fine"). Bucketing to the same
# 64-multiple grid as the live-mode collate (data/dataset.py) makes shapes
# RECUR, so freed blocks are reusable and reserved stays at the current
# batch's working set. Padded residues are masked out by fair-esm attention,
# so cached rows for real residues are bit-identical either way.
PAD_MULTIPLE = 64


def _bucket_len(length: int, multiple: int = PAD_MULTIPLE) -> int:
    """Round a residue length up to the padding grid (multiple of 64)."""
    if multiple <= 1:
        return length
    return ((length + multiple - 1) // multiple) * multiple


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return torch.device(requested if torch.cuda.is_available() else "cpu")


def load_sidechainnet(cfg: Config):
    import sidechainnet as scn
    return scn.load(
        casp_version=cfg.data.casp_version,
        casp_thinning=cfg.data.thinning,
        with_pytorch="dataloaders",
        batch_size=1,
    )


def _pack_batches(lengths: List[int], max_tokens: int,
                  max_attn_elems: Optional[int] = None,
                  pad_multiple: int = PAD_MULTIPLE) -> List[List[int]]:
    """Finite length-sorted batches for extraction (ascending bucket order).

    Lengths are first bucketed to the 64-residue padding grid (see
    PAD_MULTIPLE): proteins in the same bucket share one padded shape, so
    consecutive batches have IDENTICAL shapes and the caching allocator
    reuses freed blocks instead of accumulating segments.

    Two budgets apply simultaneously (both evaluated on the BUCKETED length,
    since that is what the forward actually materializes):
      * `max_tokens`: linear token budget (B * padded_len).
      * `max_attn_elems`: quadratic attention budget (B * heads * T^2, with
        T = padded_len + 2 for BOS/EOS). Without this cap, a token-budgeted
        batch of long proteins materializes multi-GB attention maps (see
        DEFAULT_MAX_ATTN_ELEMS above).
    Adding a longer protein raises the padded T for the WHOLE batch, so both
    conditions are evaluated with the post-addition maximum.
    """
    bucketed = [_bucket_len(L, pad_multiple) for L in lengths]
    order = sorted(range(len(bucketed)), key=lambda i: bucketed[i])
    batches, current, current_max = [], [], 0
    for idx in order:
        length = bucketed[idx]
        new_max = max(current_max, length)
        attn = ESM2_650M_HEADS * (new_max + 2) ** 2 * (len(current) + 1)
        if current and (new_max * (len(current) + 1) > max_tokens
                        or (max_attn_elems is not None and attn > max_attn_elems)):
            batches.append(current)
            current, current_max = [idx], length
        else:
            current.append(idx)
            current_max = new_max
    if current:
        batches.append(current)
    return batches


def extract_split(backbone: ESM2LoRABackbone, cfg: Config, raw, split: str,
                  device: torch.device, max_batch_tokens: int,
                  max_attn_elems: int = DEFAULT_MAX_ATTN_ELEMS) -> None:
    split_data = raw[split]
    if hasattr(split_data, "dataset"):  # DataLoader -> SCNDataset
        split_data = split_data.dataset
    records = ProteinDataset._parse_split(split_data, split)

    max_len = int(cfg.cache.max_len)
    kept = [i for i in range(len(records))
            if ProteinDataset._record_length(records[i]) <= max_len]
    skipped = len(records) - len(kept)
    print(f"[CACHE] split '{split}': {len(kept)} proteins <= max_len {max_len}; "
          f"SKIPPING {skipped} longer proteins (they are excluded from cached "
          f"training too).")
    if not kept:
        print(f"[CACHE] split '{split}': nothing to do.")
        return

    lengths = [ProteinDataset._record_length(records[i]) for i in kept]
    bucketed = [_bucket_len(L) for L in lengths]
    total_rows = sum(L + 2 for L in lengths)
    needed_bytes = total_rows * EMBED_DIM * 2
    print(f"[CACHE] split '{split}': {total_rows / 1e6:.2f}M trunk rows -> "
          f"{needed_bytes / 2**30:.2f} GiB on disk.")

    # Real disk-space check (WSL-aware: queries the Windows host drive when
    # the cache lives on the ext4 VHDX).
    check_disk_space(cfg.cache.dir, needed_bytes, cfg.cache.min_free_gb)

    batches = _pack_batches(lengths, max_batch_tokens, max_attn_elems)
    if device.type == "cuda":
        # Drop any allocator segments left by earlier work in this process
        # (e.g. the training-start GPU probe when called from train.py's
        # auto-rebuild) so extraction starts from a clean VRAM floor.
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"[CACHE] split '{split}': {len(batches)} batches "
              f"(token budget {max_batch_tokens}, attention budget "
              f"{max_attn_elems / 1e6:.0f}M elems, padded to multiples of "
              f"{PAD_MULTIPLE}); free VRAM {free_b / 2**30:.2f} / "
              f"{total_b / 2**30:.2f} GB.")

    writer = TrunkCacheWriter(cfg.cache.dir, split, num_records=len(kept))
    try:
        t0 = time.time()
        done = 0
        for batch_pos in batches:
            # Materialize the token batch, padded to the batch's 64-bucket.
            pad_len = max(bucketed[p] for p in batch_pos)
            tokens = torch.full((len(batch_pos), pad_len), 1, dtype=torch.long)
            for row, p in enumerate(batch_pos):
                seq = _rec_get(records[kept[p]], ('primary', 'sequence', 'seq'), default='')
                toks = _seq_to_tokens(seq)
                tokens[row, : toks.shape[0]] = torch.from_numpy(toks)
            tokens = tokens.to(device)

            with torch.inference_mode(), torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=device.type == "cuda"):
                hidden, _ = backbone.forward_trunk(tokens)   # [B, T, 1280] bf16

            for row, p in enumerate(batch_pos):
                L = lengths[p]
                seq = _rec_get(records[kept[p]], ('primary', 'sequence', 'seq'), default='')
                writer.append(p, hidden[row, : L + 2].contiguous(), seq)
            done += len(batch_pos)
            if device.type == "cuda":
                # Hard guarantee against segment accumulation: release
                # segments the current batch will never reuse. Cheap here --
                # the loop already synchronizes per protein for the D2H
                # copies, and extraction is not latency-sensitive.
                torch.cuda.empty_cache()
            if done % 2000 < len(batch_pos):
                el = time.time() - t0
                if device.type == "cuda":
                    free_b, _ = torch.cuda.mem_get_info()
                    mem = (f", reserved {torch.cuda.memory_reserved() / 2**30:.2f} GB, "
                           f"driver free {free_b / 2**30:.2f} GB")
                else:
                    mem = ""
                print(f"[CACHE] split '{split}': {done}/{len(kept)} proteins "
                      f"({el:.0f}s elapsed{mem})")
        meta = writer.finalize({
            "esm_model_name": "esm2_t33_650M_UR50D",
            "trunk_end": int(backbone.trunk_end),
            "casp_version": int(cfg.data.casp_version),
            "thinning": int(cfg.data.thinning),
            "max_len": max_len,
            "skipped_long": skipped,
        })
        el = time.time() - t0
        print(f"[CACHE] split '{split}': wrote {len(kept)} proteins "
              f"({meta['total_rows']} rows) in {el:.0f}s -> "
              f"{Path(cfg.cache.dir) / (split + '.bin')}")
    except BaseException:
        writer.abort()
        print(f"[CACHE] split '{split}': extraction FAILED; temporary files removed.")
        raise


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Extract frozen-trunk embeddings")
    parser.add_argument("--config", default="lora_baseline/configs/default.yaml")
    parser.add_argument("--splits", nargs="*", default=None,
                        help="Defaults to the train split + validation pool. "
                             "Never cache train-eval/test (evaluate.py runs live).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-extract even if the cache files exist.")
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--max-attn-elems", type=int,
                        default=DEFAULT_MAX_ATTN_ELEMS,
                        help="Per-batch attention budget: B * heads * T^2. "
                             "Caps VRAM for long-sequence batches (fair-esm "
                             "materializes full attention maps).")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)

    splits = args.splits
    if not splits:
        splits = [cfg.data.train_split] + cfg.data.validation_splits
    for banned in ("train-eval", "test"):
        if banned in splits:
            raise SystemExit(
                f"Refusing to cache split '{banned}': evaluate.py must stay live.")

    print(f"[CACHE] Building ESM-2 backbone (trunk_end = "
          f"{ESM2_650M_LAYERS - max(cfg.model.attn_extract_layers, cfg.lora.num_layers)})...")
    backbone = ESM2LoRABackbone(cfg.lora, cfg.model).to(device)
    backbone.eval()

    print("[CACHE] Loading SidechainNet "
          f"(CASP{cfg.data.casp_version}, thinning {cfg.data.thinning})...")
    raw = load_sidechainnet(cfg)

    for split in splits:
        bin_path = Path(cfg.cache.dir) / f"{split}.bin"
        if bin_path.exists() and not args.overwrite:
            print(f"[CACHE] split '{split}': {bin_path} already exists; use "
                  f"--overwrite to re-extract. Skipping.")
            continue
        extract_split(backbone, cfg, raw, split, device, args.max_batch_tokens,
                      max_attn_elems=args.max_attn_elems)

    print("[CACHE] Done.")


if __name__ == "__main__":
    main()
