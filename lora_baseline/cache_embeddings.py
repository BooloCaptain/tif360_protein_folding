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
from .models.esm2_lora import ESM2LoRABackbone, ESM2_650M_LAYERS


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


def _pack_batches(lengths: List[int], max_tokens: int) -> List[List[int]]:
    """Finite length-sorted token-budget batches (extraction order)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, current, current_max = [], [], 0
    for idx in order:
        length = lengths[idx]
        if current and max(current_max, length) * (len(current) + 1) > max_tokens:
            batches.append(current)
            current, current_max = [idx], length
        else:
            current.append(idx)
            current_max = max(current_max, length)
    if current:
        batches.append(current)
    return batches


def extract_split(backbone: ESM2LoRABackbone, cfg: Config, raw, split: str,
                  device: torch.device, max_batch_tokens: int) -> None:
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
    total_rows = sum(L + 2 for L in lengths)
    needed_bytes = total_rows * EMBED_DIM * 2
    print(f"[CACHE] split '{split}': {total_rows / 1e6:.2f}M trunk rows -> "
          f"{needed_bytes / 2**30:.2f} GiB on disk.")

    # Real disk-space check (WSL-aware: queries the Windows host drive when
    # the cache lives on the ext4 VHDX).
    check_disk_space(cfg.cache.dir, needed_bytes, cfg.cache.min_free_gb)

    writer = TrunkCacheWriter(cfg.cache.dir, split, num_records=len(kept))
    try:
        t0 = time.time()
        done = 0
        for batch_pos in _pack_batches(lengths, max_batch_tokens):
            # Materialize the token batch (padded to the batch max length).
            batch_lens = [lengths[p] for p in batch_pos]
            pad_len = max(batch_lens)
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
            if done % 2000 < len(batch_pos):
                el = time.time() - t0
                print(f"[CACHE] split '{split}': {done}/{len(kept)} proteins "
                      f"({el:.0f}s elapsed)")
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
        extract_split(backbone, cfg, raw, split, device, args.max_batch_tokens)

    print("[CACHE] Done.")


if __name__ == "__main__":
    main()
