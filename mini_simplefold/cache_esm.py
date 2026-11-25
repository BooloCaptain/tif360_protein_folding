"""Frozen ESM-2 (650M) Layer-33 embedding cache for mini_simplefold.

Extracts the FINAL-layer representation (layer 33, post
``emb_layer_norm_after``) of the completely frozen ESM-2 650M on full
sequences and stores one ``[L, 1280]`` bf16 row block per chain --
BOS/EOS stripped (nothing is ever fine-tuned here, so the special-token
rows carry no train-time role).

Storage reuses the verified ``lora_baseline`` format verbatim: raw int16
bytes (bf16 and int16 share itemsize), one flat ``{split}.bin`` memmap, a
``{split}.meta.json`` with per-chain offsets/lengths and SHA-1 sequence
checksums, tmp-file + atomic-rename finalization, and the WSL-aware
host-disk safety check (``check_disk_space`` queries the real Windows
host drive backing the cache directory).

Usage:
    python -m mini_simplefold.cache_esm --config mini_simplefold/configs/overfit_32_strict.yaml \
        [--splits train valid] [--limit 32] [--cache-dir mini_simplefold/cache_mini]

``--limit N`` extracts a length-stratified N-chain subset (seed 42,
lora_baseline convention; selected positions stored in the meta) so the
32-protein overfit harness needs ~5 MB instead of a full-dataset pass.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

# Read-only reuse of the verified lora_baseline cache utilities.
from lora_baseline.data.trunk_cache import (
    EMBED_DIM, check_disk_space, sequence_checksum,
)

ESM2_REPR_LAYER = 33          # final layer of esm2_t33_650M
CACHE_FORMAT = "esm2-650m-layer33-bf16-int16"
DEDUP_CACHE_FORMAT = "esm2-650m-layer33-bf16-int16-dedup-v1"

# Phase-9 B_esm3b / B_apc: frozen ESM2-3B Layer-36 embeddings
# ([L, 2560] bf16 int16-view) + pretrained contact-head APC contact
# probabilities ([L, L] uint8, round(clamp(p, 0, 1) * 255)) extracted
# in a SINGLE forward pass per unique sequence.
ESM3B_REPR_LAYER = 36          # final layer of esm2_t36_3B_UR50D
ESM3B_EMBED_DIM = 2560
DEDUP_3B_CACHE_FORMAT = "esm2-3b-layer36-bf16-int16-dedup-apc-uint8-v1"


# ---------------------------------------------------------------------------
# Writer / reader (same protocol as lora_baseline trunk_cache)
# ---------------------------------------------------------------------------
class Layer33CacheWriter:
    """Streams bf16 Layer-33 rows to ``{split}.bin`` + atomic ``.meta.json``."""

    def __init__(self, cache_dir: str, split: str, num_records: int):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.num_records = num_records
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bin_path = self.cache_dir / f"{split}.bin"
        self.meta_path = self.cache_dir / f"{split}.meta.json"
        self._tmp_bin = self.cache_dir / f"{split}.bin.tmp"
        self._fh = open(self._tmp_bin, "wb")
        self._row_cursor = 0
        self._offsets: List[Optional[int]] = [None] * num_records
        self._lengths: List[int] = [0] * num_records
        self._checksums: List[str] = [""] * num_records

    def append(self, position: int, hidden: torch.Tensor, seq: str) -> None:
        """Append one chain's ``[L, EMBED_DIM]`` bf16 rows."""
        if hidden.ndim != 2 or hidden.shape[1] != EMBED_DIM:
            raise ValueError(f"hidden must be [L, {EMBED_DIM}], got {tuple(hidden.shape)}")
        rows = hidden.detach().to(torch.bfloat16).contiguous().view(torch.int16)
        arr = rows.cpu().numpy()
        self._fh.write(arr.tobytes())
        self._offsets[position] = self._row_cursor
        self._lengths[position] = int(hidden.shape[0])
        self._checksums[position] = sequence_checksum(seq)
        self._row_cursor += int(hidden.shape[0])

    def finalize(self, extra_meta: Optional[dict] = None) -> None:
        self._fh.close()
        os.replace(self._tmp_bin, self.bin_path)   # atomic rename
        meta = {
            "format": CACHE_FORMAT,
            "embed_dim": EMBED_DIM,
            "dtype": "bfloat16",
            "storage": "int16-memmap",
            "layer": ESM2_REPR_LAYER,
            "num_records": self.num_records,
            "total_rows": self._row_cursor,
            "offsets": self._offsets,
            "lengths": self._lengths,
            "checksums": self._checksums,
        }
        if extra_meta:
            meta.update(extra_meta)
        tmp_meta = self.cache_dir / f"{self.split}.meta.json.tmp"
        with open(tmp_meta, "w") as fh:
            json.dump(meta, fh)
        os.replace(tmp_meta, self.meta_path)       # atomic rename


class Layer33CacheReader:
    """Lazy per-worker memmap reader with SHA-1 sequence verification."""

    def __init__(self, cache_dir: str, split: str):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.bin_path = self.cache_dir / f"{split}.bin"
        self.meta_path = self.cache_dir / f"{split}.meta.json"
        if not self.bin_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"Layer-33 cache for split '{split}' not found in '{cache_dir}'. "
                f"Run: python -m mini_simplefold.cache_esm --splits {split} "
                f"--cache-dir {cache_dir}")
        with open(self.meta_path) as fh:
            self.meta = json.load(fh)
        if self.meta.get("format") != CACHE_FORMAT:
            raise ValueError(
                f"Cache format mismatch: expected {CACHE_FORMAT}, "
                f"got {self.meta.get('format')}")
        self._mmap: Optional[np.memmap] = None

    @property
    def num_records(self) -> int:
        return int(self.meta["num_records"])

    def length(self, idx: int) -> int:
        return int(self.meta["lengths"][idx])

    def _open(self) -> np.memmap:
        if self._mmap is None:
            self._mmap = np.memmap(self.bin_path, dtype=np.int16, mode="r")
        return self._mmap

    def rows(self, idx: int, seq: Optional[str] = None) -> np.ndarray:
        """``[L, 1280]`` bf16-view rows for chain `idx` (checksum-verified)."""
        if seq is not None:
            expected = self.meta["checksums"][idx]
            actual = sequence_checksum(seq)
            if expected != actual:
                raise ValueError(
                    f"Layer-33 cache checksum mismatch at index {idx}: dataset "
                    f"order does not match cache order (expected {expected[:8]}..., "
                    f"got {actual[:8]}...).")
        offset = int(self.meta["offsets"][idx])
        length = int(self.meta["lengths"][idx])
        mmap = self._open()
        block = mmap[offset * EMBED_DIM: (offset + length) * EMBED_DIM]
        return block.reshape(length, EMBED_DIM).view(np.uint16)  # bf16 bits


# ---------------------------------------------------------------------------
# Sequence-deduplicated pool cache (Regime A/B share ONE cache)
# ---------------------------------------------------------------------------
class DedupLayer33CacheWriter:
    """Streams UNIQUE-sequence bf16 rows to ``{pool}.bin`` + atomic meta.

    ProteinFlow PDB biounits contain heavy homomultimer / sequence
    redundancy; each unique ``seq_sha1`` is stored ONCE. ``meta["entries"]``
    maps seq_sha1 -> [row_offset, length]; datasets slice
    ``[start:end]`` on the fly when cropping.
    """

    def __init__(self, cache_dir: str, pool: str):
        self.cache_dir = Path(cache_dir)
        self.pool = pool
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bin_path = self.cache_dir / f"{pool}.bin"
        self.meta_path = self.cache_dir / f"{pool}.meta.json"
        self._tmp_bin = self.cache_dir / f"{pool}.bin.tmp"
        self._fh = open(self._tmp_bin, "wb")
        self._row_cursor = 0
        self._entries: dict = {}

    def append(self, sha1: str, hidden: torch.Tensor) -> None:
        if sha1 in self._entries:
            raise ValueError(f"duplicate seq_sha1 appended: {sha1[:8]}...")
        if hidden.ndim != 2 or hidden.shape[1] != EMBED_DIM:
            raise ValueError(
                f"hidden must be [L, {EMBED_DIM}], got {tuple(hidden.shape)}")
        rows = hidden.detach().to(torch.bfloat16).contiguous().view(torch.int16)
        self._fh.write(rows.cpu().numpy().tobytes())
        self._entries[sha1] = [self._row_cursor, int(hidden.shape[0])]
        self._row_cursor += int(hidden.shape[0])

    def finalize(self, extra_meta: Optional[dict] = None) -> None:
        self._fh.close()
        os.replace(self._tmp_bin, self.bin_path)   # atomic rename
        meta = {
            "format": DEDUP_CACHE_FORMAT,
            "embed_dim": EMBED_DIM,
            "dtype": "bfloat16",
            "storage": "int16-memmap",
            "layer": ESM2_REPR_LAYER,
            "pool": self.pool,
            "num_unique": len(self._entries),
            "total_rows": self._row_cursor,
            "entries": self._entries,
        }
        if extra_meta:
            meta.update(extra_meta)
        tmp_meta = self.cache_dir / f"{self.pool}.meta.json.tmp"
        with open(tmp_meta, "w") as fh:
            json.dump(meta, fh)
        os.replace(tmp_meta, self.meta_path)       # atomic rename


class DedupLayer33CacheReader:
    """Lazy memmap reader keyed by seq_sha1 (checksum-verified pools)."""

    EXPECTED_FORMAT = DEDUP_CACHE_FORMAT

    def __init__(self, cache_dir: str, pool: str,
                 expected_format: Optional[str] = None):
        self.cache_dir = Path(cache_dir)
        self.pool = pool
        self.bin_path = self.cache_dir / f"{pool}.bin"
        self.meta_path = self.cache_dir / f"{pool}.meta.json"
        if not self.bin_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"Dedup Layer-33 cache for pool '{pool}' not found in "
                f"'{cache_dir}'. Run: python -m mini_simplefold.cache_esm "
                f"--pool {pool} --cache-dir {cache_dir}")
        with open(self.meta_path) as fh:
            self.meta = json.load(fh)
        fmt = expected_format or self.EXPECTED_FORMAT
        if self.meta.get("format") != fmt:
            raise ValueError(
                f"Cache format mismatch: expected {fmt}, "
                f"got {self.meta.get('format')}")
        self._entries = self.meta["entries"]
        self.embed_dim = int(self.meta.get("embed_dim", EMBED_DIM))
        self._mmap: Optional[np.memmap] = None

    @property
    def num_unique(self) -> int:
        return int(self.meta["num_unique"])

    def __contains__(self, sha1: str) -> bool:
        return sha1 in self._entries

    def _open(self) -> np.memmap:
        if self._mmap is None:
            self._mmap = np.memmap(self.bin_path, dtype=np.int16, mode="r")
        return self._mmap

    def rows(self, sha1: str) -> np.ndarray:
        """[L, embed_dim] bf16-bit rows for the unique sequence ``sha1``."""
        entry = self._entries.get(sha1)
        if entry is None:
            raise KeyError(
                f"seq_sha1 {sha1[:8]}... not in dedup cache '{self.pool}'")
        offset, length = int(entry[0]), int(entry[1])
        mmap = self._open()
        block = mmap[offset * self.embed_dim:
                     (offset + length) * self.embed_dim]
        return block.reshape(length, self.embed_dim).view(np.uint16)


def open_cache_reader(cache_dir: str, name: str):
    """Sniff the meta format -> positional, dedup, or dedup-3B reader."""
    meta_path = Path(cache_dir) / f"{name}.meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Layer-33 cache '{name}' not found in '{cache_dir}'.")
    with open(meta_path) as fh:
        fmt = json.load(fh).get("format")
    if fmt == DEDUP_3B_CACHE_FORMAT:
        return DedupESM3BCacheReader(cache_dir, name)
    if fmt == DEDUP_CACHE_FORMAT:
        return DedupLayer33CacheReader(cache_dir, name)
    return Layer33CacheReader(cache_dir, name)


# ---------------------------------------------------------------------------
# ESM-2 forward helpers
# ---------------------------------------------------------------------------
def load_esm2_650m(device: torch.device):
    """Frozen ESM-2 650M (torch-hub cache) -- never fine-tuned here."""
    import esm  # fair-esm; torch is already imported (ROCm/WSL ordering)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, alphabet


# ---------------------------------------------------------------------------
# ESM-2 3B + APC contacts (Phase-9 B_esm3b / B_apc)
# ---------------------------------------------------------------------------
class DedupESM3BCacheWriter:
    """Streams UNIQUE-sequence ESM2-3B rows + uint8 APC maps.

    Two flat memmaps per pool: ``{pool}.bin`` ([L, 2560] bf16 rows,
    int16-view) and ``{pool}.apc.bin`` ([L, L] uint8 contact maps,
    round(clamp(p, 0, 1) * 255)). ``meta["entries"]`` maps
    seq_sha1 -> [emb_row_offset, length, apc_byte_offset].
    """

    def __init__(self, cache_dir: str, pool: str):
        self.cache_dir = Path(cache_dir)
        self.pool = pool
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bin_path = self.cache_dir / f"{pool}.bin"
        self.apc_bin_path = self.cache_dir / f"{pool}.apc.bin"
        self.meta_path = self.cache_dir / f"{pool}.meta.json"
        self._fh = open(self.cache_dir / f"{pool}.bin.tmp", "wb")
        self._fh_apc = open(self.cache_dir / f"{pool}.apc.bin.tmp", "wb")
        self._row_cursor = 0
        self._apc_cursor = 0
        self._entries: dict = {}

    def append(self, sha1: str, hidden: torch.Tensor,
               contacts: torch.Tensor) -> None:
        if sha1 in self._entries:
            raise ValueError(f"duplicate seq_sha1 appended: {sha1[:8]}...")
        if hidden.ndim != 2 or hidden.shape[1] != ESM3B_EMBED_DIM:
            raise ValueError(
                f"hidden must be [L, {ESM3B_EMBED_DIM}], "
                f"got {tuple(hidden.shape)}")
        L = int(hidden.shape[0])
        if tuple(contacts.shape) != (L, L):
            raise ValueError(
                f"contacts must be [L, L] = ({L}, {L}), "
                f"got {tuple(contacts.shape)}")
        rows = hidden.detach().to(torch.bfloat16).contiguous() \
            .view(torch.int16)
        self._fh.write(rows.cpu().numpy().tobytes())
        apc = torch.clamp(contacts.detach().float(), 0.0, 1.0)
        apc = torch.round(apc * 255.0).to(torch.uint8)
        self._fh_apc.write(apc.cpu().numpy().tobytes())
        self._entries[sha1] = [self._row_cursor, L, self._apc_cursor]
        self._row_cursor += L
        self._apc_cursor += L * L

    def finalize(self, extra_meta: Optional[dict] = None) -> None:
        self._fh.close()
        self._fh_apc.close()
        os.replace(self.cache_dir / f"{self.pool}.bin.tmp", self.bin_path)
        os.replace(self.cache_dir / f"{self.pool}.apc.bin.tmp",
                   self.apc_bin_path)
        meta = {
            "format": DEDUP_3B_CACHE_FORMAT,
            "embed_dim": ESM3B_EMBED_DIM,
            "dtype": "bfloat16",
            "storage": "int16-memmap",
            "layer": ESM3B_REPR_LAYER,
            "pool": self.pool,
            "apc_storage": "uint8-memmap",
            "apc_quant": "round(clamp(p,0,1)*255)",
            "num_unique": len(self._entries),
            "total_rows": self._row_cursor,
            "total_apc_bytes": self._apc_cursor,
            "entries": self._entries,
        }
        if extra_meta:
            meta.update(extra_meta)
        tmp_meta = self.cache_dir / f"{self.pool}.meta.json.tmp"
        with open(tmp_meta, "w") as fh:
            json.dump(meta, fh)
        os.replace(tmp_meta, self.meta_path)       # atomic rename


class DedupESM3BCacheReader(DedupLayer33CacheReader):
    """sha1-keyed ESM2-3B Layer-36 + uint8 APC reader (Phase-9)."""

    EXPECTED_FORMAT = DEDUP_3B_CACHE_FORMAT

    def __init__(self, cache_dir: str, pool: str):
        super().__init__(cache_dir, pool, expected_format=DEDUP_3B_CACHE_FORMAT)
        self.apc_bin_path = self.cache_dir / f"{pool}.apc.bin"
        if not self.apc_bin_path.exists():
            raise FileNotFoundError(
                f"APC sidecar missing for pool '{pool}' in '{cache_dir}'.")
        self._apc_mmap: Optional[np.memmap] = None

    def _open_apc(self) -> np.memmap:
        if self._apc_mmap is None:
            self._apc_mmap = np.memmap(self.apc_bin_path, dtype=np.uint8,
                                        mode="r")
        return self._apc_mmap

    def apc(self, sha1: str) -> np.ndarray:
        """[L, L] uint8 APC contact map for the unique sequence ``sha1``."""
        entry = self._entries.get(sha1)
        if entry is None:
            raise KeyError(
                f"seq_sha1 {sha1[:8]}... not in dedup cache '{self.pool}'")
        _, length, apc_off = int(entry[0]), int(entry[1]), int(entry[2])
        mmap = self._open_apc()
        block = mmap[apc_off: apc_off + length * length]
        return block.reshape(length, length)


def load_esm2_3b(device: torch.device):
    """Frozen ESM-2 3B (torch-hub cache; ~11 GB download on first use).

    Weights are cast to bf16 (spec: 'bf16 offline') -- 5.6 GiB instead
    of 11.2 GiB on the 16 GB RX 9070 XT; the cached representations
    are stored bf16 anyway, so no precision is lost relative to the
    cache format.
    """
    import esm
    model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    model = model.eval().to(device=device, dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, alphabet


@torch.inference_mode()
def _extract_batch_3b(model, seqs: List[str], device: torch.device):
    """Layer-36 reps + pretrained contact-head APC maps, ONE forward pass.

    Returns ([L, 2560] fp32 each, [L, L] fp32 contact probabilities).
    """
    tokens, _ = _tokens_for_batch(model, seqs, device)
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                         enabled=use_amp):
        out = model(tokens, repr_layers=[ESM3B_REPR_LAYER],
                    return_contacts=True)
    reps = out["representations"][ESM3B_REPR_LAYER].float()
    # fair-esm's ContactPredictionHead returns contacts ALREADY
    # BOS/EOS-stripped [B, L, L] (unlike the representations, which
    # carry the special-token rows and need the [1:1+L] slice).
    contacts = out["contacts"].float().clamp(0.0, 1.0)
    return ([reps[b, 1: 1 + len(s)] for b, s in enumerate(seqs)],
            [contacts[b, : len(s), : len(s)]
             for b, s in enumerate(seqs)])


def _pack_batches_3b(lengths: List[int]) -> List[List[int]]:
    """Length-bucketed batches for ESM2-3B + contacts (16 GB VRAM):

    L <= 128: bs <= 16 | 129..256: bs <= 4 | 257..384: bs <= 2 |
    L > 384: bs = 1. Length-sorted so shapes recur.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur = [], []

    def bs_cap(L):
        if L <= 128:
            return 16
        if L <= 256:
            return 4
        if L <= 384:
            return 2
        return 1

    for i in order:
        L = lengths[i]
        if cur and (len(cur) >= bs_cap(max(L, lengths[cur[0]]))
                    or max(L, lengths[cur[0]]) > 384):
            batches.append(cur)
            cur = [i]
        else:
            cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def extract_pool_3b(model, cfg, split: str, pool: str,
                    device: torch.device,
                    cache_dir: Optional[str] = None,
                    probe: Optional[int] = None,
                    max_len_cap: Optional[int] = None,
                    overwrite: bool = False) -> Optional[dict]:
    """Extract ONE sequence-deduplicated ESM2-3B + APC pool cache.

    ``probe``: run a length-stratified N-sequence VRAM/time probe and
    RETURN the measurements without extracting. ``max_len_cap``: cap the
    pool's source length (pdb_crops_384 fallback when L > 384 blows the
    VRAM / time budget).
    """
    from .data import ProteinFlowMonomerDataset

    ds = ProteinFlowMonomerDataset(cfg, split)
    n = len(ds)
    if n == 0:
        print(f"[CACHE3B] pool '{pool}' (split '{split}'): nothing to do.")
        return None

    unique: dict = {}
    for i in range(n):
        sha = sequence_checksum(ds.sequence(i))
        if sha not in unique:
            unique[sha] = i
    uniq_indices = list(unique.values())
    if max_len_cap is not None:
        uniq_indices = [i for i in uniq_indices
                        if ds.get_length(i) <= int(max_len_cap)]
    uniq_lengths = [ds.get_length(i) for i in uniq_indices]
    total_rows = sum(uniq_lengths)
    total_apc = sum(L * L for L in uniq_lengths)
    emb_gib = total_rows * ESM3B_EMBED_DIM * 2 / 2**30
    apc_gib = total_apc / 2**30

    if probe is not None:
        probe = min(int(probe), len(uniq_indices))
        sel = _stratified_limit_indices(list(range(len(uniq_indices))),
                                        uniq_lengths, probe)
        sel_lengths = [uniq_lengths[i] for i in sel]
        batches = _pack_batches_3b(sel_lengths)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        done_rows = 0
        for batch in batches:
            seqs = [ds.sequence(uniq_indices[sel[i]]) for i in batch]
            hiddens, _contacts = _extract_batch_3b(model, seqs, device)
            done_rows += sum(len(s) for s in seqs)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        dt = time.time() - t0
        peak = (torch.cuda.max_memory_allocated() / 2**30
                if device.type == "cuda" else 0.0)
        rows_s = done_rows / max(dt, 1e-6)
        projected_s = total_rows / max(rows_s, 1e-6)
        info = {
            "probe_sequences": probe, "probe_rows": done_rows,
            "probe_seconds": round(dt, 1), "rows_s": round(rows_s, 1),
            "peak_vram_gib": round(peak, 2),
            "unique_sequences": len(uniq_indices),
            "total_rows": total_rows,
            "projected_total_minutes": round(projected_s / 60.0, 1),
            "emb_gib": round(emb_gib, 2), "apc_gib": round(apc_gib, 2),
        }
        print(f"[CACHE3B] PROBE pool '{pool}': {json.dumps(info)}")
        return info

    out_dir = cache_dir if cache_dir is not None else cfg.cache.dir
    bin_path = Path(out_dir) / f"{pool}.bin"
    if bin_path.exists() and not overwrite:
        print(f"[CACHE3B] pool '{pool}': {bin_path} already exists; "
              f"skipping (use --overwrite to redo).")
        return None

    print(f"[CACHE3B] pool '{pool}' (split '{split}'): {n} chains -> "
          f"{len(uniq_indices)} UNIQUE sequences, "
          f"{total_rows / 1e6:.2f}M rows -> {emb_gib:.2f} GiB emb + "
          f"{apc_gib:.2f} GiB APC (dir: {out_dir}).")
    check_disk_space(out_dir, int((emb_gib + apc_gib) * 2**30),
                     cfg.cache.min_free_gb)

    batches = _pack_batches_3b(uniq_lengths)
    writer = DedupESM3BCacheWriter(out_dir, pool)

    t0 = time.time()
    done = 0
    for batch in batches:
        seqs = [ds.sequence(uniq_indices[i]) for i in batch]
        shas = [sequence_checksum(s) for s in seqs]
        hiddens, contacts = _extract_batch_3b(model, seqs, device)
        for sha, hidden, cont in zip(shas, hiddens, contacts):
            writer.append(sha, hidden, cont)
        done += len(batch)
        if done % 500 < len(batch):
            print(f"[CACHE3B] pool '{pool}': {done}/{len(uniq_indices)} "
                  f"unique ({time.time() - t0:.0f}s)")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    writer.finalize(extra_meta={
        "split": split,
        "num_chains": n,
        "filters": {"monomers_only": bool(cfg.data.monomers_only),
                    "min_len": int(cfg.data.min_len),
                    "max_len": int(max_len_cap or cfg.data.max_len),
                    "max_missing_frac": float(cfg.data.max_missing_frac)},
    })
    print(f"[CACHE3B] pool '{pool}': DONE {len(uniq_indices)} unique seqs "
          f"in {time.time() - t0:.0f}s -> {bin_path}")


def _tokens_for_batch(model, seqs: List[str], device: torch.device):
    bc = model.alphabet.get_batch_converter()
    data = [("p", seq) for seq in seqs]
    _, _, tokens = bc(data)
    return tokens.to(device), [len(s) for s in seqs]


@torch.inference_mode()
def _extract_batch(model, seqs: List[str], device: torch.device) -> List[torch.Tensor]:
    """Final-layer reps for a batch; BOS/EOS stripped -> [L, 1280] each."""
    tokens, _ = _tokens_for_batch(model, seqs, device)
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                         enabled=use_amp):
        out = model(tokens, repr_layers=[ESM2_REPR_LAYER],
                    return_contacts=False)
    reps = out["representations"][ESM2_REPR_LAYER].float()   # [B, T, 1280]
    return [reps[b, 1: 1 + len(seq)] for b, seq in enumerate(seqs)]


def _pack_batches(lengths: List[int], max_batch_tokens: int,
                  max_attn_elems: int) -> List[List[int]]:
    """Length-sorted token-budget batches with an attention-element cap.

    Padded lengths are bucketed to multiples of 64 so shapes RECUR and the
    caching allocator can reuse freed blocks (verified fix for the WSL
    VRAM-overflow; see repo memory notes).
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    PAD_MULTIPLE = 64
    batches, cur, cur_tokens, cur_max = [], [], 0, 0
    for i in order:
        L = lengths[i]
        L_pad = ((max(L, cur_max) + PAD_MULTIPLE - 1) // PAD_MULTIPLE) * PAD_MULTIPLE \
            if cur else ((L + PAD_MULTIPLE - 1) // PAD_MULTIPLE) * PAD_MULTIPLE
        new_tokens = (len(cur) + 1) * L_pad
        new_attn = (len(cur) + 1) * L_pad * L_pad
        if cur and (new_tokens > max_batch_tokens or new_attn > max_attn_elems):
            batches.append(cur)
            cur, cur_tokens, cur_max = [i], L, L
        else:
            cur.append(i)
            cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    return batches


def _stratified_limit_indices(positions: List[int], lengths: List[int],
                              limit: int, seed: int = 42) -> List[int]:
    """Length-stratified subset (seed 42, lora_baseline convention)."""
    if limit >= len(positions):
        return list(positions)
    from sklearn.model_selection import train_test_split
    labels = ["short" if L < 80 else ("mid" if L < 110 else "long")
              for L in (lengths[p] for p in positions)]
    try:
        _, sub = train_test_split(positions, test_size=int(limit),
                                  stratify=labels, random_state=seed)
        return sorted(int(i) for i in sub)
    except ValueError:
        import random
        return sorted(random.Random(seed).sample(positions, int(limit)))


# ---------------------------------------------------------------------------
# Split extraction
# ---------------------------------------------------------------------------
def extract_split(model, cfg, split: str, device: torch.device,
                  max_batch_tokens: int = 16384,
                  max_attn_elems: int = 20_000_000,
                  limit: Optional[int] = None,
                  cache_dir: Optional[str] = None,
                  overwrite: bool = False) -> None:
    from .data import ProteinFlowMonomerDataset

    ds = ProteinFlowMonomerDataset(cfg, split)
    n = len(ds)
    lengths = [ds.get_length(i) for i in range(n)]
    kept = list(range(n))
    if limit is not None:
        limit = min(int(limit), n)
        kept = _stratified_limit_indices(kept, lengths, limit)
        print(f"[CACHE] split '{split}': --limit {limit} -> length-stratified "
              f"subset (seed 42 convention, positions stored in meta).")
    if not kept:
        print(f"[CACHE] split '{split}': nothing to do (0 chains kept).")
        return

    out_dir = cache_dir if cache_dir is not None else cfg.cache.dir
    bin_path = Path(out_dir) / f"{split}.bin"
    if bin_path.exists() and not overwrite:
        print(f"[CACHE] split '{split}': {bin_path} already exists; skipping "
              f"(use --overwrite to redo).")
        return

    kept_lengths = [lengths[i] for i in kept]
    total_rows = sum(kept_lengths)
    needed_bytes = total_rows * EMBED_DIM * 2
    print(f"[CACHE] split '{split}': {len(kept)} chains, "
          f"{total_rows / 1e6:.2f}M rows -> {needed_bytes / 2**30:.3f} GiB "
          f"(dir: {out_dir}).")
    check_disk_space(out_dir, needed_bytes, cfg.cache.min_free_gb)

    batches = _pack_batches(kept_lengths, max_batch_tokens, max_attn_elems)
    writer = Layer33CacheWriter(out_dir, split, num_records=len(kept))

    t0 = time.time()
    done = 0
    for batch in batches:
        seqs = [ds.sequence(kept[i]) for i in batch]
        hiddens = _extract_batch(model, seqs, device)
        for i, seq, hidden in zip(batch, seqs, hiddens):
            writer.append(i, hidden, seq)
        done += len(batch)
        if done % 500 < len(batch):
            print(f"[CACHE] split '{split}': {done}/{len(kept)} chains "
                  f"({time.time() - t0:.0f}s)")
        if device.type == "cuda":
            # Hard guarantee: no allocator creep on shape-changing batches
            # (verified fix; reserved segments otherwise accumulate).
            torch.cuda.empty_cache()

    writer.finalize(extra_meta={
        "max_len": int(cfg.data.max_len),
        "limit": limit,
        "limit_indices": kept if limit is not None else None,
    })
    print(f"[CACHE] split '{split}': DONE {len(kept)} chains in "
          f"{time.time() - t0:.0f}s -> {bin_path}")


def extract_pool(model, cfg, split: str, pool: str,
                  device: torch.device,
                  max_batch_tokens: int = 16384,
                  max_attn_elems: int = 20_000_000,
                  cache_dir: Optional[str] = None,
                  overwrite: bool = False) -> None:
    """Extract ONE sequence-deduplicated pool cache (Regime A/B).

    The pool is defined by the config's data filters (monomers_only,
    min/max_len, max_missing_frac) on ``split``; unique sequences are
    keyed by seq_sha1 so overlapping pools (strict_monomers_128 ⊂
    complete_short_128 ⊂ pdb_crops_512) can share a single extraction.
    """
    from .data import ProteinFlowMonomerDataset

    ds = ProteinFlowMonomerDataset(cfg, split)
    n = len(ds)
    if n == 0:
        print(f"[CACHE] pool '{pool}' (split '{split}'): nothing to do.")
        return

    # Deterministic first-seen order of unique sequences.
    unique: dict = {}
    for i in range(n):
        sha = sequence_checksum(ds.sequence(i))
        if sha not in unique:
            unique[sha] = i
    uniq_indices = list(unique.values())
    uniq_lengths = [ds.get_length(i) for i in uniq_indices]

    out_dir = cache_dir if cache_dir is not None else cfg.cache.dir
    bin_path = Path(out_dir) / f"{pool}.bin"
    if bin_path.exists() and not overwrite:
        print(f"[CACHE] pool '{pool}': {bin_path} already exists; skipping "
              f"(use --overwrite to redo).")
        return

    total_rows = sum(uniq_lengths)
    needed_bytes = total_rows * EMBED_DIM * 2
    print(f"[CACHE] pool '{pool}' (split '{split}'): {n} chains -> "
          f"{len(uniq_indices)} UNIQUE sequences, {total_rows / 1e6:.2f}M "
          f"rows -> {needed_bytes / 2**30:.3f} GiB (dir: {out_dir}).")
    check_disk_space(out_dir, needed_bytes, cfg.cache.min_free_gb)

    batches = _pack_batches(uniq_lengths, max_batch_tokens, max_attn_elems)
    writer = DedupLayer33CacheWriter(out_dir, pool)

    t0 = time.time()
    done = 0
    for batch in batches:
        seqs = [ds.sequence(uniq_indices[i]) for i in batch]
        shas = [sequence_checksum(s) for s in seqs]
        hiddens = _extract_batch(model, seqs, device)
        for sha, seq, hidden in zip(shas, seqs, hiddens):
            writer.append(sha, hidden)
        done += len(batch)
        if done % 500 < len(batch):
            print(f"[CACHE] pool '{pool}': {done}/{len(uniq_indices)} unique "
                  f"({time.time() - t0:.0f}s)")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    writer.finalize(extra_meta={
        "split": split,
        "num_chains": n,
        "filters": {"monomers_only": bool(cfg.data.monomers_only),
                    "min_len": int(cfg.data.min_len),
                    "max_len": int(cfg.data.max_len),
                    "max_missing_frac": float(cfg.data.max_missing_frac)},
    })
    print(f"[CACHE] pool '{pool}': DONE {len(uniq_indices)} unique seqs in "
          f"{time.time() - t0:.0f}s -> {bin_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str,
                        default="mini_simplefold/configs/overfit_32_strict.yaml")
    parser.add_argument("--splits", type=str, nargs="*",
                        default=None,
                        help="Splits to extract (default: train + val).")
    parser.add_argument("--pool", type=str, default=None,
                        help="Extract a sequence-DEDUPLICATED pool cache "
                             "named POOL (Regime A/B). Requires a config "
                             "whose data filters define the pool.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Length-stratified N-chain mini subset per split.")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--esm3b", action="store_true",
                        help="ESM2-3B Layer-36 + uint8 APC contacts "
                             "(new-format dedup pool cache; Phase-9).")
    parser.add_argument("--probe", type=int, default=None,
                        help="With --esm3b --pool: length-stratified "
                             "N-sequence VRAM/time probe (no extraction).")
    parser.add_argument("--max-len-cap", type=int, default=None,
                        help="With --esm3b --pool: cap the pool's source "
                             "length (e.g. 384 fallback).")
    args = parser.parse_args()

    from .config import load_config
    cfg = load_config(args.config)

    device = torch.device(cfg.device if torch.cuda.is_available()
                          or cfg.device == "cpu" else "cpu")

    if args.esm3b:
        if not args.pool:
            parser.error("--esm3b requires --pool (dedup pool protocol).")
        print(f"[CACHE3B] loading frozen ESM-2 3B on {device} ...")
        model, _alphabet = load_esm2_3b(device)
        splits = args.splits or [cfg.data.train_split]
        for split in splits:
            extract_pool_3b(model, cfg, split, args.pool, device,
                            cache_dir=args.cache_dir,
                            probe=args.probe,
                            max_len_cap=args.max_len_cap,
                            overwrite=args.overwrite)
        return

    print(f"[CACHE] loading frozen ESM-2 650M on {device} ...")
    model, _alphabet = load_esm2_650m(device)

    if args.pool is not None:
        splits = args.splits or [cfg.data.train_split]
        for split in splits:
            extract_pool(model, cfg, split, args.pool, device,
                         max_batch_tokens=args.max_batch_tokens,
                         cache_dir=args.cache_dir,
                         overwrite=args.overwrite)
        return

    splits = args.splits
    if splits is None:
        splits = [cfg.data.train_split, cfg.data.val_split]

    for split in splits:
        extract_split(model, cfg, split, device,
                      max_batch_tokens=args.max_batch_tokens,
                      limit=args.limit,
                      cache_dir=args.cache_dir,
                      overwrite=args.overwrite)


if __name__ == "__main__":
    main()
