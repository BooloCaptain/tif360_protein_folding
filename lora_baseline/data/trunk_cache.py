"""Full-length frozen-trunk embedding cache.

Storage format (zero-overhead memmap, bfloat16-safe):
  * One flat binary file per split: ``{split}.bin`` holding concatenated
    ``[L_i + 2, 1280]`` bf16 rows (index 0 = <bos>, 1..L_i = residues,
    L_i + 1 = <eos>), written as raw int16 bytes (bf16 and int16 share
    itemsize; NumPy has no native bf16).
  * ``{split}.meta.json``: integrity metadata -- model identity, trunk
    boundary, dtype, dataset identity (casp_version/thinning/max_len),
    per-protein offsets (in rows), residue lengths, and SHA-1 checksums of
    the primary sequences so dataset alignment is verified at load time.

Semantics note: the cache stores trunk features computed on the FULL
sequence. Training slices [BOS, crop, EOS] windows out of them, so the LoRA
tail sees full-length trunk context for cropped windows -- different from
live mode, which computes the trunk on the crop only. Checkpoints record a
``cache_mode`` flag and must not be resumed across modes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

EMBED_DIM = 1280          # ESM-2 650M hidden width
CACHE_DTYPE = "bfloat16"  # matches the bf16 autocast used in training


# ---------------------------------------------------------------------------
# Disk-space safety (WSL-aware)
# ---------------------------------------------------------------------------
def _is_wsl() -> bool:
    try:
        with open("/proc/version", "r") as fh:
            return "microsoft" in fh.read().lower()
    except OSError:
        return False


def effective_disk_path(cache_dir: str) -> str:
    """Path whose filesystem actually backs the cache bytes.

    Under WSL the cache lives in the ext4 VHDX, whose reported free space
    (hundreds of GB) is NOT the real constraint: the Windows host drive backs
    the VHDX and can be nearly full. Query the host mount instead -- unless
    the cache itself is on a Windows mount, in which case it is its own
    constraint.
    """
    if _is_wsl() and os.path.isdir("/mnt/c"):
        if os.path.abspath(cache_dir).startswith("/mnt/"):
            return cache_dir
        return "/mnt/c"
    return cache_dir


def check_disk_space(cache_dir: str, needed_bytes: int, min_free_gb: float) -> None:
    """Abort loudly if writing `needed_bytes` would leave too little real space."""
    path = effective_disk_path(cache_dir)
    free = shutil.disk_usage(path).free
    margin = min_free_gb * (2 ** 30)
    if free - needed_bytes < margin:
        raise RuntimeError(
            f"Refusing to write cache: needs {needed_bytes / 2**30:.2f} GiB, but "
            f"'{path}' reports only {free / 2**30:.2f} GiB free and the configured "
            f"safety margin is {min_free_gb:.1f} GiB. (Under WSL the ext4 df is "
            f"virtual; the Windows host drive is the real constraint. Note the "
            f"VHDX never auto-shrinks after deletion.)"
        )


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------
def sequence_checksum(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8", errors="replace")).hexdigest()


# ---------------------------------------------------------------------------
# Writer (used by lora_baseline.cache_embeddings)
# ---------------------------------------------------------------------------
class TrunkCacheWriter:
    """Streams bf16 trunk rows to `{split}.bin` and finalizes the metadata.

    Rows may be appended in any order (extraction batches are length-sorted);
    `offsets` is kept aligned with the ORIGINAL filtered-record order so the
    reader maps dataset index -> file position.
    """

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
        """Append one protein's trunk rows.

        Args:
          position: index of the protein in the filtered split order.
          hidden: [L + 2, EMBED_DIM] bf16 (or fp32 -- cast here) trunk output.
          seq: primary sequence (for the integrity checksum).
        """
        if hidden.ndim != 2 or hidden.shape[1] != EMBED_DIM:
            raise ValueError(f"hidden must be [L+2, {EMBED_DIM}], got {tuple(hidden.shape)}")
        rows = hidden.detach().to(torch.bfloat16).contiguous().view(torch.int16)
        self._fh.write(rows.cpu().numpy().tobytes())
        self._offsets[position] = self._row_cursor
        self._lengths[position] = hidden.shape[0] - 2
        self._checksums[position] = sequence_checksum(seq)
        self._row_cursor += hidden.shape[0]

    def finalize(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        """Close the stream, atomically rename, and write the metadata."""
        if any(o is None for o in self._offsets):
            missing = [i for i, o in enumerate(self._offsets) if o is None]
            raise RuntimeError(
                f"Cache incomplete: {len(missing)} record(s) never appended "
                f"(first missing position {missing[0]})."
            )
        self._fh.close()
        os.replace(self._tmp_bin, self.bin_path)
        meta = {
            **meta,
            "embed_dim": EMBED_DIM,
            "dtype": CACHE_DTYPE,
            "split": self.split,
            "num_records": self.num_records,
            "total_rows": self._row_cursor,
            "offsets": self._offsets,
            "residue_lengths": self._lengths,
            "checksums": self._checksums,
        }
        tmp_meta = self.cache_dir / f"{self.split}.meta.json.tmp"
        with open(tmp_meta, "w") as fh:
            json.dump(meta, fh)
        os.replace(tmp_meta, self.meta_path)
        return meta

    def abort(self) -> None:
        """Remove temporary files from a failed extraction."""
        try:
            self._fh.close()
        except Exception:
            pass
        for p in (self._tmp_bin, self.cache_dir / f"{self.split}.meta.json.tmp"):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Reader (used by ProteinDataset inside DataLoader workers)
# ---------------------------------------------------------------------------
class TrunkCacheReader:
    """Read-only memmap view of a trunk cache split, with integrity checks.

    The np.memmap handle is opened LAZILY (first `rows()` call) so that each
    DataLoader worker opens its own; an open handle is never pickled across
    workers.
    """

    def __init__(self, cache_dir: str, split: str, expected: Dict[str, Any],
                 sequences: Optional[Sequence[str]] = None):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.bin_path = self.cache_dir / f"{split}.bin"
        self.meta_path = self.cache_dir / f"{split}.meta.json"

        if not self.bin_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"Trunk cache for split '{split}' not found in '{cache_dir}'. "
                f"Run: python -m lora_baseline.cache_embeddings --config <cfg> "
                f"--splits {split}"
            )
        with open(self.meta_path) as fh:
            self.meta: Dict[str, Any] = json.load(fh)

        # --- fail loudly on any mismatch -----------------------------------
        mismatches = []
        for key, want in expected.items():
            got = self.meta.get(key)
            if got != want:
                mismatches.append(f"{key}: cache has {got!r}, expected {want!r}")
        if self.meta.get("embed_dim") != EMBED_DIM:
            mismatches.append(f"embed_dim: cache has {self.meta.get('embed_dim')!r}, "
                              f"expected {EMBED_DIM}")
        if self.meta.get("dtype") != CACHE_DTYPE:
            mismatches.append(f"dtype: cache has {self.meta.get('dtype')!r}, "
                              f"expected {CACHE_DTYPE!r}")
        if mismatches:
            raise ValueError(
                f"Trunk cache '{self.meta_path}' does not match the current "
                f"configuration:\n  - " + "\n  - ".join(mismatches) +
                f"\nRe-extract with: python -m lora_baseline.cache_embeddings "
                f"--config <config.yaml> --overwrite --splits {self.split}"
            )

        self.offsets: List[int] = self.meta["offsets"]
        self.residue_lengths: List[int] = self.meta["residue_lengths"]
        self.checksums: List[str] = self.meta["checksums"]
        self.total_rows: int = int(self.meta["total_rows"])

        if sequences is not None:
            if len(sequences) != len(self.checksums):
                raise ValueError(
                    f"Trunk cache split '{split}' holds {len(self.checksums)} records "
                    f"but the dataset has {len(sequences)}. The cache was extracted "
                    f"with a different filter (max_len={self.meta.get('max_len')}) "
                    f"or a different SidechainNet thinning."
                )
            bad = [i for i, seq in enumerate(sequences)
                   if sequence_checksum(seq) != self.checksums[i]]
            if bad:
                raise ValueError(
                    f"Trunk cache split '{split}' misaligned with the dataset at "
                    f"{len(bad)} position(s) (first: {bad[0]}). Record order or "
                    f"content differs from extraction time."
                )

        self._mmap: Optional[np.memmap] = None

    # -- pickling: never carry an open memmap across process boundaries ------
    def __getstate__(self):
        state = dict(self.__dict__)
        state["_mmap"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __len__(self) -> int:
        return len(self.residue_lengths)

    def _open(self) -> None:
        if self._mmap is None:
            self._mmap = np.memmap(
                self.bin_path, dtype=np.int16, mode="r",
                shape=(self.total_rows, EMBED_DIM),
            )

    def rows(self, idx: int) -> np.ndarray:
        """[L + 2, EMBED_DIM] int16 rows for protein `idx` (copied, safe to slice)."""
        self._open()
        off = self.offsets[idx]
        L = self.residue_lengths[idx]
        return np.array(self._mmap[off: off + L + 2])
