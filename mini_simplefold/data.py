"""ProteinFlow short-monomer dataset for Mini-SimpleFold (sidecar-backed).

``ProteinFlowMonomerDataset`` reads the compact parsed sidecar built by
``mini_simplefold.prepare_data`` (raw ProteinFlow pickles are parsed once,
never mutated). Config-driven filters:

  * ``data.monomers_only`` (default true): only TRUE single-chain
    biounits (``n_chains_biounit == 1`` -- the structural criterion;
    ``classes.pickle`` covers only the test split's 977 clusters, so the
    class label is unavailable on train/valid).
  * ``data.min_len`` / ``data.max_len`` (30 / 128).
  * ``data.max_missing_frac`` (0.10).
  * ``data.min_bond_len`` / ``data.max_bond_len`` (2.0 / 4.5 A): broken
    sequential CA-CA bonds are treated as internal gaps, producing clean
    ``mask_1d [L]`` and unbroken ``segment_ids [L]`` (prefix-sum IDs).

Because ``max_len`` is short, sequences are NEVER randomly cropped: full
cleaned domains are padded to the batch max length (multiple of
``data.pad_multiple``). For long-chain pools (Regime A ``pdb_crops``),
``data.crop_len`` enables a random contiguous crop with local missing
fraction <= ``max_missing_frac`` (fallback: best-coverage window), with
the ESM-2 Layer-33 window sliced in alignment. Zero-centering +
``coord_scale`` normalization happen in the flow
(``flow.build_multicopy_batch``).

The frozen ESM-2 Layer-33 embedding window is sliced directly from the
int16 memmap (lazy per-worker open, SHA-1 checksum verified).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from lora_baseline.data.trunk_cache import sequence_checksum

from .cache_esm import EMBED_DIM, DedupLayer33CacheReader, Layer33CacheReader

BOND_MIN, BOND_MAX = 2.0, 4.5   # A; verified CA-CA plausibility window


# ---------------------------------------------------------------------------
# Cleaning: masks + unbroken-chain segments from the CA trace
# ---------------------------------------------------------------------------
def compute_masks_and_segments(coords: np.ndarray, raw_mask: np.ndarray,
                               bond_min: float = BOND_MIN,
                               bond_max: float = BOND_MAX):
    """Verified cleaning guards -> (mask_1d, segment_ids).

    Non-finite coords and bonds outside [bond_min, bond_max] are gaps;
    segment IDs increment at every gap boundary (prefix sum).
    """
    L = coords.shape[0]
    finite = np.isfinite(coords).all(axis=-1).astype(np.float32)
    mask_1d = raw_mask.astype(np.float32) * finite

    if L > 1:
        d = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
        bad_bond = (~np.isfinite(d)) | (d > bond_max) | (d < bond_min)
    else:
        bad_bond = np.zeros(0, dtype=bool)

    break_flags = np.zeros(L, dtype=np.int64)
    if L > 1:
        # A break precedes residue i (i >= 1) when either neighbor is a
        # gap or the (i-1 -> i) bond is implausible.
        cur = (mask_1d[1:] == 0) | (mask_1d[:-1] == 0) | bad_bond
        break_flags[1:] = cur.astype(np.int64)
    segment_ids = np.cumsum(break_flags).astype(np.int64)
    return mask_1d, segment_ids


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class ProteinFlowMonomerDataset(Dataset):
    """Sidecar-backed short-monomer dataset emitting flow training items.

    Items: coords [L, 3] fp32 Angstrom (zeroed at invalid residues),
    mask_1d [L], segment_ids [L], esm_emb [L, 1280] bf16 bits (cached).
    """

    def __init__(self, cfg, split: str,
                 cache_reader=None,
                 deterministic_crops: bool = False):
        self.cfg = cfg
        self.split = split
        d = cfg.data
        min_len, max_len = int(d.min_len), int(d.max_len)
        monomers_only = bool(d.monomers_only)
        crop_len = int(d.crop_len) if getattr(d, "crop_len", None) else 0
        if split == d.val_split:
            # Per-split validation overrides (None -> inherit).
            if d.val_monomers_only is not None:
                monomers_only = bool(d.val_monomers_only)
            if d.val_max_len is not None:
                max_len = int(d.val_max_len)
            if d.val_crop_len is not None:
                crop_len = int(d.val_crop_len) or 0
        self.min_len, self.max_len = min_len, max_len
        self.max_missing_frac = float(d.max_missing_frac)
        self.monomers_only = monomers_only
        self.cache = cache_reader
        # Contiguous random crop for long chains (Regime A pdb_crops).
        # Validation datasets pass deterministic_crops=True so val_tm is
        # reproducible (crop start seeded by dataset index).
        self.crop_len = crop_len
        self.deterministic_crops = bool(deterministic_crops)

        parsed_dir = Path(d.parsed_dir)
        meta_path = parsed_dir / f"{split}_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Parsed sidecar for split '{split}' not found at {meta_path}. "
                f"Run: python -m mini_simplefold.prepare_data --splits {split}")
        with open(meta_path) as fh:
            meta = json.load(fh)
        if meta.get("format") != "mini-simplefold-parsed-sidecar-v1":
            raise ValueError(f"Unexpected sidecar format in {meta_path}")
        records = meta["records"]

        # Deterministic filter chain (order = sidecar order).
        keep = []
        for i, r in enumerate(records):
            if not r["finite"]:
                continue
            if not (self.min_len <= r["length"] <= self.max_len):
                continue
            if r["missing_frac"] > self.max_missing_frac:
                continue
            if r["offset"] is None:
                continue
            if self.monomers_only and r["n_chains_biounit"] != 1:
                continue
            keep.append(i)
        self.records = [records[i] for i in keep]
        self._kept_positions = keep

        self._coords_mmap = np.memmap(parsed_dir / f"{split}_coords.bin",
                                       dtype=np.float32, mode="r")
        self._mask_mmap = np.memmap(parsed_dir / f"{split}_mask.bin",
                                    dtype=np.uint8, mode="r")
        n = len(self.records)
        print(f"[DATA] {split.upper()}: {n}/{len(records)} chains kept "
              f"(monomers_only={self.monomers_only}, "
              f"{self.min_len} <= L <= {self.max_len}, "
              f"missing <= {self.max_missing_frac}).")

    # -- index plumbing --------------------------------------------------
    def __len__(self) -> int:
        return len(self.records)

    def get_length(self, idx: int) -> int:
        return int(self.records[idx]["length"])

    def sequence(self, idx: int) -> str:
        return str(self.records[idx]["seq"])

    def _slice(self, idx: int):
        r = self.records[idx]
        off, L = int(r["offset"]), int(r["length"])
        ca = np.array(self._coords_mmap[off * 3: (off + L) * 3],
                      copy=True).reshape(L, 3)
        msk = np.array(self._mask_mmap[off: off + L], copy=True)
        return ca, msk

    # -- cropping ---------------------------------------------------------
    def _crop_start(self, idx: int, mask_1d: np.ndarray) -> int:
        """Random contiguous crop_len window with local missing fraction
        <= max_missing_frac (fallback: the best-coverage window).

        Deterministic (seeded by idx) when ``deterministic_crops``;
        otherwise the global numpy RNG (DataLoader workers are seeded
        per-epoch, so training crops vary across epochs).
        """
        L, C = len(mask_1d), self.crop_len
        max_start = L - C
        cum = np.concatenate([[0.0], np.cumsum(mask_1d)])
        starts = np.arange(max_start + 1)
        cov = cum[starts + C] - cum[starts]              # valid count per window
        ok = (1.0 - cov / C) <= self.max_missing_frac
        if self.deterministic_crops:
            rng = np.random.RandomState(int(idx))
        else:
            rng = np.random
        if ok.any():
            return int(rng.choice(np.flatnonzero(ok)))
        return int(starts[np.argmax(cov)])               # best coverage

    # -- dataset protocol -------------------------------------------------
    def __getitem__(self, idx: int) -> Dict:
        ca, msk = self._slice(idx)
        mask_1d, segment_ids = compute_masks_and_segments(
            ca, msk, self.cfg.data.min_bond_len, self.cfg.data.max_bond_len)

        start = 0
        if self.crop_len and ca.shape[0] > self.crop_len:
            start = self._crop_start(idx, mask_1d)
            ca = ca[start: start + self.crop_len]
            mask_1d = mask_1d[start: start + self.crop_len]
            segment_ids = segment_ids[start: start + self.crop_len]

        # Non-finite coords are excluded by mask_1d, but raw NaNs must not
        # survive into the item (NaN * 0 = NaN poisons masked sums).
        ca = np.where(np.isfinite(ca), ca, 0.0).astype(np.float32)

        item = {
            "coords": ca,
            "mask_1d": mask_1d,
            "segment_ids": segment_ids.astype(np.int64),
            "length": int(ca.shape[0]),
        }
        if self.cache is not None:
            if isinstance(self.cache, DedupLayer33CacheReader):
                rows = self.cache.rows(sequence_checksum(self.sequence(idx)))
            else:
                rows = self.cache.rows(idx)
            if start > 0 or rows.shape[0] > item["length"]:
                rows = rows[start: start + item["length"]]
            item["esm_emb"] = np.array(rows, copy=True)
        return item


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------
def collate_fn(batch: List[Dict], pad_multiple: int = 32,
               pad_to_len: Optional[int] = None) -> Dict:
    """Pad to a multiple of `pad_multiple`; emit the flow contract.

    No random cropping (max_len is short): full cleaned domains padded to
    the batch max length on the pad_multiple grid (shape recurrence for
    allocator reuse). With ``pad_to_len`` set (data.pad_to_max_len:
    true -- the torch.compile default), every batch pads to EXACTLY that
    length instead: fixed shapes => zero variable-shape Inductor
    recompilations on real ProteinFlow batches (p25/p50/p75 = 91/108/123
    would otherwise trigger a recompile per new shape bucket).
    """
    B = len(batch)
    lengths = [item["coords"].shape[0] for item in batch]
    if pad_to_len is not None:
        target = int(pad_to_len)
        L_max = ((target + pad_multiple - 1) // pad_multiple) * pad_multiple
        L_max = max(L_max, max(lengths))   # safety: never truncate
    else:
        L_max = ((max(lengths) + pad_multiple - 1) // pad_multiple) * pad_multiple

    coords = torch.zeros((B, L_max, 3), dtype=torch.float32)
    mask_1d = torch.zeros((B, L_max), dtype=torch.float32)
    segment_ids = torch.zeros((B, L_max), dtype=torch.long)
    esm_emb = torch.zeros((B, L_max, EMBED_DIM), dtype=torch.uint16)
    has_emb = any("esm_emb" in item for item in batch)

    for i, item in enumerate(batch):
        L = lengths[i]
        coords[i, :L] = torch.from_numpy(item["coords"]).float()
        mask_1d[i, :L] = torch.from_numpy(item["mask_1d"]).float()
        segment_ids[i, :L] = torch.from_numpy(item["segment_ids"]).long()
        if has_emb and "esm_emb" in item:
            esm_emb[i, :L] = torch.from_numpy(
                np.array(item["esm_emb"], copy=True))

    # Hard guarantee: batch tensors are finite.
    coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

    out = {
        "coords": coords,            # [B, L, 3] fp32, Angstrom
        "mask_1d": mask_1d,          # [B, L]
        "segment_ids": segment_ids,  # [B, L]
        "lengths": lengths,
    }
    if has_emb:
        out["esm_emb"] = esm_emb     # [B, L, 1280] bf16 bits (uint16 view)
    return out


def esm_emb_to_bf16(esm_emb_uint16: torch.Tensor) -> torch.Tensor:
    """[B, L, 1280] uint16 bf16-bits -> bf16 tensor."""
    return esm_emb_uint16.view(torch.bfloat16)


# ---------------------------------------------------------------------------
# Cluster-balanced sampling
# ---------------------------------------------------------------------------
class ClusterBalancedSampler(Sampler):
    """Uniform over ProteinFlow cluster ids, then uniform within cluster.

    One chain per cluster per epoch (epoch length = number of distinct
    clusters): over-represented PDB families cannot dominate gradients.
    """

    def __init__(self, dataset: ProteinFlowMonomerDataset, seed: int = 42):
        clusters: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(dataset.records):
            clusters[str(r["cluster"])].append(i)
        self._members = [v for v in clusters.values()]
        self.n_clusters = len(self._members)
        self.seed = int(seed)
        self._epoch = 0

    def __iter__(self) -> Iterator[int]:
        rng = np.random.RandomState(self.seed + self._epoch)
        self._epoch += 1
        order = rng.permutation(self.n_clusters)
        for c in order:
            members = self._members[c]
            yield members[rng.randint(len(members))]

    def __len__(self) -> int:
        return self.n_clusters


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def build_train_loader(dataset: ProteinFlowMonomerDataset, cfg,
                       collate_with=None) -> DataLoader:
    """Shuffled (or cluster-balanced) loader over unique proteins.

    Multi-copy expansion happens in the flow, not in the loader.
    """
    sampler = None
    if getattr(cfg.data, "cluster_balanced", False):
        sampler = ClusterBalancedSampler(dataset, seed=cfg.training.seed)
        print(f"[DATA] ClusterBalancedSampler: {sampler.n_clusters} clusters "
              f"(uniform over clusters, uniform within).")
    # Fixed-length padding for zero-recompile torch.compile.
    pad_to_len = None
    if getattr(cfg.data, "pad_to_max_len", False):
        pad_to_len = int(getattr(cfg.data, "crop_len", None)
                         or cfg.data.max_len)
        print(f"[DATA] pad_to_max_len: fixed training batch length "
              f"L={pad_to_len} (zero variable-shape recompiles).")
    return DataLoader(
        dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(cfg.data.num_workers),
        collate_fn=collate_with or (
            lambda b: collate_fn(b, cfg.data.pad_multiple, pad_to_len)),
        pin_memory=True,
        persistent_workers=int(cfg.data.num_workers) > 0,
        drop_last=True,
    )


def build_val_loader(dataset: ProteinFlowMonomerDataset, cfg,
                     batch_size: Optional[int] = None) -> DataLoader:
    """Length-sorted packed loader for validation sampling.

    Validation samples full structures with the model; packing
    similar-length proteins into one batch is ~5x faster with identical
    per-protein metrics (deterministic order, per-protein metrics on
    unpadded slices).
    """
    lengths = [dataset.get_length(i) for i in range(len(dataset))]
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    max_tokens = int(cfg.data.max_len) * max(
        8, int(cfg.training.batch_size))
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = lengths[i]
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, cur_max = [i], L
        else:
            cur.append(i)
            cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    return DataLoader(
        dataset,
        batch_sampler=batches,
        num_workers=int(cfg.data.num_workers),
        collate_fn=lambda b: collate_fn(b, cfg.data.pad_multiple),
        pin_memory=True,
    )
