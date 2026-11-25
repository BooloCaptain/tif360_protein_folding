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
from .models.simplefold_dit import (UNK_INDEX, RESIDUE_TO_INDEX,
                                     sequence_to_restype)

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
        # Phase-9 A_aug: variable crop lengths (UniformInt(crop_len_min,
        # min(L, crop_len)) when L > crop_len; 0 -> fixed crop_len) and
        # spatial crops (SimpleFold App. A / Boltz-1: L_c 3D-nearest
        # valid residues around a random anchor, sequence order
        # preserved, segment_ids broken at every index jump).
        self.crop_len_min = int(getattr(d, "crop_len_min", 0) or 0)
        self.spatial_crop_prob = float(getattr(d, "spatial_crop_prob", 0.0))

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
    def _sample_crop_len(self, L_src: int, rng) -> int:
        """Window length: fixed crop_len (backwards compatible) or
        UniformInt(crop_len_min, min(L_src, crop_len)) for A_aug."""
        if self.crop_len_min > 0 and self.crop_len_min < self.crop_len:
            hi = min(L_src, self.crop_len)
            lo = min(self.crop_len_min, hi)
            return int(rng.randint(lo, hi + 1))
        return int(self.crop_len)

    def _crop_start(self, idx: int, mask_1d: np.ndarray,
                    crop_len: Optional[int] = None) -> int:
        """Random contiguous crop window with local missing fraction
        <= max_missing_frac (fallback: the best-coverage window).

        Deterministic (seeded by idx) when ``deterministic_crops``;
        otherwise the global numpy RNG (DataLoader workers are seeded
        per-epoch, so training crops vary across epochs).
        """
        C = int(crop_len if crop_len is not None else self.crop_len)
        L = len(mask_1d)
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

    def _spatial_crop(self, idx: int, ca: np.ndarray, mask_1d: np.ndarray,
                      segment_ids: np.ndarray):
        """SimpleFold App. A / Boltz-1 spatial crop (A_aug).

        Pick a random valid anchor residue, select the L_c nearest
        VALID residues by 3D CA distance, sort their original residue
        indices ascending (sequence order preserved), slice
        coords/restype/esm/apc, and recompute segment_ids so every
        non-consecutive index jump (idx[k+1] != idx[k] + 1) increments
        segment_id (prevents bogus 3.8 A bonds / fake chiral triples
        across spatial jump boundaries). Returns (ca_s, mask_s, seg_s,
        idx_sorted).
        """
        L_src = ca.shape[0]
        if self.deterministic_crops:
            rng = np.random.RandomState(int(idx))
        else:
            rng = np.random
        L_c = self._sample_crop_len(L_src, rng)
        valid_pos = np.flatnonzero(mask_1d > 0)
        if len(valid_pos) == 0:
            valid_pos = np.arange(L_src)
        anchor = valid_pos[rng.randint(len(valid_pos))]
        d = np.linalg.norm(ca - ca[anchor], axis=-1)
        order = np.argsort(d[valid_pos], kind="stable")[:L_c]
        idx_sorted = np.sort(valid_pos[order])
        ca_s = ca[idx_sorted]
        msk_s = mask_1d[idx_sorted]
        # Segment ids: bond/gap breaks on the sliced chain PLUS a break
        # at every non-consecutive original-index jump.
        m_s, seg_base = compute_masks_and_segments(
            ca_s, msk_s, self.cfg.data.min_bond_len,
            self.cfg.data.max_bond_len)
        jumps = np.zeros(len(idx_sorted), dtype=np.int64)
        if len(idx_sorted) > 1:
            jumps[1:] = (np.diff(idx_sorted) != 1).astype(np.int64)
        seg_s = (seg_base + np.cumsum(jumps)).astype(np.int64)
        return ca_s, m_s, seg_s, idx_sorted

    # -- dataset protocol -------------------------------------------------
    def __getitem__(self, idx: int) -> Dict:
        ca, msk = self._slice(idx)
        mask_1d, segment_ids = compute_masks_and_segments(
            ca, msk, self.cfg.data.min_bond_len, self.cfg.data.max_bond_len)

        # sel: original-residue index array of the emitted crop (None ->
        # full chain). Contiguous crops are arange(start, start + L_c);
        # spatial crops are the sorted 3D-nearest valid indices.
        sel = None
        sel_is_spatial = False
        if self.crop_len and ca.shape[0] > self.crop_len:
            do_spatial = (self.spatial_crop_prob > 0.0
                          and (np.random.RandomState(int(idx)).rand()
                               if self.deterministic_crops
                               else np.random.rand())
                          < self.spatial_crop_prob)
            if do_spatial:
                ca, mask_1d, segment_ids, sel = self._spatial_crop(
                    idx, ca, mask_1d, segment_ids)
                sel_is_spatial = True
            else:
                if self.deterministic_crops:
                    rng = np.random.RandomState(int(idx))
                else:
                    rng = np.random
                L_c = self._sample_crop_len(ca.shape[0], rng)
                start = self._crop_start(idx, mask_1d, crop_len=L_c)
                ca = ca[start: start + L_c]
                mask_1d = mask_1d[start: start + L_c]
                segment_ids = segment_ids[start: start + L_c]
                sel = np.arange(start, start + L_c, dtype=np.int64)

        # Non-finite coords are excluded by mask_1d, but raw NaNs must not
        # survive into the item (NaN * 0 = NaN poisons masked sums).
        ca = np.where(np.isfinite(ca), ca, 0.0).astype(np.float32)
        if sel is None:
            sel = np.arange(ca.shape[0], dtype=np.int64)

        # 21-class restype (20 standard AAs + UNK), sliced with the crop.
        seq = self.sequence(idx)
        rt = np.array([RESIDUE_TO_INDEX.get(c, UNK_INDEX) for c in seq],
                      dtype=np.int64)[sel]

        # True residue positions: ONLY spatial crops need them (the
        # pair-bias relative separation |i-j| and RoPE are SHIFT-
        # INVARIANT, so contiguous crops / full chains are exactly
        # equivalent to sequential positions -- omitting the key keeps
        # the compiled hot path on the shared [L, L] tables).
        item = {
            "coords": ca,
            "mask_1d": mask_1d,
            "segment_ids": segment_ids.astype(np.int64),
            "length": int(ca.shape[0]),
            "restype": rt,
        }
        if sel_is_spatial:
            item["residue_index"] = sel.astype(np.int64)
        if self.cache is not None:
            if isinstance(self.cache, DedupLayer33CacheReader):
                sha = sequence_checksum(seq)
                rows = self.cache.rows(sha)
                apc = (self.cache.apc(sha)
                       if hasattr(self.cache, "apc") else None)
            else:
                rows = self.cache.rows(idx)
                apc = None
            rows = rows[sel]
            item["esm_emb"] = np.array(rows, copy=True)
            if apc is not None:
                item["apc"] = np.array(apc[sel][:, sel], copy=True)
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
    # residue_index rides along ONLY when a spatial crop is present in
    # the batch (shift-invariance makes it redundant otherwise; the
    # compiled hot path stays on the shared [L, L] tables).
    has_ridx = any("residue_index" in item for item in batch)
    if pad_to_len is not None:
        target = int(pad_to_len)
        L_max = ((target + pad_multiple - 1) // pad_multiple) * pad_multiple
        L_max = max(L_max, max(lengths))   # safety: never truncate
    else:
        L_max = ((max(lengths) + pad_multiple - 1) // pad_multiple) * pad_multiple

    coords = torch.zeros((B, L_max, 3), dtype=torch.float32)
    mask_1d = torch.zeros((B, L_max), dtype=torch.float32)
    segment_ids = torch.zeros((B, L_max), dtype=torch.long)
    restype = torch.full((B, L_max), UNK_INDEX, dtype=torch.long)
    residue_index = torch.zeros((B, L_max), dtype=torch.long) \
        if has_ridx else None
    has_emb = any("esm_emb" in item for item in batch)
    has_apc = any("apc" in item for item in batch)
    esm_dim = (item["esm_emb"].shape[1] for item in batch
               if "esm_emb" in item)
    esm_dim = next(esm_dim, EMBED_DIM)
    esm_emb = torch.zeros((B, L_max, esm_dim), dtype=torch.uint16)
    apc = torch.zeros((B, L_max, L_max), dtype=torch.uint8) if has_apc \
        else None

    for i, item in enumerate(batch):
        L = lengths[i]
        coords[i, :L] = torch.from_numpy(item["coords"]).float()
        mask_1d[i, :L] = torch.from_numpy(item["mask_1d"]).float()
        segment_ids[i, :L] = torch.from_numpy(item["segment_ids"]).long()
        # Backwards compatibility: synthetic items without restype /
        # residue_index fall back to UNK / sequential positions (the
        # restype projection is masked by valid; unused when
        # model.use_restype is false).
        if "restype" in item:
            restype[i, :L] = torch.from_numpy(
                np.asarray(item["restype"], dtype=np.int64)).long()
        if residue_index is not None:
            if "residue_index" in item:
                residue_index[i, :L] = torch.from_numpy(
                    np.asarray(item["residue_index"], dtype=np.int64)).long()
            else:
                residue_index[i, :L] = torch.arange(L, dtype=torch.long)
        if has_emb and "esm_emb" in item:
            esm_emb[i, :L] = torch.from_numpy(
                np.array(item["esm_emb"], copy=True))
        if apc is not None and "apc" in item:
            a = np.asarray(item["apc"], dtype=np.uint8)
            apc[i, :L, :L] = torch.from_numpy(a)

    # Hard guarantee: batch tensors are finite.
    coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

    out = {
        "coords": coords,            # [B, L, 3] fp32, Angstrom
        "mask_1d": mask_1d,          # [B, L]
        "segment_ids": segment_ids,  # [B, L]
        "restype": restype,          # [B, L] long (UNK on padding)
        "lengths": lengths,
    }
    if residue_index is not None:
        out["residue_index"] = residue_index  # [B, L] long (spatial only)
    if has_emb:
        out["esm_emb"] = esm_emb     # [B, L, esm_dim] bf16 bits (uint16)
    if apc is not None:
        out["apc"] = apc             # [B, L, L] uint8 probabilities * 255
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
class MixedTrainDataset(Dataset):
    """Concatenation of two parsed-split datasets (Phase-9 B_afdb).

    Indices [0, n_a) route to the primary (PDB crops) dataset; indices
    [n_a, n_a + n_b) route to the mixed-in (AFDB) dataset. Each side
    keeps its OWN cache pool reader.
    """

    def __init__(self, ds_a: ProteinFlowMonomerDataset,
                 ds_b: ProteinFlowMonomerDataset):
        self.ds_a = ds_a
        self.ds_b = ds_b

    def __len__(self) -> int:
        return len(self.ds_a) + len(self.ds_b)

    def __getitem__(self, idx: int) -> Dict:
        if idx < len(self.ds_a):
            return self.ds_a[idx]
        return self.ds_b[idx - len(self.ds_a)]


class MixedBatchSampler(Sampler):
    """Every batch: (1 - frac) primary + frac mixed-in proteins.

    Cluster-balanced within each side (uniform over cluster ids, uniform
    within); epoch length = the shorter side's stream (the infinite
    train-loop iterator re-creates it every epoch).
    """

    def __init__(self, dataset: MixedTrainDataset, batch_size: int,
                 frac_b: float, seed: int = 42):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.frac_b = float(frac_b)
        self.seed = int(seed)
        self.n_b = max(1, int(round(self.frac_b * self.batch_size)))
        self.n_a = max(1, self.batch_size - self.n_b)

    def _stream(self, ds, rng, offset: int):
        clusters: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(ds.records):
            clusters[str(r["cluster"])].append(i)
        members = [v for v in clusters.values()]
        order = rng.permutation(len(members))
        out = []
        for c in order:
            m = members[c]
            out.append(offset + m[rng.randint(len(m))])
        return out

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.RandomState(self.seed)
        n_a = len(self.dataset.ds_a)
        stream_a = self._stream(self.dataset.ds_a, rng, 0)
        stream_b = self._stream(self.dataset.ds_b, rng, n_a)
        n_batches = min(len(stream_a) // self.n_a,
                        len(stream_b) // self.n_b)
        for k in range(n_batches):
            batch = stream_a[k * self.n_a:(k + 1) * self.n_a] \
                + stream_b[k * self.n_b:(k + 1) * self.n_b]
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return min(len(self.dataset.ds_a) // self.n_a,
                   len(self.dataset.ds_b) // self.n_b)


def build_train_loader(dataset, cfg,
                       collate_with=None) -> DataLoader:
    """Shuffled (or cluster-balanced) loader over unique proteins.

    Multi-copy expansion happens in the flow, not in the loader.
    MixedTrainDataset (Phase-9 B_afdb) uses MixedBatchSampler as a
    BATCH sampler (it yields index LISTS -- passing it as ``sampler=``
    would feed whole lists into dataset[__getitem__]): every batch is
    (1 - mix_frac) primary + mix_frac AFDB proteins.
    """
    sampler = None
    batch_sampler = None
    if isinstance(dataset, MixedTrainDataset):
        batch_sampler = MixedBatchSampler(
            dataset, int(cfg.training.batch_size),
            float(getattr(cfg.data, "mix_frac", 0.5)),
            seed=cfg.training.seed)
        print(f"[DATA] MixedBatchSampler: {len(dataset.ds_a)} primary + "
              f"{len(dataset.ds_b)} mixed-in chains, "
              f"{batch_sampler.n_a}/{batch_sampler.n_b} per batch.")
    elif getattr(cfg.data, "cluster_balanced", False):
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
    # batch_sampler is mutually exclusive with batch_size/shuffle/
    # sampler/drop_last -- those kwargs must be OMITTED entirely.
    common = dict(
        num_workers=int(cfg.data.num_workers),
        collate_fn=collate_with or (
            lambda b: collate_fn(b, cfg.data.pad_multiple, pad_to_len)),
        pin_memory=True,
        persistent_workers=int(cfg.data.num_workers) > 0,
        prefetch_factor=(4 if int(cfg.data.num_workers) > 0 else None),
    )
    if batch_sampler is not None:
        return DataLoader(dataset, batch_sampler=batch_sampler, **common)
    return DataLoader(
        dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        **common,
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
