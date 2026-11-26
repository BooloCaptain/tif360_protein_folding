"""5-atom backbone dataset (Phase-10 NE3) on the bb5 sidecar.

``ProteinFlowBB5Dataset`` subclasses ``ProteinFlowMonomerDataset``
(same record metadata / filtering / cache attachment -- the bb5 sidecar
reuses the v1 offsets verbatim) and emits:

  * ``coords_bb5`` [L, 5, 3] fp32 Angstrom, canonical order
    [N, CA, C, O, vCB], zeroed at invalid residues,
  * ``mask_1d`` [L] (all-4-backbone-atoms finite per residue),
  * ``segment_ids`` [L] (CA-trace bond/gap breaks),
  * ``restype`` [L], ``esm_emb`` [L, esm_dim] (cached), ``length``.

Crops replicate the parent logic (contiguous / variable-length /
spatial) with the CA channel (bb5[:, 1]) driving window selection; the
bb5 arrays are sliced with the same ``sel`` index array.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .cache_esm import EMBED_DIM, DedupLayer33CacheReader
from .data import ProteinFlowMonomerDataset, compute_masks_and_segments
from lora_baseline.data.trunk_cache import sequence_checksum
from .models.simplefold_dit import UNK_INDEX, RESIDUE_TO_INDEX
from .models.simplefold_bb5 import N_ATOMS, CA_IDX

BB5_FORMAT = "mini-simplefold-bb5-sidecar-v1"


class ProteinFlowBB5Dataset(ProteinFlowMonomerDataset):
    """bb5 sidecar-backed dataset emitting 5-atom backbone items."""

    def __init__(self, cfg, split: str, cache_reader=None,
                 deterministic_crops: bool = False):
        super().__init__(cfg, split, cache_reader=cache_reader,
                         deterministic_crops=deterministic_crops)
        parsed_dir = Path(cfg.data.parsed_bb5_dir)
        meta_path = parsed_dir / f"{split}_meta.json"
        with open(meta_path) as fh:
            import json
            meta = json.load(fh)
        if meta.get("format") != BB5_FORMAT:
            raise ValueError(f"Unexpected bb5 sidecar format in {meta_path}")
        self._bb5_mmap = np.memmap(parsed_dir / f"{split}_coords_bb5.bin",
                                    dtype=np.float32, mode="r")
        self._bb5_valid_mmap = np.memmap(parsed_dir / f"{split}_mask_bb5.bin",
                                         dtype=np.uint8, mode="r")

    def _slice_bb5(self, idx: int):
        """bb5 [L, 5, 3] + per-residue valid mask (all-4-atoms finite)."""
        r = self.records[idx]
        off, L = int(r["offset"]), int(r["length"])
        bb5 = np.array(
            self._bb5_mmap[off * N_ATOMS * 3: (off + L) * N_ATOMS * 3],
            copy=True).reshape(L, N_ATOMS, 3)
        valid = np.array(self._bb5_valid_mmap[off: off + L], copy=True)
        return bb5, valid

    def __getitem__(self, idx: int) -> Dict:
        bb5, valid_raw = self._slice_bb5(idx)
        ca = bb5[:, CA_IDX]
        mask_1d, segment_ids = compute_masks_and_segments(
            ca, valid_raw, self.cfg.data.min_bond_len,
            self.cfg.data.max_bond_len)

        # Crop selection on the CA channel (parent logic, replicated so
        # the bb5 arrays ride the same ``sel``).
        sel = None
        sel_is_spatial = False
        if self.crop_len and ca.shape[0] > self.crop_len:
            do_spatial = (self.spatial_crop_prob > 0.0
                          and (np.random.RandomState(int(idx)).rand()
                               if self.deterministic_crops
                               else np.random.rand())
                          < self.spatial_crop_prob)
            if do_spatial:
                ca_s, m_s, seg_s, sel = self._spatial_crop(
                    idx, ca, mask_1d, segment_ids)
                mask_1d, segment_ids = m_s, seg_s
                sel_is_spatial = True
            else:
                if self.deterministic_crops:
                    rng = np.random.RandomState(int(idx))
                else:
                    rng = np.random
                L_c = self._sample_crop_len(ca.shape[0], rng)
                start = self._crop_start(idx, mask_1d, crop_len=L_c)
                sel = np.arange(start, start + L_c, dtype=np.int64)

        if sel is None:
            sel = np.arange(ca.shape[0], dtype=np.int64)
        bb5 = bb5[sel]
        mask_1d = mask_1d[sel]
        segment_ids = segment_ids[sel]
        bb5 = np.where(np.isfinite(bb5), bb5, 0.0).astype(np.float32)
        bb5 = bb5 * mask_1d[:, None, None]

        seq = self.sequence(idx)
        rt = np.array([RESIDUE_TO_INDEX.get(c, UNK_INDEX) for c in seq],
                      dtype=np.int64)[sel]

        item = {
            "coords_bb5": bb5,
            "mask_1d": mask_1d,
            "segment_ids": segment_ids.astype(np.int64),
            "length": int(bb5.shape[0]),
            "restype": rt,
        }
        if sel_is_spatial:
            item["residue_index"] = sel.astype(np.int64)
        if self.cache is not None:
            if isinstance(self.cache, DedupLayer33CacheReader):
                sha = sequence_checksum(seq)
                rows = self.cache.rows(sha)
            else:
                rows = self.cache.rows(idx)
            item["esm_emb"] = np.array(rows[sel], copy=True)
        return item


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------
def collate_fn_bb5(batch: List[Dict], pad_multiple: int = 32,
                   pad_to_len: Optional[int] = None) -> Dict:
    """Pad bb5 items to the pad grid; emit the 5-atom flow contract."""
    B = len(batch)
    lengths = [item["coords_bb5"].shape[0] for item in batch]
    has_ridx = any("residue_index" in item for item in batch)
    if pad_to_len is not None:
        target = int(pad_to_len)
        L_max = ((target + pad_multiple - 1) // pad_multiple) * pad_multiple
        L_max = max(L_max, max(lengths))
    else:
        L_max = ((max(lengths) + pad_multiple - 1) // pad_multiple) \
            * pad_multiple

    coords_bb5 = torch.zeros((B, L_max, N_ATOMS, 3), dtype=torch.float32)
    mask_1d = torch.zeros((B, L_max), dtype=torch.float32)
    segment_ids = torch.zeros((B, L_max), dtype=torch.long)
    restype = torch.full((B, L_max), UNK_INDEX, dtype=torch.long)
    residue_index = torch.zeros((B, L_max), dtype=torch.long) \
        if has_ridx else None
    has_emb = any("esm_emb" in item for item in batch)
    esm_dim = next((item["esm_emb"].shape[1] for item in batch
                    if "esm_emb" in item), EMBED_DIM)
    esm_emb = torch.zeros((B, L_max, esm_dim), dtype=torch.uint16) \
        if has_emb else None

    for i, item in enumerate(batch):
        L = lengths[i]
        coords_bb5[i, :L] = torch.from_numpy(item["coords_bb5"]).float()
        mask_1d[i, :L] = torch.from_numpy(item["mask_1d"]).float()
        segment_ids[i, :L] = torch.from_numpy(item["segment_ids"]).long()
        if "restype" in item:
            restype[i, :L] = torch.from_numpy(
                np.asarray(item["restype"], dtype=np.int64)).long()
        if residue_index is not None:
            if "residue_index" in item:
                residue_index[i, :L] = torch.from_numpy(
                    np.asarray(item["residue_index"], dtype=np.int64)).long()
            else:
                residue_index[i, :L] = torch.arange(L, dtype=torch.long)
        if esm_emb is not None and "esm_emb" in item:
            esm_emb[i, :L] = torch.from_numpy(
                np.array(item["esm_emb"], copy=True))

    coords_bb5 = torch.nan_to_num(coords_bb5, nan=0.0, posinf=0.0, neginf=0.0)
    out = {
        "coords_bb5": coords_bb5,   # [B, L, 5, 3] fp32 Angstrom
        "mask_1d": mask_1d,
        "segment_ids": segment_ids,
        "restype": restype,
        "lengths": lengths,
    }
    if residue_index is not None:
        out["residue_index"] = residue_index
    if esm_emb is not None:
        out["esm_emb"] = esm_emb
    return out


# ---------------------------------------------------------------------------
# Loaders (mirror data.py; bb5 collate)
# ---------------------------------------------------------------------------
def build_train_loader_bb5(dataset, cfg):
    pad_to_len = None
    if getattr(cfg.data, "pad_to_max_len", False):
        pad_to_len = int(getattr(cfg.data, "crop_len", None)
                         or cfg.data.max_len)
        print(f"[DATA] pad_to_max_len: fixed training batch length "
              f"L={pad_to_len} (zero variable-shape recompiles).")
    from torch.utils.data import DataLoader
    from .data import ClusterBalancedSampler
    sampler = None
    if getattr(cfg.data, "cluster_balanced", False):
        sampler = ClusterBalancedSampler(dataset, seed=cfg.training.seed)
        print(f"[DATA] ClusterBalancedSampler: {sampler.n_clusters} clusters.")
    common = dict(
        num_workers=int(cfg.data.num_workers),
        collate_fn=lambda b: collate_fn_bb5(b, cfg.data.pad_multiple,
                                           pad_to_len),
        pin_memory=True,
        persistent_workers=int(cfg.data.num_workers) > 0,
        prefetch_factor=(4 if int(cfg.data.num_workers) > 0 else None),
    )
    return DataLoader(
        dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        **common,
    )


def build_val_loader_bb5(dataset, cfg, batch_size: Optional[int] = None):
    from torch.utils.data import DataLoader
    lengths = [dataset.get_length(i) for i in range(len(dataset))]
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    max_tokens = int(cfg.data.max_len) * max(8, int(cfg.training.batch_size))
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
        collate_fn=lambda b: collate_fn_bb5(b, cfg.data.pad_multiple),
        pin_memory=True,
    )
