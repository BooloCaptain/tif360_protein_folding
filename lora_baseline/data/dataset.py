"""SidechainNet dataset with coarse-grained C-alpha target extraction.

Conventions:
  * Tokens use the ESM-2 alphabet indices (A=5 .. C=23, X=24); 1 is <pad>.
  * `angles`  : (L, 4) = (sin(theta), cos(theta), sin(tau), cos(tau)).
  * `distances`: (L,) with distances[i] = |CA_i - CA_{i-1}|, dead zones backfilled.
  * `mask_1d` : cascading NeRF mask -- a missing, non-finite-coordinate, or
    chain-break residue zeroes itself and the next three residues (their
    geometry depends on the gap).
  * Train split: random sliding-window crop to `crop_len`; eval splits: full length.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .trunk_cache import EMBED_DIM as TRUNK_EMBED_DIM

# ESM-2 integer mapping for the 20 canonical amino acids (+X unknown). 1 = <pad>.
ESM_AA_TO_IDX = {
    'L': 4, 'A': 5, 'G': 6, 'V': 7, 'S': 8, 'E': 9, 'R': 10, 'T': 11, 'I': 12,
    'D': 13, 'P': 14, 'K': 15, 'Q': 16, 'N': 17, 'F': 18, 'Y': 19, 'M': 20,
    'H': 21, 'W': 22, 'C': 23, 'X': 24,
}
ESM_PAD_IDX = 1
ESM_UNK_IDX = 24

# 3-state DSSP vocabulary; 3 = padding/missing.
DSSP_TO_IDX = {
    'H': 0, 'G': 0, 'I': 0,                # helices
    'E': 1, 'B': 1,                        # sheets
    'T': 2, 'S': 2, '-': 2, 'C': 2, ' ': 2  # coil
}
SS_PAD_IDX = 3

VALID_SPLITS = ("train", "train-eval", "test") + tuple(
    f"valid-{i}" for i in range(10, 100, 10)
)


def _rec_get(rec, keys, default=None):
    """Fetch the first matching key from a dict record or attribute from an object."""
    if isinstance(rec, dict):
        for k in keys:
            if k in rec:
                return rec[k]
        return default
    for k in keys:
        if hasattr(rec, k):
            return getattr(rec, k)
    return default


def _extract_missing_mask(rec, L: int) -> np.ndarray:
    raw = _rec_get(rec, ('masks', 'mask', 'msk', 'missing_mask'), default=None)
    if raw is None:
        return np.ones(L, dtype=np.float32)
    if isinstance(raw, str):
        arr = np.array([1.0 if c in ('+', '1') else 0.0 for c in raw], dtype=np.float32)
    else:
        arr = np.asarray(raw).reshape(-1)
        if arr.dtype.kind in {'U', 'S'}:
            arr = np.array([1.0 if str(c) in ('+', '1') else 0.0 for c in arr], dtype=np.float32)
        elif arr.dtype == np.bool_:
            arr = arr.astype(np.float32)
        else:
            arr = (arr > 0).astype(np.float32)
    if len(arr) < L:
        padded = np.zeros(L, dtype=np.float32)
        padded[: len(arr)] = arr
        return padded
    return arr[:L].astype(np.float32)


def _extract_ca_coords(rec) -> np.ndarray:
    """Extract the C-alpha trace from a SidechainNet record. CA is atom index 1."""
    coords = _rec_get(rec, ('coords', 'coords_pdb', 'crd'), default=None)
    if coords is None:
        raise RuntimeError("Record has no coordinate field ('coords'/'coords_pdb'/'crd').")
    arr = np.asarray(coords)
    if arr.ndim == 2 and arr.shape[-1] == 3 and arr.shape[0] % 14 == 0:
        arr = arr.reshape(-1, 14, 3)  # flattened SidechainNet all-atom format
    if arr.ndim == 2 and arr.shape[-1] == 3:
        return arr.astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        if arr.shape[1] > 1:
            return arr[:, 1, :].astype(np.float32)  # N, CA, C, O -> CA at index 1
        raise RuntimeError(f"Atom axis too small for CA extraction: {arr.shape}")
    raise RuntimeError(f"Unexpected coordinate shape: {arr.shape}")


def _safe_norm(v, eps=1e-8):
    n = np.linalg.norm(v)
    if n < eps:
        return v * 0.0, 0.0
    return v / n, n


def _bond_angle(a, b, c) -> float:
    v1, _ = _safe_norm(a - b)
    v2, _ = _safe_norm(c - b)
    return float(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0)))


def _dihedral(a, b, c, d) -> float:
    b0 = a - b
    b1 = c - b
    b2 = d - c
    b1n, _ = _safe_norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    v, _ = _safe_norm(v)
    w, _ = _safe_norm(w)
    x = np.dot(v, w)
    y = np.dot(np.cross(b1n, v), w)
    return float(np.arctan2(y, x))


def ca_to_internal_targets(ca_coords) -> tuple:
    """Coarse-grained targets from a C-alpha trace.

    Returns:
        angles: (L, 4) = (sin theta, cos theta, sin tau, cos tau)
        distances: (L,) where index i stores |CA_i - CA_{i-1}|.
    Dead zones (first 3 residues) are backfilled from index 3 so the model is
    never trained to predict arbitrary zeros; the mapping matches exactly how
    the differentiable NeRF consumes the predictions.
    """
    ca = np.asarray(ca_coords, dtype=np.float32)
    L = ca.shape[0]
    distances = np.full((L,), 3.8, dtype=np.float32)
    theta = np.zeros((L,), dtype=np.float32)
    tau = np.zeros((L,), dtype=np.float32)

    if L > 1:
        distances[0] = np.linalg.norm(ca[1] - ca[0])
    if L > 2:
        distances[1] = np.linalg.norm(ca[2] - ca[1])   # NeRF reads index 1 second
        theta[0] = _bond_angle(ca[0], ca[1], ca[2])
    for i in range(3, L):
        distances[i] = np.linalg.norm(ca[i] - ca[i - 1])
        theta[i] = _bond_angle(ca[i - 2], ca[i - 1], ca[i])
        tau[i] = _dihedral(ca[i - 3], ca[i - 2], ca[i - 1], ca[i])

    if L > 3:
        distances[2] = distances[3]
        theta[1] = theta[3]
        theta[2] = theta[3]
        tau[0] = tau[3]
        tau[1] = tau[3]
        tau[2] = tau[3]

    angles = np.stack([np.sin(theta), np.cos(theta), np.sin(tau), np.cos(tau)], axis=-1)
    return angles.astype(np.float32), distances


def _seq_to_tokens(seq) -> np.ndarray:
    if isinstance(seq, str):
        return np.array([ESM_AA_TO_IDX.get(ch, ESM_UNK_IDX) for ch in seq], dtype=np.int64)
    arr = np.asarray(seq)
    if arr.dtype.kind in 'iu' and arr.ndim == 1:
        return arr.astype(np.int64)
    raise ValueError(f"Unsupported sequence type for tokenization: {type(seq)}")


class ProteinDataset(Dataset):
    """SidechainNet-backed dataset producing coarse-grained training items.

    Items are dicts with keys: tokens, mask_1d, mask_3d, angles, distances,
    coords, dssp_str. Use `collate_fn` to form padded batches.
    """

    def __init__(
        self,
        raw_data,
        split: str,
        crop_len: int = 200,
        filter_max_len: Optional[int] = None,
        subset_size: Optional[int] = None,
        rng_seed: int = 42,
        trunk_cache=None,
    ):
        if split not in VALID_SPLITS:
            raise ValueError(
                f"Unknown split '{split}'. Valid splits: {VALID_SPLITS}. "
                "Unlike the legacy loader, no silent fallback to 'train' occurs."
            )
        self.split = split
        self.crop_len = crop_len
        self.is_train = "train" in split.lower()
        self._rng = np.random.RandomState(rng_seed)
        # Optional TrunkCacheReader (attached by train.py after integrity
        # verification). When present, __getitem__ also emits the sliced
        # [BOS, crop, EOS] trunk-hidden window from the full-length cache.
        self.trunk_cache = trunk_cache

        self.data = self._parse_split(raw_data, split)
        if not self.data:
            raise RuntimeError(f"Split '{split}' parsed to 0 records.")

        if filter_max_len is not None:
            before = len(self.data)
            self.data = [r for r in self.data if self._record_length(r) <= filter_max_len]
            print(f"[INFO] {split.upper()} length filter (<= {filter_max_len}): "
                  f"kept {len(self.data)}/{before}")

        if subset_size is not None and 0 < subset_size < len(self.data):
            self.data = self._stratified_subset(self.data, subset_size, rng_seed)
            print(f"[INFO] {split.upper()} stratified subset: {len(self.data)} proteins "
                  f"(seed {rng_seed}).")

        print(f"[INFO] {split.upper()} dataset initialized with {len(self.data)} proteins.")

    @staticmethod
    def _stratified_subset(records: list, subset_size: int, seed: int) -> list:
        """Legacy convention: sklearn stratification over length buckets
        (<200 Short, 200-499 Medium, >=500 Long), random_state=42."""
        from sklearn.model_selection import train_test_split

        labels = []
        for rec in records:
            length = ProteinDataset._record_length(rec)
            if length < 200:
                labels.append("short")
            elif length < 500:
                labels.append("medium")
            else:
                labels.append("long")
        try:
            _, subset = train_test_split(
                records, test_size=subset_size, stratify=labels, random_state=seed
            )
            return subset
        except ValueError:
            import random
            return random.Random(seed).sample(records, subset_size)

    # -- parsing -----------------------------------------------------------
    @staticmethod
    def _record_length(rec) -> int:
        return len(_rec_get(rec, ('primary', 'sequence', 'seq'), default=''))

    @staticmethod
    def _parse_split(raw_data, split: str) -> list:
        """Accept a raw dict-of-lists (scn.load default) or any list-like
        record collection (e.g. SCNDataset from with_pytorch='dataloaders')."""
        if isinstance(raw_data, dict):
            if split not in raw_data:
                raise KeyError(
                    f"Split '{split}' not present in the SidechainNet dictionary. "
                    f"Available: {sorted(raw_data)}"
                )
            split_data = raw_data[split]
            if isinstance(split_data, dict):
                keys = list(split_data.keys())
                n = len(split_data[keys[0]])
                return [{k: split_data[k][i] for k in keys} for i in range(n)]
            return split_data
        if hasattr(raw_data, "__len__") and hasattr(raw_data, "__getitem__"):
            return raw_data  # already a record collection (SCNDataset)
        raise TypeError(
            f"Unsupported raw_data type for split '{split}': {type(raw_data)}"
        )

    # -- Dataset protocol ---------------------------------------------------
    def __len__(self):
        return len(self.data)

    def get_length(self, idx: int) -> int:
        return self._record_length(self.data[idx])

    def sequence(self, idx: int) -> str:
        """Primary sequence (used for trunk-cache alignment checksums)."""
        return _rec_get(self.data[idx], ('primary', 'sequence', 'seq'), default='')

    def __getitem__(self, idx: int) -> Dict:
        rec = self.data[idx]
        seq = _rec_get(rec, ('primary', 'sequence', 'seq'), default='')
        tokens = _seq_to_tokens(seq)
        coords = _extract_ca_coords(rec)

        dssp_raw = _rec_get(rec, ('sec', 'secondary_structure', 'dssp'), default=' ' * len(tokens))
        dssp_str = dssp_raw if isinstance(dssp_raw, str) else "".join(map(str, dssp_raw))
        raw_mask = _extract_missing_mask(rec, len(tokens))

        L_full = min(len(tokens), coords.shape[0], len(dssp_str), len(raw_mask))

        # Train: random sliding-window crop; eval: full chain.
        if self.is_train and L_full > self.crop_len:
            start = int(self._rng.randint(0, L_full - self.crop_len + 1))
            end = start + self.crop_len
        else:
            start, end = 0, L_full

        tokens = tokens[start:end]
        coords = coords[start:end]
        dssp_str = dssp_str[start:end]
        raw_mask_cropped = raw_mask[start:end].copy()

        angles, distances = ca_to_internal_targets(coords)

        # Data-quality guard: records can mark residues present while their
        # coords are non-finite, and "resolved" segments can be separated by
        # physically impossible CA-CA jumps (chain breaks). Treat both as
        # missing residues so no corrupt target is ever supervised.
        finite_coords = np.isfinite(coords).all(axis=-1)
        raw_mask_cropped = raw_mask_cropped * finite_coords.astype(np.float32)
        bad_target = (~np.isfinite(distances)
                       | (distances > 4.5) | (distances < 2.0))

        # Cascading NeRF mask: geometry of the 3 residues after a gap is invalid.
        mask_1d = raw_mask_cropped.copy()
        gap_indices = np.where((raw_mask_cropped == 0) | bad_target)[0]
        for i in gap_indices:
            for j in range(i, min(i + 4, len(mask_1d))):
                mask_1d[j] = 0.0
        # Final guard: never supervise a residue whose angle/distance target
        # is non-finite (e.g. N-terminal dead-zone backfill through a gap).
        mask_1d[bad_target | ~np.isfinite(angles).all(axis=-1)] = 0.0
        mask_3d = raw_mask_cropped.copy()

        item = {
            'tokens': tokens,
            'mask_1d': mask_1d,
            'mask_3d': mask_3d,
            'angles': angles,
            'distances': distances,
            'coords': coords,
            'dssp_str': dssp_str,
        }

        # Cached mode: slice the [BOS, crop, EOS] window out of the
        # full-length trunk embedding. BOS/EOS rows are ALWAYS included so
        # the tail sees exactly the token layout it sees in live mode
        # ([BOS, residues, EOS], T = res_len + 2).
        if self.trunk_cache is not None:
            rows = self.trunk_cache.rows(idx)          # int16 [L_cache + 2, 1280]
            cache_L = rows.shape[0] - 2
            window = np.concatenate(
                (rows[0:1], rows[start + 1: end + 1], rows[cache_L + 1: cache_L + 2]),
                axis=0,
            )
            item['trunk_hidden'] = torch.from_numpy(window).view(torch.bfloat16)

        return item


def collate_fn(batch: List[Dict]) -> Dict:
    """Pad a list of dataset items to a multiple of 64 residues (ESM pad = 1)."""
    B = len(batch)
    lengths = [item['tokens'].shape[0] for item in batch]
    pad_multiple = 64
    max_len = ((max(lengths) + pad_multiple - 1) // pad_multiple) * pad_multiple

    tokens = torch.full((B, max_len), ESM_PAD_IDX, dtype=torch.long)
    mask_1d = torch.zeros((B, max_len), dtype=torch.float32)
    mask_3d = torch.zeros((B, max_len), dtype=torch.float32)
    angles = torch.zeros((B, max_len, 4), dtype=torch.float32)
    distances = torch.zeros((B, max_len), dtype=torch.float32)
    coords = torch.zeros((B, max_len, 3), dtype=torch.float32)
    pad_mask = torch.ones((B, max_len), dtype=torch.bool)   # True = padding
    target_ss = torch.full((B, max_len), SS_PAD_IDX, dtype=torch.long)
    dssp_strs = []

    for i, item in enumerate(batch):
        L = item['tokens'].shape[0]
        tokens[i, :L] = torch.from_numpy(item['tokens']).long()
        mask_1d[i, :L] = torch.from_numpy(item['mask_1d']).float()
        mask_3d[i, :L] = torch.from_numpy(item['mask_3d']).float()
        angles[i, :L] = torch.from_numpy(item['angles']).float()
        distances[i, :L] = torch.from_numpy(item['distances']).float()
        coords[i, :L] = torch.from_numpy(item['coords']).float()
        pad_mask[i, :L] = False
        dssp_str = item.get('dssp_str', ' ' * L)
        dssp_strs.append(dssp_str)
        target_ss[i, :L] = torch.tensor(
            [DSSP_TO_IDX.get(ch, SS_PAD_IDX) for ch in dssp_str], dtype=torch.long
        )

    out = {
        'tokens': tokens,
        'mask_1d': mask_1d,
        'mask_3d': mask_3d,
        'angles': angles,
        'distances': distances,
        'coords': coords,
        'lengths': lengths,
        'pad_mask': pad_mask,
        'target_ss': target_ss,
        'dssp_strs': dssp_strs,
    }

    # Cached mode: pad trunk windows to T = max_len + 2 (the SAME
    # multiple-of-64 convention as the live token padding) and build the
    # tail padding mask (True = pad). Layout per sample: BOS at 0,
    # residues 1..res_len, EOS at res_len + 1, pads after.
    if any('trunk_hidden' in item for item in batch):
        T = max_len + 2
        trunk_hidden = torch.zeros((B, T, TRUNK_EMBED_DIM), dtype=torch.bfloat16)
        tail_padding_mask = torch.ones((B, T), dtype=torch.bool)  # True = pad
        for i, item in enumerate(batch):
            th = item['trunk_hidden']            # [res_len + 2, 1280] bf16
            res_len = th.shape[0] - 2
            trunk_hidden[i, : res_len + 2] = th
            tail_padding_mask[i, : res_len + 2] = False
        out['trunk_hidden'] = trunk_hidden
        out['tail_padding_mask'] = tail_padding_mask

    return out
