"""Shared fixtures: tiny configs, synthetic batches, synthetic sidecars."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mini_simplefold.config import Config  # noqa: E402
from mini_simplefold.data import collate_fn  # noqa: E402


def make_cfg(use_pair_bias: bool = False, use_plddt_head: bool = True,
             **flow_overrides) -> Config:
    cfg = Config()
    cfg.model.d_model = 64
    cfg.model.n_layers = 2
    cfg.model.n_heads = 4
    cfg.model.use_pair_bias = use_pair_bias
    cfg.model.use_plddt_head = use_plddt_head
    cfg.model.plddt_heads = 2
    cfg.data.max_len = 48
    cfg.data.pad_multiple = 16
    cfg.training.batch_size = 4
    cfg.training.num_copies = 3
    cfg.training.total_steps = 10
    cfg.training.warmup_steps = 2
    for k, v in flow_overrides.items():
        setattr(cfg.flow, k, v)
    return cfg


def make_protein(L: int, seed: int = 0, gap: int = None):
    """A synthetic compact backbone with an optional internal gap."""
    rng = np.random.RandomState(seed)
    t = np.arange(L, dtype=np.float32)
    # Crude helix-ish chain: radius 2.3 A, rise 1.5 A/res -> ~3.8 A bonds.
    ang = t * (100.0 / 180.0 * np.pi)
    coords = np.stack([2.3 * np.cos(ang), 2.3 * np.sin(ang),
                       1.5 * t], axis=-1).astype(np.float32)
    mask = np.ones(L, dtype=np.float32)
    if gap is not None:
        mask[gap] = 0.0
        coords[gap] = 0.0
    return coords, mask


def make_batch(lengths: List[int], gaps: Dict[int, int] = None,
               pad_multiple: int = 16, seed: int = 0) -> Dict:
    """Mixed-length padded batch with optional internal gaps."""
    gaps = gaps or {}
    items = []
    for i, L in enumerate(lengths):
        coords, mask = make_protein(L, seed=seed + i, gap=gaps.get(i))
        # segment ids: prefix sum over gaps
        break_flags = np.zeros(L, dtype=np.int64)
        for j in range(1, L):
            if mask[j] == 0 or mask[j - 1] == 0:
                break_flags[j] = 1
        seg = np.cumsum(break_flags).astype(np.int64)
        items.append({"coords": coords, "mask_1d": mask,
                      "segment_ids": seg, "length": L})
    return collate_fn(items, pad_multiple)


@pytest.fixture(scope="session")
def tiny_cfg() -> Config:
    return make_cfg()


@pytest.fixture(scope="session")
def tiny_cfg_pairbias() -> Config:
    return make_cfg(use_pair_bias=True)


@pytest.fixture(scope="session")
def mixed_batch() -> Dict:
    # lengths straddling the pad grid + one internal gap + one all-valid.
    return make_batch([11, 16, 23, 31], gaps={2: 12})


def write_sidecar(tmp_path: Path, split: str, lengths, seed: int = 0):
    """Write a minimal parsed sidecar (meta + coords/mask bins).

    Sequences are UNIQUE per record (rng-seeded) so dedup-cache and
    leakage tests have distinct seq_sha1 keys.
    """
    records, coord_rows, mask_rows = [], [], []
    cursor = 0
    alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    for i, L in enumerate(lengths):
        coords, mask = make_protein(L, seed=seed + i)
        rng = np.random.RandomState(seed + 1000 + i)
        seq = "".join(rng.choice(alphabet, size=L))
        records.append({
            "file": f"test{i}-1.pickle", "chain": "A",
            "n_chains_biounit": 1, "class": "single_chains",
            "cluster": f"{split}_c{i}",
            "seq": seq,
            "length": int(L), "missing": 0, "missing_frac": 0.0,
            "finite": True, "unbroken": True, "offset": cursor,
        })
        coord_rows.append(coords.reshape(-1, 3))
        mask_rows.append(mask.astype(np.uint8).reshape(-1))
        cursor += L
    parsed = tmp_path / "parsed"
    parsed.mkdir(parents=True, exist_ok=True)
    np.concatenate(coord_rows).tofile(parsed / f"{split}_coords.bin")
    np.concatenate(mask_rows).tofile(parsed / f"{split}_mask.bin")
    meta = {"format": "mini-simplefold-parsed-sidecar-v1", "split": split,
            "store_min_len": 10, "store_max_len": 256,
            "bond_min": 2.0, "bond_max": 4.5,
            "num_chains": len(records), "total_rows": cursor,
            "records": records}
    with open(parsed / f"{split}_meta.json", "w") as fh:
        json.dump(meta, fh)
    return parsed
