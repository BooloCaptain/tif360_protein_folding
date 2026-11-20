"""Shared fixtures for the LoRA baseline test suite.

The ESM-2 650M weights are loaded once per session (from the torch-hub cache)
and shared across all tests to keep the suite fast.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ..config import Config
from ..models import build_model


def make_config(**overrides) -> Config:
    cfg = Config()
    cfg.lora.num_layers = overrides.get("lora_num_layers", 2)  # small for tests
    cfg.lora.rank = overrides.get("rank", 4)
    cfg.model.gradient_checkpointing = overrides.get("gradient_checkpointing", False)
    return cfg


@pytest.fixture(scope="session")
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def cfg() -> Config:
    return make_config()


@pytest.fixture(scope="session")
def model(cfg, device):
    m = build_model(cfg).to(device)
    m.train()
    return m


def synthetic_batch(B: int = 2, L: int = 48, seed: int = 0) -> dict:
    """Random protein-like batch matching the collate output contract."""
    rng = np.random.RandomState(seed)
    from ..data.dataset import ESM_AA_TO_IDX, collate_fn

    items = []
    aas = list(ESM_AA_TO_IDX.values())
    for b in range(B):
        length = L - 8 * b
        tokens = np.array(rng.choice(aas, size=length), dtype=np.int64)
        coords = rng.randn(length, 3).astype(np.float32) * 8.0
        mask = np.ones(length, dtype=np.float32)
        if length > 20:  # simulate one missing residue -> cascading mask
            mask[10] = 0.0
        from ..data.dataset import ca_to_internal_targets
        angles, distances = ca_to_internal_targets(coords)
        dssp = "".join(rng.choice(list("HEC"), size=length))
        items.append({
            "tokens": tokens, "mask_1d": mask, "mask_3d": mask,
            "angles": angles, "distances": distances, "coords": coords,
            "dssp_str": dssp,
        })
    return collate_fn(items)
