"""Sidecar dataset: filters, cleaning, collate, mini-cache alignment."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mini_simplefold.data import (
    ProteinFlowMonomerDataset, collate_fn, compute_masks_and_segments,
)

from conftest import make_cfg, write_sidecar


@pytest.fixture()
def sidecar(tmp_path):
    # lengths: one below min_len, two in range, one above max_len.
    return write_sidecar(tmp_path, "train", [8, 40, 64, 300])


def _cfg_with_parsed(tmp_path):
    cfg = make_cfg()
    cfg.data.parsed_dir = str(tmp_path / "parsed")
    cfg.data.min_len = 30
    cfg.data.max_len = 128
    return cfg


def test_dataset_filters(sidecar, tmp_path):
    cfg = _cfg_with_parsed(tmp_path)
    ds = ProteinFlowMonomerDataset(cfg, "train")
    # 8 < min_len and 300 > max_len are dropped.
    assert len(ds) == 2
    assert ds.get_length(0) == 40 and ds.get_length(1) == 64


def test_dataset_item_contract(sidecar, tmp_path):
    cfg = _cfg_with_parsed(tmp_path)
    ds = ProteinFlowMonomerDataset(cfg, "train")
    item = ds[0]
    L = item["coords"].shape[0]
    assert item["coords"].shape == (L, 3)
    assert item["mask_1d"].shape == (L,)
    assert item["segment_ids"].shape == (L,)
    assert np.isfinite(item["coords"]).all()
    assert (item["mask_1d"] == 1).all()          # synthetic chains unbroken
    assert (item["segment_ids"] == 0).all()
    assert len(ds.sequence(0)) == L


def test_collate_pads_to_grid(sidecar, tmp_path):
    cfg = _cfg_with_parsed(tmp_path)
    ds = ProteinFlowMonomerDataset(cfg, "train")
    batch = collate_fn([ds[0], ds[1]], pad_multiple=16)
    assert batch["coords"].shape == (2, 64, 3)   # 40 -> pad 48? no: max 64
    assert batch["mask_1d"].shape == (2, 64)
    # Padded region zero.
    assert (batch["mask_1d"][0, 40:] == 0).all()
    assert (batch["coords"][0, 40:] == 0).all()


def test_compute_masks_and_segments_gap_cascade():
    # 10-res chain with residue 4 missing and a broken 7->8 bond.
    coords = np.random.RandomState(0).randn(10, 3).astype(np.float32)
    coords[4] = 0.0
    raw = np.ones(10, dtype=np.float32)
    raw[4] = 0.0
    coords[8] = coords[7] + np.array([50.0, 0, 0])   # broken bond
    mask, seg = compute_masks_and_segments(coords, raw)
    assert mask[4] == 0.0
    assert mask[7] == 1.0 and mask[8] == 1.0         # valid but gapped
    # Segment increments at the missing residue, its downstream cascade,
    # and at/after the broken bond (both flanking bonds are implausible).
    assert seg[0] == 0
    assert seg[4] > seg[3]          # missing residue
    assert seg[5] > seg[4]          # prev-gap cascade
    assert seg[8] > seg[7]          # broken 7->8 bond
    assert (np.diff(seg) >= 0).all()


def test_nonfinite_coords_masked(sidecar, tmp_path):
    cfg = _cfg_with_parsed(tmp_path)
    ds = ProteinFlowMonomerDataset(cfg, "train")
    item = ds[1]
    assert np.isfinite(item["coords"]).all()
