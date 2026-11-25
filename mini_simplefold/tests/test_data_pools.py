"""Pools: dedup cache, contiguous cropping + ESM alignment, cluster
balancing, and zero train/valid/test leakage."""

from __future__ import annotations

import numpy as np
import torch

from mini_simplefold.cache_esm import (
    DedupLayer33CacheReader, DedupLayer33CacheWriter, EMBED_DIM,
)
from mini_simplefold.config import Config
from mini_simplefold.data import (
    ClusterBalancedSampler, ProteinFlowMonomerDataset, collate_fn,
)

from conftest import make_cfg, write_sidecar

from lora_baseline.data.trunk_cache import sequence_checksum


def _pool_cfg(parsed_dir, max_len=512, crop_len=128, monomers_only=False,
              min_len=30):
    cfg = Config()
    cfg.data.parsed_dir = str(parsed_dir)
    cfg.data.min_len = min_len
    cfg.data.max_len = max_len
    cfg.data.monomers_only = monomers_only
    cfg.data.crop_len = crop_len
    cfg.data.max_missing_frac = 0.10
    return cfg


def test_dedup_cache_roundtrip(tmp_path):
    writer = DedupLayer33CacheWriter(str(tmp_path), "testpool")
    seqs = ["ACDEFGHIK", "KLMNPQRST", "VWYACDEFG"]
    rows = []
    for i, seq in enumerate(seqs):
        hidden = torch.arange(len(seq) * EMBED_DIM,
                              dtype=torch.float32).reshape(len(seq), EMBED_DIM)
        rows.append(hidden.to(torch.bfloat16).view(torch.int16).numpy())
        writer.append(sequence_checksum(seq), hidden)
    writer.finalize(extra_meta={"note": "unit"})
    # Duplicate append must raise.
    w2 = DedupLayer33CacheWriter(str(tmp_path / "sub"), "p2")
    w2.append("aa", torch.zeros(2, EMBED_DIM))
    try:
        w2.append("aa", torch.zeros(2, EMBED_DIM))
        raised = False
    except ValueError:
        raised = True
    assert raised

    reader = DedupLayer33CacheReader(str(tmp_path), "testpool")
    assert reader.num_unique == 3
    for seq, row in zip(seqs, rows):
        got = reader.rows(sequence_checksum(seq))
        assert np.array_equal(got.view(np.int16), row.view(np.int16))
    assert sequence_checksum("ZZZZ") not in reader
    try:
        reader.rows(sequence_checksum("ZZZZ"))
        raised = False
    except KeyError:
        raised = True
    assert raised


def test_crop_alignment_coords_and_esm(tmp_path):
    """A cropped item's coords AND ESM slice come from the SAME window."""
    parsed = write_sidecar(tmp_path, "train", [200, 50])
    cfg = _pool_cfg(parsed, max_len=512, crop_len=64)
    ds = ProteinFlowMonomerDataset(cfg, "train",
                                   deterministic_crops=True)
    assert len(ds) == 2

    # Build a dedup cache whose rows encode the residue index.
    writer = DedupLayer33CacheWriter(str(tmp_path / "cache"), "train")
    for i in range(len(ds)):
        seq = ds.sequence(i)
        L = ds.get_length(i)
        hidden = torch.arange(L * EMBED_DIM, dtype=torch.float32) \
            .reshape(L, EMBED_DIM) / EMBED_DIM      # row r has value r
        writer.append(sequence_checksum(seq), hidden)
    writer.finalize()

    from mini_simplefold.cache_esm import DedupLayer33CacheReader
    ds.cache = DedupLayer33CacheReader(str(tmp_path / "cache"), "train")

    # Long chain: cropped to exactly crop_len; short chain: untouched.
    item_long = ds[0]
    item_short = ds[1]
    assert item_long["coords"].shape[0] == 64
    assert item_short["coords"].shape[0] == 50

    # ESM slice alignment: row values == global residue index (row r was
    # stored with value r in column 0; bf16-exact for r <= 256).
    emb_bf16 = torch.from_numpy(
        np.ascontiguousarray(item_long["esm_emb"])).view(torch.bfloat16)
    row_idx = emb_bf16.float().numpy()[:, 0]
    coords = item_long["coords"]
    L_full = 200
    full_ca = np.memmap(parsed / "train_coords.bin", dtype=np.float32,
                        mode="r")[: L_full * 3].reshape(L_full, 3)
    start = int(round(row_idx[0]))
    assert 0 <= start <= L_full - 64
    assert np.allclose(row_idx, np.arange(start, start + 64), atol=0.51)
    assert np.allclose(coords, np.array(full_ca[start: start + 64]),
                       atol=1e-4)

    # Deterministic crops: same item -> identical window.
    again = ds[0]
    assert np.allclose(again["coords"], coords)

    # Random crops (training mode): windows vary across draws in general
    # (probabilistic statement avoided; just check validity of output).
    ds_rand = ProteinFlowMonomerDataset(cfg, "train")
    ds_rand.cache = ds.cache
    it = ds_rand[0]
    assert it["coords"].shape[0] == 64
    assert (it["mask_1d"].mean() >= 0.5)


def test_crop_missing_frac_guard(tmp_path):
    """Windows with local missing fraction <= 0.10 are preferred."""
    parsed = write_sidecar(tmp_path, "train", [128])
    # Punch 30 consecutive holes in the middle of the mask via the mask
    # bin (write_sidecar writes all-valid; rewrite mask manually).
    mask = np.memmap(parsed / "train_mask.bin", dtype=np.uint8, mode="r+")
    mask[40:70] = 0
    mask.flush()
    cfg = _pool_cfg(parsed, max_len=128, crop_len=32)
    ds = ProteinFlowMonomerDataset(cfg, "train",
                                   deterministic_crops=True)
    starts = []
    for trial in range(50):
        ds.deterministic_crops = False
        item = ds[0]
        # Recover the window from the ESM-free item: use mask pattern.
        m = item["mask_1d"]
        # Find start by matching the mask against the full mask.
        full = np.memmap(parsed / "train_mask.bin", dtype=np.uint8,
                         mode="r")
        for s in range(128 - 32 + 1):
            if np.array_equal(full[s: s + 32], m):
                starts.append(s)
                break
    starts = np.array(starts)
    # All sampled windows must satisfy the local missing constraint
    # (fallback window only if none does -- here valid windows exist).
    frac = 1.0 - (np.array([np.memmap(parsed / "train_mask.bin",
                                      dtype=np.uint8, mode="r")[s: s + 32]
                            .sum() for s in starts]) / 32.0)
    assert (frac <= 0.10 + 1e-9).all()


def test_cluster_balanced_sampler_uniform(tmp_path):
    """Cluster visit frequencies are uniform regardless of cluster size."""
    parsed = write_sidecar(tmp_path, "train", [40] * 60)
    cfg = _pool_cfg(parsed, max_len=128, crop_len=None)
    ds = ProteinFlowMonomerDataset(cfg, "train")
    # Rewrite cluster ids: c0 has 50 chains, c1/c2 have 5 each.
    import json
    meta_path = parsed / "train_meta.json"
    meta = json.load(open(meta_path))
    for i, r in enumerate(meta["records"]):
        r["cluster"] = "c0" if i < 50 else ("c1" if i < 55 else "c2")
    json.dump(meta, open(meta_path, "w"))
    ds = ProteinFlowMonomerDataset(cfg, "train")

    sampler = ClusterBalancedSampler(ds, seed=0)
    assert len(sampler) == 3
    counts = {"c0": 0, "c1": 0, "c2": 0}
    rec_cluster = [r["cluster"] for r in ds.records]
    epochs = 300
    for _ in range(epochs):
        for idx in iter(sampler):
            counts[rec_cluster[idx]] += 1
    # Each cluster is visited exactly once per epoch.
    for c, n in counts.items():
        assert n == epochs, f"cluster {c}: {n} != {epochs}"
    # Within the big cluster, members are spread (not one fixed chain).
    seen = set()
    for _ in range(20):
        seen.update(iter(sampler))
    assert len(seen) > 10


def test_zero_cluster_leakage(tmp_path):
    """Train pool clusters/sequences never appear in valid/test pools."""
    write_sidecar(tmp_path, "train", [40, 40, 40], seed=0)
    write_sidecar(tmp_path, "valid", [40, 40], seed=100)
    write_sidecar(tmp_path, "test", [40], seed=200)
    cfg = _pool_cfg(parsed_dir=tmp_path / "parsed", max_len=128,
                    crop_len=None)
    train = ProteinFlowMonomerDataset(cfg, "train")
    valid = ProteinFlowMonomerDataset(cfg, "valid")
    test = ProteinFlowMonomerDataset(cfg, "test")
    tr_c = {r["cluster"] for r in train.records}
    va_c = {r["cluster"] for r in valid.records}
    te_c = {r["cluster"] for r in test.records}
    assert not (tr_c & va_c) and not (tr_c & te_c) and not (va_c & te_c)
    tr_s = {sequence_checksum(r["seq"]) for r in train.records}
    va_s = {sequence_checksum(r["seq"]) for r in valid.records}
    assert not (tr_s & va_s)


def test_cache_pool_name_per_split():
    """cache.split (the dedup TRAIN pool) applies ONLY to the train split;
    valid/test datasets read their OWN pools named by the split (zero
    train/valid leakage means their sha1s are NOT in the train pool)."""
    from mini_simplefold.train import cache_pool_name

    cfg = _pool_cfg(parsed_dir="parsed", max_len=128, crop_len=None)
    cfg.data.train_split, cfg.data.val_split = "train", "valid"
    cfg.cache.split = "pdb_crops_512"
    assert cache_pool_name(cfg, "train") == "pdb_crops_512"
    assert cache_pool_name(cfg, "valid") == "valid"
    assert cache_pool_name(cfg, "test") == "test"
    # No pool override -> every split falls back to its own name.
    cfg.cache.split = ""
    assert cache_pool_name(cfg, "train") == "train"
