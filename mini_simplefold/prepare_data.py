"""One-time ProteinFlow parse -> compact sidecar arrays (raw files untouched).

ProteinFlow ``20230102_stable`` stores one pickle per biounit
(``{pdb_id}-{biounit}.pickle``, ``ProteinEntry.to_dict`` layout: per-chain
``seq`` / ``crd_bb [L, 4, 3]`` (N, C, CA, O) / ``crd_sc`` / ``msk``).
Parsing ~10^5 pickles per training step would dominate the data pipeline,
so this script walks each split ONCE (multiprocessing) and writes:

  * ``{split}_coords.bin``  -- fp32 memmap ``[rows, 3]`` of CA coordinates
    (chains with ``store_min_len <= L <= store_max_len`` only),
  * ``{split}_mask.bin``    -- uint8 memmap ``[rows]`` residue masks,
  * ``{split}_meta.json``   -- per-chain records for EVERY referenced chain:
    file, chain, biounit chain count, class (single_chains / homomers /
    heteromers from ``classes.pickle``), cluster id, length, missing
    fraction, finite-coords flag, unbroken-chain flag, sidecar offset.

The audit (``audit_proteinflow.py``) and the training dataset
(``data.ProteinFlowMonomerDataset``) both read the sidecar, so adjustable
length cutoffs never require re-parsing the raw pickles. Raw ProteinFlow
files are NEVER mutated.

Usage:
    python -m mini_simplefold.prepare_data \
        [--dataset-dir /mnt/d/proteinflow_data/proteinflow_20230102_stable] \
        [--splits train valid test] [--parsed-dir mini_simplefold/parsed] \
        [--store-max-len 256] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

CA_IDX = 2                    # BACKBONE_ORDER = ["N", "C", "CA", "O"]
BOND_MIN, BOND_MAX = 2.0, 4.5  # A; outside -> internal chain break
STORE_MIN_LEN = 10


def _load_split_refs(dataset_dir: str, split: str):
    """cluster_id -> [(biounit_file, chain_id)] + cluster -> class map."""
    base = Path(dataset_dir)
    with open(base / "splits_dict" / f"{split}.pickle", "rb") as f:
        clusters = pickle.load(f)
    with open(base / "splits_dict" / "classes.pickle", "rb") as f:
        classes = pickle.load(f)
    cluster_class = {}
    for cls, cls_clusters in classes.items():
        for cid in cls_clusters:
            cluster_class[cid] = cls
    # file -> {chain: cluster_id}
    refs: Dict[str, Dict[str, str]] = defaultdict(dict)
    for cid, pairs in clusters.items():
        for fname, chain in pairs:
            refs[str(fname)][str(chain)] = cid
    return refs, cluster_class


def _parse_one(args):
    """Worker: parse one biounit pickle -> per-chain compact records.

    Returns (fname, n_chains, [per-chain dicts]) with flags computed on the
    CA trace: finite coords, missing fraction, unbroken (no internal gap
    after bond-range marking). CA coords/mask arrays are attached ONLY for
    storable chains (``STORE_MIN_LEN <= L <= store_max_len``) to keep the
    worker->parent transfer small.
    """
    fname, path, chains_wanted, store_max_len = args
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        return fname, -1, [{"error": repr(e)}]
    n_chains = sum(1 for k in data if k != "protein_id")
    out = []
    for chain in chains_wanted:
        if chain not in data:
            out.append({"error": f"chain {chain} absent"})
            continue
        rec = data[chain]
        seq = str(rec["seq"])
        crd_bb = np.asarray(rec["crd_bb"], dtype=np.float32)
        msk = np.asarray(rec["msk"], dtype=np.uint8)
        L = min(len(seq), crd_bb.shape[0], len(msk))
        seq, crd_bb, msk = seq[:L], crd_bb[:L], msk[:L]
        ca = crd_bb[:, CA_IDX, :]                                  # [L, 3]
        finite = bool(np.isfinite(ca).all())
        n_missing = int((msk == 0).sum())
        missing_frac = n_missing / max(L, 1)
        # Internal-gap detection on the CA trace (verified cleaning rule:
        # non-finite coords or bonds outside [2.0, 4.5] A are breaks).
        if L > 1 and finite:
            d = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
            bad = ~np.isfinite(d) | (d > BOND_MAX) | (d < BOND_MIN)
        else:
            bad = np.zeros(max(L - 1, 0), dtype=bool)
        # Unbroken: no missing residues AND no bad bonds anywhere.
        unbroken = bool(n_missing == 0 and not bad.any())
        entry = {
            "chain": chain, "seq": seq, "length": int(L),
            "missing": n_missing,
            "missing_frac": round(float(missing_frac), 6),
            "finite": finite, "unbroken": unbroken,
        }
        # Attach arrays (not JSON-serializable) ONLY for storable chains.
        if STORE_MIN_LEN <= L <= store_max_len:
            entry["_ca"] = ca
            entry["_msk"] = msk
        out.append(entry)
    return fname, n_chains, out


def prepare_split(dataset_dir: str, split: str, parsed_dir: str,
                  store_max_len: int = 256, workers: int = 8,
                  ) -> Path:
    refs, cluster_class = _load_split_refs(dataset_dir, split)
    files = sorted(refs.keys())
    print(f"[PARSE] split '{split}': {len(files)} referenced biounits, "
          f"{sum(len(c) for c in refs.values())} chain references.")

    from joblib import Parallel, delayed
    jobs = [(fname, os.path.join(dataset_dir, split, fname),
             sorted(refs[fname]), store_max_len)
            for fname in files]
    t0 = time.time()
    results = Parallel(n_jobs=workers, verbose=1)(
        delayed(_parse_one)(j) for j in jobs)
    print(f"[PARSE] split '{split}': parsed {len(results)} biounits in "
          f"{time.time() - t0:.0f}s.")

    # Assemble sidecar: metadata for every chain, coords for storable ones.
    out_dir = Path(parsed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_records = []
    coord_blocks, mask_blocks = [], []
    row_cursor = 0
    n_err = 0
    for fname, n_chains, chains in results:
        if n_chains < 0:
            n_err += len(chains)
            continue
        for entry in chains:
            if "error" in entry:
                n_err += 1
                continue
            ca = entry.pop("_ca", None)
            msk = entry.pop("_msk", None)
            chain = entry["chain"]
            cid = refs[fname][chain]
            rec = {
                "file": fname, "chain": chain,
                "n_chains_biounit": int(n_chains),
                "class": cluster_class.get(cid, "unknown"),
                "cluster": cid,
                "seq": entry["seq"],
                "length": entry["length"],
                "missing": entry["missing"],
                "missing_frac": entry["missing_frac"],
                "finite": entry["finite"],
                "unbroken": entry["unbroken"],
            }
            if ca is not None:
                rec["offset"] = row_cursor
                coord_blocks.append(ca.astype(np.float32).reshape(-1, 3))
                mask_blocks.append(msk.astype(np.uint8).reshape(-1))
                row_cursor += entry["length"]
            else:
                rec["offset"] = None
            meta_records.append(rec)

    coords_path = out_dir / f"{split}_coords.bin"
    mask_path = out_dir / f"{split}_mask.bin"
    if coord_blocks:
        coords = np.concatenate(coord_blocks, axis=0)
        coords.tofile(coords_path)
        np.concatenate(mask_blocks, axis=0).tofile(mask_path)
    else:
        np.zeros((0, 3), dtype=np.float32).tofile(coords_path)
        np.zeros((0,), dtype=np.uint8).tofile(mask_path)

    meta = {
        "format": "mini-simplefold-parsed-sidecar-v1",
        "split": split,
        "store_min_len": STORE_MIN_LEN,
        "store_max_len": int(store_max_len),
        "bond_min": BOND_MIN, "bond_max": BOND_MAX,
        "num_chains": len(meta_records),
        "total_rows": row_cursor,
        "records": meta_records,
    }
    tmp = out_dir / f"{split}_meta.json.tmp"
    with open(tmp, "w") as fh:
        json.dump(meta, fh)
    os.replace(tmp, out_dir / f"{split}_meta.json")
    print(f"[PARSE] split '{split}': {len(meta_records)} chain records "
          f"({n_err} errors skipped), {row_cursor} coord rows -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir",
                        default="/mnt/d/proteinflow_data/proteinflow_20230102_stable")
    parser.add_argument("--splits", nargs="*", default=["train", "valid", "test"])
    parser.add_argument("--parsed-dir", default="mini_simplefold/parsed")
    parser.add_argument("--store-max-len", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for split in args.splits:
        prepare_split(args.dataset_dir, split, args.parsed_dir,
                      store_max_len=args.store_max_len, workers=args.workers)


if __name__ == "__main__":
    main()
