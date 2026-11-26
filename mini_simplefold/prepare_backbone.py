"""5-atom backbone sidecar (N, CA, C, O, vCB) for Phase-10 NE3.

ProteinFlow ``crd_bb`` is [L, 4, 3] in the order (N, C, CA, O) -- CA is
column 2 (Phase-0 finding, re-verified below by covalent bond lengths).
This script:

  1. ``--verify-only``: samples 50 raw biounit pickles and AUDITS the
     ``crd_bb`` column identity via median covalent bond lengths
     (N-CA 1.46, CA-C 1.52, C-O 1.23, peptide C(i)-N(i+1) 1.33 A) over
     > 98% of masked residues, then verifies the deterministic L-amino-
     acid virtual-CB construction on real data.
  2. Stream-parses every chain stored in the v1 CA sidecar
     (``{split}_meta.json`` offsets are REUSED verbatim) into
     ``{split}_coords_bb5.bin`` (fp32 [rows, 5, 3], canonical order
     [N, CA, C, O, vCB]) + ``{split}_mask_bb5.bin`` (uint8 [rows];
     requires all 4 backbone atoms finite) + ``{split}_meta.json``
     (v1 records + bb5 audit stats). Because records / offsets / seqs
     are bit-identical to v1, the existing ESM2-3B cache attaches with
     ZERO re-extraction.

vCB (deterministic, L-amino-acid; computed for EVERY valid residue
including Glycine for a uniform [L, 5, 3] layout):
    b = CA - N;  c = C - CA;  a = cross(b, c)
    vCB = -0.58273431 a + 0.56802827 b - 0.54067466 c + CA
Asserted: median |vCB - CA| ~ 1.527 A and CORN L-chirality
((N - CA) x (C - CA)) . (vCB - CA) > 0 on ~100% of valid residues.

Usage:
    PYTHONPATH=$(pwd) python -m mini_simplefold.prepare_backbone \
        --verify-only
    PYTHONPATH=$(pwd) python -m mini_simplefold.prepare_backbone \
        --splits train valid test \
        --parsed-dir /mnt/d/mini_simplefold_parsed_bb5 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ProteinFlow crd_bb column order (verified by --verify-only below).
CRD_BB_ORDER = ["N", "C", "CA", "O"]
CA_IDX_RAW = 2
# Canonical bb5 storage order.
BB5_ORDER = ["N", "CA", "C", "O", "vCB"]
CA_IDX_BB5 = 1
# Raw -> canonical column permutation: [N, CA, C, O].
RAW_TO_CANON = [0, 2, 1, 3]

VCB_A, VCB_B, VCB_C = -0.58273431, 0.56802827, -0.54067466

# Canonical bond lengths (A) for the audit.
BOND_N_CA = 1.46
BOND_CA_C = 1.52
BOND_C_O = 1.23
BOND_C_N_PEPTIDE = 1.33
BOND_CA_CA = 3.80


def virtual_cb(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Deterministic L-amino-acid virtual CB from (N, CA, C) [.., 3]."""
    b = ca - n
    c = c - ca
    a = np.cross(b, c)
    return VCB_A * a + VCB_B * b + VCB_C * c + ca


def corn_chirality(n: np.ndarray, ca: np.ndarray, c: np.ndarray,
                   vcb: np.ndarray) -> np.ndarray:
    """((N - CA) x (C - CA)) . (vCB - CA); > 0 for L-amino acids."""
    return np.einsum("...i,...i->...", np.cross(n - ca, c - ca), vcb - ca)


def _load_split_refs(dataset_dir: str, split: str):
    base = Path(dataset_dir)
    with open(base / "splits_dict" / f"{split}.pickle", "rb") as f:
        clusters = pickle.load(f)
    refs: Dict[str, Dict[str, str]] = {}
    for cid, pairs in clusters.items():
        for fname, chain in pairs:
            refs.setdefault(str(fname), {})[str(chain)] = cid
    return refs


def _chain_arrays(rec_bb: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pickle chain record -> (bb5 [L, 5, 3] fp32, valid_bb5 [L] u8, msk)."""
    crd_bb = np.asarray(rec_bb["crd_bb"], dtype=np.float32)
    msk = np.asarray(rec_bb["msk"], dtype=np.uint8)
    L = min(len(rec_bb["seq"]), crd_bb.shape[0], len(msk))
    crd_bb, msk = crd_bb[:L], msk[:L]
    bb4 = crd_bb[:, RAW_TO_CANON, :]                       # [L, 4, 3]
    finite4 = np.isfinite(bb4).all(axis=(1, 2))            # [L]
    n, ca, c = bb4[:, 0], bb4[:, 1], bb4[:, 2]
    vcb = np.zeros((L, 3), dtype=np.float32)
    ok = np.isfinite(n).all(-1) & np.isfinite(ca).all(-1) & np.isfinite(c).all(-1)
    vcb[ok] = virtual_cb(n[ok], ca[ok], c[ok]).astype(np.float32)
    bb5 = np.concatenate([bb4, vcb[:, None]], axis=1)       # [L, 5, 3]
    valid = (msk > 0) & finite4
    bb5[~valid] = 0.0
    return bb5.astype(np.float32), valid.astype(np.uint8), msk


# ---------------------------------------------------------------------------
# --verify-only: crd_bb column audit on 50 raw pickles
# ---------------------------------------------------------------------------
def verify_crd_bb_order(dataset_dir: str, split: str = "valid",
                        n_files: int = 50) -> None:
    refs = _load_split_refs(dataset_dir, split)
    files = sorted(refs.keys())[:n_files]
    print(f"[VERIFY] auditing crd_bb column order on {len(files)} "
          f"'{split}' biounits ...")
    # Accumulators: within-row pair distances (6 pairs), same-column
    # consecutive distances (4), cross-row pair distances (12).
    pair_names = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    within = {p: [] for p in pair_names}
    consec = {i: [] for i in range(4)}
    crossrow = {(i, j): [] for i in range(4) for j in range(4)}
    vcb_len, corn = [], []
    n_res = 0
    for fname in files:
        path = os.path.join(dataset_dir, split, fname)
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
        except Exception as e:
            print(f"  [skip] {fname}: {e!r}")
            continue
        for key, rec in data.items():
            if key == "protein_id" or "crd_bb" not in rec:
                continue
            crd_bb = np.asarray(rec["crd_bb"], dtype=np.float32)
            msk = np.asarray(rec["msk"], dtype=np.uint8)
            L = min(len(rec.get("seq", "")), crd_bb.shape[0], len(msk))
            crd_bb, msk = crd_bb[:L], msk[:L]
            ok = (msk > 0) & np.isfinite(crd_bb).all(axis=(1, 2))
            if ok.sum() < 8:
                continue
            n_res += int(ok.sum())
            x = crd_bb[ok]                                    # [N, 4, 3]
            for i, j in pair_names:
                within[(i, j)].append(
                    np.linalg.norm(x[:, i] - x[:, j], axis=-1))
            for i in range(4):
                consec[i].append(
                    np.linalg.norm(x[1:, i] - x[:-1, i], axis=-1))
            for i in range(4):
                for j in range(4):
                    crossrow[(i, j)].append(
                        np.linalg.norm(x[1:, i] - x[:-1, j], axis=-1))
            # vCB sanity on this chain.
            bb5, valid, _ = _chain_arrays(rec)
            v = valid > 0
            if v.sum() >= 8:
                vcb_len.append(np.linalg.norm(
                    bb5[v, 4] - bb5[v, 1], axis=-1))
                corn.append(corn_chirality(
                    bb5[v, 0], bb5[v, 1], bb5[v, 2], bb5[v, 4]))

    def med(v):
        return float(np.median(np.concatenate(v))) if v else float("nan")

    print(f"[VERIFY] {n_res} masked residues audited.")
    print("  within-row medians (A):")
    for (i, j) in pair_names:
        print(f"    crd_bb[{i}] - crd_bb[{j}] : {med(within[(i, j)]):.3f}")
    print("  same-column consecutive medians (A):")
    for i in range(4):
        print(f"    crd_bb[{i}] -> crd_bb[{i}] : {med(consec[i]):.3f}")
    print("  cross-row medians (A): row r col i -> row r+1 col j")
    for i in range(4):
        for j in range(4):
            v = med(crossrow[(i, j)])
            if 1.0 < v < 1.7:
                print(f"    crd_bb[{i}](r) - crd_bb[{j}](r+1) : {v:.3f}")

    # ---- identification assertions ----
    ca_col = int(np.argmin([abs(med(consec[i]) - BOND_CA_CA)
                            for i in range(4)]))
    assert med(consec[ca_col]) == med(consec[ca_col]) and \
        abs(med(consec[ca_col]) - BOND_CA_CA) < 0.15, \
        f"CA column not identified: consec={ [round(med(consec[i]),2) for i in range(4)] }"
    # N column: within-row distance to CA ~ 1.46.
    n_col = None
    for cand in range(4):
        if cand == ca_col:
            continue
        d = [med(within[(min(cand, j), max(cand, j))])
             for j in range(4) if j != cand]
        if abs(np.sort(d)[0] - BOND_N_CA) < 0.06:
            n_col = cand
            break
    assert n_col is not None, "N column (N-CA ~ 1.46 A) not identified"
    # C column: within-row CA-C ~ 1.52 AND cross-row C(r)-N(r+1) ~ 1.33.
    c_col = None
    for cand in range(4):
        if cand in (ca_col, n_col):
            continue
        d_ca = med(within[(min(cand, ca_col), max(cand, ca_col))])
        # crossrow[(i, j)] = dist(col_i(r+1), col_j(r)); the peptide
        # bond C(r)-N(r+1) is therefore crossrow[(n_col, cand)].
        pep = med(crossrow[(n_col, cand)])
        if abs(d_ca - BOND_CA_C) < 0.06 and abs(pep - BOND_C_N_PEPTIDE) < 0.08:
            c_col = cand
            break
    assert c_col is not None, "C column (CA-C ~ 1.52, C-N pep ~ 1.33) not identified"
    o_col = [i for i in range(4) if i not in (n_col, ca_col, c_col)][0]
    perm = [n_col, ca_col, c_col, o_col]
    print(f"[VERIFY] identified crd_bb order: "
          f"[{CRD_BB_ORDER[n_col]}, {CRD_BB_ORDER[ca_col]}, "
          f"{CRD_BB_ORDER[c_col]}, {CRD_BB_ORDER[o_col]}] "
          f"(perm {perm}).")
    assert perm == RAW_TO_CANON, \
        f"crd_bb order changed vs Phase-0: got {perm}, expected {RAW_TO_CANON}"
    # > 98% residue pass rates on the canonical bonds.
    def frac_near(vals, target, tol):
        a = np.concatenate(vals)
        return float((np.abs(a - target) <= tol).mean())
    f_nca = frac_near(within[(min(n_col, ca_col), max(n_col, ca_col))],
                      BOND_N_CA, 0.05)
    f_cac = frac_near(within[(min(c_col, ca_col), max(c_col, ca_col))],
                      BOND_CA_C, 0.05)
    f_co = frac_near(within[(min(c_col, o_col), max(c_col, o_col))],
                     BOND_C_O, 0.05)
    f_pep = frac_near(crossrow[(n_col, c_col)], BOND_C_N_PEPTIDE, 0.06)
    print(f"[VERIFY] bond pass rates: N-CA {f_nca:.4f}, CA-C {f_cac:.4f}, "
          f"C-O {f_co:.4f}, peptide C-N {f_pep:.4f}")
    assert min(f_nca, f_cac, f_co, f_pep) > 0.98, \
        "canonical bond pass rate <= 98% -- crd_bb audit FAILED"
    # vCB + CORN chirality on real data.
    vmed = float(np.median(np.concatenate(vcb_len)))
    corn_all = np.concatenate(corn)
    l_pct = float((corn_all > 0).mean() * 100.0)
    print(f"[VERIFY] vCB |vCB - CA| median {vmed:.3f} A "
          f"(target 1.527 +/- 0.02); L-CORN chirality {l_pct:.3f}% "
          f"of {corn_all.size} valid residues.")
    assert abs(vmed - 1.527) < 0.02, f"vCB length off: {vmed:.3f}"
    assert l_pct >= 99.9, \
        f"L-chirality violated on {100.0 - l_pct:.3f}% of residues"
    print("[VERIFY] PASSED: crd_bb order + vCB + CORN chirality all "
          "within tolerance.")


# ---------------------------------------------------------------------------
# Stream parse -> bb5 sidecar (v1 offsets reused verbatim)
# ---------------------------------------------------------------------------
def _parse_one_bb5(args):
    """Worker: one biounit pickle -> per-chain bb5 arrays (v1 order)."""
    fname, path, chains_wanted = args
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        return fname, None, [{"error": repr(e)}]
    out = []
    for chain in chains_wanted:
        rec = data.get(chain)
        if rec is None or "crd_bb" not in rec:
            out.append({"error": f"chain {chain} absent"})
            continue
        bb5, valid, _ = _chain_arrays(rec)
        from lora_baseline.data.trunk_cache import sequence_checksum
        out.append({"chain": chain, "bb5": bb5, "valid": valid,
                    "sha1": sequence_checksum(str(rec["seq"]))})
    return fname, None, out


def prepare_split_bb5(dataset_dir: str, split: str, parsed_dir: str,
                      v1_parsed_dir: str, workers: int = 8) -> Path:
    v1_dir = Path(v1_parsed_dir)
    with open(v1_dir / f"{split}_meta.json") as fh:
        v1_meta = json.load(fh)
    records = [r for r in v1_meta["records"] if r.get("offset") is not None]
    records.sort(key=lambda r: int(r["offset"]))
    total_rows = int(v1_meta["total_rows"])
    print(f"[BB5] split '{split}': {len(records)} stored chains, "
          f"{total_rows} rows (v1 offsets reused verbatim).")

    # file -> [(chain, record)] in v1 offset order.
    by_file: Dict[str, List] = {}
    for r in records:
        by_file.setdefault(r["file"], []).append(r)
    jobs = [(fname, os.path.join(dataset_dir, split, fname),
             [r["chain"] for r in by_file[fname]])
            for fname in sorted(by_file.keys())]

    from joblib import Parallel, delayed
    t0 = time.time()
    results = Parallel(n_jobs=workers, verbose=1)(
        delayed(_parse_one_bb5)(j) for j in jobs)
    print(f"[BB5] split '{split}': parsed {len(results)} biounits in "
          f"{time.time() - t0:.0f}s.")

    out_dir = Path(parsed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coords_path = out_dir / f"{split}_coords_bb5.bin"
    mask_path = out_dir / f"{split}_mask_bb5.bin"

    # Stream write in v1 offset order; verify offsets + seqs as we go.
    from lora_baseline.data.trunk_cache import sequence_checksum
    rec_by_key = {(r["file"], r["chain"]): r for r in records}
    stats = {"vcb_len": [], "corn": [], "n_valid_res": 0,
             "n_err": 0, "n_seq_mismatch": 0}
    row_cursor = 0
    t_write = time.time()
    with open(coords_path, "wb") as f_c, open(mask_path, "wb") as f_m:
        for fname, _, chains in results:
            if chains and "error" in chains[0] and "chain" not in chains[0]:
                stats["n_err"] += len(chains)
                continue
            for entry in chains:
                if "error" in entry:
                    stats["n_err"] += 1
                    continue
                rec = rec_by_key[(fname, entry["chain"])]
                assert int(rec["offset"]) == row_cursor, \
                    (f"offset drift at {fname}/{entry['chain']}: "
                     f"{rec['offset']} != {row_cursor}")
                bb5, valid = entry["bb5"], entry["valid"]
                L = bb5.shape[0]
                assert L == int(rec["length"]), \
                    f"length drift at {fname}/{entry['chain']}"
                # Zero-leakage guard: the raw pickle's sequence must
                # hash to the v1 record's seq (the ESM2-3B cache
                # attaches by exactly this sha1).
                if entry["sha1"] != sequence_checksum(rec["seq"]):
                    stats["n_seq_mismatch"] += 1
                    raise RuntimeError(
                        f"seq sha1 mismatch at {fname}/{entry['chain']} "
                        f"-- bb5 rows would misalign the ESM cache")
                v = valid > 0
                if v.any():
                    stats["vcb_len"].append(np.linalg.norm(
                        bb5[v, 4] - bb5[v, 1], axis=-1))
                    stats["corn"].append(corn_chirality(
                        bb5[v, 0], bb5[v, 1], bb5[v, 2], bb5[v, 4]))
                    stats["n_valid_res"] += int(v.sum())
                f_c.write(np.ascontiguousarray(bb5).tobytes())
                f_m.write(np.ascontiguousarray(valid).tobytes())
                row_cursor += L
    assert row_cursor == total_rows, \
        f"row count drift: {row_cursor} != {total_rows}"
    print(f"[BB5] split '{split}': wrote {row_cursor} rows in "
          f"{time.time() - t_write:.0f}s -> {out_dir}")

    vcb_med = float(np.median(np.concatenate(stats["vcb_len"])))
    corn_all = np.concatenate(stats["corn"])
    l_pct = float((corn_all > 0).mean() * 100.0)
    print(f"[BB5] split '{split}': vCB median {vcb_med:.3f} A; "
          f"L-CORN {l_pct:.3f}% over {stats['n_valid_res']} residues; "
          f"{stats['n_err']} chain errors.")
    assert abs(vcb_med - 1.527) < 0.02
    assert l_pct >= 99.9

    meta = dict(v1_meta)
    meta["format"] = "mini-simplefold-bb5-sidecar-v1"
    meta["bb5_order"] = BB5_ORDER
    meta["ca_idx_bb5"] = CA_IDX_BB5
    meta["vcb_median_len"] = round(vcb_med, 4)
    meta["l_corn_pct"] = round(l_pct, 4)
    meta["n_valid_residues"] = stats["n_valid_res"]
    tmp = out_dir / f"{split}_meta.json.tmp"
    with open(tmp, "w") as fh:
        json.dump(meta, fh)
    os.replace(tmp, out_dir / f"{split}_meta.json")
    print(f"[BB5] split '{split}': meta -> {out_dir/f'{split}_meta.json'}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir",
                        default="/mnt/d/proteinflow_data/proteinflow_20230102_stable")
    parser.add_argument("--splits", nargs="*", default=["train", "valid", "test"])
    parser.add_argument("--parsed-dir",
                        default="/mnt/d/mini_simplefold_parsed_bb5")
    parser.add_argument("--v1-parsed-dir", default="mini_simplefold/parsed")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verify-files", type=int, default=50)
    args = parser.parse_args()
    if args.verify_only:
        verify_crd_bb_order(args.dataset_dir, split="valid",
                            n_files=args.verify_files)
        return
    for split in args.splits:
        prepare_split_bb5(args.dataset_dir, split, args.parsed_dir,
                          args.v1_parsed_dir, workers=args.workers)


if __name__ == "__main__":
    main()
