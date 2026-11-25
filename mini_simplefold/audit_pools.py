"""Competitive data-pool audit (sidecar-backed, read-only).

Reports for each candidate /mnt/d pool -- complete_short_128,
pdb_crops_384, pdb_crops_512, strict_monomers_128 -- plus the valid/test
monomer eval pools:

  * raw chains, DEDUPLICATED unique sequences (seq_sha1), clusters,
  * estimated dedup cache size in GiB (rows * 1280 * 2 bytes),
  * estimated ESM-2 extraction time (calibrated by --benchmark, which
    times the frozen 650M on a small sample; skipped by default),
  * strict zero cluster/sequence leakage between the train pools and the
    valid (174) / test (344) monomer pools.

Usage:
    python -m mini_simplefold.audit_pools [--parsed-dir mini_simplefold/parsed]
        [--min-len 30] [--max-missing-frac 0.10] [--benchmark]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

GIB = 2 ** 30
EMBED_DIM = 1280
BYTES_PER_ROW = EMBED_DIM * 2          # bf16 stored as int16


def _sha(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8", errors="replace")).hexdigest()


def _load(parsed_dir: Path, split: str):
    with open(parsed_dir / f"{split}_meta.json") as fh:
        return json.load(fh)["records"]


def _pool(records, min_len, max_len, monomers_only, max_missing):
    out = []
    for r in records:
        if not r["finite"]:
            continue
        if not (min_len <= r["length"] <= max_len):
            continue
        if r["missing_frac"] > max_missing:
            continue
        if monomers_only and r["n_chains_biounit"] != 1:
            continue
        out.append(r)
    return out


def _audit_pool(name, records):
    seqs = {}
    for r in records:
        seqs.setdefault(_sha(r["seq"]), r["length"])
    n_raw = len(records)
    n_uniq = len(seqs)
    rows = sum(seqs.values())
    gib = rows * BYTES_PER_ROW / GIB
    clusters = len({r["cluster"] for r in records})
    lens = sorted(r["length"] for r in records)
    p50 = lens[len(lens) // 2] if lens else 0
    return {"name": name, "raw_chains": n_raw, "unique_seqs": n_uniq,
            "clusters": clusters, "unique_rows": rows,
            "cache_gib": gib, "len_p50": p50,
            "sha_set": set(seqs),
            "cluster_set": {r["cluster"] for r in records}}


def _benchmark_esm(rows_per_seq_sample, device="cuda"):
    """Time the frozen ESM-2 650M on a small unique-seq sample."""
    import torch
    from mini_simplefold.cache_esm import (
        _extract_batch, _pack_batches, load_esm2_650m,
    )
    dev = torch.device(device if torch.cuda.is_available()
                       or device == "cpu" else "cpu")
    print(f"[BENCH] loading frozen ESM-2 650M on {dev} for timing ...")
    model, _ = load_esm2_650m(dev)
    lengths = rows_per_seq_sample
    batches = _pack_batches(lengths, 16384, 20_000_000)
    seqs = [("ACDEFGHIKLMNPQRSTVWY" * 32)[:L] for L in lengths]
    # Warmup + timed reps.
    _extract_batch(model, seqs[:min(8, len(seqs))], dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    done_rows = 0
    reps = 3
    for _ in range(reps):
        for b in batches:
            _extract_batch(model, [seqs[i] for i in b], dev)
            done_rows += sum(lengths[i] for i in b)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    dt = time.time() - t0
    rows_per_s = done_rows / dt
    print(f"[BENCH] ESM-2 Layer-33: {rows_per_s:.0f} rows/s "
          f"({rows_per_s * 3600 / GIB:.2f} GiB-equivalent rows/h).")
    return rows_per_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed-dir", default="mini_simplefold/parsed")
    parser.add_argument("--min-len", type=int, default=30)
    parser.add_argument("--max-missing-frac", type=float, default=0.10)
    parser.add_argument("--benchmark", action="store_true",
                        help="Calibrate the extraction-time estimate by "
                             "timing the frozen ESM-2 on a small sample.")
    parser.add_argument("--benchmark-seqs", type=int, default=48)
    args = parser.parse_args()

    parsed = Path(args.parsed_dir)
    train = _load(parsed, "train")
    valid = _load(parsed, "valid")
    test = _load(parsed, "test")

    pools = [
        _audit_pool("complete_short_128",
                    _pool(train, args.min_len, 128, False,
                          args.max_missing_frac)),
        _audit_pool("pdb_crops_384",
                    _pool(train, args.min_len, 384, False,
                          args.max_missing_frac)),
        _audit_pool("pdb_crops_512",
                    _pool(train, args.min_len, 512, False,
                          args.max_missing_frac)),
        _audit_pool("strict_monomers_128",
                    _pool(train, args.min_len, 128, True,
                          args.max_missing_frac)),
    ]
    eval_pools = [
        _audit_pool("valid_monomers_128",
                    _pool(valid, args.min_len, 128, True,
                          args.max_missing_frac)),
        _audit_pool("test_monomers_128",
                    _pool(test, args.min_len, 128, True,
                          args.max_missing_frac)),
    ]

    rows_per_s = None
    if args.benchmark:
        rng_lengths = [60, 90, 120, 150, 200, 250, 300, 400, 480] * \
            (args.benchmark_seqs // 9 + 1)
        rows_per_s = _benchmark_esm(rng_lengths[:args.benchmark_seqs])

    print("\n=== Competitive train pools (deduplicated /mnt/d cache) ===")
    header = (f"  {'pool':22s} | {'raw':>7s} {'unique':>7s} {'clusters':>8s} "
              f"| {'rows':>9s} {'GiB':>6s} {'len_p50':>7s} | {'est_time':>9s}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for p in pools:
        if rows_per_s is not None:
            est = f"{p['unique_rows'] / rows_per_s / 60:.0f} min"
        else:
            est = "n/a (--benchmark)"
        print(f"  {p['name']:22s} | {p['raw_chains']:7d} "
              f"{p['unique_seqs']:7d} {p['clusters']:8d} | "
              f"{p['unique_rows']:9d} {p['cache_gib']:6.2f} "
              f"{p['len_p50']:7d} | {est:>9s}")

    print("\n=== Eval pools (valid/test short monomers) ===")
    for p in eval_pools:
        print(f"  {p['name']:22s} | {p['raw_chains']:7d} "
              f"{p['unique_seqs']:7d} {p['clusters']:8d} | "
              f"{p['unique_rows']:9d} {p['cache_gib']:6.3f} GiB")

    # ------------------ leakage verification ------------------
    print("\n=== Leakage verification (train pools vs valid/test monomers) ===")
    ok = True
    for p in pools:
        for ev in eval_pools:
            c_overlap = p["cluster_set"] & ev["cluster_set"]
            s_overlap = p["sha_set"] & ev["sha_set"]
            status = "CLEAN" if not c_overlap and not s_overlap else "LEAK!"
            if c_overlap or s_overlap:
                ok = False
            print(f"  {p['name']:22s} vs {ev['name']:22s}: "
                  f"clusters {len(c_overlap):3d} shared, "
                  f"seqs {len(s_overlap):3d} shared -> {status}")
    print(f"  ZERO-LEAKAGE: {'CONFIRMED' if ok else 'VIOLATION DETECTED'}")

    # Subset structure: which pools are covered by pdb_crops_512?
    big = pools[2]
    print("\n=== Pool subset structure (shared-cache coverage) ===")
    for p in pools:
        covered = p["sha_set"] <= big["sha_set"]
        print(f"  {p['name']:22s} subset of pdb_crops_512: "
              f"{'YES' if covered else 'NO'}")
    print("  (pdb_crops_512 is the single extraction that covers every "
          "train pool.)")


if __name__ == "__main__":
    main()
