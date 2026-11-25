"""ProteinFlow short-monomer data audit (read-only; sidecar-backed).

Inspects ``train`` / ``valid`` / ``test`` WITHOUT mutating raw files: run
``mini_simplefold.prepare_data`` first (one-time parse into the compact
sidecar), then this script reports, per split and across adjustable
length cutoffs ``max_len in {100, 128, 160, 200}`` (``min_len = 30``):

  * TRUE single-chain monomers (biounits with EXACTLY ONE chain -- the
    structural criterion; ``classes.pickle`` corroborates on the test
    split only, where every ``single_chains`` cluster is a 1-chain
    biounit) vs. individual chains extracted from complexes
    (multi-chain biounits: ``homomers`` / ``heteromers``),
  * chains with valid (finite) CA coordinates and missing fraction
    <= 0.10,
  * strictly unbroken monomers (zero internal gaps: no missing residues
    and every sequential CA-CA bond inside [2.0, 4.5] A),
  * available metadata per entry: sequence-identity cluster IDs, class
    (single_chains / homomers / heteromers), biounit chain counts.

Metadata NOT carried by the ``20230102_stable`` pickle release is
reported explicitly: resolution / experimental method / B-factors are not
stored per entry (the release was generated with X-ray/EM only and
resolution <= 3.5 A filters applied upstream at generation time).

Usage:
    python -m mini_simplefold.audit_proteinflow \
        [--parsed-dir mini_simplefold/parsed] \
        [--max-lens 100 128 160 200] [--min-len 30] [--max-missing-frac 0.10]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _fmt(n: int) -> str:
    return f"{n:>8d}"


def audit_split(parsed_dir: Path, split: str, max_lens, min_len: int,
                max_missing_frac: float) -> None:
    meta_path = parsed_dir / f"{split}_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} missing -- run mini_simplefold.prepare_data first.")
    with open(meta_path) as fh:
        meta = json.load(fh)
    records = meta["records"]

    total = len(records)
    classes = Counter(r["class"] for r in records)
    finite = [r for r in records if r["finite"]]
    n_nonfinite = total - len(finite)

    def is_monomer(r) -> bool:
        # Structural criterion: the biounit IS a single chain. (Verified on
        # test: 100% of classes.pickle 'single_chains' clusters are
        # 1-chain biounits; classes.pickle covers ONLY the 977 test
        # clusters, so train/valid must use the structural rule.)
        return r["n_chains_biounit"] == 1

    print(f"\n=== split '{split.upper()}' ===")
    print(f"  total chain references      : {total}")
    print(f"  class distribution          : {dict(classes)}")
    print(f"  non-finite-CA chains         : {n_nonfinite}")
    print(f"  metadata available per entry : cluster id, class, biounit chain "
          f"count, sequence, missing mask; resolution/method/B-factors NOT "
          f"stored in the stable pickle release (X-ray/EM, res<=3.5 A "
          f"filtered upstream at generation).")

    header = (f"  {'max_len':>7} | {'mono_kept':>8} {'mono_unbroken':>13} | "
              f"{'complex_kept':>12} {'complex_unbr':>12} | "
              f"{'mono_miss>thr':>13}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for ml in max_lens:
        mono_kept = mono_unbr = cx_kept = cx_unbr = 0
        mono_miss = 0
        for r in finite:
            if not (min_len <= r["length"] <= ml):
                continue
            if r["missing_frac"] > max_missing_frac:
                if is_monomer(r):
                    mono_miss += 1
                continue
            if is_monomer(r):
                mono_kept += 1
                mono_unbr += int(bool(r["unbroken"]))
            else:
                cx_kept += 1
                cx_unbr += int(bool(r["unbroken"]))
        print(f"  {ml:>7} | {_fmt(mono_kept)} {mono_unbr:>13} | "
              f"{cx_kept:>12} {cx_unbr:>12} | {mono_miss:>13}")

    # Length histogram of the trainable monomer pool at the primary cutoff.
    primary = max_lens[1] if len(max_lens) > 1 else max_lens[0]
    pool = [r for r in finite if is_monomer(r)
            and min_len <= r["length"] <= primary
            and r["missing_frac"] <= max_missing_frac]
    if pool:
        lens = sorted(r["length"] for r in pool)
        n = len(lens)
        print(f"  monomer pool @ max_len={primary}: n={n}, "
              f"len p25/p50/p75 = {lens[n // 4]}/{lens[n // 2]}/{lens[3 * n // 4]}, "
              f"unbroken={sum(1 for r in pool if r['unbroken'])}")
        clusters = len({r["cluster"] for r in pool})
        print(f"  distinct sequence-identity clusters in pool: {clusters}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed-dir", default="mini_simplefold/parsed")
    parser.add_argument("--splits", nargs="*", default=["train", "valid", "test"])
    parser.add_argument("--max-lens", type=int, nargs="*",
                        default=[100, 128, 160, 200])
    parser.add_argument("--min-len", type=int, default=30)
    parser.add_argument("--max-missing-frac", type=float, default=0.10)
    args = parser.parse_args()

    parsed_dir = Path(args.parsed_dir)
    print("ProteinFlow 20230102_stable short-monomer audit "
          f"(min_len={args.min_len}, missing_frac<={args.max_missing_frac})")
    for split in args.splits:
        audit_split(parsed_dir, split, args.max_lens, args.min_len,
                    args.max_missing_frac)


if __name__ == "__main__":
    main()
