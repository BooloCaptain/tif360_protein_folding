"""AFDB SwissProt short-monomer acquisition for mini_simplefold (Phase 9).

Downloads the EBI AlphaFold DB SwissProt PDB archive (28.7 GB,
``swissprot_pdb_v6.tar`` -- the latest version; v4 is no longer hosted), STREAM-PARSes it
directly from the tar (never unpacking 542k loose files onto /mnt/d
drvfs), filters to high-confidence short monomers, applies a STRICT
zero-leakage filter against the ProteinFlow valid/test monomers, and
writes a compact parsed sidecar (same format as
``mini_simplefold.prepare_data``) named ``afdb_swissprot_128``.

Filters (SimpleFold Section 2.6):
  * 30 <= L <= 128, finite CA coordinates,
  * unbroken sequential CA-CA bonds (2.0 <= d <= 4.5 A),
  * mean pLDDT > 85.0 AND std pLDDT < 15.0 (B-factor column),
  * deduplicated by seq_sha1.

Zero-leakage guard: any AFDB sequence with an EXACT match OR >= 30%
pairwise identity to ANY ProteinFlow valid (134 unique) / test (186
unique) monomer is REMOVED. Fast 4-mer shared-count prefilter (chance
overlap ~0.06% of positions vs ~1.5% at 35% identity) selects alignment
candidates; Biopython PairwiseAligner decides.

Usage:
    python -m mini_simplefold.prepare_afdb \
        [--tar /mnt/d/afdb_swissprot/swissprot_pdb_v4.tar] \
        [--url https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/swissprot_pdb_v4.tar] \
        [--skip-download] [--max-scan N] [--out-split afdb_swissprot_128]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from lora_baseline.data.trunk_cache import sequence_checksum

AFDB_URL = ("https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"
            "swissprot_pdb_v6.tar")
DEFAULT_TAR = "/mnt/d/afdb_swissprot/swissprot_pdb_v6.tar"
DEFAULT_PARSED = "mini_simplefold/parsed"
OUT_SPLIT = "afdb_swissprot_128"

MIN_LEN, MAX_LEN = 30, 128
BOND_MIN, BOND_MAX = 2.0, 4.5
PLDDT_MEAN_MIN = 85.0
PLDDT_STD_MAX = 15.0

AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


# ---------------------------------------------------------------------------
# PDB-format CA parsing (streamed from the tar)
# ---------------------------------------------------------------------------
def parse_pdb_ca(text: str) -> Tuple[str, np.ndarray, np.ndarray]:
    """One AFDB PDB text -> (seq, coords [L, 3], plddt [L]).

    CA atoms only, altloc ' ' or 'A', ordered by first appearance
    (AFDB files are strictly residue-ordered single-chain PDBs).
    """
    seq_chars, rows, plddts = [], [], []
    seen: set = set()
    for line in text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom = line[12:16]
        if atom.strip() != "CA":
            continue
        altloc = line[16:17]
        if altloc not in (" ", "A"):
            continue
        resseq = line[22:27].strip()
        key = (line[21:22], resseq, line[26:27])
        if key in seen:
            continue
        seen.add(key)
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            b = float(line[60:66])
        except ValueError:
            continue
        aa = AA3_TO_AA1.get(line[17:20].strip(), "X")
        seq_chars.append(aa)
        rows.append((x, y, z))
        plddts.append(b)
    L = len(rows)
    return ("".join(seq_chars),
            np.asarray(rows, dtype=np.float32).reshape(L, 3),
            np.asarray(plddts, dtype=np.float32))


def quality_pass(seq: str, ca: np.ndarray, plddt: np.ndarray) -> bool:
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        return False
    if "X" in seq:
        return False
    if not np.isfinite(ca).all():
        return False
    if float(plddt.mean()) <= PLDDT_MEAN_MIN:
        return False
    if float(plddt.std()) >= PLDDT_STD_MAX:
        return False
    if len(ca) > 1:
        d = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
        if ((d < BOND_MIN) | (d > BOND_MAX)).any():
            return False
    return True


def iter_tar_members(tar_path: str, max_scan: Optional[int] = None
                     ) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    """Stream (seq, ca, plddt) from every PDB member of the archive.

    AFDB v6 members are GZIP-COMPRESSED PDBs (``*.pdb.gz``); plain
    members are handled too.
    """
    n = 0
    with tarfile.open(tar_path, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            try:
                raw = f.read()
                if member.name.endswith(".gz"):
                    raw = gzip.decompress(raw)
                text = raw.decode("utf-8", errors="ignore")
            except (OSError, gzip.BadGzipFile):
                continue
            yield parse_pdb_ca(text)
            n += 1
            if max_scan is not None and n >= max_scan:
                return


# ---------------------------------------------------------------------------
# Zero-leakage filter (>= 30% identity to ANY valid/test monomer)
# ---------------------------------------------------------------------------
KMER_K = 4


def build_kmer_index(targets: List[str]) -> Dict[str, List[int]]:
    """4-mer -> target indices (shared-count prefilter)."""
    index: Dict[str, List[int]] = defaultdict(list)
    for ti, seq in enumerate(targets):
        for i in range(len(seq) - KMER_K + 1):
            index[seq[i:i + KMER_K]].append(ti)
    return index


def prefilter_candidates(seq: str, kmer_index: Dict[str, List[int]],
                          target_lengths: List[int]) -> List[int]:
    """Target indices sharing >= max(2, 1% of min-length) 4-mers.

    Chance-level 4-mer overlap between unrelated same-length proteins is
    ~0.06% of positions; a 35%-identity pair shares ~1.5% (0.35^4), so
    the 1% threshold catches it with margin while passing unrelated
    pairs straight through.
    """
    counts: Dict[int, int] = defaultdict(int)
    L = len(seq)
    for i in range(L - KMER_K + 1):
        km = seq[i:i + KMER_K]
        for ti in kmer_index.get(km, ()):
            counts[ti] += 1
    out = []
    for ti, c in counts.items():
        thresh = max(2, math.ceil(0.01 * min(L, target_lengths[ti])))
        if c >= thresh:
            out.append(ti)
    return out


def pairwise_identity(a: str, b: str) -> float:
    """Global-alignment identity: matches / max(len(a), len(b)).

    Gaps count as mismatches (conservative for the >= 30% removal rule).
    """
    from Bio import Align
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(a, b)[0]
    matches = 0
    for (s1, e1), (s2, e2) in zip(aln.aligned[0], aln.aligned[1]):
        matches += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return matches / max(len(a), len(b))


def is_leaky(seq: str, kmer_index: Dict[str, List[int]],
             target_seqs: List[str], target_lengths: List[int],
             identity_threshold: float = 0.30) -> Tuple[bool, Optional[int]]:
    """True when seq matches ANY eval target at >= 30% identity."""
    for ti in prefilter_candidates(seq, kmer_index, target_lengths):
        if pairwise_identity(seq, target_seqs[ti]) >= identity_threshold:
            return True, ti
    return False, None


def load_eval_targets(parsed_dir: str) -> List[str]:
    """Unique valid + test monomer sequences from the parsed sidecars."""
    targets: List[str] = []
    seen = set()
    for split in ("valid", "test"):
        meta_path = Path(parsed_dir) / f"{split}_meta.json"
        with open(meta_path) as fh:
            meta = json.load(fh)
        for r in meta["records"]:
            if r["n_chains_biounit"] != 1:
                continue
            if not (MIN_LEN <= r["length"] <= MAX_LEN):
                continue
            sha = sequence_checksum(r["seq"])
            if sha in seen:
                continue
            seen.add(sha)
            targets.append(r["seq"])
    return targets


# ---------------------------------------------------------------------------
# Sidecar writing (same format as mini_simplefold.prepare_data)
# ---------------------------------------------------------------------------
def write_sidecar(records: List[dict], coords_rows: List[np.ndarray],
                  mask_rows: List[np.ndarray], parsed_dir: str,
                  split: str) -> Path:
    parsed = Path(parsed_dir)
    parsed.mkdir(parents=True, exist_ok=True)
    np.concatenate(coords_rows).tofile(parsed / f"{split}_coords.bin")
    np.concatenate(mask_rows).tofile(parsed / f"{split}_mask.bin")
    meta = {
        "format": "mini-simplefold-parsed-sidecar-v1", "split": split,
        "source": "afdb-swissprot",
        "store_min_len": MIN_LEN, "store_max_len": MAX_LEN,
        "bond_min": BOND_MIN, "bond_max": BOND_MAX,
        "plddt_mean_min": PLDDT_MEAN_MIN, "plddt_std_max": PLDDT_STD_MAX,
        "num_chains": len(records),
        "total_rows": sum(r["length"] for r in records),
        "records": records,
    }
    with open(parsed / f"{split}_meta.json", "w") as fh:
        json.dump(meta, fh)
    return parsed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar", type=str, default=DEFAULT_TAR)
    parser.add_argument("--url", type=str, default=AFDB_URL)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--max-scan", type=int, default=None,
                        help="Stop after N tar members (smoke tests).")
    parser.add_argument("--parsed-dir", type=str, default=DEFAULT_PARSED)
    parser.add_argument("--out-split", type=str, default=OUT_SPLIT)
    parser.add_argument("--identity-threshold", type=float, default=0.30)
    args = parser.parse_args()

    tar_path = Path(args.tar)
    if not args.skip_download and not tar_path.exists():
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[AFDB] downloading {args.url} -> {tar_path} ...")
        import urllib.request
        t0 = time.time()
        urllib.request.urlretrieve(args.url, tar_path)
        gib = tar_path.stat().st_size / 2**30
        print(f"[AFDB] download DONE: {gib:.1f} GiB in "
              f"{(time.time() - t0) / 60:.1f} min")

    targets = load_eval_targets(args.parsed_dir)
    print(f"[AFDB] leakage guard: {len(targets)} unique valid/test "
          f"monomer sequences.")
    kmer_index = build_kmer_index(targets)
    target_lengths = [len(s) for s in targets]

    audit = {"scanned": 0, "quality_pass": 0, "duplicate": 0,
             "leaky_removed": 0, "kept": 0}
    kept_records, coord_rows, mask_rows = [], [], []
    seen_sha: set = set()
    length_hist: Dict[int, int] = defaultdict(int)
    t0 = time.time()
    cursor = 0
    for seq, ca, plddt in iter_tar_members(str(tar_path), args.max_scan):
        audit["scanned"] += 1
        if audit["scanned"] % 25_000 == 0:
            print(f"[AFDB] scanned {audit['scanned']} "
                  f"({time.time() - t0:.0f}s) kept {audit['kept']} "
                  f"leaky {audit['leaky_removed']}")
        if not quality_pass(seq, ca, plddt):
            continue
        audit["quality_pass"] += 1
        sha = sequence_checksum(seq)
        if sha in seen_sha:
            audit["duplicate"] += 1
            continue
        seen_sha.add(sha)
        leaky, ti = is_leaky(seq, kmer_index, targets, target_lengths,
                             args.identity_threshold)
        if leaky:
            audit["leaky_removed"] += 1
            continue
        # Sidecar record (same schema as prepare_data; cluster = sha1 so
        # AFDB participates cleanly in cluster-balanced sampling).
        mask = np.ones(len(seq), dtype=np.uint8)
        kept_records.append({
            "file": f"afdb_{sha[:12]}.pdb", "chain": "A",
            "n_chains_biounit": 1, "class": "single_chains",
            "cluster": sha,
            "seq": seq, "length": int(len(seq)),
            "missing": 0, "missing_frac": 0.0,
            "finite": True, "unbroken": True, "offset": cursor,
            "plddt_mean": float(plddt.mean()),
            "plddt_std": float(plddt.std()),
        })
        coord_rows.append(ca.reshape(-1, 3))
        mask_rows.append(mask.reshape(-1))
        cursor += len(seq)
        audit["kept"] += 1
        length_hist[len(seq) // 10 * 10] += 1

    if not kept_records:
        print("[AFDB] NOTHING KEPT -- audit: " + json.dumps(audit))
        sys.exit(1)

    write_sidecar(kept_records, coord_rows, mask_rows, args.parsed_dir,
                  args.out_split)
    audit["length_hist_10res_bins"] = dict(sorted(length_hist.items()))
    audit_path = (Path(args.parsed_dir) /
                  f"{args.out_split}_audit.json")
    with open(audit_path, "w") as fh:
        json.dump(audit, fh, indent=2)
    print(f"[AFDB] DONE in {(time.time() - t0) / 60:.1f} min: "
          f"{audit['kept']} unique leak-free short monomers -> "
          f"{args.out_split} sidecar; audit -> {audit_path}")
    print(f"[AFDB] audit: {json.dumps(audit)}")


if __name__ == "__main__":
    main()
