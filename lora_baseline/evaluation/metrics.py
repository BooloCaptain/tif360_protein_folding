"""Structure evaluation metrics (numpy, per-protein).

Exact legacy implementations: Kabsch alignment (SVD + determinant fix),
TM-score (d0 = 1.24 * cbrt(L - 15) - 1.8, floored at 0.5), GDT-TS at
1/2/4/8 A, contiguous secondary-structure dRMSD (blocks >= 4 residues,
helix = class 0, sheet = class 1), and continuous steric clash severity
(sum of penetration depths over |i - j| >= 3 pairs, normalized by length).
"""

from __future__ import annotations

import numpy as np


def kabsch_align(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Rigid-body align `candidate` onto `reference` (no scaling)."""
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)

    ref_centered = reference - reference.mean(axis=0)
    cand_centered = candidate - candidate.mean(axis=0)

    covariance = cand_centered.T @ ref_centered
    u, _, vh = np.linalg.svd(covariance)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        vh[-1, :] *= -1
        rotation = u @ vh

    return cand_centered @ rotation + reference.mean(axis=0)


def rmsd_after_alignment(aligned: np.ndarray, reference: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((aligned - reference) ** 2).sum(axis=-1))))


def calculate_tm_score(pred: np.ndarray, target: np.ndarray) -> float:
    L = len(target)
    if L <= 15:
        return 0.0
    d0 = 1.24 * np.cbrt(L - 15) - 1.8
    d0 = max(d0, 0.5)
    dists = np.linalg.norm(pred - target, axis=-1)
    return float(np.mean(1.0 / (1.0 + (dists / d0) ** 2)))


def calculate_gdt_ts(pred: np.ndarray, target: np.ndarray) -> float:
    dists = np.linalg.norm(pred - target, axis=-1)
    p1 = np.mean(dists <= 1.0)
    p2 = np.mean(dists <= 2.0)
    p4 = np.mean(dists <= 4.0)
    p8 = np.mean(dists <= 8.0)
    return float((p1 + p2 + p4 + p8) / 4.0)


def compute_contiguous_drmsd(pred_ca: np.ndarray, target_ca: np.ndarray,
                             target_ss: np.ndarray, helix_idx: int = 0,
                             sheet_idx: int = 1) -> dict:
    """Full + intra-helix/sheet dRMSD over contiguous SS blocks (>= 4 residues)."""
    pred = np.asarray(pred_ca, dtype=np.float32)
    target = np.asarray(target_ca, dtype=np.float32)
    ss = np.asarray(target_ss)

    p_dist = np.linalg.norm(pred[:, None] - pred[None, :], axis=-1)
    t_dist = np.linalg.norm(target[:, None] - target[None, :], axis=-1)
    full_drmsd = float(np.abs(p_dist - t_dist).sum() / (len(pred) ** 2))

    def blocks_for(class_idx):
        blocks, current = [], []
        for i, label in enumerate(ss):
            if label == class_idx:
                current.append(i)
            else:
                if len(current) >= 4:
                    blocks.append(current)
                current = []
        if len(current) >= 4:
            blocks.append(current)
        return blocks

    def block_drmsd(blocks):
        if not blocks:
            return float('nan')
        total_err, total_pairs = 0.0, 0
        for block in blocks:
            idx = np.asarray(block)
            err = np.abs(p_dist[np.ix_(idx, idx)] - t_dist[np.ix_(idx, idx)])
            total_err += err.sum()
            total_pairs += err.size
        return float(total_err / total_pairs) if total_pairs else float('nan')

    return {
        "full_drmsd": full_drmsd,
        "intra_helix_drmsd": block_drmsd(blocks_for(helix_idx)),
        "intra_sheet_drmsd": block_drmsd(blocks_for(sheet_idx)),
    }


def calculate_steric_clashes(pred_coords: np.ndarray, seq_sep: int = 3,
                             clash_threshold: float = 3.8) -> float:
    """Continuous clash severity: total penetration (A) per residue."""
    L = len(pred_coords)
    if L < seq_sep:
        return 0.0
    diff = pred_coords[:, None, :] - pred_coords[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    i, j = np.triu_indices(L, k=seq_sep)
    penetrations = np.maximum(0, clash_threshold - dists[i, j])
    return float(np.sum(penetrations) / L)
