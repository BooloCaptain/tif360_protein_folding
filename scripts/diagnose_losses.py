"""Dataset-pipeline diagnostic (CPU-only).

Scans SidechainNet splits through the actual ProteinDataset code path and
reports any supervised target that is non-finite or physically impossible
(CA-CA bond outside [2, 4.5] A), the internal-gap frequency, and the
worst-case per-protein distance-NLL excess at logvar = -4.

Run: python scripts/diagnose_losses.py
"""

import sys
import numpy as np

sys.path.insert(0, ".")

from lora_baseline.data.dataset import ProteinDataset  # noqa: E402


def scan_split(ds: ProteinDataset, label: str) -> None:
    n = len(ds)
    gap_proteins = 0
    bad_proteins = 0
    bad_residues = 0
    dist_all = []
    worst = []  # (per-token d-NLL excess at logvar=-4, idx)

    for idx in range(n):
        item = ds[idx]
        mask = item["mask_1d"] == 1.0
        if mask.sum() < 5:
            continue
        d = item["distances"][mask]
        a = item["angles"][mask]
        dist_all.append(d)

        corrupt = (~np.isfinite(d)) | (d < 2.0) | (d > 4.5) \
            | (~np.isfinite(a).all(axis=-1))
        if corrupt.any():
            bad_proteins += 1
            bad_residues += int(corrupt.sum())

        raw = item["mask_3d"]
        if len(raw) > 3 and (raw[1:-1] == 0).any():
            gap_proteins += 1

        # worst-case distance-NLL excess at logvar = -4 (sigma ~ 0.135 A),
        # per-token like gaussian_nll_loss
        excess = 0.5 * np.exp(4.0) * ((3.8 - d) ** 2).sum() / mask.sum()
        worst.append((float(excess), idx))

    dists = np.concatenate(dist_all)
    worst.sort(reverse=True)
    print(f"\n===== {label} ({n} records) =====")
    print(f"proteins with internal gaps: {gap_proteins} ({100 * gap_proteins / n:.1f}%)")
    print(f"supervised corrupt targets: {bad_residues} residues in {bad_proteins} proteins")
    print(f"supervised distances: n={dists.size}")
    for q in (0, 0.01, 0.5, 0.99, 1):
        print(f"   q{q}: {np.quantile(dists, q):.3f} A")
    print("top-5 per-protein worst-case d-NLL excess at logvar=-4 (nats/token):")
    for v, idx in worst[:5]:
        print(f"   idx {idx}: {v:.3f}")


def distogram_weight_stats():
    """Mean seq-separation weight and diagonal fraction by length."""
    print("\n===== distogram weighting stats =====")
    for L in (50, 200, 600, 1024):
        sep = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
        seq_w = 1.0 + 4.0 * np.clip(sep / 100.0, 0, 1)
        print(f"L={L:5d}: mean seq_weight {seq_w.mean():.2f}, "
              f"diagonal fraction {1 / L:.3%}")


def main():
    import torch  # noqa: F401  (must load BEFORE sidechainnet: import order
    # determines which libamdhip64.so the dynamic linker resolves first on
    # this ROCm/WSL box; importing scn first pulls an incompatible one.)
    import sidechainnet as scn
    print("[INFO] loading sidechainnet casp12 thinning 30 ...")
    raw = scn.load(casp_version=12, casp_thinning=30, with_pytorch="dataloaders",
                   batch_size=1)
    for split in ("train", "valid-10"):
        split_data = raw[split]
        if hasattr(split_data, "dataset"):  # DataLoader -> SCNDataset
            split_data = split_data.dataset
        ds = ProteinDataset(raw_data=split_data, split=split, crop_len=200)
        scan_split(ds, split)
    distogram_weight_stats()


if __name__ == "__main__":
    main()
