"""Test 2: NeRF numerical and geometric sanity.

Round-trip: random internal coordinates -> NeRF coords -> internal targets
-> NeRF coords again. Because the target extraction backfills the first three
residues' dead zones, residues >= 3 must reproduce exactly up to a rigid
transform (Kabsch RMSD ~ 0). Also checks for NaN/Inf freedom.
"""

from __future__ import annotations

import numpy as np
import torch

from ..data.dataset import ca_to_internal_targets
from ..evaluation.metrics import kabsch_align, rmsd_after_alignment
from ..models.nerf import angles_to_coords


def _random_means(B: int, L: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.RandomState(seed)
    theta = rng.uniform(0.5, 2.5, size=(B, L))
    tau = rng.uniform(-np.pi, np.pi, size=(B, L))
    d = rng.uniform(3.6, 4.0, size=(B, L))
    return torch.tensor(
        np.stack([np.sin(theta), np.cos(theta), np.sin(tau), np.cos(tau), d], axis=-1),
        dtype=torch.float32,
    )


def test_nerf_output_finite():
    means = _random_means(B=2, L=64)
    coords = angles_to_coords(means)
    assert coords.shape == (2, 64, 3)
    assert torch.isfinite(coords).all(), "NeRF produced NaN/Inf coordinates"


def test_nerf_roundtrip_geometry():
    L = 64
    means = _random_means(B=1, L=L, seed=3)
    coords_a = angles_to_coords(means)[0].numpy()

    angles, distances = ca_to_internal_targets(coords_a)
    means_b = torch.tensor(
        np.concatenate([angles, distances[:, None]], axis=-1),
        dtype=torch.float32,
    ).unsqueeze(0)
    coords_b = angles_to_coords(means_b)[0].numpy()

    # Residues >= 3 share internal geometry -> identical up to rigid transform.
    a = coords_a[3:]
    b = coords_b[3:]
    aligned = kabsch_align(a, b)
    rmsd = rmsd_after_alignment(aligned, a)
    assert rmsd < 0.05, f"NeRF round-trip RMSD too large: {rmsd:.4f} A"


def test_nerf_gradient_flow():
    means = _random_means(B=1, L=32, seed=5).requires_grad_(True)
    coords = angles_to_coords(means)
    coords.sum().backward()
    assert means.grad is not None
    assert torch.isfinite(means.grad).all(), "NaNs in NeRF gradients"
    assert means.grad.abs().sum().item() > 0


def test_nerf_no_nans_under_bf16_autocast():
    """NeRF must stay numerically safe even if invoked near an autocast region."""
    means = _random_means(B=1, L=48, seed=7)
    if not torch.cuda.is_available():
        return  # bf16 autocast requires CUDA
    means = means.cuda()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        # angles_to_coords internally casts to fp32; result must be finite.
        coords = angles_to_coords(means)
    assert torch.isfinite(coords).all()
