"""Differentiable NeRF-style C-alpha reconstruction (memory-safe prefix scan).

Identical math to the legacy `build_ca_coords_nerf`: each residue contributes a
4x4 homogeneous transform built from (bond length, theta, tau); a doubling
prefix-scan of matrix products yields global transforms, and the origin is
mapped through them.

fp32 is enforced *inside* this function: torch.matmul is an autocast-downcast
op, so merely calling .float() on the inputs is not enough -- if a caller
invokes this under an autocast region, the prefix-scan products would silently
drop back to bf16 (and checkpoint() would replay them in bf16 during backward).
Compounding ceil(log2 L) 4x4 products in bf16 introduces visible coordinate
jitter, so the autocast guard makes the fp32 guarantee structural.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

# Cached [0, 0, 0, 1] homogeneous origin, per (device type, index, dtype).
# Read-only after construction; keyed so CPU/fp32 tests never share GPU state.
_ORIGIN_CACHE: dict = {}


def build_ca_coords_nerf(bond_lengths: torch.Tensor, thetas: torch.Tensor,
                         phis: torch.Tensor) -> torch.Tensor:
    """[B, L] lengths/angles -> [B, L, 3] C-alpha coordinates (always fp32)."""
    bond_lengths = bond_lengths.float()
    thetas = thetas.float()
    phis = phis.float()

    # Defensive fp32 island: never trust callers to keep us out of autocast.
    with torch.autocast(device_type=bond_lengths.device.type, enabled=False):
        B, L = bond_lengths.shape
        device = bond_lengths.device
        dtype = bond_lengths.dtype

        l = bond_lengths.flatten()
        c_theta = torch.cos(thetas.flatten())
        s_theta = torch.sin(thetas.flatten())
        c_phi = torch.cos(phis.flatten())
        s_phi = torch.sin(phis.flatten())

        tmats = torch.zeros((B * L, 4, 4), device=device, dtype=dtype)
        tmats[:, 0, 0] = -c_theta
        tmats[:, 0, 1] = -s_theta
        tmats[:, 0, 3] = -l * c_theta
        tmats[:, 1, 3] = l * s_theta * c_phi
        tmats[:, 2, 3] = l * s_theta * s_phi
        tmats[:, 1, 0] = s_theta * c_phi
        tmats[:, 1, 1] = -c_theta * c_phi
        tmats[:, 1, 2] = -s_phi
        tmats[:, 2, 0] = s_theta * s_phi
        tmats[:, 2, 1] = -c_theta * s_phi
        tmats[:, 2, 2] = c_phi
        tmats[:, 3, 3] = 1.0
        tmats = tmats.view(B, L, 4, 4)

        global_tmats = tmats
        step = 1
        while step < L:
            left = global_tmats[:, :-step]
            right = global_tmats[:, step:]
            updated = torch.matmul(left, right)
            global_tmats = torch.cat([global_tmats[:, :step], updated], dim=1)
            step *= 2

        # torch.tensor([...], device=cuda) is a BLOCKING host-to-device copy
        # (full pipeline sync every call -- and again during checkpoint
        # recompute in backward). Build the constant with async kernels and
        # cache it per (device, dtype); values are identical.
        key = (device.type, device.index, dtype)
        origin = _ORIGIN_CACHE.get(key)
        if origin is None:
            origin = torch.zeros(4, device=device, dtype=dtype)
            origin[3] = 1.0
            origin = origin.view(1, 1, 4, 1)
            _ORIGIN_CACHE[key] = origin
        return torch.matmul(global_tmats, origin)[..., :3, 0]


def angles_to_coords(pred_means: torch.Tensor) -> torch.Tensor:
    """Reconstruct coordinates from [B, L, 5] = (sin t, cos t, sin p, cos p, d).

    Wrapped in gradient checkpointing so long chains stay memory-friendly.
    """
    thetas = torch.atan2(pred_means[..., 0], pred_means[..., 1])
    phis = torch.atan2(pred_means[..., 2], pred_means[..., 3])
    bond_lengths = pred_means[..., 4]
    return checkpoint(build_ca_coords_nerf, bond_lengths, thetas, phis,
                      use_reentrant=False)
