"""Flow matching for the 5-atom backbone model (Phase-10 NE3).

Mirrors ``flow.py`` with an atom-level valid convention:
  * Zero-CoM over ALL valid 5 * L atoms (coord_scale normalization).
  * One coherent random proper SO(3) rotation per copy applied to all
    5 * L atoms; independent zero-CoM Gaussian per copy.
  * Linear flow x_t = t x_1 + (1 - t) eps on the flat atom cloud.
  * Losses (fp32 island): unweighted all-5-atom velocity MSE with
    SimpleFold Appendix C.2 proper-rotation Rigid Alignment over all
    valid atoms; smooth-LDDT (``flow.bb5_lddt_mode``):
      - "full": all-5-atom [B, 5L, 5L] smooth-LDDT,
      - "ca_local": full CA-CA [B, L, L] + banded (|i - j| <= 12)
        all-5-atom smooth-LDDT;
    multi-scale signed chirality loss on the CA trace.
  * Sampler: the exact Phase-8 stabilized 2-decade 200-step SDE
    (sde_eta, tau, CoM re-centering over all valid atoms).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .flow import (
    alpha_t_weight, chirality_loss, chiral_t_weight, kabsch_align_proper,
    masked_mean, random_proper_rotation, sample_timesteps, sampler_grid,
    stable_sde_coeffs, sde_drift, smooth_lddt_loss, velocity_mse_loss,
    zero_com,
)
from .models.simplefold_bb5 import N_ATOMS, CA_IDX

BANDED_HALF_WINDOW = 12


def valid_atoms_from_res(valid_res: torch.Tensor) -> torch.Tensor:
    """[B, L] -> [B, 5L] atom-level valid mask (float)."""
    return valid_res.float().repeat_interleave(N_ATOMS, dim=1)


def zero_com_atoms(x: torch.Tensor, valid_res: torch.Tensor) -> torch.Tensor:
    """Zero-CoM over all valid atoms; x [B, L, 5, 3] or [B, 5L, 3]."""
    B = x.shape[0]
    if x.dim() == 4:
        flat = x.reshape(B, -1, 3)
        v = valid_atoms_from_res(valid_res)
        return zero_com(flat, v).view_as(x)
    return zero_com(x, valid_atoms_from_res(valid_res))


# ---------------------------------------------------------------------------
# Multi-copy batch construction
# ---------------------------------------------------------------------------
def build_multicopy_batch_bb5(model, coords_bb5: torch.Tensor,
                              valid_res: torch.Tensor, esm_emb: torch.Tensor,
                              cfg, generator: Optional[torch.Generator] = None,
                              restype: Optional[torch.Tensor] = None,
                              ) -> Dict[str, torch.Tensor]:
    """Expand B_p proteins into B_p * B_c independent flow copies.

    coords_bb5: [B_p, L, 5, 3] fp32 Angstrom (zeroed at invalid
    residues); valid_res: [B_p, L]; esm_emb: [B_p, L, esm_dim].

    Returns x1 / eps / x_t / v_target [B, L, 5, 3] (all zero-CoM over
    valid atoms, / coord_scale), t [B], esm_tokens [B, L, d], valid
    [B, L].
    """
    fl = cfg.flow
    device = coords_bb5.device
    B_p, L, A, _ = coords_bb5.shape
    B_c = int(cfg.training.num_copies)
    B = B_p * B_c

    with torch.autocast(device_type=device.type, enabled=False):
        x1 = torch.nan_to_num(coords_bb5.float(), nan=0.0, posinf=0.0,
                              neginf=0.0)
        x1 = zero_com_atoms(x1, valid_res) / cfg.data.coord_scale
        esm_tokens = model.project_esm(esm_emb, restype=restype,
                                       valid=valid_res)      # [B_p, L, d]
        esm_tokens = esm_tokens.repeat_interleave(B_c, dim=0)
        valid = valid_res.float().repeat_interleave(B_c, dim=0)
        x1 = x1.repeat_interleave(B_c, dim=0)                 # [B, L, 5, 3]

        # One coherent proper rotation per COPY applied to all atoms.
        R = random_proper_rotation(B, device, generator=generator)
        x1 = torch.einsum("bij,blaj->blai", R, x1) * valid[..., None, None]

        eps = torch.randn(B, L, A, 3, device=device, generator=generator)
        eps = zero_com_atoms(eps, valid)

        t = sample_timesteps(B, device, cfg, generator=generator)
        t_expand = t[:, None, None, None]
        x_t = t_expand * x1 + (1.0 - t_expand) * eps
        v_target = x1 - eps

    return {"x1": x1, "eps": eps, "t": t, "x_t": x_t,
            "v_target": v_target, "esm_tokens": esm_tokens,
            "valid": valid}


# ---------------------------------------------------------------------------
# Banded all-5-atom smooth-LDDT (ca_local mode)
# ---------------------------------------------------------------------------
def banded_atom_lddt(pred_flat: torch.Tensor, true_flat: torch.Tensor,
                     valid_atoms: torch.Tensor, L: int,
                     cutoff: float = 15.0,
                     thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
                     half_window: int = BANDED_HALF_WINDOW,
                     ) -> torch.Tensor:
    """Banded (|i - j| <= half_window) all-5-atom smooth-LDDT, [B].

    pred_flat / true_flat: [B, 5L, 3] Angstrom; valid_atoms: [B, 5L].
    Each anchor atom scores against the 5 * (2 * half_window + 1) atoms
    of its residue window (self-residue excluded), masked to valid
    targets with true distance < cutoff.
    """
    B, Na, _ = pred_flat.shape
    device = pred_flat.device
    W = 2 * half_window + 1
    ri = torch.arange(L, device=device)
    # Neighbor residue slots per ANCHOR RESIDUE (clamped; in-range flag).
    slots = ri[:, None] + torch.arange(-half_window, half_window + 1,
                                       device=device)[None]   # [L, W]
    in_range = (slots >= 0) & (slots < L)
    slots_c = slots.clamp(0, L - 1)
    # Target ATOM indices per anchor residue: [L, W * 5].
    idx_atom = (slots_c[:, :, None] * N_ATOMS
                + torch.arange(N_ATOMS, device=device)[None, None]) \
        .reshape(L, W * N_ATOMS)
    # Per-ATOM gather tables (anchor atom n lives at residue n // 5).
    res_of = torch.arange(Na, device=device) // N_ATOMS      # [Na]
    idx_flat = idx_atom[res_of]                               # [Na, W*5]
    slot_res = slots_c[res_of]                                # [Na, W]
    ok_res = in_range[res_of] & (slot_res != res_of[:, None])  # [Na, W]
    ok_flat = ok_res[:, :, None].expand(Na, W, N_ATOMS) \
        .reshape(Na, W * N_ATOMS)                             # [Na, W*5]

    def _gather(x):
        return x.index_select(1, idx_flat.reshape(-1)) \
            .view(B, Na, W * N_ATOMS, 3)

    D_hat = (pred_flat[:, :, None, :] - _gather(pred_flat)).norm(dim=-1)
    with torch.no_grad():
        D_true = (true_flat[:, :, None, :] - _gather(true_flat)).norm(dim=-1)
    # Target validity GATHERED by the window indices (not broadcast over
    # all atoms): [B, Na, W * 5].
    tgt_valid = valid_atoms.index_select(1, idx_flat.reshape(-1)) \
        .view(B, Na, W * N_ATOMS)
    pair_valid = ok_flat[None] * valid_atoms[:, :, None] * tgt_valid \
        * (D_true < cutoff).float()
    delta = (D_hat - D_true).abs()
    score = torch.zeros_like(delta)
    for c in thresholds:
        score = score + torch.sigmoid(c - delta)
    score = score / len(thresholds)
    return 1.0 - masked_mean(score, pair_valid, dim=(1, 2))


# ---------------------------------------------------------------------------
# Training forward + losses
# ---------------------------------------------------------------------------
def training_step_bb5(model, batch: Dict[str, torch.Tensor],
                      coords_bb5: torch.Tensor, segment_ids: torch.Tensor,
                      cfg, generator: Optional[torch.Generator] = None,
                      ) -> Dict[str, torch.Tensor]:
    """One multi-copy 5-atom flow-matching step -> loss dict (fp32)."""
    fl = cfg.flow
    device = batch["x_t"].device
    B_c = int(cfg.training.num_copies)
    valid = batch["valid"]                                    # [B, L]
    t = batch["t"]
    B, L, A, _ = batch["x_t"].shape
    Na = L * N_ATOMS
    seg_exp = (segment_ids.repeat_interleave(B_c, dim=0)
               if segment_ids is not None else None)
    valid_atoms = valid_atoms_from_res(valid)                # [B, Na]

    use_amp = device.type == "cuda" and cfg.training.amp
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=use_amp):
        out = model(batch["esm_tokens"], batch["x_t"], t, valid,
                    segment_ids=seg_exp)
    v_pred = out["velocity"]

    with torch.autocast(device_type=device.type, enabled=False):
        v_flat = v_pred.float().reshape(B, Na, 3)
        x_t_flat = batch["x_t"].reshape(B, Na, 3)
        x1_flat = batch["x1"].reshape(B, Na, 3)
        eps_flat = batch["eps"].reshape(B, Na, 3)
        t_expand = t[:, None, None]
        x1_hat = x_t_flat + (1.0 - t_expand) * v_flat

        # Appendix C.2 proper-rotation rigid alignment over ALL valid
        # atoms (never excuses a mirror flip: det R = +1).
        if fl.use_rigid_align:
            with torch.no_grad():
                x1_aligned = kabsch_align_proper(x1_flat,
                                                 x1_hat.detach(),
                                                 valid_atoms)
            v_target = x1_aligned - eps_flat
        else:
            v_target = batch["v_target"].reshape(B, Na, 3)
        l_vel = velocity_mse_loss(v_flat, v_target, valid_atoms)

        # Smooth-LDDT on the 1-step clean estimate (Angstrom).
        # pred_ang: normalized -> A (x coord_scale); true_ang: the raw
        # coords are ALREADY in A -- no scaling (a x10 here inflated
        # every true distance past the 15 A cutoff, emptying the pair
        # mask and pinning loss_lddt at 1.0 with zero gradient).
        pred_ang = x1_hat * cfg.data.coord_scale
        true_ang = coords_bb5.float().repeat_interleave(B_c, dim=0) \
            .reshape(B, Na, 3)
        if fl.bb5_lddt_mode == "full":
            l_lddt = smooth_lddt_loss(pred_ang, true_ang, valid_atoms,
                                       cutoff=fl.lddt_cutoff,
                                       thresholds=tuple(fl.lddt_thresholds))
        else:
            l_ca = smooth_lddt_loss(
                pred_ang.view(B, L, N_ATOMS, 3)[:, :, CA_IDX],
                true_ang.view(B, L, N_ATOMS, 3)[:, :, CA_IDX],
                valid, cutoff=fl.lddt_cutoff,
                thresholds=tuple(fl.lddt_thresholds))
            l_band = banded_atom_lddt(pred_ang, true_ang, valid_atoms, L,
                                       cutoff=fl.lddt_cutoff,
                                       thresholds=tuple(fl.lddt_thresholds))
            l_lddt = l_ca + l_band
        alpha = alpha_t_weight(t, fl.lddt_schedule)

        # Multi-scale signed chirality on the CA trace.
        l_chiral = None
        if fl.lambda_chiral > 0.0:
            ca_hat = x1_hat.view(B, L, N_ATOMS, 3)[:, :, CA_IDX]
            ca_true = x1_flat.view(B, L, N_ATOMS, 3)[:, :, CA_IDX]
            l_chiral = chirality_loss(ca_hat, ca_true, valid, seg_exp)

        total = l_vel + fl.lambda_lddt * alpha * l_lddt
        if l_chiral is not None:
            chiral_w = chiral_t_weight(t, fl.chiral_schedule)
            total = total + fl.lambda_chiral * chiral_w * l_chiral

        loss_dict = {
            "loss": total.mean(),
            "loss_vel": l_vel.mean().detach(),
            "loss_lddt": l_lddt.mean().detach(),
            "t_mean": t.mean().detach(),
        }
        if l_chiral is not None:
            loss_dict["loss_chiral"] = l_chiral.mean().detach()
    return loss_dict


# ---------------------------------------------------------------------------
# Euler-Maruyama Langevin SDE / ODE sampler (atom-level)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_bb5(model, esm_tokens: torch.Tensor, valid_res: torch.Tensor,
               cfg, num_samples: int = 1, sampler: Optional[str] = None,
               tau: Optional[float] = None, steps: Optional[int] = None,
               eta: Optional[float] = None,
               generator: Optional[torch.Generator] = None,
               segment_ids: Optional[torch.Tensor] = None):
    """Batched K-sample generation -> [B_p, K, L, 5, 3] Angstrom coords.

    The exact Phase-8 stabilized SDE (2-decade log grid + deterministic
    landing, stability-capped Langevin coefficients, CoM re-centering
    over ALL valid atoms after every step).
    """
    fl = cfg.flow
    device = esm_tokens.device
    sampler = sampler or fl.sampler
    tau = fl.tau if tau is None else float(tau)
    eta = fl.sde_eta if eta is None else float(eta)
    K_steps = int(steps if steps is not None else fl.sample_steps)

    B_p, L, d = esm_tokens.shape
    K = int(num_samples)
    B = B_p * K
    tokens = esm_tokens.repeat_interleave(K, dim=0)
    valid = valid_res.float().repeat_interleave(K, dim=0)     # [B, L]
    valid_atoms = valid_atoms_from_res(valid)                # [B, Na]
    seg_exp = (segment_ids.repeat_interleave(K, dim=0)
               if segment_ids is not None else None)
    Na = L * N_ATOMS

    with torch.autocast(device_type=device.type, enabled=False):
        x = torch.randn(B, Na, 3, device=device, generator=generator)
        x = zero_com(x, valid_atoms)
        grid = sampler_grid(K_steps, fl.time_grid, fl.t_eps, device=device)
        use_amp = device.type == "cuda" and cfg.training.amp
        for k in range(K_steps):
            t_val = float(grid[k])
            t = torch.full((B,), t_val, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=use_amp):
                out = model(tokens, x.view(B, L, N_ATOMS, 3), t, valid,
                            segment_ids=seg_exp)
            v = out["velocity"].float().reshape(B, Na, 3)
            dt = float(grid[k + 1] - grid[k])
            final = (k == K_steps - 1)
            if sampler == "ode" or final or t_val >= 0.99:
                x = x + dt * v
            else:
                c_eff, w_eff = stable_sde_coeffs(
                    t_val, dt, eta, fl.sde_w_scale)
                drift = sde_drift(x, v, t, c_eff)
                noise_std = math.sqrt(tau * w_eff * dt)
                xi = torch.randn(B, Na, 3, device=device,
                                 generator=generator)
                xi = zero_com(xi, valid_atoms)
                x = x + dt * drift + noise_std * xi
            x = zero_com(x, valid_atoms)

        coords = x.view(B, L, N_ATOMS, 3) * cfg.data.coord_scale
    return coords.reshape(B_p, K, L, N_ATOMS, 3)
