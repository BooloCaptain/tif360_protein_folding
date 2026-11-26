"""SimpleFold flow matching: multi-copy SO(3) batching, losses, SDE/ODE sampler.

Training coupling (per step):
  * ``B_p`` unique proteins are drawn; the frozen ESM-2 projection is
    computed ONCE on ``[B_p, L, d]`` and expanded to ``[B_p * B_c, L, d]``.
  * Each of the ``B_c`` copies of a protein draws an INDEPENDENT uniform
    proper rotation R in SO(3) (det = +1) applied to x_1, an independent
    zero-CoM isotropic Gaussian eps ~ N(0, I), and an independent
    timestep t.
  * ``flow.use_kabsch_ot`` (default False) is an ablation flag ONLY:
    the independent eps perpendicular to x_1 is required for Tweedie's
    exact score identity s_t(x_t) = (t v_t - x_t) / (1 - t) used by the
    Langevin SDE sampler.

Losses (fp32 islands outside bf16 autocast):
  1. Unweighted masked velocity MSE: ||v_theta - (x_1 - eps)||^2.
  2. Smooth-LDDT on the 1-step Euler clean estimate
     x1_hat = x_t + (1 - t) v_theta (Angstrom: coord_scale * x1_hat),
     weighted by lambda_lddt * alpha(t) with alpha = 1 + 8 relu(t - 0.5)
     (simplefold_finetune) | 1.0 (constant) | t^2 (t_squared).
  3. Optional t^2-gated local geometry guard (bond 3.80 A + clash 3.5 A)
     on coord_scale * x1_hat.
  4. Optional pLDDT cross-entropy on 50-bin per-residue lDDT-Ca of the
     DETACHED 1-step clean estimate (gradients never reach the trunk).

Sampler (Euler-Maruyama on the SimpleFold Langevin SDE, Appendices
C.3 + E.5) -- Phase-8 stability fix:
  * 2-decade ACTIVE log grid + 1 landing step: S - 1 geometric steps
    span u = 1 - t from (1 - t_eps) down to u_min = 0.01 (t = 0.99) --
    every step where w(t) > 0 -- followed by ONE deterministic
    landing step from t = 0.99 to 1.0 (= the clean estimate
    x_t + (1 - t) v). The Phase-<=7 4-decade grid (u down to 1e-4)
    wasted half of all steps inside [0.99, 1.0] where w = 0 and
    doubled the step-0 size (dt_0 0.045 -> 0.023 at S = 200).
  * ODE mode:  x_{t+dt} = x_t + dt * v_theta.
  * SDE mode (Fokker-Planck-preserving, stability-capped): raw
    diffusion w_raw = sde_w_scale * (1 - t)/(t + eta) (Appendix E.5),
    raw score-drift rate c_raw = w_raw / (2(1 - t)) =
    sde_w_scale / (2(t + eta)), stability cap c_eff = min(c_raw,
    0.5/dt), matching diffusion w_eff = 2(1 - t) c_eff:
        x_{t+dt} = x_t + dt (v + c_eff (t v - x_t))
                   + sqrt(tau * w_eff * dt) * xi,
    xi zero-CoM over valid residues. Because 1 - dt * c_eff >= 0.5 > 0
    strictly at EVERY step (the Phase-7 S=200 collapse had
    1 - dt_0/(t_0 + eta) = -3.45: explicit Euler sign-flipped x_t) and
    the identical w_eff appears in drift and noise, the marginal
    Fokker-Planck identity is preserved. c_eff = w_eff = 0
    (deterministic Euler, no noise) for t >= 0.99 and on the final
    step; x is re-centered to zero CoM after EVERY step.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .models.simplefold_dit import (
    CHIRAL_STRIDES, MiniSimpleFoldDiT, stride_chirality,
)


# ---------------------------------------------------------------------------
# SO(3) / centering utilities
# ---------------------------------------------------------------------------
def random_proper_rotation(B: int, device,
                           generator: Optional[torch.Generator] = None,
                           dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Uniform-ish random R in SO(3) (det = +1) via QR of a Gaussian matrix.

    Branchless det fix (a Python `if flip.any()` would sync the host every
    training step).
    """
    g = torch.randn(B, 3, 3, device=device, dtype=dtype, generator=generator)
    q, r = torch.linalg.qr(g)
    d = torch.diagonal(r, dim1=-2, dim2=-1).sign()
    q = q * d[:, None, :]
    det = torch.linalg.det(q)
    sign = torch.where(det < 0, -1.0, 1.0).to(q.dtype)
    q = torch.cat([q[..., :1] * sign[:, None, None], q[..., 1:]], dim=-1)
    return q


def apply_rotation(x: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """x: [B, L, 3] row vectors; R: [B, 3, 3] -> x @ R^T."""
    return torch.einsum("bij,blj->bli", R, x)


def zero_com(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Center x over valid residues; invalid rows -> 0."""
    denom = valid.sum(dim=1).clamp(min=1.0)
    mean = (x * valid[..., None]).sum(1) / denom[:, None]
    return (x - mean[:, None, :]) * valid[..., None]


def kabsch_proper_rotation(P: torch.Tensor, Q: torch.Tensor,
                           mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Batched proper-rotation Kabsch (ablation path: use_kabsch_ot)."""
    P, Q = P.float(), Q.float()
    B = P.shape[0]
    if mask is None:
        mask = P.new_ones(P.shape[:2])
    mask = mask.float()
    denom = mask.sum(dim=1).clamp(min=1.0)
    p_mean = (P * mask[..., None]).sum(1) / denom[:, None]
    q_mean = (Q * mask[..., None]).sum(1) / denom[:, None]
    Pc = (P - p_mean[:, None, :]) * mask[..., None]
    Qc = (Q - q_mean[:, None, :]) * mask[..., None]
    H = torch.einsum("bli,blj->bij", Pc, Qc)
    U, S, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-1, -2)
    det = torch.linalg.det(V @ U.transpose(-1, -2))
    sign = torch.where(det < 0, -1.0, 1.0).to(V.dtype)
    V = torch.cat([V[..., :-1], V[..., -1:] * sign[:, None, None]], dim=-1)
    R = V @ U.transpose(-1, -2)
    n_valid = mask.sum(dim=1)
    degenerate = n_valid < 3
    eye = torch.eye(3, device=P.device, dtype=P.dtype).expand(B, 3, 3)
    return torch.where(degenerate[:, None, None], eye, R)


@torch.no_grad()
def kabsch_align_proper(src: torch.Tensor, dst: torch.Tensor,
                        mask: Optional[torch.Tensor] = None,
                        ) -> torch.Tensor:
    """SimpleFold Appendix C.2 proper-rotation rigid alignment.

    Rotates ``src`` into the frame of ``dst`` with the BEST PROPER
    rotation (det R = +1) over masked atoms, fp32, no gradient:

      1. Center src / dst to zero CoM over ``mask``.
      2. H = src_c^T dst_c; SVD H = U S V^T; d = sign(det(V U^T))
         (+1 if 0); R = V diag(1, 1, d) U^T.
      3. Return x_aligned = src_c @ R^T, masked to 0 on invalid rows.

    Reflection refusal: d only flips the LAST column of V, so a mirror
    target (dst = -src) is NEVER aligned away -- the optimal proper
    rotation leaves a large residual RMSD (the whole point: rigid
    alignment must not excuse handedness errors).

    Works for any [B, N, 3] atom layout (C-alpha [B, L, 3] or 5-atom
    backbone [B, 5*L, 3]).
    """
    src = src.float()
    dst = dst.float()
    B, N, _ = src.shape
    if mask is None:
        mask = src.new_ones(B, N)
    mask = mask.float()
    denom = mask.sum(dim=1).clamp(min=1.0)
    src_mean = (src * mask[..., None]).sum(1) / denom[:, None]
    src_c = (src - src_mean[:, None, :]) * mask[..., None]
    R = kabsch_proper_rotation(src, dst, mask=mask)
    aligned = torch.einsum("bnj,bij->bni", src_c, R)      # src_c @ R^T
    return aligned * mask[..., None]


# ---------------------------------------------------------------------------
# Timestep sampling
# ---------------------------------------------------------------------------
def sample_timesteps(B: int, device, cfg, generator: Optional[torch.Generator] = None,
                     ) -> torch.Tensor:
    """SimpleFold-aligned schedule, clamped to [t_eps, 1 - t_eps].

    logit_normal: t = unif_mix * U(0,1)
                 + (1 - unif_mix) * sigmoid(Normal(mu, sigma)).
    beta:        t = unif_mix * U(0,1) + (1 - unif_mix) * Beta(a, b).
    """
    fl = cfg.flow
    if generator is not None:
        u = torch.rand(B, device=device, generator=generator)
        if fl.t_dist == "logit_normal":
            z = torch.randn(B, generator=generator)
            core = torch.sigmoid(fl.t_logit_mu + fl.t_logit_sigma * z).to(device)
        else:
            core = torch.distributions.Beta(fl.t_beta_a, fl.t_beta_b).sample(
                torch.Size([B])).to(device)
    else:
        u = torch.rand(B, device=device)
        if fl.t_dist == "logit_normal":
            z = torch.randn(B, device=device)
            core = torch.sigmoid(fl.t_logit_mu + fl.t_logit_sigma * z)
        else:
            x = torch._standard_gamma(
                torch.full((B,), float(fl.t_beta_a), device=device))
            y = torch._standard_gamma(
                torch.full((B,), float(fl.t_beta_b), device=device))
            core = x / (x + y)
    t = fl.t_unif_mix * u + (1.0 - fl.t_unif_mix) * core
    return t.clamp(fl.t_eps, 1.0 - fl.t_eps).float()


def ode_grid(K: int, power: float = 1.5, device=None) -> torch.Tensor:
    """Power grid t_k = 1 - (1 - k/K)^power, k = 0..K (denser near 1)."""
    k = torch.arange(K + 1, device=device, dtype=torch.float64)
    t = 1.0 - (1.0 - k / K) ** power
    return t.float()


def sampler_grid(K: int, mode: str = "log", t_eps: float = 1e-4,
                power: float = 1.5, device=None) -> torch.Tensor:
    """Sampler time grid, k = 0..K (ascending, t_K = 1).

    log (Phase-8 stable, 2-decade ACTIVE grid + 1 landing step): S - 1
    geometric steps span the ACTIVE interval u = 1 - t from (1 - t_eps)
    down to u_min = 0.01 (t = 0.99) -- every step where w(t) > 0 --
    followed by ONE final deterministic landing step from t = 0.99 to
    t = 1.0 (the last Euler update x + (1 - t) v is exactly the clean
    estimate). t_0 = t_eps (never exactly 0: the score is singular
    there). The Phase-<=7 4-decade grid (u down to t_eps = 1e-4)
    placed t = 0.99 at k = S/2, wasting half of all steps inside
    [0.99, 1.0] where w = 0 and doubling the step-0 size
    (dt_0 = 0.045 -> 0.023 at S = 200).
    power: legacy t_k = 1 - (1 - k/K)^power grid (t_0 = 0).
    """
    if mode == "power":
        return ode_grid(K, power, device)
    u_min = 0.01                                   # t = 0.99 landing edge
    k = torch.arange(K, device=device, dtype=torch.float64)   # 0..K-1
    u = (1.0 - t_eps) * (u_min / (1.0 - t_eps)) ** (
        k / max(K - 1, 1))                         # geometric in u
    t = 1.0 - u                                    # t[K-1] = 0.99 exactly
    t = torch.cat([t, torch.ones(1, dtype=t.dtype, device=t.device)])
    return t.float()


# ---------------------------------------------------------------------------
# Masked statistics & losses
# ---------------------------------------------------------------------------
def masked_mean(values: torch.Tensor, mask: torch.Tensor,
                dim: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
    if dim is None:
        total = (values * mask).sum()
        count = mask.sum()
        return total / count.clamp(min=1.0)
    summed = (values * mask).sum(dim=dim)
    count = mask.sum(dim=dim)
    return summed / count.clamp(min=1.0)


def pairwise_distances(x: torch.Tensor) -> torch.Tensor:
    return torch.cdist(x.float(), x.float())


def velocity_mse_loss(v_pred: torch.Tensor, v_target: torch.Tensor,
                      valid: torch.Tensor) -> torch.Tensor:
    """Unweighted masked velocity MSE (SimpleFold primary loss), per-copy [B]."""
    sq = ((v_pred.float() - v_target.float()) ** 2).sum(-1)   # [B, L]
    return masked_mean(sq, valid, dim=1)


def smooth_lddt_loss(pred_coords: torch.Tensor, true_coords: torch.Tensor,
                     valid: torch.Tensor, cutoff: float = 15.0,
                     thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
                     ) -> torch.Tensor:
    """Per-element smooth-LDDT loss [B]; 1 - mean sigmoid score over valid pairs."""
    D_hat = pairwise_distances(pred_coords)
    D_true = pairwise_distances(true_coords)
    L = pred_coords.shape[1]
    eye = torch.eye(L, device=pred_coords.device, dtype=torch.bool)
    pair_valid = (valid[:, :, None] * valid[:, None, :]) * (~eye)[None]
    pair_valid = pair_valid * (D_true < cutoff).float()
    delta = (D_hat - D_true).abs()
    score = torch.zeros_like(delta)
    for c in thresholds:
        score = score + torch.sigmoid(c - delta)
    score = score / len(thresholds)
    return 1.0 - masked_mean(score, pair_valid, dim=(1, 2))


def bond_and_clash_loss(pred_coords: torch.Tensor, valid: torch.Tensor,
                        segment_ids: Optional[torch.Tensor],
                        bond_target: float = 3.80,
                        clash_threshold: float = 3.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-element [B] sequential-bond MSE + steric clash penalty."""
    D = pairwise_distances(pred_coords)
    L = pred_coords.shape[1]
    device = pred_coords.device
    i = torch.arange(L, device=device)
    seq_sep = (i[None, :] - i[:, None]).abs()
    both_valid = (valid[:, :, None] * valid[:, None, :]) > 0
    if segment_ids is not None:
        same_seg = (segment_ids[:, :, None] == segment_ids[:, None, :])
    else:
        same_seg = torch.ones_like(both_valid)
    bond_mask = (both_valid & same_seg & (seq_sep == 1)).float()
    bond_err = ((D - bond_target) ** 2) * bond_mask
    bond = bond_err.sum(dim=(1, 2)) / bond_mask.sum(dim=(1, 2)).clamp(min=1.0)
    clash_mask = (both_valid & (seq_sep > 2)).float()
    clash_pen = (F.relu(clash_threshold - D) ** 2) * clash_mask
    clash = clash_pen.sum(dim=(1, 2)) / clash_mask.sum(dim=(1, 2)).clamp(min=1.0)
    return bond, clash


def alpha_t_weight(t: torch.Tensor, mode: str) -> torch.Tensor:
    """LDDT-loss time weighting alpha(t) (flow.lddt_schedule)."""
    t = t.float()
    if mode == "constant":
        return torch.ones_like(t)
    if mode == "t_squared":
        return t ** 2
    # simplefold_finetune: 1 + 8 relu(t - 0.5)
    return 1.0 + 8.0 * F.relu(t - 0.5)


def per_residue_lddt(pred_coords: torch.Tensor, true_coords: torch.Tensor,
                     valid: torch.Tensor, cutoff: float = 15.0,
                     thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
                     ) -> torch.Tensor:
    """Per-residue lDDT-Ca score [B, L] in [0, 1] (0 where no neighbors)."""
    D_hat = pairwise_distances(pred_coords)
    D_true = pairwise_distances(true_coords)
    L = pred_coords.shape[1]
    eye = torch.eye(L, device=pred_coords.device, dtype=torch.bool)
    pair_valid = (valid[:, :, None] * valid[:, None, :]) * (~eye)[None]
    pair_valid = pair_valid * (D_true < cutoff).float()
    delta = (D_hat - D_true).abs()
    score = torch.zeros_like(delta)
    for c in thresholds:
        score = score + torch.sigmoid(c - delta)
    score = score / len(thresholds)                          # [B, L, L]
    per_res = masked_mean(score, pair_valid, dim=2)          # [B, L]
    return per_res * valid


def signed_chirality(coords: torch.Tensor, valid: torch.Tensor,
                     segment_ids: Optional[torch.Tensor]) \
        -> Tuple[torch.Tensor, torch.Tensor]:
    """Signed normalized triple product c_i over sequential bond vectors.

    coords [B, L, 3] (any consistent unit -- scale-invariant); valid [B, L];
    segment_ids [B, L] (None -> all one segment). Returns
    (c [B, L-3], tuple_mask [B, L-3]) where
        c_i = (u_i x u_{i+1}) . u_{i+2} in [-1, 1],
        u_j = (x_{j+1} - x_j) / (||x_{j+1} - x_j|| + 1e-6),
    masked to 0 unless residues i..i+3 are ALL valid AND inside the same
    unbroken segment. Strictly odd under reflection (c_i(-X) = -c_i(X)):
    the mirror-image discriminator. O(L), singularity-free.
    """
    B, L, _ = coords.shape
    if segment_ids is None:
        segment_ids = torch.zeros(B, L, dtype=torch.long,
                                  device=coords.device)
    u = coords[:, 1:] - coords[:, :-1]                     # [B, L-1, 3]
    u = u / (u.norm(dim=-1, keepdim=True) + 1e-6)
    cross = torch.cross(u[:, :-1], u[:, 1:], dim=-1)       # u_i x u_{i+1}
    c = (cross[:, :-1] * u[:, 2:]).sum(-1)                 # [B, L-3]
    m4 = (valid[:, :-3] * valid[:, 1:-2] * valid[:, 2:-1]
          * valid[:, 3:])                                  # [B, L-3]
    same_seg = (segment_ids[:, :-3] == segment_ids[:, 3:]).float()
    return c, m4 * same_seg


def chirality_loss(pred_coords: torch.Tensor, true_coords: torch.Tensor,
                   valid: torch.Tensor,
                   segment_ids: Optional[torch.Tensor],
                   strides: tuple = CHIRAL_STRIDES) -> torch.Tensor:
    """Per-element [B] masked MSE between MULTI-SCALE signed triple
    products, averaged across strides k in {1, 2, 4}.

    k = 1 supervises local helix handedness; k = 2, 4 add supersecondary
    twist across up to 12 residues. Supervises the HANDEDNESS of the
    1-step clean estimate against the (properly rotated --
    chirality-preserving) ground truth. Both velocity MSE and
    smooth-LDDT are O(3)-reflection-invariant, so without this term the
    model flips handedness ~50/50.
    """
    losses = []
    for k in strides:
        c_pred, mask = stride_chirality(pred_coords, valid, segment_ids, k)
        with torch.no_grad():
            c_true, _ = stride_chirality(true_coords, valid, segment_ids, k)
        losses.append(masked_mean((c_pred - c_true) ** 2, mask, dim=1))
    return torch.stack(losses, dim=0).mean(dim=0)


def chiral_t_weight(t: torch.Tensor, mode: str) -> torch.Tensor:
    """Time gating of the chirality loss (flow.chiral_schedule).

    t (default): full gradient pressure through the t in [0.1, 0.5]
    symmetry-breaking window -- the t^2 gate starved early-t chirality
    gradients and left handedness a per-trajectory coin flip.
    constant | t_squared (legacy Phase-5 gate).
    """
    t = t.float()
    if mode == "constant":
        return torch.ones_like(t)
    if mode == "t_squared":
        return t ** 2
    return t


def plddt_bins(per_res: torch.Tensor, n_bins: int) -> torch.Tensor:
    """lDDT in [0, 1] -> bin indices [0, n_bins)."""
    return (per_res * n_bins).long().clamp(0, n_bins - 1)


def plddt_ce_loss(plddt_logits: torch.Tensor, pred_ang: torch.Tensor,
                   true_ang: torch.Tensor, valid: torch.Tensor, t: torch.Tensor,
                   cfg) -> torch.Tensor:
    """50-bin CE on per-residue lDDT-Ca of the DETACHED clean estimate.

    Non-detached (caller decides); gradients flow ONLY into the pLDDT head
    because the logits are computed from ``trunk_latents.detach()`` and
    ``pred_ang`` is built from the detached velocity.
    """
    fl = cfg.flow
    per_res = per_residue_lddt(pred_ang, true_ang, valid,
                               cutoff=fl.lddt_cutoff,
                               thresholds=tuple(fl.lddt_thresholds))
    target_bins = plddt_bins(per_res, cfg.model.plddt_bins)
    if fl.plddt_weight_mode == "high_t":
        gate = (t >= 0.5).float()
    else:
        gate = t ** 2
    ce = F.cross_entropy(
        plddt_logits.float().reshape(-1, cfg.model.plddt_bins),
        target_bins.reshape(-1), reduction="none").reshape_as(target_bins)
    return masked_mean(ce * gate[:, None], valid, dim=1)


# ---------------------------------------------------------------------------
# Multi-copy SO(3) training batch construction
# ---------------------------------------------------------------------------
def build_multicopy_batch(model: MiniSimpleFoldDiT, coords: torch.Tensor,
                          valid: torch.Tensor, esm_emb: torch.Tensor,
                          cfg, generator: Optional[torch.Generator] = None,
                          restype: Optional[torch.Tensor] = None,
                          apc: Optional[torch.Tensor] = None,
                          residue_index: Optional[torch.Tensor] = None,
                          ) -> Dict[str, torch.Tensor]:
    """Expand B_p proteins into B_p * B_c independent flow copies.

    coords: [B_p, L, 3] fp32 Angstrom (zeroed at invalid residues);
    valid: [B_p, L]; esm_emb: [B_p, L, esm_dim] (bf16 bits or float);
    restype: [B_p, L] long (model.use_restype); apc: [B_p, L, L]
    probabilities (model.use_apc_contacts); residue_index: [B_p, L] long
    TRUE sequence positions (spatial crops).

    Returns dict with x1, eps, t, x_t, v_target, esm_tokens,
    static_bias, residue_index -- all [B_p * B_c, ...]. Static ESM
    tokens AND the static sequence/APC pair bias are computed ONCE on
    [B_p] and repeat-expanded (bit-identical across copies by
    construction; the pair bias never re-runs per copy or per SDE
    step).
    """
    fl = cfg.flow
    device = coords.device
    B_p, L, _ = coords.shape
    B_c = int(cfg.training.num_copies)
    B = B_p * B_c

    with torch.autocast(device_type=device.type, enabled=False):
        # Zero-center valid coords, scale to normalized space.
        x1 = zero_com(torch.nan_to_num(coords.float(), nan=0.0,
                                       posinf=0.0, neginf=0.0), valid)
        x1 = x1 / cfg.data.coord_scale

        # Static ESM projection (+ restype one-hot): once per unique
        # protein, then expand.
        esm_tokens = model.project_esm(esm_emb, restype=restype,
                                       valid=valid)          # [B_p, L, d]
        # Static sequence/APC pair bias: ONCE per unique protein
        # [B_p, H, L, L] BEFORE B_c expansion (Phase-9 A_seqpair/B_apc).
        # Static sequence/APC pair bias: ONCE per unique protein
        # [B_p, H, L, L] BEFORE B_c expansion (Phase-9 A_seqpair/B_apc).
        compute_bias = getattr(model, "compute_static_pair_bias", None)
        static_bias = (compute_bias(esm_tokens, valid, apc)
                       if compute_bias is not None else None)
        esm_tokens = esm_tokens.repeat_interleave(B_c, dim=0)  # [B, L, d]
        if static_bias is not None:
            static_bias = static_bias.repeat_interleave(B_c, dim=0)
        valid = valid.float()
        valid_exp = valid.repeat_interleave(B_c, dim=0)
        ridx_exp = (residue_index.repeat_interleave(B_c, dim=0)
                    if residue_index is not None else None)
        # Expand x1 to copies BEFORE the per-copy rotation.
        x1 = x1.repeat_interleave(B_c, dim=0)                # [B, L, 3]

        # Independent proper rotation per COPY (not per protein).
        R = random_proper_rotation(B, device, generator=generator)
        x1 = apply_rotation(x1, R) * valid_exp[..., None]

        # Independent zero-CoM Gaussian per copy.
        eps = torch.randn(B, L, 3, device=device, generator=generator)
        eps = zero_com(eps, valid_exp)

        if fl.use_kabsch_ot:      # ablation only (breaks exact score ID)
            Rk = kabsch_proper_rotation(eps, x1, mask=valid_exp)
            eps = apply_rotation(eps, Rk) * valid_exp[..., None]

        t = sample_timesteps(B, device, cfg, generator=generator)
        t_expand = t[:, None, None]
        x_t = t_expand * x1 + (1.0 - t_expand) * eps
        v_target = x1 - eps

    return {"x1": x1, "eps": eps, "t": t, "x_t": x_t,
            "v_target": v_target, "esm_tokens": esm_tokens,
            "valid": valid_exp, "static_bias": static_bias,
            "residue_index": ridx_exp}


# ---------------------------------------------------------------------------
# Training forward + losses
# ---------------------------------------------------------------------------
def training_step(model: MiniSimpleFoldDiT, batch: Dict[str, torch.Tensor],
                  coords_ang: torch.Tensor, segment_ids: torch.Tensor,
                  cfg, generator: Optional[torch.Generator] = None,
                  ) -> Dict[str, torch.Tensor]:
    """One multi-copy flow-matching step -> loss dict (fp32 losses).

    ``batch`` comes from build_multicopy_batch; ``coords_ang`` /
    ``segment_ids`` are the UNEXPANDED [B_p, ...] tensors (repeat-expanded
    internally for the auxiliary losses).
    """
    fl = cfg.flow
    device = batch["x_t"].device
    B_c = int(cfg.training.num_copies)
    valid = batch["valid"]
    t = batch["t"]
    # Unbroken-segment ids, expanded to flow copies (SO(3)-chiral
    # feature masks only; None -> single-segment assumption).
    seg_exp = (segment_ids.repeat_interleave(B_c, dim=0)
               if segment_ids is not None else None)

    # Optional SO(3)-equivariant self-conditioning (Phase-9
    # A_selfcond; default off). With probability self_cond_prob, run a
    # torch.no_grad() first pass with has_prev = 0, form the detached
    # zero-CoM masked clean estimate x1_prev = x_t + (1 - t) v, and
    # pass it with has_prev = 1 into the grad-enabled second pass.
    # FIXED shapes are always passed when use_self_cond (zeros +
    # has_prev = 0 on the skipped steps) so torch.compile never sees
    # a graph break.
    x1_prev = None
    has_prev = None
    if fl.self_cond_prob > 0.0 and model.training:
        B = valid.shape[0]
        coin = (torch.rand((), device=device, generator=generator)
                if generator is not None else torch.rand(()))
        model_self_cond = bool(getattr(model, "use_self_cond", False))
        use_prev = model_self_cond and float(coin) < fl.self_cond_prob
        if model_self_cond:
            if use_prev:
                with torch.no_grad():
                    out_prev = model(batch["esm_tokens"],
                                     batch["x_t"].detach(), t, valid,
                                     x1_prev=torch.zeros_like(batch["x_t"]),
                                     has_prev=valid.new_zeros(B, 1, 1),
                                     segment_ids=seg_exp,
                                     static_bias=batch.get("static_bias"),
                                     residue_index=batch.get("residue_index"))
                v_prev = out_prev["velocity"].detach()
                x1_prev = zero_com(batch["x_t"].detach()
                                   + (1.0 - t[:, None, None]) * v_prev,
                                   valid)
                has_prev = valid.new_ones(B, 1, 1)
            else:
                x1_prev = torch.zeros_like(batch["x_t"])
                has_prev = valid.new_zeros(B, 1, 1)
        elif float(coin) < fl.self_cond_prob:
            # Legacy non-SO(3) Fourier self-conditioning path.
            with torch.no_grad():
                out_prev = model(batch["esm_tokens"], batch["x_t"].detach(),
                                 t, valid, segment_ids=seg_exp)
            v_prev = out_prev["velocity"].detach()
            x1_prev = (batch["x_t"].detach()
                       + (1.0 - t[:, None, None]) * v_prev)

    use_amp = device.type == "cuda" and cfg.training.amp
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=use_amp):
        out = model(batch["esm_tokens"], batch["x_t"], t, valid,
                    x1_prev=x1_prev, has_prev=has_prev,
                    segment_ids=seg_exp,
                    static_bias=batch.get("static_bias"),
                    residue_index=batch.get("residue_index"))
    v_pred = out["velocity"]

    # ---------------- fp32 loss island ----------------
    with torch.autocast(device_type=device.type, enabled=False):
        v_pred_f = v_pred.float()
        t_expand = t[:, None, None]
        # 1-step Euler clean estimate; DIFFERENTIABLE for the LDDT / geom
        # losses (SimpleFold's auxiliary losses shape the velocity field),
        # detached only for the pLDDT confidence target.
        x1_hat = batch["x_t"] + (1.0 - t_expand) * v_pred_f
        if fl.use_rigid_align:
            # SimpleFold Appendix C.2 proper-rotation rigid alignment:
            # rotate the ground-truth x_1 into the PREDICTED frame with
            # the best det = +1 rotation before the FM loss. Removes the
            # (Bayes-irreducible for a non-equivariant trunk) global-
            # rotation component of the velocity target. loss_lddt /
            # loss_chiral stay against x_1 -- both are strictly
            # SO(3)-invariant, and the proper-rotation constraint means
            # rigid alignment NEVER excuses a mirror flip.
            with torch.no_grad():
                x1_aligned = kabsch_align_proper(
                    batch["x1"], x1_hat.detach(), valid)
            v_target = x1_aligned - batch["eps"].float()
        else:
            v_target = batch["v_target"]
        l_vel = velocity_mse_loss(v_pred_f, v_target, valid)

        pred_ang = x1_hat * cfg.data.coord_scale
        true_ang = coords_ang.float().repeat_interleave(B_c, dim=0)
        valid_exp = valid

        l_lddt = smooth_lddt_loss(pred_ang, true_ang, valid_exp,
                                   cutoff=fl.lddt_cutoff,
                                   thresholds=tuple(fl.lddt_thresholds))
        alpha = alpha_t_weight(t, fl.lddt_schedule)
        l_bond = l_clash = None
        if fl.lambda_geom > 0.0:
            l_bond, l_clash = bond_and_clash_loss(
                pred_ang, valid_exp, seg_exp,
                bond_target=fl.bond_target, clash_threshold=fl.clash_threshold)

        # Multi-scale signed chirality loss on the 1-step clean estimate
        # (normalized space: c is scale-invariant; proper rotations in
        # build_multicopy_batch preserve signed volumes exactly), gated
        # by flow.chiral_schedule (default t: full pressure through the
        # early-t symmetry-breaking window).
        l_chiral = None
        if fl.lambda_chiral > 0.0:
            l_chiral = chirality_loss(x1_hat, batch["x1"], valid_exp,
                                      seg_exp)

        total = l_vel + fl.lambda_lddt * alpha * l_lddt
        t2 = t ** 2
        if fl.lambda_geom > 0.0:
            total = total + fl.lambda_geom * t2 * (l_bond + l_clash)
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
        if l_bond is not None:
            loss_dict["loss_bond"] = l_bond.mean().detach()
            loss_dict["loss_clash"] = l_clash.mean().detach()

        # pLDDT confidence loss: strictly detached from the trunk (the
        # confidence target uses the DETACHED clean estimate).
        if model.use_plddt_head and "plddt_logits" in out:
            pred_ang_det = pred_ang.detach()
            l_plddt = plddt_ce_loss(out["plddt_logits"], pred_ang_det,
                                    true_ang, valid_exp, t, cfg)
            loss_dict["loss"] = loss_dict["loss"] + \
                fl.lambda_plddt * l_plddt.mean()
            loss_dict["loss_plddt"] = l_plddt.mean().detach()

    return loss_dict


# ---------------------------------------------------------------------------
# Euler-Maruyama Langevin SDE / ODE sampler
# ---------------------------------------------------------------------------
def stable_sde_coeffs(t_val: float, dt: float, eta: float,
                      w_scale: float = 1.0) -> Tuple[float, float]:
    """Fokker-Planck-preserving, stability-capped Langevin coefficients.

    Raw diffusion schedule (SimpleFold Appendix E.5 / Tables 13-14):
        w_raw(t) = w_scale * (1 - t) / (t + eta)
    -> raw score-drift rate
        c_raw = w_raw / (2 (1 - t)) = w_scale / (2 (t + eta)).
    Stability cap c_eff = min(c_raw, 0.5 / dt) keeps the explicit-Euler
    contraction factor on x_t
        1 - dt * c_eff >= 0.5 > 0
    strictly at EVERY step (the Phase-7 S=200 tau=0.01 collapse had
    1 - dt_0 / (t_0 + eta) = 1 - 0.0449/0.0101 = -3.45: Euler sign-
    flipped x_t at step 0). The EXACT matching diffusion
        w_eff = 2 (1 - t) c_eff
    appears identically in drift and noise, preserving the marginal
    Fokker-Planck SDE identity. t >= 0.99 -> (0, 0): deterministic
    landing (no score drift, no noise).
    """
    if t_val >= 0.99:
        return 0.0, 0.0
    c_raw = w_scale / (2.0 * (t_val + eta))
    c_eff = min(c_raw, 0.5 / dt)
    return c_eff, 2.0 * (1.0 - t_val) * c_eff


def sde_drift(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor,
              c_eff: float) -> torch.Tensor:
    """(1 - t)-cancelled Langevin drift: v + c_eff * (t v - x_t).

    Algebra: (1/2) w_eff s_t with w_eff = 2 (1 - t) c_eff and
    s_t = (t v - x_t)/(1 - t) -> c_eff (t v - x_t). Never divides by
    (1 - t) (pinned by tests to match the uncanceled form to < 1e-5).
    """
    t_expand = t[:, None, None]
    return v + c_eff * (t_expand * v - x_t)


@torch.no_grad()
def sample(model: MiniSimpleFoldDiT, esm_tokens: torch.Tensor,
           valid: torch.Tensor, cfg, num_samples: int = 1,
           sampler: Optional[str] = None, tau: Optional[float] = None,
           steps: Optional[int] = None, eta: Optional[float] = None,
           generator: Optional[torch.Generator] = None,
           return_plddt: bool = False,
           segment_ids: Optional[torch.Tensor] = None,
           restype: Optional[torch.Tensor] = None,
           apc: Optional[torch.Tensor] = None,
           residue_index: Optional[torch.Tensor] = None):
    """Batched K-sample generation -> [B, K, L, 3] Angstrom coordinates.

    Static ESM tokens are computed by the caller ONCE per protein; all
    B * K trajectories run in parallel (fast aleatoric/epistemic eval).
    The static sequence/APC pair bias is likewise computed ONCE per
    protein here (BEFORE the K expansion and the sampling loop).
    Padded rows are exactly zero. With ``return_plddt`` (pLDDT head
    enabled), also returns the final-step 50-bin logits
    [B, K, L, bins] for confidence calibration.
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
    valid_exp = valid.float().repeat_interleave(K, dim=0)
    seg_exp = (segment_ids.repeat_interleave(K, dim=0)
               if segment_ids is not None else None)
    ridx_exp = (residue_index.repeat_interleave(K, dim=0)
                if residue_index is not None else None)
    compute_bias = getattr(model, "compute_static_pair_bias", None)
    static_bias = (compute_bias(esm_tokens, valid, apc)
                   if compute_bias is not None else None)
    if static_bias is not None:
        static_bias = static_bias.repeat_interleave(K, dim=0)
    model_self_cond = bool(getattr(model, "use_self_cond", False))

    with torch.autocast(device_type=device.type, enabled=False):
        x = torch.randn(B, L, 3, device=device, generator=generator)
        x = zero_com(x, valid_exp)
        grid = sampler_grid(K_steps, fl.time_grid, fl.t_eps,
                            fl.sample_grid_power, device=device)
        use_amp = device.type == "cuda" and cfg.training.amp
        x1_prev = None
        has_prev = None
        if fl.self_cond_prob > 0.0 and model_self_cond:
            # Fixed shapes at EVERY step (zeros + has_prev = 0 on k = 0)
            # -> zero torch.compile graph breaks.
            x1_prev = torch.zeros_like(x)
            has_prev = valid_exp.new_zeros(B, 1, 1)
        plddt_logits = None
        for k in range(K_steps):
            t_val = float(grid[k])
            t = torch.full((B,), t_val, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                 enabled=use_amp):
                out = model(tokens, x, t, valid_exp, x1_prev=x1_prev,
                            has_prev=has_prev, segment_ids=seg_exp,
                            static_bias=static_bias,
                            residue_index=ridx_exp)
            v = out["velocity"].float()
            dt = float(grid[k + 1] - grid[k])
            final = (k == K_steps - 1)
            if sampler == "ode" or final or t_val >= 0.99:
                # ODE mode; the final SDE step (the deterministic jump
                # x_t + (1 - t) v is EXACTLY the last Euler update, so x
                # after this step IS the clean estimate); and the
                # SimpleFold w(t) = 0 rule for t >= 0.99 -- the Langevin
                # score drift and noise are switched OFF for a clean
                # deterministic landing on the data manifold.
                x = x + dt * v
            else:
                # Stability-capped, Fokker-Planck-preserving Langevin
                # coefficients (Appendix E.5): 1 - dt * c_eff >= 0.5
                # strictly at every step; the identical w_eff in drift
                # and noise preserves the exact marginal SDE identity.
                c_eff, w_eff = stable_sde_coeffs(
                    t_val, dt, eta, fl.sde_w_scale)
                drift = sde_drift(x, v, t, c_eff)
                noise_std = math.sqrt(tau * w_eff * dt)
                xi = torch.randn(B, L, 3, device=device,
                                 generator=generator)
                xi = zero_com(xi, valid_exp)
                x = x + dt * drift + noise_std * xi
            # Re-center to zero CoM over valid residues after EVERY
            # sampler step (SimpleFold C.3); also zeroes padded rows.
            x = zero_com(x, valid_exp)
            if fl.self_cond_prob > 0.0:
                if model_self_cond:
                    # SO(3)-equivariant self-conditioning: feed the
                    # previous step's zero-CoM clean estimate
                    # (has_prev = 1 for k >= 1).
                    x1_prev = zero_com(x + (1.0 - t_val) * v, valid_exp)
                    has_prev = valid_exp.new_ones(B, 1, 1)
                else:
                    x1_prev = (x + (1.0 - t_val) * v).detach()
            if return_plddt and final and model.use_plddt_head:
                plddt_logits = out["plddt_logits"].float()

        coords = x * cfg.data.coord_scale

    if return_plddt:
        return (coords.reshape(B_p, K, L, 3),
                plddt_logits.reshape(B_p, K, L, -1))
    return coords.reshape(B_p, K, L, 3)
