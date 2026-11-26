"""Mini-SimpleFold DiT: residue trunk with AdaLN-Zero, RoPE, SwiGLU.

Architecture (SimpleFold-aligned, C-alpha only):
  * Frozen ESM-2 projection: LayerNorm -> Linear(1280 -> d) -> SiLU ->
    Linear(d -> d), computed ONCE per unique protein before multi-copy
    expansion (see flow.py).
  * 3D Fourier coordinate encoder on noisy x_t: raw coordinates plus
    ``n_freqs`` log-spaced sinusoidal features, projected to d_model,
    masked to 0 on invalid residues. Optional parallel encoder embeds the
    self-conditioning estimate x1_prev.
  * Backbone: d_model=384, n_layers=8, n_heads=12, SwiGLU FFN, RoPE on
    Q/K, AdaLN-Zero (zero-init residual gates + zero-init final velocity
    projection).
  * ``use_pair_bias=False`` (strict SimpleFold): pure 1D
    ``F.scaled_dot_product_attention`` with a key padding mask only -- zero
    O(L^2) pair-bias overhead, maximum SDPA/Flash throughput.
    ``use_pair_bias=True``: a static ``PairBiasEncoder`` computed once per
    forward from noisy pairwise distances (20 Gaussian RBFs over 0..30 A)
    plus a clamped relative-separation embedding -> [B, H, L, L] additive
    attention bias (padded query rows kept finite).
  * Velocity head: final AdaLN (shift/scale from the timestep embedding) +
    zero-initialized Linear(d -> 3).
  * Optional decoupled pLDDT head: 2 lightweight transformer blocks on
    ``trunk_latents.detach()`` predicting 50-bin per-residue lDDT-Ca
    logits -- confidence training NEVER interferes with the flow dynamics.

Padding safety (verified flow_folding conventions): padded key positions
are masked; padded query rows keep a finite attention row (diagonal
allowed) so softmax never sees an all-masked row; the residual stream is
re-zeroed at padded positions after every block.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

EMBED_DIM = 1280          # ESM-2 650M hidden width (default esm_dim)

# 20 standard amino acids (restype one-hot classes 0..19; 20 = UNK).
RESIDUE_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
RESIDUE_TO_INDEX = {c: i for i, c in enumerate(RESIDUE_ALPHABET)}
UNK_INDEX = 20
RESTYPE_DIM = 21


def sequence_to_restype(seq: str) -> torch.Tensor:
    """AA-letter string -> [L] long tensor (UNK for non-standard)."""
    return torch.tensor([RESIDUE_TO_INDEX.get(c, UNK_INDEX)
                          for c in seq], dtype=torch.long)


# ---------------------------------------------------------------------------
# Timestep embedding
# ---------------------------------------------------------------------------
class SinusoidalTimeEmbed(nn.Module):
    """t in [0, 1] -> [B, d] sinusoidal -> MLP.

    DiT convention: the sinusoidal table assumes t on a ~[0, 1000] scale;
    with raw t in [0, 1] every angle would be <= 1 radian and the
    embedding would be nearly CONSTANT in t (measured failure mode: the
    velocity field is strongly t-dependent, and a t-blind AdaLN cannot
    fit it). t is therefore scaled by 1000 before the sinusoid.
    """

    def __init__(self, d_model: int, max_period: float = 10000.0,
                 t_scale: float = 1000.0):
        super().__init__()
        self.d_model = d_model
        self.max_period = max_period
        self.t_scale = t_scale
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float() * self.t_scale
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(1, half))
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.d_model % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def rope_cos_sin(L: int, head_dim: int, base: float, device,
                 dtype=torch.float32, positions: Optional[torch.Tensor] = None):
    """Half-split RoPE tables: (cos, sin) each [L, head_dim/2] -- or
    [B, L, head_dim/2] when per-sample ``positions`` [B, L] are given
    (spatial crops keep TRUE sequence positions after index jumps)."""
    half = head_dim // 2
    inv = base ** (-torch.arange(0, half, device=device,
                                 dtype=torch.float32) / half)
    if positions is None:
        pos = torch.arange(L, device=device, dtype=torch.float32)
        angles = pos[:, None] * inv[None, :]                 # [L, half]
    else:
        pos = positions.float()
        angles = pos[..., None] * inv[None, :]               # [B, L, half]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """x: [B, H, L, head_dim]; half-split rotation."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# ---------------------------------------------------------------------------
# 3D Fourier coordinate encoder
# ---------------------------------------------------------------------------
class FourierCoordEncoder(nn.Module):
    """Raw x + log-spaced sinusoidal features -> Linear -> d_model.

    For each of the 3 coordinate axes: [x, sin(2^k x), cos(2^k x)] for
    k = 0..n_freqs-1 (frequencies 1, 2, 4, ..., 2^(n_freqs-1) -- log-spaced
    over the ~+/-3 A normalized coordinate range). Output is masked to 0
    on invalid residues.
    """

    def __init__(self, d_model: int, n_freqs: int = 16):
        super().__init__()
        self.n_freqs = n_freqs
        in_dim = 3 * (1 + 2 * n_freqs)
        self.proj = nn.Linear(in_dim, d_model)
        # Static log-spaced frequency table (buffer: moves with .to()).
        freqs = 2.0 ** torch.arange(n_freqs, dtype=torch.float32)
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """x: [B, L, 3] fp32; valid: [B, L] -> [B, L, d_model]."""
        x = x.float()
        f = self.freqs.to(x.dtype)                           # [n_freqs]
        args = x[..., None] * f                              # [B, L, 3, F]
        # Per axis: [x, sin(2^k x), cos(2^k x)] -> 1 + 2F features.
        feats = torch.cat([x[..., None], torch.sin(args), torch.cos(args)],
                          dim=-1)                            # [B, L, 3, 1+2F]
        feats = feats.reshape(*x.shape[:2], -1)              # [B, L, 3(1+2F)]
        return self.proj(feats) * valid[..., None]


# ---------------------------------------------------------------------------
# QK-normalization (SimpleFold Section 2.3)
# ---------------------------------------------------------------------------
class QKNorm(nn.Module):
    """RMSNorm over the head dim, applied to Q and K before RoPE/SDPA.

    Keeps the pre-softmax QK logits bounded at full-scale training
    depths regardless of the residual-stream magnitude (stability fix
    from SimpleFold Section 2.3).
    """

    def __init__(self, head_dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return x * rms.to(x.dtype) * self.scale.to(x.dtype)


# ---------------------------------------------------------------------------
# AdaLN-Zero block
# ---------------------------------------------------------------------------
class DiTBlock(nn.Module):
    """Pre-norm block with AdaLN-Zero (shift/scale/gate from the timestep).

    ``attn_bias`` is None for the strict 1D path (key padding mask only).
    """

    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int,
                 dropout: float = 0.0, use_qk_norm: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.qk_norm = QKNorm(self.head_dim) if use_qk_norm else None
        self.attn_out = nn.Linear(d_model, d_model)
        # SwiGLU FFN
        self.ff_gate = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_up = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_down = nn.Linear(ffn_hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        # AdaLN-Zero: 6 modulation streams (shift/scale/gate x attn/mlp).
        self.ada = nn.Linear(d_model, 6 * d_model)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor,
                attn_bias: Optional[torch.Tensor], valid: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(
            t_emb).chunk(6, dim=-1)

        x = self.norm1(h) * (1.0 + scale_a[:, None, :]) + shift_a[:, None, :]
        qkv = self.qkv(x)
        B, L, _ = qkv.shape
        q, k, v = qkv.view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if self.qk_norm is not None:
            q = self.qk_norm(q)
            k = self.qk_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if attn_bias is None:
            # Strict 1D path: key padding mask only (bool: True = masked).
            key_pad = (valid <= 0)                          # [B, L]
            # Padded query rows keep their own key allowed so softmax
            # never sees an all-masked row (NaN guard).
            eye = torch.eye(L, device=h.device, dtype=torch.bool)
            pad_q = (valid <= 0)
            mask = key_pad[:, None, :] & ~(pad_q[:, :, None] & eye[None])
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask[:, None])   # [B, 1, L, L] -> heads
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias.to(q.dtype))
        out = out.transpose(1, 2).reshape(B, L, -1)
        out = self.attn_out(out)
        h = h + self.dropout(gate_a[:, None, :] * out)

        x = self.norm2(h) * (1.0 + scale_m[:, None, :]) + shift_m[:, None, :]
        ff = self.ff_down(self.dropout(F.silu(self.ff_gate(x)) * self.ff_up(x)))
        h = h + self.dropout(gate_m[:, None, :] * ff)

        # Padding safety: padded rows stay exactly zero in the residual stream.
        return h * valid[..., None]


# ---------------------------------------------------------------------------
# Multi-scale signed chirality on x_t (SO(3)-chiral token/pair features)
# ---------------------------------------------------------------------------
def _stride_chirality_parts(coords: torch.Tensor, valid: torch.Tensor,
                             segment_ids: Optional[torch.Tensor], k: int
                             ) -> tuple:
    """Unit k-step vector triple (u_a, u_b, u_c) + anchor mask [B, L-3k]."""
    B, L, _ = coords.shape
    span = 3 * int(k)
    device = coords.device
    if segment_ids is None:
        segment_ids = torch.zeros(B, L, dtype=torch.long, device=device)
    valid = valid.float()
    ua = coords[:, k:L - 2 * k] - coords[:, 0:L - 3 * k]
    ub = coords[:, 2 * k:L - k] - coords[:, k:L - 2 * k]
    uc = coords[:, 3 * k:] - coords[:, 2 * k:L - k]
    ua = ua / (ua.norm(dim=-1, keepdim=True) + 1e-4)
    ub = ub / (ub.norm(dim=-1, keepdim=True) + 1e-4)
    uc = uc / (uc.norm(dim=-1, keepdim=True) + 1e-4)
    m = (valid[:, 0:L - 3 * k] * valid[:, k:L - 2 * k]
          * valid[:, 2 * k:L - k] * valid[:, span:])
    seg_ok = (segment_ids[:, 0:L - 3 * k] == segment_ids[:, span:]).float()
    return ua, ub, uc, m * seg_ok


def stride_chirality(coords: torch.Tensor, valid: torch.Tensor,
                     segment_ids: Optional[torch.Tensor], k: int
                     ) -> tuple:
    """Signed triple product at stride k over unit k-step vectors.

    For position i (i = 0..L-1-3k):
        u_a = (x_{i+k} - x_i)/n,  u_b = (x_{i+2k} - x_{i+k})/n,
        u_c = (x_{i+3k} - x_{i+2k})/n
        c_i^(k) = (u_a x u_b) . u_c  in [-1, 1].
    k = 1 is the sequential-bond triple product (local helix handedness);
    k = 4 spans 12 residues (supersecondary twist). Strictly invariant
    under proper rotations; strictly ODD under reflection X -> -X
    (each u flips sign; the cross of two flipped vectors is unchanged,
    the third dot flips). Masked to 0 unless the 4 anchor residues
    i, i+k, i+2k, i+3k are ALL valid AND segment_id[i] == segment_id[i+3k]
    (prefix-sum segment ids: endpoint equality => unbroken span).

    Returns (c [B, L-3k], mask [B, L-3k]).
    """
    B, L, _ = coords.shape
    span = 3 * int(k)
    if L < span + 1:
        return coords.new_zeros(B, 0), coords.new_zeros(B, 0)
    ua, ub, uc, m = _stride_chirality_parts(coords, valid, segment_ids, k)
    c = (torch.cross(ua, ub, dim=-1) * uc).sum(-1)          # [B, L-3k]
    return c, m


CHIRAL_STRIDES = (1, 2, 4)


def multiscale_chiral_feats(coords: torch.Tensor, valid: torch.Tensor,
                            segment_ids: Optional[torch.Tensor],
                            strides: tuple = CHIRAL_STRIDES) -> tuple:
    """[B, L, 2*len(strides)] chiral 1D features + validity mask [B, L].

    Column layout per stride k: [c_i^(k) (signed, reflection-ODD),
    cos_i^(k) = u_a . u_b (reflection-EVEN)]. Zero-padded at positions
    whose 3k+1 span is invalid/broken or beyond the chain end.
    """
    B, L, _ = coords.shape
    cols, mask_out = [], None
    for k in strides:
        span = 3 * int(k)
        if L < span + 1:
            c_pad = coords.new_zeros(B, L)
            cos_pad = coords.new_zeros(B, L)
            m_pad = coords.new_zeros(B, L)
        else:
            ua, ub, uc, m = _stride_chirality_parts(coords, valid,
                                                    segment_ids, k)
            c_pad = F.pad((torch.cross(ua, ub, dim=-1) * uc).sum(-1) * m,
                          (0, span))
            cos_pad = F.pad((ua * ub).sum(-1) * m, (0, span))
            m_pad = F.pad(m, (0, span))
        cols.extend([c_pad[..., None], cos_pad[..., None]])
        mask_out = m_pad if mask_out is None else torch.maximum(mask_out,
                                                                m_pad)
    feats = torch.cat(cols, dim=-1) if cols else coords.new_zeros(B, L, 0)
    return feats, (mask_out if mask_out is not None
                   else coords.new_zeros(B, L))


class Chiral1DEncoder(nn.Module):
    """Multi-scale signed chirality/cosine features -> Linear -> d_model.

    Makes handedness DIRECTLY observable rotation-invariantly in the 1D
    token stream: the trunk can read c_i^(k)(x_t) at every step instead
    of inferring it indirectly through the (reflection-invariant) RBF
    pair distances. Output masked to 0 on invalid residues.
    """

    def __init__(self, d_model: int, strides: tuple = CHIRAL_STRIDES):
        super().__init__()
        self.strides = tuple(strides)
        self.proj = nn.Linear(2 * len(self.strides), d_model)

    def forward(self, x: torch.Tensor, valid: torch.Tensor,
                segment_ids: Optional[torch.Tensor]) -> torch.Tensor:
        feats, _ = multiscale_chiral_feats(x, valid, segment_ids,
                                           self.strides)
        return self.proj(feats) * valid[..., None]


# ---------------------------------------------------------------------------
# Global-anchor SO(3) I/O adapter (model.so3_equivariant: true)
# ---------------------------------------------------------------------------
def anchor_pos_prior(valid: torch.Tensor, num_anchors: int,
                     sigma: float = 0.15) -> torch.Tensor:
    """Fixed positional anchor prior [B, L, M] (fp32).

    M evenly spaced Gaussian bumps (sigma = 0.15) along the normalized
    residue index p_i = i / max(L_valid - 1, 1): added to the anchor
    logits so anchors immediately attend to M distinct chain regions
    at step 0 and never collapse to the zero CoM. Depends ONLY on the
    valid-residue count -> strictly padding-invariant.
    """
    B, L = valid.shape
    device = valid.device
    n_valid = valid.sum(dim=1).clamp(min=1.0)               # [B]
    idx = torch.arange(L, device=device, dtype=torch.float32)
    p = idx[None, :] / (n_valid[:, None] - 1.0).clamp(min=1.0)  # [B, L]
    centers = torch.arange(num_anchors, device=device,
                           dtype=torch.float32) / max(num_anchors - 1, 1)
    d2 = (p[:, :, None] - centers[None, None, :]) ** 2      # [B, L, M]
    return torch.exp(-d2 / (2.0 * sigma * sigma))


class GlobalAnchorSO3Encoder(nn.Module):
    """Strictly SO(3)-invariant chiral per-residue input features.

    Replaces the non-equivariant Fourier(x_t) encoder when
    model.so3_equivariant: the trunk token stream carries ONLY
    rotation-invariant information, so the whole DiT trunk is strictly
    SO(3)-invariant and the equivariant velocity head supplies all
    directional content. All geometry in fp32.

      1. M = 16 diverse global anchors a0_m = sum_k alpha0_{k,m} x_{t,k}
         with masked-softmax weights over valid residues, from static
         esm_feat logits + the fixed positional anchor prior (high SNR
         at t in [0.1, 0.3]: sequence averaging beats per-residue
         noise; ~25 A global distances emerge before local 3.8 A
         binormals do).
      2. M/2 = 8 global pseudovectors
         n_glob_k = unit(a0_{2k} x a0_{2k+1})  (reflection-EVEN).
      3. Per-residue features [B, L, 1 + M + M/2 + M/2 = 33]:
           ||x_i||                     (1,  even),
           x_i . a0_hat_m             (M,  even),
           x_hat_i . n_glob_k         (M/2, reflection-ODD),
           x_i . n_glob_k             (M/2, reflection-ODD),
         projected LayerNorm -> Linear -> SiLU -> Linear, masked to 0
         on padding.
    """

    def __init__(self, d_model: int, num_anchors: int = 16,
                 sigma: float = 0.15, prior_gain: float = 4.0,
                 use_self_cond: bool = False):
        super().__init__()
        self.num_anchors = int(num_anchors)
        self.sigma = float(sigma)
        # Logit-space gain on the positional prior: raw bump values lie
        # in (0, 1] while random-init esm logits have std ~0.7, so an
        # unscaled prior would NOT separate the anchor regions at step
        # 0. gain = 4 makes the prior dominate initialization (anchors
        # immediately attend to M distinct chain regions and never
        # collapse to the zero CoM) while staying trivially learnable.
        self.prior_gain = float(prior_gain)
        self.use_self_cond = bool(use_self_cond)
        self.anchor_logits = nn.Linear(d_model, self.num_anchors)
        # 1 radius + M polar projections + M/2 normalized + M/2 scaled
        # global chiral volumes.
        in_dim = 1 + self.num_anchors + self.num_anchors
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model), nn.SiLU(),
            nn.Linear(d_model, d_model))
        # Phase-9 SO(3)-equivariant self-conditioning: strictly
        # invariant/chiral features of the previous clean estimate
        # x1_prev (radius, projections onto a0_hat, chiral volumes with
        # n_glob, plus ||x1_prev - x_t||) through a ZERO-initialized
        # projection -> has_prev = 0 contributes exact 0.0.
        if self.use_self_cond:
            prev_dim = 2 + self.num_anchors + self.num_anchors
            self.prev_proj = nn.Linear(prev_dim, d_model)
            nn.init.zeros_(self.prev_proj.weight)
            nn.init.zeros_(self.prev_proj.bias)

    def forward(self, x_t: torch.Tensor, valid: torch.Tensor,
                esm_tokens: torch.Tensor,
                x1_prev: Optional[torch.Tensor] = None,
                has_prev: Optional[torch.Tensor] = None) -> tuple:
        """x_t [B, L, 3] fp32; valid [B, L]; esm_tokens [B, L, d] fp32;
        x1_prev [B, L, 3] fp32 + has_prev [B, 1, 1] (0.0/1.0) optional
        (SO(3)-equivariant self-conditioning).

        Returns (tokens [B, L, d], a0 [B, M, 3], a0_unit [B, M, 3]).
        """
        B, L, _ = x_t.shape
        M = self.num_anchors
        logits = self.anchor_logits(esm_tokens) \
            + self.prior_gain * anchor_pos_prior(valid, M, self.sigma)
        logits = logits.masked_fill((valid <= 0)[..., None],
                                    float("-inf"))
        alpha = torch.softmax(logits, dim=1)                # [B, L, M]
        a0 = torch.einsum("blm,bld->bmd", alpha, x_t)       # [B, M, 3]
        a0_unit = a0 / (a0.norm(dim=-1, keepdim=True) + 1e-4)
        n_glob = torch.cross(a0[:, 0::2], a0[:, 1::2], dim=-1)
        n_glob = n_glob / (n_glob.norm(dim=-1, keepdim=True) + 1e-4)
        xn = x_t.norm(dim=-1, keepdim=True)                 # [B, L, 1]
        x_hat = x_t / (xn + 1e-4)
        feats = torch.cat([
            xn,
            torch.einsum("bld,bmd->blm", x_t, a0_unit).reshape(B, L, M),
            torch.einsum("bld,bkd->blk", x_hat, n_glob),
            torch.einsum("bld,bkd->blk", x_t, n_glob),
        ], dim=-1)                                          # [B, L, 33]
        tokens = self.proj(feats) * valid[..., None]
        if self.use_self_cond and x1_prev is not None:
            if has_prev is None:
                has_prev = x_t.new_ones(B, 1, 1)
            xp = x1_prev.float()
            xpn = xp.norm(dim=-1, keepdim=True)             # [B, L, 1]
            xp_hat = xp / (xpn + 1e-4)
            prev_feats = torch.cat([
                xpn,
                torch.einsum("bld,bmd->blm", xp, a0_unit).reshape(B, L, M),
                torch.einsum("bld,bkd->blk", xp_hat, n_glob),
                torch.einsum("bld,bkd->blk", xp, n_glob),
                (xp - x_t).norm(dim=-1, keepdim=True),      # [B, L, 1]
            ], dim=-1)                                      # [B, L, 34]
            # has_prev = 0 -> EXACT zero contribution (feature gate
            # AND zero-init projection; fixed shapes -> no compile
            # graph breaks).
            prev_feats = prev_feats * has_prev.to(prev_feats.dtype)
            tokens = tokens + self.prev_proj(prev_feats) * valid[..., None]
        return tokens, a0, a0_unit


class SO3VelocityHead(nn.Module):
    """Strictly SO(3)-equivariant polar + axial velocity readout.

    Replaces the non-equivariant Linear(d_model -> 3) head (which
    defaults to an O(3)-equivariant shortcut instead of expressing the
    reflection-breaking axial component of the true SO(3)-equivariant
    velocity field). From the final AdaLN-normalized tokens h and the
    noisy x_t (all fp32):

      1. M = 16 dynamic anchors a_m = sum_k alpha_out_{k,m} x_{t,k}
         (masked softmax over Linear(h) + the fixed positional prior).
      2. Per-residue equivariant 3D basis (Phase-8: UNIT-NORMALIZED
         directional vectors -- the Langevin score drift contracts
         ||x_t|| to ~0.3x the training-coupling norm at low tau, and the
         old UNNORMALIZED basis (cross products / (|a||b| + 1)) shrank
         with it, degrading the field outside its training
         distribution; norms are SO(3)-invariant so normalization
         preserves exact equivariance and reflection parity):
           self x_{t,i}   (1, polar, UNNORMALIZED -- lets the head
                           represent the exact t = 0 Bayes-optimal
                           velocity -x_0 with a single scalar),
           a_hat_m = a_m / (|a_m| + 1e-4)   (16, polar, unit),
           e_ax_k = (a_{2k} x a_{2k+1}) / (|a_{2k} x a_{2k+1}| + 1e-4)
                          (8, axial, unit, reflection-EVEN),
           e_loc_{i,r} = (x_{t,i} x a_r) / (|x_{t,i} x a_r| + 1e-4)
                          (4, axial, unit, reflection-EVEN).
      3. 1 + 16 + 8 + 4 = 29 per-residue scalars from a ZERO-initialized
         Linear(d_model -> 29) combine the basis; output masked to 0 on
         padding and strictly zero-CoM over valid residues.

    Equivariance: every basis vector transforms as R(.) under proper
    rotations while the scalars (functions of the strictly invariant
    trunk) do not -> v(R x_t) = R v(x_t) EXACTLY. Reflection: the polar
    basis flips, the axial basis does not, and the scalars see the
    reflection-ODD input features -> the O(3) mirror shortcut is
    structurally broken.
    """

    def __init__(self, d_model: int, num_anchors: int = 16,
                 sigma: float = 0.15, n_loc: int = 4,
                 prior_gain: float = 4.0):
        super().__init__()
        self.num_anchors = int(num_anchors)
        self.sigma = float(sigma)
        self.prior_gain = float(prior_gain)
        self.n_loc = int(n_loc)
        self.anchor_logits = nn.Linear(d_model, self.num_anchors)
        out_dim = 1 + self.num_anchors + self.num_anchors // 2 + self.n_loc
        self.coeff = nn.Linear(d_model, out_dim)
        nn.init.zeros_(self.coeff.weight)
        nn.init.zeros_(self.coeff.bias)

    def forward(self, h: torch.Tensor, x_t: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        """h [B, L, d] fp32; x_t [B, L, 3] fp32; valid [B, L].

        Returns the zero-CoM masked velocity [B, L, 3] fp32.
        """
        B, L, _ = x_t.shape
        M = self.num_anchors
        logits = self.anchor_logits(h) \
            + self.prior_gain * anchor_pos_prior(valid, M, self.sigma)
        logits = logits.masked_fill((valid <= 0)[..., None],
                                    float("-inf"))
        alpha = torch.softmax(logits, dim=1)                # [B, L, M]
        a = torch.einsum("blm,bld->bmd", alpha, x_t)        # [B, M, 3]
        # Phase-8 scale invariance: UNIT-normalize every directional
        # basis vector (norms are SO(3)-invariant -> equivariance and
        # reflection parity are preserved exactly); only the self vector
        # x_{t,i} stays unnormalized so v(x_0) = -x_0 remains exact.
        a_hat = a / (a.norm(dim=-1, keepdim=True) + 1e-4)   # [B, M, 3]
        a_even, a_odd = a[:, 0::2], a[:, 1::2]
        e_ax = torch.cross(a_even, a_odd, dim=-1)
        e_ax = e_ax / (e_ax.norm(dim=-1, keepdim=True) + 1e-4)
        a_loc = a[:, :self.n_loc]                           # [B, 4, 3]
        xi = x_t[:, :, None, :].expand(-1, -1, self.n_loc, -1)
        ar = a_loc[:, None, :, :].expand(-1, L, -1, -1)
        e_loc = torch.cross(xi, ar, dim=-1)                 # [B, L, 4, 3]
        e_loc = e_loc / (e_loc.norm(dim=-1, keepdim=True) + 1e-4)

        c = self.coeff(h)                                    # [B, L, 29]
        c_self, c_pol, c_ax, c_loc = torch.split(
            c, [1, M, M // 2, self.n_loc], dim=-1)
        v = c_self * x_t
        v = v + torch.einsum("blm,bmd->bld", c_pol, a_hat)
        v = v + torch.einsum("blk,bkd->bld", c_ax, e_ax)
        v = v + torch.einsum("blr,blrd->bld", c_loc, e_loc)
        v = v * valid[..., None]
        denom_v = valid.sum(dim=1).clamp(min=1.0)
        mean = (v.sum(dim=1) / denom_v[:, None])[:, None, :]
        return (v - mean) * valid[..., None]


# ---------------------------------------------------------------------------
# Pair-bias encoder (use_pair_bias: true only)
# ---------------------------------------------------------------------------
class PairBiasEncoder(nn.Module):
    """Static per-forward pair bias from noisy distances + relative sep.

    Input D_t: [B, L, L] fp32 Angstrom; valid: [B, L].
    With ``use_chiral=True`` (model.use_chiral_pair_bias), a 1-channel
    SIGNED orientation scalar is appended per pair:
        s_ij = d_hat_ij . n_i  in [-1, 1],
    where n_i is the local unit binormal at residue i (from sequential
    bond vectors) and d_hat_ij the unit pair direction. s_ij is
    strictly invariant under proper rotations and strictly ODD under
    mirror reflection (d_hat flips, n does not) -- the pair stream stops
    being O(3)-reflection-invariant and can discriminate handedness.
    Output: additive attention bias [B, H, L, L] (padded query rows
    finite).
    """

    def __init__(self, n_heads: int, rbf_bins: int = 20,
                 rbf_max_dist: float = 30.0, rel_sep_clamp: int = 32,
                 hidden: int = 64, use_chiral: bool = True,
                 use_global_chiral: bool = False,
                 use_self_cond: bool = False, coord_scale: float = 10.0):
        super().__init__()
        self.n_heads = n_heads
        self.rbf_bins = rbf_bins
        self.use_chiral = bool(use_chiral)
        self.use_global_chiral = bool(use_global_chiral)
        self.use_self_cond = bool(use_self_cond)
        self.coord_scale = float(coord_scale)
        centers = torch.linspace(0.0, rbf_max_dist, rbf_bins)
        width = rbf_max_dist / rbf_bins
        self.register_buffer("rbf_centers", centers)
        self.register_buffer("rbf_width", torch.tensor(float(width)))
        # Python-float clamp bound: reading a buffer .item() per forward
        # would force a host-device sync in the training hot path.
        self._rbf_clamp_max = float(rbf_max_dist + 3 * width)
        self.rel_sep_clamp = rel_sep_clamp
        self.sep_embed = nn.Embedding(rel_sep_clamp + 1, 32)
        in_dim = rbf_bins + 32 + (1 if self.use_chiral else 0) \
            + (1 if self.use_global_chiral else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, n_heads),
        )
        # Phase-9 SO(3)-equivariant self-conditioning pair channels:
        # 20 RBF pairwise distances of x1_prev + signed chiral pair
        # s_ij(x1_prev) -> ZERO-init Linear(21 -> n_heads), gated by
        # has_prev (exact 0.0 when has_prev = 0).
        if self.use_self_cond:
            self.self_cond_pair = nn.Linear(rbf_bins + 1, n_heads)
            nn.init.zeros_(self.self_cond_pair.weight)
            nn.init.zeros_(self.self_cond_pair.bias)

    def _rbf(self, D: torch.Tensor) -> torch.Tensor:
        D = D.clamp(min=0.0, max=self._rbf_clamp_max)
        c = self.rbf_centers.to(D.dtype)
        w = self.rbf_width.to(D.dtype)
        return torch.exp(-((D[..., None] - c) ** 2) / (2.0 * w * w))

    @staticmethod
    def _signed_binormal_pairs(x_t: torch.Tensor, valid: torch.Tensor,
                               segment_ids: Optional[torch.Tensor]
                               ) -> torch.Tensor:
        """s_ij = d_hat_ij . n_i in [-1, 1]; [B, L, L] fp32.

        x_t: [B, L, 3] fp32 (any consistent scale -- unit vectors make
        the feature scale-invariant). n_i is the unit local binormal at
        residue i in 1..L-2, live only on unbroken valid triples
        (mask_1d[i-1..i+1] all valid AND segment_id[i-1] == segment_id[i+1]);
        zero elsewhere. s_ij is zeroed wherever n_i is invalid, i == j,
        or either endpoint is invalid/padded.
        """
        B, L, _ = x_t.shape
        device = x_t.device
        if L < 3:
            return x_t.new_zeros(B, L, L)
        if segment_ids is None:
            segment_ids = torch.zeros(B, L, dtype=torch.long, device=device)
        valid = valid.float()
        u = x_t[:, 1:] - x_t[:, :-1]                          # [B, L-1, 3]
        u = u / (u.norm(dim=-1, keepdim=True) + 1e-4)
        n = torch.cross(u[:, :-1], u[:, 1:], dim=-1)          # [B, L-2, 3]
        n = n / (n.norm(dim=-1, keepdim=True) + 1e-4)
        trip = (valid[:, :-2] * valid[:, 1:-1] * valid[:, 2:])
        seg_ok = (segment_ids[:, :-2] == segment_ids[:, 2:]).float()
        live = trip * seg_ok                                  # [B, L-2]
        # n_i lives at residue i in 1..L-2 (pad to full length).
        n_full = F.pad(n * live[..., None], (0, 0, 1, 1))     # [B, L, 3]
        live_full = F.pad(live, (1, 1))                       # [B, L]
        # Unit pair directions d_hat_ij = (x_j - x_i)/(|.| + 1e-4).
        diff = x_t[:, None, :, :] - x_t[:, :, None, :]        # [B, L, L, 3]
        d = diff / (diff.norm(dim=-1, keepdim=True) + 1e-4)
        s = (d * n_full[:, :, None, :]).sum(-1)               # [B, L, L]
        pair_ok = (live_full[:, :, None] * valid[:, None, :]
                   * valid[:, :, None])
        eye = torch.eye(L, device=device, dtype=torch.bool)
        return s * pair_ok * (~eye)[None].to(s.dtype)

    @staticmethod
    def _global_chiral_pairs(x_t: torch.Tensor, valid: torch.Tensor,
                             anchor0: torch.Tensor) -> torch.Tensor:
        """s_glob_ij in [-1, 1]; [B, L, L] fp32 (high-SNR global chiral
        pair channel, model.so3_equivariant only).

            s_glob_ij = ((x_i x x_j) . a0_hat) / (|x_i| |x_j| + 1e-4)

        anchor0: [B, 3] UNIT global anchor (a0_hat_0 from
        GlobalAnchorSO3Encoder). Strictly SO(3)-invariant ((R x) x
        (R x')) . (R a0) = (x x x') . a0 for det R = +1) and strictly
        reflection-ODD ((-x_i x -x_j) . (-a0) = -(x_i x x_j) . a0).
        Zeroed on the diagonal and invalid/padded pairs.
        """
        B, L, _ = x_t.shape
        device = x_t.device
        xi = x_t[:, :, None, :].expand(-1, -1, L, -1)
        xj = x_t[:, None, :, :].expand(-1, L, -1, -1)
        cr = torch.cross(xi, xj, dim=-1)                    # [B, L, L, 3]
        s = (cr * anchor0[:, None, None, :]).sum(-1)        # [B, L, L]
        n = x_t.norm(dim=-1)
        s = s / (n[:, :, None] * n[:, None, :] + 1e-4)
        pair_ok = valid[:, :, None] * valid[:, None, :]
        eye = torch.eye(L, device=device, dtype=torch.bool)
        return s * pair_ok * (~eye)[None].to(s.dtype)

    def forward(self, D_t: torch.Tensor, valid: torch.Tensor,
                x_t: Optional[torch.Tensor] = None,
                segment_ids: Optional[torch.Tensor] = None,
                global_anchor: Optional[torch.Tensor] = None,
                x1_prev: Optional[torch.Tensor] = None,
                has_prev: Optional[torch.Tensor] = None,
                residue_index: Optional[torch.Tensor] = None,
                static_bias: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
        B, L, _ = D_t.shape
        device = D_t.device
        feats = self._rbf(D_t)                               # [B, L, L, bins]

        # True sequence separation (spatial crops keep original residue
        # indices; |idx[i] - idx[j]| clamped at rel_sep_clamp).
        if residue_index is not None:
            sep = (residue_index[:, :, None]
                   - residue_index[:, None, :]).abs()
        else:
            i = torch.arange(L, device=device)
            sep = (i[None, :] - i[:, None]).abs()
        sep = sep.clamp(max=self.rel_sep_clamp)
        feats = torch.cat([feats, self.sep_embed(sep).expand(B, L, L, -1)],
                          dim=-1)
        if self.use_chiral:
            s_ij = self._signed_binormal_pairs(x_t.float(), valid.float(),
                                               segment_ids)
            feats = torch.cat([feats, s_ij[..., None]], dim=-1)
        if self.use_global_chiral:
            s_g = self._global_chiral_pairs(x_t.float(), valid.float(),
                                            global_anchor)
            feats = torch.cat([feats, s_g[..., None]], dim=-1)
        bias = self.net(feats)                                # [B, L, L, H]
        # Static sequence/APC bias: added INSIDE the fp32 island so
        # Inductor fuses it with the mask ops below (adding it in the
        # outer graph materialized an extra [B, H, L, L] fp32 chain and
        # cost ~38 ms/step compiled on the ROCm stack).
        if static_bias is not None:
            bias = bias + static_bias.permute(0, 2, 3, 1).to(bias.dtype)

        if self.use_self_cond and x1_prev is not None:
            if has_prev is None:
                has_prev = D_t.new_ones(B, 1, 1)
            xp = x1_prev.float()
            D_prev = torch.cdist(xp, xp) * self.coord_scale
            s_prev = self._signed_binormal_pairs(xp, valid.float(),
                                                 segment_ids)
            prev_feats = torch.cat([self._rbf(D_prev), s_prev[..., None]],
                                   dim=-1)                    # [B, L, L, 21]
            prev_feats = prev_feats * has_prev.to(prev_feats.dtype)[..., None]
            bias = bias + self.self_cond_pair(prev_feats)

        # Mask invalid KEY positions; keep padded query rows finite by
        # allowing their diagonal.
        key_mask = (valid[:, None, :] <= 0)                   # [B, 1, L]
        bias = bias.masked_fill(key_mask[..., None], float("-inf"))
        pad_query = (valid <= 0)                              # [B, L]
        eye = torch.eye(L, device=device, dtype=torch.bool)
        allow_diag = pad_query[:, :, None] & eye[None, :, :]
        bias = torch.where(allow_diag[..., None], torch.zeros_like(bias), bias)

        return bias.permute(0, 3, 1, 2)                      # [B, H, L, L]


# ---------------------------------------------------------------------------
# Static sequence/APC pair bias (Phase-9 A_seqpair / B_apc)
# ---------------------------------------------------------------------------
class StaticPairBiasEncoder(nn.Module):
    """Sequence-only pair bias computed ONCE per unique protein.

    Runs on the [B_p, L, d] ESM token stream BEFORE B_c expansion and
    BEFORE the sampling loop -> nearly free at train and inference
    (once per protein, not per copy / per SDE step).

      * Sequence pair features: project esm_feat into s_i, s_j (d_sq)
        and low-rank bilinear factors a_i, b_j (rank); form
n        [s_i + s_j, a_i * b_j] -> [B, L, L, 2 d_sq + rank].
      * APC contacts (use_apc): [B, L, L] probability map
        (symmetrized, zeroed on diagonal/padding) embedded with 8
        Gaussian RBFs over [0, 1] + the raw probability (9 channels).
      * LayerNorm -> Linear(-> 64) -> SiLU -> ZERO-init
        Linear(64 -> n_heads); padded keys masked to -inf, padded
        query rows keep a finite diagonal (softmax NaN guard).
    """

    def __init__(self, d_model: int, n_heads: int, d_sq: int = 64,
                 rank: int = 32, apc_rbf_bins: int = 8, hidden: int = 64,
                 use_apc: bool = False, use_seq: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.d_sq = int(d_sq)
        self.rank = int(rank)
        self.apc_rbf_bins = int(apc_rbf_bins)
        self.use_apc = bool(use_apc)
        self.use_seq = bool(use_seq)
        # APC-only fast path (Phase-9 B_apc_fast): when use_seq is false
        # NO seq_pair projections exist at all and the head is the
        # minimal Linear(9 -> 16) -> SiLU -> zero-init Linear(16 -> H)
        # (the 9 channels are RBFs + raw p, both already in [0, 1] --
        # no LayerNorm needed). The old path allocated a 105-channel
        # LayerNorm + 4 seq projections even for APC-only runs (the
        # measured ~1.8x step-time bloat).
        if self.use_seq:
            self.s_proj = nn.Linear(d_model, self.d_sq)
            self.t_proj = nn.Linear(d_model, self.d_sq)
            self.a_proj = nn.Linear(d_model, self.rank)
            self.b_proj = nn.Linear(d_model, self.rank)
            in_dim = self.d_sq + self.rank \
                + (self.apc_rbf_bins + 1 if self.use_apc else 0)
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, n_heads))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            if not self.use_apc:
                raise ValueError(
                    "StaticPairBiasEncoder requires use_seq_pair_bias "
                    "and/or use_apc_contacts")
            in_dim = self.apc_rbf_bins + 1
            self.net = nn.Sequential(
                nn.Linear(in_dim, 16), nn.SiLU(),
                nn.Linear(16, n_heads))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        centers = torch.linspace(0.0, 1.0, self.apc_rbf_bins)
        width = 1.0 / self.apc_rbf_bins
        self.register_buffer("apc_centers", centers)
        self.register_buffer("apc_width", torch.tensor(float(width)))

    def forward(self, esm_tokens: torch.Tensor, valid: torch.Tensor,
                apc: Optional[torch.Tensor] = None) -> torch.Tensor:
        """esm_tokens [B, L, d] fp32; valid [B, L]; apc [B, L, L]
        probabilities in [0, 1] (uint8/255 or float) or None.

        Returns the additive attention bias [B, H, L, L].
        """
        B, L, _ = esm_tokens.shape
        device = esm_tokens.device
        eye = torch.eye(L, device=device, dtype=torch.bool)
        if self.use_seq:
            esm = esm_tokens.float()
            s_i = self.s_proj(esm)[:, :, None, :]               # [B, L, 1, d_sq]
            s_j = self.t_proj(esm)[:, None, :, :]               # [B, 1, L, d_sq]
            a_i = self.a_proj(esm)[:, :, None, :]               # [B, L, 1, r]
            b_j = self.b_proj(esm)[:, None, :, :]               # [B, 1, L, r]
            feats = torch.cat([s_i + s_j, a_i * b_j], dim=-1)   # [B, L, L, ...]
        else:
            feats = None
        if self.use_apc:
            if apc is None:
                p = esm.new_zeros(B, L, L)
            else:
                # uint8 / 255 detection by DTYPE (compile-safe, no
                # host-device sync -- the old `p.max() > 1.5` check
                # synced every step and stalled the pipeline).
                p = apc.float()
                if apc.dtype == torch.uint8:
                    p = p / 255.0
                p = 0.5 * (p + p.transpose(-1, -2))          # symmetrize
            pair_ok = valid[:, :, None] * valid[:, None, :]
            p = p * pair_ok * (~eye)[None].to(p.dtype)      # diag/pad -> 0
            c = self.apc_centers.to(p.dtype)
            w = self.apc_width.to(p.dtype)
            rbf = torch.exp(-((p[..., None] - c) ** 2) / (2.0 * w * w))
            apc_feats = torch.cat([rbf, p[..., None]], dim=-1)
            feats = (apc_feats if feats is None
                     else torch.cat([feats, apc_feats], dim=-1))
        bias = self.net(feats)                                # [B, L, L, H]

        key_mask = (valid[:, None, :] <= 0)                   # [B, 1, L]
        bias = bias.masked_fill(key_mask[..., None], float("-inf"))
        pad_query = (valid <= 0)                              # [B, L]
        allow_diag = pad_query[:, :, None] & eye[None, :, :]
        bias = torch.where(allow_diag[..., None], torch.zeros_like(bias), bias)
        return bias.permute(0, 3, 1, 2)                      # [B, H, L, L]


# ---------------------------------------------------------------------------
# pLDDT confidence head (decoupled, detached trunk)
# ---------------------------------------------------------------------------
class PLddtHead(nn.Module):
    """2-layer transformer on detached trunk latents -> 50-bin lDDT logits.

    Gradients NEVER flow into the DiT trunk (caller passes
    ``trunk_latents.detach()``); the head is a pure confidence calibrator.
    """

    def __init__(self, d_model: int, n_heads: int = 4, n_bins: int = 50,
                 dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.blocks = nn.ModuleList([
            self._make_block(d_model, dropout) for _ in range(2)])
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_bins)

    def _make_block(self, d_model: int, dropout: float) -> nn.Module:
        block = nn.Module()
        block.norm1 = nn.LayerNorm(d_model)
        block.attn = nn.MultiheadAttention(
            d_model, self.n_heads, dropout=dropout, batch_first=True)
        block.norm2 = nn.LayerNorm(d_model)
        block.ff = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        return block

    @staticmethod
    def _run_block(block, h, key_pad):
        x = block.norm1(h)
        attn_out, _ = block.attn(x, x, x, key_padding_mask=key_pad,
                                 need_weights=False)
        h = h + attn_out
        h = h + block.ff(block.norm2(h))
        return h

    def forward(self, latents: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """latents: [B, L, d] (ALREADY detached); valid: [B, L]."""
        # 2-D key padding mask for nn.MultiheadAttention. Fully-padded
        # samples never occur (dataset min_len >= 30 guarantees at least
        # one valid key per sample).
        key_pad = (valid <= 0)                              # [B, L]
        h = latents
        for block in self.blocks:
            h = self._run_block(block, h, key_pad)
        return self.out(self.norm(h))                        # [B, L, bins]


# ---------------------------------------------------------------------------
# Standalone frozen-trunk pLDDT module (SimpleFold Section 2.5 / Fig. 8)
# ---------------------------------------------------------------------------
class PLddtTransformer(nn.Module):
    """4-layer STANDARD transformer pLDDT head (no AdaLN, no RoPE).

    Trained by ``mini_simplefold.train_plddt`` on frozen trunk latents:
    generated structures are fed back through the frozen folding trunk
    at t = 1.0 and the final residue latents r are classified into
    50-bin per-residue lDDT-Ca logits with masked cross-entropy.
    """

    def __init__(self, d_model: int = 384, n_heads: int = 4, n_layers: int = 4,
                 n_bins: int = 50, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.blocks = nn.ModuleList([
            self._make_block(d_model, n_heads, dropout)
            for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_bins)

    def _make_block(self, d_model: int, n_heads: int,
                    dropout: float) -> nn.Module:
        block = nn.Module()
        block.norm1 = nn.LayerNorm(d_model)
        block.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True)
        block.norm2 = nn.LayerNorm(d_model)
        block.ff = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        return block

    @staticmethod
    def _run_block(block, h, key_pad):
        x = block.norm1(h)
        attn_out, _ = block.attn(x, x, x, key_padding_mask=key_pad,
                                 need_weights=False)
        h = h + attn_out
        h = h + block.ff(block.norm2(h))
        return h

    def forward(self, latents: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        """latents: [B, L, d] (frozen trunk output); valid: [B, L]."""
        key_pad = (valid <= 0)                              # [B, L]
        h = latents
        for block in self.blocks:
            h = self._run_block(block, h, key_pad)
        return self.out(self.norm(h))                        # [B, L, bins]


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class MiniSimpleFoldDiT(nn.Module):
    """Residue trunk + velocity head (+ optional pLDDT head).

    forward(esm_tokens, x_t, t, valid, x1_prev=None, segment_ids=None)
      -> {"velocity": [B, L, 3], "latents": [B, L, d], "plddt_logits": ...}

    ``esm_tokens`` are the projected ESM-2 features (``project_esm``),
    computed once per unique protein by the caller and expanded across
    multi-copy noise/rotation copies.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        d = m.d_model
        self.d_model = d
        self.n_heads = m.n_heads
        self.head_dim = d // m.n_heads
        assert d % m.n_heads == 0
        self.use_pair_bias = m.use_pair_bias
        self.use_plddt_head = m.use_plddt_head
        # SO(3)-chiral inputs: signed pair orientation in the bias stream
        # + multi-scale signed triple products in the 1D token stream.
        self.use_chiral_pair_bias = bool(getattr(m, "use_chiral_pair_bias",
                                                 True))
        self.use_chiral_1d = bool(getattr(m, "use_chiral_1d", True))
        # Global-anchor SO(3) I/O adapter: strictly equivariant input
        # encoder + polar/axial velocity head (replaces the
        # non-equivariant Fourier(x_t) encoder and Linear(d -> 3)
        # readout; all anchor geometry in fp32).
        self.so3_equivariant = bool(getattr(m, "so3_equivariant", False))
        self.num_anchors = int(getattr(m, "num_anchors", 16))
        # Phase-9 SO(3)-equivariant self-conditioning (model.use_self_cond
        # + flow.self_cond_prob): forward() always accepts fixed-shape
        # x1_prev [B, L, 3] + has_prev [B, 1, 1] so torch.compile sees
        # zero graph breaks.
        self.use_self_cond = bool(getattr(m, "use_self_cond", False))
        if self.so3_equivariant:
            if self.num_anchors % 2 != 0:
                raise ValueError("model.num_anchors must be even")
            self.so3_input = GlobalAnchorSO3Encoder(
                d, self.num_anchors, use_self_cond=self.use_self_cond)
            self.so3_head = SO3VelocityHead(d, self.num_anchors)

        # Frozen ESM-2 projection: LN -> Linear -> SiLU -> Linear.
        # esm_dim is configurable (1280 = ESM2-650M Layer-33, 2560 =
        # ESM2-3B Layer-36; Phase-9 B_esm3b).
        self.esm_dim = int(getattr(m, "esm_dim", EMBED_DIM))
        self.esm_norm = nn.LayerNorm(self.esm_dim)
        self.esm_proj = nn.Sequential(
            nn.Linear(self.esm_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.esm_dropout = float(getattr(m, "esm_dropout", 0.0))
        # Phase-9 A_seqpair: 21-dim restype one-hot summed into the
        # static token stream once per unique protein.
        self.use_restype = bool(getattr(m, "use_restype", False))
        if self.use_restype:
            self.restype_embed = nn.Linear(RESTYPE_DIM, d)
        # Phase-9 A_seqpair / B_apc: static pair bias computed ONCE per
        # unique protein BEFORE B_c expansion.
        self.use_seq_pair_bias = bool(getattr(m, "use_seq_pair_bias", False))
        self.use_apc_contacts = bool(getattr(m, "use_apc_contacts", False))
        if self.use_seq_pair_bias or self.use_apc_contacts:
            self.static_pair = StaticPairBiasEncoder(
                d, m.n_heads, int(getattr(m, "seq_pair_dim", 64)),
                int(getattr(m, "seq_pair_rank", 32)),
                int(getattr(m, "apc_rbf_bins", 8)),
                use_apc=self.use_apc_contacts,
                use_seq=self.use_seq_pair_bias)

        # Noisy-coordinate encoder (REPLACED by the strictly invariant
        # GlobalAnchorSO3Encoder when so3_equivariant); parallel
        # self-conditioning encoder is built ONLY when self-conditioning
        # is enabled (strict SimpleFold default: self_cond_prob 0.0 ->
        # no dead parameters).
        if not self.so3_equivariant:
            self.coord_enc = FourierCoordEncoder(d, m.n_freqs)
        if self.use_chiral_1d:
            self.chiral_enc = Chiral1DEncoder(d)
        self.has_self_cond = bool(getattr(cfg.flow, "self_cond_prob", 0.0) > 0)
        if self.has_self_cond:
            self.self_cond_enc = FourierCoordEncoder(d, m.n_freqs)

        self.time_embed = SinusoidalTimeEmbed(d)
        if self.use_pair_bias:
            self.pair_bias = PairBiasEncoder(
                m.n_heads, m.rbf_bins, m.rbf_max_dist, m.rel_sep_clamp,
                m.pair_hidden, use_chiral=self.use_chiral_pair_bias,
                use_global_chiral=self.so3_equivariant,
                use_self_cond=self.use_self_cond,
                coord_scale=float(cfg.data.coord_scale))

        self.blocks = nn.ModuleList([
            DiTBlock(d, m.n_heads, int(m.ffn_mult * d), m.dropout,
                     use_qk_norm=m.use_qk_norm)
            for _ in range(m.n_layers)
        ])
        # Final AdaLN: shift/scale from the timestep embedding.
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_out = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.ada_out.weight)
        nn.init.zeros_(self.ada_out.bias)
        # Zero-init velocity projection (DiT convention; the ONLY zero-init
        # in the output path -- see flow_folding memory: double zero-init
        # permanently disconnects a trunk). Replaced by the zero-init
        # SO3VelocityHead coefficient Linear when so3_equivariant.
        if not self.so3_equivariant:
            self.vel_head = nn.Linear(d, 3)
            nn.init.zeros_(self.vel_head.weight)
            nn.init.zeros_(self.vel_head.bias)

        if self.use_plddt_head:
            self.plddt_head = PLddtHead(d, m.plddt_heads, m.plddt_bins)

    # ------------------------------------------------------------------
    def project_esm(self, esm_emb: torch.Tensor,
                    restype: Optional[torch.Tensor] = None,
                    valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[B, L, esm_dim] (any dtype) -> [B, L, d_model] static tokens.

        Called ONCE per unique protein per step (before multi-copy
        expansion); fp32 so the projection is exact and copy-invariant.
        With model.use_restype, the 21-dim one-hot restype projection
        is summed in (masked to 0 on padding). With model.esm_dropout >
        0, light dropout is applied on the token stream (training only).
        """
        tokens = self.esm_proj(self.esm_norm(esm_emb.float()))
        if self.use_restype and restype is not None:
            oh = F.one_hot(restype.long().clamp(0, UNK_INDEX),
                           num_classes=RESTYPE_DIM).float()
            proj = self.restype_embed(oh)
            if valid is not None:
                proj = proj * valid[..., None].float()
            tokens = tokens + proj
        if self.esm_dropout > 0.0 and self.training:
            tokens = F.dropout(tokens, self.esm_dropout, self.training)
        return tokens

    # ------------------------------------------------------------------
    def compute_static_pair_bias(self, esm_tokens: torch.Tensor,
                                  valid: torch.Tensor,
                                  apc: Optional[torch.Tensor] = None
                                  ) -> Optional[torch.Tensor]:
        """Static sequence/APC pair bias, ONCE per unique protein
        [B_p, L, L, n_heads] (BEFORE B_c expansion / the sampling loop).

        Returns None when neither use_seq_pair_bias nor
        use_apc_contacts is enabled (bit-compatible Phase-<=8 path).
        ``train.py`` may install ``_compiled_static_pair`` (a
        torch.compile wrapper of ``self.static_pair`` -- parameters are
        SHARED, so EMA / state_dict on the uncompiled tree are
        unaffected) so the encoder runs fused instead of as a long
        eager launch sequence.
        """
        if not (self.use_seq_pair_bias or self.use_apc_contacts):
            return None
        fn = getattr(self, "_compiled_static_pair", None)
        if fn is None:
            fn = self.static_pair
        with torch.autocast(device_type=esm_tokens.device.type,
                            enabled=False):
            return fn(esm_tokens.float(), valid.float(), apc)

    # ------------------------------------------------------------------
    def forward(self, esm_tokens: torch.Tensor, x_t: torch.Tensor,
                t: torch.Tensor, valid: torch.Tensor,
                x1_prev: Optional[torch.Tensor] = None,
                has_prev: Optional[torch.Tensor] = None,
                segment_ids: Optional[torch.Tensor] = None,
                static_bias: Optional[torch.Tensor] = None,
                residue_index: Optional[torch.Tensor] = None,
                ) -> Dict[str, torch.Tensor]:
        """esm_tokens: [B, L, d]; x_t: [B, L, 3] fp32; t: [B] in [0, 1].

        ``x1_prev`` / ``has_prev``: fixed-shape self-conditioning inputs
        ([B, L, 3] fp32, [B, 1, 1] 0.0/1.0; has_prev = 0 -> exact zero
        contribution). ``segment_ids``: [B, L] long (prefix-sum
        unbroken-segment ids); None -> one unbroken segment.
        ``static_bias``: [B, H, L, L] additive attention bias computed
        ONCE per unique protein by the caller (sequence pair bias +
        APC contacts). ``residue_index``: [B, L] long TRUE sequence
        positions (spatial crops) feeding the pair-bias relative
        separation and RoPE.
        """
        B, L, _ = x_t.shape
        device = x_t.device

        anchor_unit = None
        if self.so3_equivariant:
            # Strictly SO(3)-invariant global-anchor input features
            # (fp32 island); the raw non-equivariant Fourier(x_t)
            # encoder is REPLACED. The trunk sees only invariant
            # tokens -> the whole DiT is strictly SO(3)-invariant.
            with torch.autocast(device_type=device.type, enabled=False):
                inv_tokens, a0, anchor_unit = self.so3_input(
                    x_t.float(), valid.float(), esm_tokens.float(),
                    x1_prev=x1_prev, has_prev=has_prev)
                tokens = esm_tokens + inv_tokens.to(esm_tokens.dtype)
                if self.use_chiral_1d:
                    tokens = tokens + self.chiral_enc(
                        x_t.float(), valid.float(),
                        segment_ids).to(tokens.dtype)
        else:
            tokens = esm_tokens + self.coord_enc(x_t, valid)
            if self.use_chiral_1d:
                with torch.autocast(device_type=device.type, enabled=False):
                    tokens = tokens + self.chiral_enc(x_t.float(),
                                                      valid.float(),
                                                      segment_ids).to(tokens.dtype)
            if x1_prev is not None:
                gate = (has_prev.to(tokens.dtype)
                        if has_prev is not None else 1.0)
                tokens = tokens + self.self_cond_enc(x1_prev, valid) * gate

        attn_bias = None
        if self.use_pair_bias:
            with torch.autocast(device_type=device.type, enabled=False):
                D_t = torch.cdist(x_t.float(), x_t.float()) \
                    * self.cfg.data.coord_scale
                attn_bias = self.pair_bias(
                    D_t, valid.float(),
                    x_t.float() if (self.use_chiral_pair_bias
                                    or self.pair_bias.use_global_chiral)
                    else None,
                    segment_ids,
                    global_anchor=(anchor_unit[:, 0]
                                   if anchor_unit is not None else None),
                    x1_prev=x1_prev, has_prev=has_prev,
                    residue_index=residue_index,
                    static_bias=static_bias)
        elif static_bias is not None:
            raise ValueError(
                "static pair bias requires model.use_pair_bias (the bias "
                "is fused inside the PairBiasEncoder fp32 island)")

        t_emb = self.time_embed(t)
        if residue_index is not None:
            cos, sin = rope_cos_sin(L, self.head_dim,
                                    self.cfg.model.rope_base, device,
                                    positions=residue_index)
            cos = cos[:, None]                              # [B, 1, L, half]
            sin = sin[:, None]
        else:
            cos, sin = rope_cos_sin(L, self.head_dim, self.cfg.model.rope_base,
                                    device)
            cos = cos[None, None]
            sin = sin[None, None]

        h = tokens
        for block in self.blocks:
            h = block(h, t_emb, attn_bias, valid, cos, sin)

        shift, scale = self.ada_out(t_emb).chunk(2, dim=-1)
        h = self.norm_out(h) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        latents = h * valid[..., None]
        if self.so3_equivariant:
            # Equivariant polar + axial readout (fp32 island): the
            # velocity is a linear combination of equivariant basis
            # vectors with invariant scalar coefficients.
            with torch.autocast(device_type=device.type, enabled=False):
                velocity = self.so3_head(h.float(), x_t.float(),
                                         valid.float())       # [B, L, 3]
        else:
            # Non-equivariant readout (Phase-10 NE benchmark): masked
            # AND strictly zero-CoM over valid residues -- x1_hat and
            # the ODE/SDE trajectories stay centered (the sampler
            # re-centers x after every step, so the mean-translation
            # component of v is dead weight; matches SO3VelocityHead).
            velocity = self.vel_head(h) * valid[..., None]       # [B, L, 3]
            denom_v = valid.sum(dim=1).clamp(min=1.0)
            mean_v = (velocity.sum(dim=1) / denom_v[:, None])[:, None, :]
            velocity = (velocity - mean_v) * valid[..., None]

        out = {"velocity": velocity, "latents": latents}
        if self.use_plddt_head:
            out["plddt_logits"] = self.plddt_head(latents.detach(), valid)
        return out


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
