"""5-Atom Hierarchical SimpleFold (Phase-10 NE3, SimpleFold Sec. 2.3 / Table 5).

Fine -> coarse -> fine hierarchy around the residue trunk:

  1. Atom Input Encoding (N_a = 5 * L atoms, canonical order
     [N, CA, C, O, vCB]):
       FourierCoordEncoder(x_t_atoms) + Linear(3 -> d_a)(ref_pos) +
       learned 5-atom-type embedding. ``ref_pos`` is the ideal
       unrotated L-amino-acid reference conformer centered at
       CA = 0, scaled by 1/5 (SimpleFold Appendix A).
  2. Atom Encoder: 1 DiT-style block (d_a = 256, 4 heads, QK-Norm,
     SwiGLU, AdaLN-Zero) under a LOCAL sequence-neighborhood attention
     mask (atom at residue i attends to atoms of residues |i - j| <=
     atom_window) with 4D AXIAL RoPE: head_dim = 64 split into 4 equal
     16-dim quarters rotated by [ref_x, ref_y, ref_z, res_idx].
  3. Grouping: masked average-pool of the 5 atom tokens per residue ->
     Linear(d_a -> d_model); + projected frozen ESM2-3B tokens +
     optional Chiral1DEncoder on the CA channel.
  4. Residue Trunk: PairBiasEncoder + DiTBlock stack (d_model = 512,
     12 layers, 16 heads, QK-Norm, SwiGLU, 1D RoPE, AdaLN-Zero) on the
     residue-level CA coordinates (20 distance RBFs + clamped |i - j| +
     signed local-binormal s_ij; so3_equivariant: false).
  5. Ungrouping + skip: Linear(d_model -> d_a), broadcast each residue
     token to its 5 atoms, ADD the Atom Encoder output skip, run the
     1-block symmetric Atom Decoder (same local mask + 4D axial RoPE),
     final AdaLN, zero-init Linear(d_a -> 3) velocity readout, masked
     + strictly zero-CoM over all valid atoms.

All atom geometry runs in fp32 islands (matching simplefold_dit
conventions); the residue trunk runs under the caller's autocast.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .simplefold_dit import (
    Chiral1DEncoder, DiTBlock, FourierCoordEncoder, PairBiasEncoder,
    QKNorm, SinusoidalTimeEmbed, rope_cos_sin,
)

# Canonical bb5 atom order.
BB5_ORDER = ("N", "CA", "C", "O", "vCB")
CA_IDX = 1
N_ATOMS = 5

# Ideal L-amino-acid local geometry (A / degrees): N-CA 1.458,
# CA-C 1.525, C-O 1.231, angle(N, CA, C) = 111.2, angle(CA, C, O) =
# 120.8, O in the N-CA-C plane on the far side of N.
_IDEAL_N_CA = 1.458
_IDEAL_CA_C = 1.525
_IDEAL_C_O = 1.231
_IDEAL_ANGLE_N_CA_C = 111.2
_IDEAL_ANGLE_CA_C_O = 120.8
VCB_A, VCB_B, VCB_C = -0.58273431, 0.56802827, -0.54067466


def ideal_bb5_ref(scale: float = 1.0 / N_ATOMS) -> torch.Tensor:
    """Ideal [N, CA, C, O, vCB] reference conformer, CA at origin [5, 3].

    Scaled by 1/5 (SimpleFold Appendix A reference-conformer scaling).
    """
    ca = np.zeros(3, dtype=np.float64)
    n = np.array([_IDEAL_N_CA, 0.0, 0.0])
    ang = math.radians(_IDEAL_ANGLE_N_CA_C)
    c = _IDEAL_CA_C * np.array([math.cos(ang), math.sin(ang), 0.0])
    # O: in the N-CA-C plane, angle(CA, C, O) fixed, far side from N.
    u_ca = (ca - c) / np.linalg.norm(ca - c)
    u_n = (n - c) / np.linalg.norm(n - c)
    u_perp = u_n - (u_n @ u_ca) * u_ca
    u_perp = u_perp / (np.linalg.norm(u_perp) + 1e-9)
    a2 = math.radians(_IDEAL_ANGLE_CA_C_O)
    d_o = math.cos(a2) * u_ca - math.sin(a2) * u_perp
    o = c + _IDEAL_C_O * d_o
    # Deterministic L-amino-acid virtual CB.
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    vcb = VCB_A * a + VCB_B * b + VCB_C * cc + ca
    ref = np.stack([n, ca, c, o, vcb]) * scale
    return torch.tensor(ref, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 4D axial RoPE (SimpleFold Section 2.3)
# ---------------------------------------------------------------------------
def axial_rope_cos_sin(positions: torch.Tensor, head_dim: int,
                        base: float = 10000.0):
    """4D axial RoPE tables.

    positions: [Na, 4] fp32 -- per-atom [ref_x, ref_y, ref_z, res_idx].
    head_dim is split into 4 equal quarters; quarter q is rotated by
    positions[:, q] with half-split RoPE of head_dim/4 dims.
    Returns (cos, sin) each [Na, 4, head_dim // 8].
    """
    quarter = head_dim // 4
    half = quarter // 2
    inv = base ** (-torch.arange(half, device=positions.device,
                                dtype=torch.float32) / half)
    angles = positions.float()[..., None] * inv[None, :]   # [Na, 4, half]
    return angles.cos(), angles.sin()


def apply_axial_rope(x: torch.Tensor, cos: torch.Tensor,
                     sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, Na, head_dim]; cos/sin: [Na, 4, half] -> rotated x.

    Each 16-dim quarter is split into two 8-dim halves and rotated by
    its own axial position (half-split RoPE per quarter).
    """
    B, H, Na, head_dim = x.shape
    quarter = head_dim // 4
    xq = x.view(B, H, Na, 4, 2, quarter // 2)
    x1, x2 = xq[..., 0, :], xq[..., 1, :]
    cos = cos[None, None]                                  # [1, 1, Na, 4, h]
    sin = sin[None, None]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-2).reshape(B, H, Na, head_dim)


# ---------------------------------------------------------------------------
# Atom block (local attention + 4D axial RoPE + AdaLN-Zero)
# ---------------------------------------------------------------------------
class AtomBlock(nn.Module):
    """1 DiT-style block over atoms with a LOCAL residue-window mask.

    Mirrors DiTBlock (QK-Norm, SwiGLU, AdaLN-Zero, zero-gated
    residuals, padded-row safety) but applies 4D axial RoPE and the
    precomputed local attention mask instead of the global 1D path.
    """

    def __init__(self, d_a: int, n_heads: int, ffn_hidden: int,
                 dropout: float = 0.0, use_qk_norm: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_a // n_heads
        self.norm1 = nn.LayerNorm(d_a, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_a, elementwise_affine=False)
        self.qkv = nn.Linear(d_a, 3 * d_a)
        self.qk_norm = QKNorm(self.head_dim) if use_qk_norm else None
        self.attn_out = nn.Linear(d_a, d_a)
        self.ff_gate = nn.Linear(d_a, ffn_hidden, bias=False)
        self.ff_up = nn.Linear(d_a, ffn_hidden, bias=False)
        self.ff_down = nn.Linear(ffn_hidden, d_a, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.ada = nn.Linear(d_a, 6 * d_a)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor,
                attn_mask: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> torch.Tensor:
        """h [B, Na, d_a]; attn_mask [B, Na, Na] bool (True = masked
        key, DiTBlock convention); cos/sin [Na, 4, half]."""
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(
            t_emb).chunk(6, dim=-1)
        x = self.norm1(h) * (1.0 + scale_a[:, None, :]) + shift_a[:, None, :]
        qkv = self.qkv(x)
        B, Na, _ = qkv.shape
        q, k, v = qkv.view(B, Na, 3, self.n_heads,
                           self.head_dim).permute(2, 0, 3, 1, 4)
        if self.qk_norm is not None:
            q = self.qk_norm(q)
            k = self.qk_norm(k)
        q = apply_axial_rope(q, cos, sin)
        k = apply_axial_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask[:, None])
        out = out.transpose(1, 2).reshape(B, Na, -1)
        out = self.attn_out(out)
        h = h + self.dropout(gate_a[:, None, :] * out)
        x = self.norm2(h) * (1.0 + scale_m[:, None, :]) + shift_m[:, None, :]
        ff = self.ff_down(self.dropout(F.silu(self.ff_gate(x)) * self.ff_up(x)))
        h = h + self.dropout(gate_m[:, None, :] * ff)
        return h


def local_atom_mask(valid_res: torch.Tensor, L: int,
                    window: int = 16) -> torch.Tensor:
    """[B, Na, Na] bool mask, True = masked-out key (DiTBlock convention).

    valid_res: [B, L]. Atom at residue i attends to atoms of valid
    residues j with |i - j| <= window. Padded query rows keep their own
    diagonal allowed (softmax NaN guard).
    """
    device = valid_res.device
    Na = L * N_ATOMS
    valid_atoms = valid_res.float().repeat_interleave(N_ATOMS, dim=1)
    ri = torch.arange(L, device=device)
    win = (ri[:, None] - ri[None, :]).abs() <= int(window)   # [L, L]
    atom_win = win.repeat_interleave(N_ATOMS, 0) \
        .repeat_interleave(N_ATOMS, 1)                        # [Na, Na]
    key_pad = valid_atoms <= 0                                # [B, Na]
    mask = (~atom_win)[None] | key_pad[:, None, :]            # [B, Na, Na]
    eye = torch.eye(Na, device=device, dtype=torch.bool)
    pad_q = key_pad
    allow_diag = pad_q[:, :, None] & eye[None]
    return mask & ~allow_diag


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class SimpleFoldBB5(nn.Module):
    """5-atom hierarchical SimpleFold (NE3).

    forward(esm_tokens, x_atoms, t, valid_res, segment_ids=None)
      -> {"velocity": [B, L, 5, 3], "latents": [B, L, d_model]}

    ``esm_tokens``: projected frozen ESM2-3B features (project_esm),
    computed once per unique protein by the caller. ``x_atoms``:
    [B, L, 5, 3] fp32 normalized (zero-CoM over all valid atoms,
    / coord_scale). ``valid_res``: [B, L].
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
        self.use_chiral_1d = bool(getattr(m, "use_chiral_1d", True))
        self.use_chiral_pair_bias = bool(getattr(m, "use_chiral_pair_bias",
                                                 True))
        self.atom_window = int(getattr(m, "atom_window", 16))
        d_a = int(getattr(m, "atom_dim", 256))
        self.d_a = d_a
        self.atom_heads = int(getattr(m, "atom_heads", 4))
        assert d_a % self.atom_heads == 0
        assert (d_a // self.atom_heads) % 8 == 0, \
            "4D axial RoPE needs head_dim divisible by 8"

        # Frozen ESM projection (same recipe as MiniSimpleFoldDiT).
        self.esm_dim = int(getattr(m, "esm_dim", 1280))
        self.esm_norm = nn.LayerNorm(self.esm_dim)
        self.esm_proj = nn.Sequential(
            nn.Linear(self.esm_dim, d), nn.SiLU(), nn.Linear(d, d))

        # Atom input encoding.
        self.register_buffer("ref_pos", ideal_bb5_ref())      # [5, 3]
        self.ref_proj = nn.Linear(3, d_a)
        self.atom_type_embed = nn.Embedding(N_ATOMS, d_a)
        self.atom_coord_enc = FourierCoordEncoder(d_a, m.n_freqs)

        # Atom Encoder / Decoder (1 block each, symmetric).
        self.atom_time = SinusoidalTimeEmbed(d_a)
        self.atom_enc = AtomBlock(d_a, self.atom_heads,
                                  int(m.ffn_mult * d_a), m.dropout,
                                  use_qk_norm=m.use_qk_norm)
        self.atom_dec = AtomBlock(d_a, self.atom_heads,
                                  int(m.ffn_mult * d_a), m.dropout,
                                  use_qk_norm=m.use_qk_norm)

        # Grouping / ungrouping.
        self.group_proj = nn.Linear(d_a, d)
        self.ungroup_proj = nn.Linear(d, d_a)

        # Residue trunk.
        if self.use_chiral_1d:
            self.chiral_enc = Chiral1DEncoder(d)
        self.time_embed = SinusoidalTimeEmbed(d)
        if self.use_pair_bias:
            self.pair_bias = PairBiasEncoder(
                m.n_heads, m.rbf_bins, m.rbf_max_dist, m.rel_sep_clamp,
                m.pair_hidden, use_chiral=self.use_chiral_pair_bias,
                use_global_chiral=False, use_self_cond=False,
                coord_scale=float(cfg.data.coord_scale))
        self.blocks = nn.ModuleList([
            DiTBlock(d, m.n_heads, int(m.ffn_mult * d), m.dropout,
                     use_qk_norm=m.use_qk_norm)
            for _ in range(m.n_layers)
        ])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_out = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.ada_out.weight)
        nn.init.zeros_(self.ada_out.bias)

        # Atom Decoder output head: final AdaLN + zero-init velocity.
        self.atom_norm_out = nn.LayerNorm(d_a, elementwise_affine=False)
        self.atom_ada_out = nn.Linear(d_a, 2 * d_a)
        nn.init.zeros_(self.atom_ada_out.weight)
        nn.init.zeros_(self.atom_ada_out.bias)
        self.vel_head = nn.Linear(d_a, 3)
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

    # ------------------------------------------------------------------
    def project_esm(self, esm_emb: torch.Tensor,
                    restype: Optional[torch.Tensor] = None,
                    valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[B, L, esm_dim] -> [B, L, d_model] static residue tokens."""
        return self.esm_proj(self.esm_norm(esm_emb.float()))

    # ------------------------------------------------------------------
    def forward(self, esm_tokens: torch.Tensor, x_atoms: torch.Tensor,
                t: torch.Tensor, valid_res: torch.Tensor,
                segment_ids: Optional[torch.Tensor] = None,
                ) -> Dict[str, torch.Tensor]:
        B, L, A, _ = x_atoms.shape
        assert A == N_ATOMS
        device = x_atoms.device
        Na = L * N_ATOMS
        valid_res = valid_res.float()
        valid_atoms = valid_res.repeat_interleave(N_ATOMS, dim=1)  # [B, Na]

        xa = x_atoms.float().reshape(B, Na, 3)
        with torch.autocast(device_type=device.type, enabled=False):
            # ---- atom input encoding (fp32 island) ----
            atom_types = torch.arange(N_ATOMS, device=device)
            type_emb = self.atom_type_embed(atom_types)          # [5, d_a]
            ref_emb = self.ref_proj(self.ref_pos.to(xa.dtype))   # [5, d_a]
            # Per-atom static embedding, gathered by atom type (n % 5).
            atom_type_of = torch.arange(Na, device=device) % N_ATOMS
            static = (type_emb + ref_emb)[atom_type_of]          # [Na, d_a]
            tokens_a = self.atom_coord_enc(xa, valid_atoms) + static[None]
            tokens_a = tokens_a * valid_atoms[..., None]

            # 4D axial RoPE positions: [ref_x, ref_y, ref_z, res_idx].
            res_idx = (torch.arange(Na, device=device) // N_ATOMS).float()
            ref = self.ref_pos.to(device)                        # [5, 3]
            # Residue-major atom layout: atom n lives at residue n // 5,
            # type n % 5 -> tile the reference conformer per residue.
            pos = torch.cat([
                ref[None].expand(L, N_ATOMS, 3).reshape(Na, 3),
                res_idx[:, None]], dim=-1)                       # [Na, 4]
            cos, sin = axial_rope_cos_sin(pos, self.d_a // self.atom_heads,
                                          self.cfg.model.rope_base)
            mask_a = local_atom_mask(valid_res, L, self.atom_window)

            t_emb_a = self.atom_time(t)
            h_a = self.atom_enc(tokens_a, t_emb_a, mask_a, cos, sin)
            h_a = h_a * valid_atoms[..., None]

            # ---- grouping (masked mean over the 5 atoms per residue) ----
            h_res_a = h_a.view(B, L, N_ATOMS, self.d_a).mean(dim=2)
            h_res = self.group_proj(h_res_a) * valid_res[..., None]
            tokens = esm_tokens + h_res.to(esm_tokens.dtype)
            if self.use_chiral_1d:
                ca = xa.view(B, L, N_ATOMS, 3)[:, :, CA_IDX]      # [B, L, 3]
                tokens = tokens + self.chiral_enc(
                    ca, valid_res, segment_ids).to(tokens.dtype)

        # ---- residue trunk (caller autocast) ----
        attn_bias = None
        if self.use_pair_bias:
            with torch.autocast(device_type=device.type, enabled=False):
                ca = xa.view(B, L, N_ATOMS, 3)[:, :, CA_IDX].float()
                D_t = torch.cdist(ca, ca) * self.cfg.data.coord_scale
                attn_bias = self.pair_bias(D_t, valid_res, x_t=ca,
                                           segment_ids=segment_ids)
        t_emb = self.time_embed(t)
        cos_r, sin_r = rope_cos_sin(L, self.head_dim,
                                    self.cfg.model.rope_base, device)
        h = tokens
        for block in self.blocks:
            h = block(h, t_emb, attn_bias, valid_res,
                      cos_r[None, None], sin_r[None, None])
        shift, scale = self.ada_out(t_emb).chunk(2, dim=-1)
        h = self.norm_out(h) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        latents = h * valid_res[..., None]

        # ---- ungrouping + skip -> atom decoder -> velocity ----
        with torch.autocast(device_type=device.type, enabled=False):
            res_tok = self.ungroup_proj(h.float())               # [B, L, d_a]
            res_tok = res_tok[:, :, None, :].expand(
                B, L, N_ATOMS, self.d_a).reshape(B, Na, self.d_a)
            h_d = res_tok + h_a                                  # skip
            h_d = self.atom_dec(h_d, t_emb_a, mask_a, cos, sin)
            h_d = h_d * valid_atoms[..., None]
            shift_a, scale_a = self.atom_ada_out(t_emb_a).chunk(2, dim=-1)
            h_d = self.atom_norm_out(h_d) * (1.0 + scale_a[:, None, :]) \
                + shift_a[:, None, :]
            v = self.vel_head(h_d) * valid_atoms[..., None]      # [B, Na, 3]
            # Strictly zero-CoM over ALL valid atoms.
            denom = valid_atoms.sum(dim=1).clamp(min=1.0)
            mean = (v.sum(dim=1) / denom[:, None])[:, None, :]
            v = (v - mean) * valid_atoms[..., None]

        return {"velocity": v.view(B, L, N_ATOMS, 3), "latents": latents}
