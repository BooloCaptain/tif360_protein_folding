"""Full LoRA-ESM2 folding model: 1D Gaussian geometry track + 2D distogram track.

Architecture (per the baseline specification):
  1. ESM-2 650M with LoRA on the last N layers produces final-layer reps
     [B, L, 1280] and symmetrized attention maps [B, L, L, 120].
  2. 1D track: reps -> GaussianGeometryHead -> [B, L, 8] (mu/logvar for
     theta, tau, d) -> differentiable NeRF -> [B, L, 3] coordinates.
  3. 2D track: reps -> h_left/h_right (d_pair) ->
        z_ij = h_i^left + h_j^right + (h_i^left * h_j^right) / sqrt(d_pair)
     plus LayerNorm(Linear(attn maps)) and clamped relative position embeddings,
     then a GELU MLP distogram head with symmetrized logits. With
     attn_extract_layers == 0 the attention term is omitted entirely and the
     pair track is the outer-product features + relative positions only.

Note: the legacy model REPLACED the outer-product pair track with the projected
attention maps; this baseline ADDS them, per the specification.
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn

from ..config import Config
from .esm2_lora import ESM2LoRABackbone, ESM2_650M_DIM, ESM2_650M_HEADS
from .heads import DistogramHead, GaussianGeometryHead
from .nerf import angles_to_coords


class LoRAESM2FoldingModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.backbone = ESM2LoRABackbone(cfg.lora, cfg.model)

        d_pair = cfg.model.d_pair
        self.d_pair = d_pair

        # 2D pair track.
        self.pair_proj_left = nn.Linear(ESM2_650M_DIM, d_pair)
        self.pair_proj_right = nn.Linear(ESM2_650M_DIM, d_pair)
        # Attention-map projection: only exists when attention maps are
        # extracted (attn_extract_layers > 0). With 0 extracted layers the
        # distogram track runs on the outer-product pair features + relative
        # position embeddings alone (no ESM-2 attention term).
        self.attn_channels = cfg.model.attn_extract_layers * ESM2_650M_HEADS
        if self.attn_channels > 0:
            self.attn_map_proj = nn.Linear(self.attn_channels, d_pair, bias=False)
            self.attn_norm = nn.LayerNorm(d_pair)
        else:
            self.attn_map_proj = None
            self.attn_norm = None
        self.rel_pos_emb = nn.Embedding(2 * cfg.model.rel_pos_clamp + 1, d_pair)
        nn.init.normal_(self.rel_pos_emb.weight, mean=0.0, std=0.02)
        self.pair_norm = nn.LayerNorm(d_pair)
        self.disto_head = DistogramHead(d_pair=d_pair, bins=cfg.model.disto_bins)

        # 1D geometry track.
        self.geometry_head = GaussianGeometryHead(
            d_in=ESM2_650M_DIM, hidden=cfg.model.geom_hidden
        )

    # -- forward ---------------------------------------------------------
    def forward(self, tokens: torch.Tensor):
        """tokens: [B, L] (pad = 1). Returns (pred_1d [B, L, 8], disto_logits [B, L, L, bins])."""
        reps, attn = self.backbone(tokens)
        return self._heads(reps, attn)

    def forward_from_trunk(self, trunk_hidden: torch.Tensor,
                           padding_mask: torch.Tensor):
        """Cached mode: heads on precomputed frozen-trunk features.

        Args:
          trunk_hidden: [B, T, 1280] bf16 rows from the full-length cache,
            already sliced to [BOS, crop residues, EOS] per sample and padded
            to T = L_pad + 2 (same multiple-of-64 convention as live mode).
          padding_mask: [B, T] bool, True on padding rows.
        Returns the same tuple as `forward`.
        """
        reps, attn = self.backbone.forward_tail(trunk_hidden, padding_mask)
        return self._heads(reps, attn)

    def _heads(self, reps: torch.Tensor, attn: torch.Tensor):
        B, L, _ = reps.shape

        # ---- 2D pair track ----
        left = self.pair_proj_left(reps)
        right = self.pair_proj_right(reps)
        pair = left.unsqueeze(2) + right.unsqueeze(1)
        pair = pair + (left.unsqueeze(2) * right.unsqueeze(1)) / math.sqrt(self.d_pair)

        if self.attn_map_proj is not None:
            attn_sym = (attn + attn.transpose(1, 2)) / 2.0
            pair = pair + self.attn_norm(self.attn_map_proj(attn_sym))

        positions = torch.arange(L, device=reps.device)
        offsets = torch.clamp(
            positions.unsqueeze(1) - positions.unsqueeze(0),
            -self.cfg.model.rel_pos_clamp, self.cfg.model.rel_pos_clamp,
        ) + self.cfg.model.rel_pos_clamp
        pair = pair + self.rel_pos_emb(offsets).unsqueeze(0)

        pair = self.pair_norm(pair)
        disto_logits = self.disto_head(pair)

        # ---- 1D geometry track ----
        pred_1d = self.geometry_head(reps)

        return pred_1d, disto_logits

    # -- helpers -----------------------------------------------------------
    def predict_coords(self, pred_1d: torch.Tensor) -> torch.Tensor:
        """NeRF reconstruction from the Gaussian head means. Keep in fp32."""
        pred_means = torch.cat(
            [pred_1d[..., 0:2], pred_1d[..., 3:5], pred_1d[..., 6:7]], dim=-1
        )
        return angles_to_coords(pred_means.float())

    def head_parameters(self) -> List[nn.Parameter]:
        head_modules = [
            self.pair_proj_left, self.pair_proj_right, self.attn_map_proj,
            self.attn_norm, self.rel_pos_emb, self.pair_norm, self.disto_head,
            self.geometry_head,
        ]
        head_modules = [m for m in head_modules if m is not None]
        seen = set()
        params = []
        for m in head_modules:
            for p in m.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def trainable_parameters(self) -> List[nn.Parameter]:
        return self.backbone.trainable_parameters() + self.head_parameters()


def build_model(cfg: Config) -> LoRAESM2FoldingModel:
    return LoRAESM2FoldingModel(cfg)
