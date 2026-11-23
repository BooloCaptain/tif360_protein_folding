"""ESM-2 (650M) backbone with LoRA on the last N layers and gradient-carrying
attention-map extraction.

Key differences from the legacy `FrozenESMEmbedder`:
  * The ESM forward is driven manually, layer by layer. The frozen trunk
    (everything below the LoRA / attention-extract range) runs under
    `torch.no_grad()` and discards its attention weights; the LoRA layers run
    with grad enabled, so gradients flow only through the adapters.
  * fair-esm computes attention eagerly (explicit softmax), so the extracted
    attention maps are differentiable -- the 2D distogram loss backpropagates
    into the LoRA adapters through them.
  * The base model is pinned to eval mode (dropout off) while LoRA dropout
    follows the surrounding module's training mode.
"""

from __future__ import annotations

import functools
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import esm

from ..config import LoRAConfig, ModelConfig
from .lora import inject_lora_into_esm2

ESM2_650M_LAYERS = 33
ESM2_650M_HEADS = 20
ESM2_650M_DIM = 1280
ESM_BOS_IDX = 0
ESM_EOS_IDX = 2
ESM_PAD_IDX = 1


class ESM2LoRABackbone(nn.Module):
    """Frozen ESM-2 650M + LoRA adapters on the last N transformer layers."""

    def __init__(self, lora_cfg: LoRAConfig, model_cfg: ModelConfig):
        super().__init__()
        self.lora_cfg = lora_cfg
        self.model_cfg = model_cfg
        self.num_layers = ESM2_650M_LAYERS
        self.extract_layers = int(model_cfg.attn_extract_layers)

        if self.extract_layers < 0 or self.extract_layers > self.num_layers:
            raise ValueError(
                f"model.attn_extract_layers must be in [0, {self.num_layers}], "
                f"got {self.extract_layers}"
            )

        if lora_cfg.num_layers <= 0 or lora_cfg.num_layers > self.num_layers:
            raise ValueError(
                f"lora.num_layers must be in [1, {self.num_layers}], got {lora_cfg.num_layers}"
            )
        self.lora_layer_indices = list(range(self.num_layers - lora_cfg.num_layers, self.num_layers))
        # First layer whose attention maps must survive, and the trunk/tail
        # boundary. Layers below `trunk_end` are pure frozen inference (no
        # grad, no attention retention); the tail runs everything above it.
        # With attn_extract_layers <= lora.num_layers (the default 6/6) the
        # boundary coincides with the first LoRA layer, so the cached trunk
        # output feeds the LoRA layers directly.
        self.attn_start = self.num_layers - self.extract_layers
        self.trunk_end = min(self.attn_start, self.lora_layer_indices[0])

        self.esm_model, self.esm_alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        for p in self.esm_model.parameters():
            p.requires_grad = False

        self.lora_modules = inject_lora_into_esm2(
            self.esm_model,
            layer_indices=self.lora_layer_indices,
            rank=lora_cfg.rank,
            alpha=lora_cfg.alpha,
            dropout=lora_cfg.dropout,
            target_modules=tuple(lora_cfg.target_modules),
        )

        # NOTE: no extra LayerNorm here. ESM-2 already applies
        # emb_layer_norm_after to the final-layer representations, and both
        # consumers (geometry head, pair projections) have their own norms.
        # An extra trainable LayerNorm here would be orphaned from the
        # optimizer (trainable_parameters() returns LoRA only) and would
        # just stack a third consecutive LayerNorm on the 1D track.
        self.attn_channels = self.extract_layers * ESM2_650M_HEADS

        if model_cfg.gradient_checkpointing:
            self._enable_layer_checkpointing(self.lora_layer_indices)

    # -- training-mode handling ---------------------------------------------
    def train(self, mode: bool = True):
        """Keep the frozen base in eval mode; only LoRA adapters follow `mode`."""
        super().train(mode)
        self.esm_model.eval()
        if mode:
            for m in self.lora_modules:
                m.train()
        return self

    # -- gradient checkpointing ----------------------------------------------
    def _enable_layer_checkpointing(self, layer_indices: Sequence[int]) -> None:
        for idx in layer_indices:
            layer = self.esm_model.layers[idx]
            orig_forward = layer.forward

            @functools.wraps(orig_forward)
            def ckpt_forward(x, *args, _orig=orig_forward, **kwargs):
                # No `x.requires_grad` check: the hidden state entering the
                # FIRST LoRA layer has requires_grad=False (everything below
                # is frozen), but the layer's LoRA params do require grad --
                # use_reentrant=False checkpointing handles that fine.
                if torch.is_grad_enabled() and self.training:
                    return checkpoint(_orig, x, *args, use_reentrant=False, **kwargs)
                return _orig(x, *args, **kwargs)

            layer.forward = ckpt_forward

    # -- token plumbing --------------------------------------------------------
    def _add_special_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Insert <bos>/<eos> around the valid region (legacy convention)."""
        B, L = tokens.shape
        esm_tokens = torch.full((B, L + 2), ESM_PAD_IDX, dtype=torch.long,
                                device=tokens.device)
        esm_tokens[:, 0] = ESM_BOS_IDX
        esm_tokens[:, 1: L + 1] = tokens
        valid_lens = (tokens != ESM_PAD_IDX).sum(dim=1)
        esm_tokens[torch.arange(B, device=tokens.device), valid_lens + 1] = ESM_EOS_IDX
        return esm_tokens

    # -- forward -----------------------------------------------------------------
    def forward(self, tokens: torch.Tensor):
        """Returns (reps [B, L, 1280], attn [B, L, L, extract_layers*heads]).

        Live mode: trunk + tail in one call. Numerically identical to the
        monolithic `ESM2.forward` (verified bit-exact), but per-head
        attention maps are retained ONLY for the last `extract_layers`
        layers, the frozen trunk runs under `torch.no_grad()`, and the
        unused `lm_head` projection is skipped.
        """
        hidden, padding_mask = self.forward_trunk(tokens)
        return self.forward_tail(hidden, padding_mask)

    # -- frozen trunk ------------------------------------------------------------
    def forward_trunk(self, tokens: torch.Tensor):
        """Frozen trunk: embedding + layers [0, trunk_end), no grad, no attn.

        Returns (hidden [B, T, 1280], padding_mask [B, T] with True on pad
        rows), where T = tokens.shape[1] + 2 (BOS/EOS added here, EOS at
        valid_len + 1, pads after -- the fair-esm token layout).

        The output is a pure function of `tokens` (all parameters below the
        boundary are frozen), which is what makes it cacheable: the cache
        stores these rows for the FULL uncropped sequence, and training
        slices [BOS, crop, EOS] windows out of them.
        """
        B, L = tokens.shape
        esm_tokens = self._add_special_tokens(tokens)
        esm = self.esm_model

        padding_mask = esm_tokens.eq(esm.padding_idx)  # B, T (T = L + 2)

        # --- embedding stage (identical to ESM2.forward) ----------------------
        x = esm.embed_scale * esm.embed_tokens(esm_tokens)
        if esm.token_dropout:
            x.masked_fill_((esm_tokens == esm.mask_idx).unsqueeze(-1), 0.0)
            mask_ratio_train = 0.15 * 0.8
            src_lengths = (~padding_mask).sum(-1)
            mask_ratio_observed = (esm_tokens == esm.mask_idx).sum(-1).to(x.dtype) / src_lengths
            x = x * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]
        x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))

        # (B, T, E) => (T, B, E)
        x = x.transpose(0, 1)
        # NOTE: the historical `if not padding_mask.any(): padding_mask = None`
        # was removed: .any() on a GPU tensor is a full device sync once per
        # forward, which serializes the CPU/GPU pipeline. Passing an all-False
        # mask instead is bit-identical (fair-esm attention masked_fill is a
        # no-op with no True positions; the embedding zeroing multiplies by
        # 1.0), verified by scripts/check_esm_forward_equiv.py + tests.

        with torch.no_grad():
            for idx in range(self.trunk_end):
                x, _ = esm.layers[idx](
                    x, self_attn_padding_mask=padding_mask, need_head_weights=False,
                )

        hidden = x.transpose(0, 1)  # (T, B, E) => [B, T, E]
        if padding_mask is None:
            padding_mask = torch.zeros((B, L + 2), dtype=torch.bool, device=tokens.device)
        return hidden, padding_mask

    # -- LoRA tail -----------------------------------------------------------------
    def forward_tail(self, hidden: torch.Tensor, padding_mask: Optional[torch.Tensor]):
        """LoRA tail: layers [trunk_end, 33) with per-head attention retention.

        Args:
          hidden: [B, T, 1280] trunk output (BOS at 0, EOS at res_len + 1,
            pads after). May come from `forward_trunk` (live) or from the
            full-length cache (bf16) -- cached bf16 rows are cast to the
            frozen weights' dtype when autocast is off.
          padding_mask: [B, T] bool, True on padding rows (None = no pads).

        Returns (reps [B, T-2, 1280], attn [B, T-2, T-2, extract_layers*heads])
        with padded attention rows/cols zeroed, matching fair-esm.
        """
        esm = self.esm_model
        T = hidden.shape[1]
        # NOTE: `if padding_mask is not None and not padding_mask.any():
        # padding_mask = None` was removed -- .any() on a GPU tensor is a full
        # device sync once per forward (the dominant GPU-idle source: it
        # prevented the CPU from ever running ahead of the GPU). An all-False
        # mask is bit-identical to None downstream (masked_fill no-op in
        # fair-esm attention; the attention zeroing below multiplies by 1.0).
        if hidden.dtype != esm.embed_tokens.weight.dtype and not torch.is_autocast_enabled():
            hidden = hidden.to(esm.embed_tokens.weight.dtype)

        x = hidden.transpose(0, 1)  # (B, T, E) => (T, B, E)

        attn_weights = []
        for idx in range(self.trunk_end, self.num_layers):
            x, attn = esm.layers[idx](
                x, self_attn_padding_mask=padding_mask,
                need_head_weights=idx >= self.attn_start,
            )
            if idx >= self.attn_start:
                # (H, B, T, T) => (B, H, T, T)
                attn_weights.append(attn.transpose(1, 0))

        # --- final layer norm (identical to ESM2.forward) ----------------------
        x = esm.emb_layer_norm_after(x)
        reps = x.transpose(0, 1)[:, 1: T - 1, :]

        if not attn_weights:
            # attn_extract_layers == 0: no attention maps were retained. Keep
            # the uniform [B, L, L, 0] return interface so callers need no
            # special case (the model skips the attention term entirely).
            attn = reps.new_zeros(reps.shape[0], reps.shape[1], reps.shape[1], 0)
            return reps, attn

        # attentions: [B, n_ext, H, T, T] -> zero pad rows/cols, strip bos/eos.
        attentions = torch.stack(attn_weights, 1)
        if padding_mask is not None:
            attention_mask = 1 - padding_mask.type_as(attentions)
            attention_mask = attention_mask.unsqueeze(1) * attention_mask.unsqueeze(2)
            attentions = attentions * attention_mask[:, None, None, :, :]
        attn = attentions[:, :, :, 1: T - 1, 1: T - 1]
        B_a, n_ext, n_heads, L, _ = attn.shape
        attn = attn.reshape(B_a, n_ext * n_heads, L, L).permute(0, 2, 3, 1)
        return reps, attn

    # -- parameter helpers ---------------------------------------------------------
    def lora_parameters(self) -> List[nn.Parameter]:
        return [p for m in self.lora_modules for p in m.parameters() if p.requires_grad]

    def trainable_parameters(self) -> List[nn.Parameter]:
        return self.lora_parameters()
