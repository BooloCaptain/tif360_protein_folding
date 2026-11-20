"""Minimal, dependency-free LoRA adapter for nn.Linear modules.

The adapter wraps (not replaces) the frozen base linear so the original
weights stay untouched in the state dict. Only `lora_A`/`lora_B` require
gradients, which keeps optimizer state and checkpoints tiny (~50 MB).

Future probabilistic extensions (MC Dropout, Deep Ensembles) can subclass
`LoRALinear` or stack independent adapters without touching the pipeline.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """y = base(x) + scaling * B(A(dropout(x))), with base frozen."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0,
                 dropout: float = 0.05):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        self.scaling = alpha / rank

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)  # start as identity (no-op adapter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling

    def extra_repr(self) -> str:
        return (f"rank={self.lora_A.out_features}, "
                f"alpha={self.scaling * self.lora_A.out_features:.0f}, "
                f"in={self.base.in_features}, out={self.base.out_features}")


def inject_lora_into_esm2(
    esm_model: nn.Module,
    layer_indices: Sequence[int],
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_modules: Iterable[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
) -> list:
    """Wrap the attention projections of the given ESM-2 layers with LoRA.

    Returns the list of injected LoRALinear modules (for train-mode handling).
    """
    injected = []
    for idx in layer_indices:
        attn = esm_model.layers[idx].self_attn
        for name in target_modules:
            base = getattr(attn, name)
            if isinstance(base, LoRALinear):
                continue
            adapter = LoRALinear(base, rank=rank, alpha=alpha, dropout=dropout)
            setattr(attn, name, adapter)
            injected.append(adapter)
    return injected
