"""One-off equivalence check: manual layer-loop forward vs. the original
monolithic `esm_model(..., need_head_weights=True)` call.

Run: python scripts/check_esm_forward_equiv.py
"""
from __future__ import annotations

import numpy as np
import torch

from lora_baseline.config import Config
from lora_baseline.models.esm2_lora import ESM2LoRABackbone, ESM2_650M_LAYERS
from lora_baseline.data.dataset import ESM_AA_TO_IDX, collate_fn


def make_batch(B=3, L=96, seed=0):
    rng = np.random.RandomState(seed)
    aas = list(ESM_AA_TO_IDX.values())
    items = []
    for b in range(B):
        length = L - 20 * b  # unequal lengths -> exercises the padding mask
        tokens = np.array(rng.choice(aas, size=length), dtype=np.int64)
        items.append({
            "tokens": tokens,
            "mask_1d": np.ones(length, dtype=np.float32),
            "mask_3d": np.ones(length, dtype=np.float32),
            "angles": np.zeros((length, 4), dtype=np.float32),
            "distances": np.full((length,), 3.8, dtype=np.float32),
            "coords": np.zeros((length, 3), dtype=np.float32),
            "dssp_str": "H" * length,
        })
    return collate_fn(items)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()  # defaults: 6 LoRA layers, extract_layers=6
    backbone = ESM2LoRABackbone(cfg.lora, cfg.model).to(device)
    backbone.eval()  # dropout off -> deterministic

    batch = make_batch()
    tokens = batch["tokens"].to(device)

    with torch.no_grad():
        # --- new manual path ---------------------------------------------------
        reps_new, attn_new = backbone(tokens)

        # --- original monolithic path (verbatim from the old forward) ---------
        B, L = tokens.shape
        esm_tokens = backbone._add_special_tokens(tokens)
        out = backbone.esm_model(
            esm_tokens,
            repr_layers=[backbone.num_layers],
            need_head_weights=True,
        )
        reps_old = out["representations"][backbone.num_layers][:, 1: L + 1, :]
        attn_old = out["attentions"][:, -backbone.extract_layers:, :, 1: L + 1, 1: L + 1]
        B_a, n_ext, n_heads, _, _ = attn_old.shape
        attn_old = attn_old.reshape(B_a, n_ext * n_heads, L, L).permute(0, 2, 3, 1)

    for name, a, b in (("reps", reps_old, reps_new), ("attn", attn_old, attn_new)):
        diff = (a - b).abs().max().item()
        rel = diff / max(a.abs().max().item(), 1e-9)
        print(f"{name}: shape {tuple(a.shape)}  max|old-new| = {diff:.3e}  rel = {rel:.3e}")
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), f"{name} MISMATCH"
    print("PASS: manual layer-loop forward is numerically identical.")


if __name__ == "__main__":
    main()
