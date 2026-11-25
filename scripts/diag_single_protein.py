"""Diagnostic: can the DiT memorize ONE protein's velocity field?

Full-size model, one protein, B_c copies with rotation ON/OFF, fixed eps
per step. Success signal: loss_vel falls well below the v=0 baseline and
the 1-step clean estimate at t=0.9 reaches low lDDT loss (structure
visible). Run with PYTHONPATH=. from the repo root.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from mini_simplefold.config import Config
from mini_simplefold.flow import (
    build_multicopy_batch, per_residue_lddt, sample_timesteps, smooth_lddt_loss,
    training_step, zero_com,
)
from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT

from mini_simplefold.data import ProteinFlowMonomerDataset


def main():
    device = torch.device("cuda")
    cfg = Config()
    cfg.data.parsed_dir = "mini_simplefold/parsed"
    ds = ProteinFlowMonomerDataset(cfg, "train")
    item = ds[0]
    L = item["length"]
    coords = torch.tensor(item["coords"])[None]          # [1, L, 3]
    valid = torch.tensor(item["mask_1d"])[None]
    esm_emb = torch.zeros(1, L, 1280).to(torch.bfloat16)  # no ESM signal:
    # isolate pure geometric memorization.
    seq = ds.sequence(0)

    for rot_on in (False, True):
        torch.manual_seed(0)
        model = MiniSimpleFoldDiT(cfg).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        cfg2 = Config()
        cfg2.training.num_copies = 4
        cfg2.flow.t_unif_mix = 0.2
        coords_d = coords.to(device)
        valid_d = valid.to(device)
        seg = torch.zeros(1, L, dtype=torch.long, device=device)
        base = None
        for step in range(400):
            mc = build_multicopy_batch(model, coords_d, valid_d, esm_emb.to(device), cfg2)
            if not rot_on:
                # Override: identity rotation (isolate the rotation-ambiguity
                # factor).
                mc["x1"] = zero_com(coords_d, valid_d).repeat_interleave(
                    4, dim=0) / cfg.data.coord_scale
                mc["v_target"] = mc["x1"] - mc["eps"]
                mc["x_t"] = mc["t"][:, None, None] * mc["x1"] + \
                    (1 - mc["t"][:, None, None]) * mc["eps"]
            out = training_step(model, mc, coords_d, seg, cfg2)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            opt.step()
            if step % 100 == 0 or step == 399:
                with torch.no_grad():
                    # 1-step estimate quality at t = 0.9.
                    t_hi = torch.full((4,), 0.9, device=device)
                    x_t_hi = 0.9 * mc["x1"][:4] + 0.1 * mc["eps"][:4]
                    o = model(mc["esm_tokens"][:4], x_t_hi, t_hi, mc["valid"][:4])
                    x1_hat = x_t_hi + 0.1 * o["velocity"]
                    lddt = smooth_lddt_loss(
                        x1_hat * 10.0, coords_d.repeat_interleave(4, dim=0),
                        mc["valid"][:4]).mean().item()
                print(f"rot={rot_on} step {step:3d} loss {out['loss'].item():.3f} "
                      f"vel {out['loss_vel'].item():.3f} "
                      f"lddt_loss(t=0.9) {lddt:.3f}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
