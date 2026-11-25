"""Diagnostic grid: which spec-provided knob unlocks rotation-commitment?

Single protein, full SO(3) rotation ON, full training_step loss. Sweeps:
  A. baseline (spec defaults)
  B. lambda_lddt 5.0 (stronger 1-step-estimate supervision)
  C. t_logit_sigma 0.5 (more mid-t mass where the gate lives)
  D. self_cond_prob 0.5 (iterative symmetry breaking)
  E. B + C combined
Reports ODE / SDE(tau=0.01) sample TM after 1500 steps.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from mini_simplefold.config import Config
from mini_simplefold.models.simplefold_dit import MiniSimpleFoldDiT
from mini_simplefold.data import ProteinFlowMonomerDataset
from mini_simplefold.cache_esm import Layer33CacheReader
from mini_simplefold.flow import build_multicopy_batch, sample, training_step
from lora_baseline.evaluation.metrics import kabsch_align, calculate_tm_score


def main():
    device = torch.device("cuda")
    base_cfg = Config()
    base_cfg.data.parsed_dir = "mini_simplefold/parsed"
    ds = ProteinFlowMonomerDataset(base_cfg, "train")
    reader = Layer33CacheReader("mini_simplefold/cache_mini", "train")
    pos = reader.meta["limit_indices"][0]
    item = ds[pos]
    L = item["length"]
    esm = torch.from_numpy(
        np.array(reader.rows(0, seq=ds.sequence(pos)), copy=True)
    ).view(torch.bfloat16)[None].to(device)
    coords = torch.tensor(item["coords"])[None].to(device)
    valid = torch.tensor(item["mask_1d"])[None].to(device)
    seg = torch.zeros(1, L, dtype=torch.long, device=device)
    true_np = coords[0].cpu().numpy()
    v_np = valid[0].cpu().numpy() > 0

    def run(tag, mutate):
        cfg = Config()
        cfg.data.parsed_dir = "mini_simplefold/parsed"
        mutate(cfg)
        torch.manual_seed(0)
        model = MiniSimpleFoldDiT(cfg).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for step in range(1500):
            mc = build_multicopy_batch(model, coords, valid, esm, cfg)
            out = training_step(model, mc, coords, seg, cfg)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tokens = model.project_esm(esm)
        res = []
        for sampler, tau in (("ode", 0.0), ("sde", 0.01)):
            g = torch.Generator(device=device)
            g.manual_seed(3)
            o = sample(model, tokens, valid, cfg, num_samples=4,
                       sampler=sampler, tau=tau, steps=50, generator=g)
            tms = []
            for k in range(4):
                p = o[0, k].cpu().numpy()[v_np]
                tv = true_np[v_np]
                tms.append(calculate_tm_score(kabsch_align(tv, p), tv))
            res.append(f"{sampler}{' tau=' + str(tau) if tau else ''}:"
                       f" TM {np.mean(tms):.3f}")
        print(f"{tag}: vel {out['loss_vel'].item():.3f} "
              f"lddt {out['loss_lddt'].item():.3f} | " + " | ".join(res),
              flush=True)
        del model
        torch.cuda.empty_cache()

    run("A baseline      ", lambda c: None)
    run("B lddt=5        ", lambda c: setattr(c.flow, "lambda_lddt", 5.0))
    run("C sigma=0.5     ", lambda c: setattr(c.flow, "t_logit_sigma", 0.5))
    run("D selfcond=0.5  ", lambda c: setattr(c.flow, "self_cond_prob", 0.5))
    run("E lddt5+sig0.5  ", lambda c: (setattr(c.flow, "lambda_lddt", 5.0),
                                       setattr(c.flow, "t_logit_sigma", 0.5)))


if __name__ == "__main__":
    main()
