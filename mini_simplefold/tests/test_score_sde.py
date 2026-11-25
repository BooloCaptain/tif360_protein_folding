"""Score & SDE algebra: drift identity, zero-CoM preservation, oracle ODE."""

from __future__ import annotations

import math

import pytest
import torch

from mini_simplefold.flow import (
    apply_rotation, ode_grid, random_proper_rotation, sample, sde_drift,
    stable_sde_coeffs, zero_com,
)

from conftest import make_cfg


class _OracleModel(torch.nn.Module):
    """Mock trunk returning the oracle field v* = (x1 - x_t)/(1 - t).

    This field is constant along its own trajectories (v* = -(x0 - x1)),
    so Euler integration is EXACT on any time grid from ANY x0.
    """

    def __init__(self, x1):
        super().__init__()
        self.x1 = x1          # [B, L, 3]
        self.use_plddt_head = False
        self.use_pair_bias = False

    def forward(self, esm_tokens, x_t, t, valid, x1_prev=None,
                segment_ids=None, has_prev=None, static_bias=None,
                residue_index=None):
        v = (self.x1 - x_t) / (1.0 - t[:, None, None]).clamp(min=1e-6)
        return {"velocity": v, "latents": None}


def test_sde_drift_matches_half_w_times_score():
    """The (1-t)-cancelled SCORE DRIFT equals (1/2) w_eff s_theta to < 1e-5.

    Full Langevin drift v + score_term with score_term = c_eff (t v - x_t);
    the identity under test is score_term == (1/2) w_eff s_theta with the
    EXACT matching diffusion w_eff = 2(1-t) c_eff (stable_sde_coeffs,
    uncapped regime c_eff = c_raw) and s = (t v - x_t)/(1-t) -- the
    (1-t) factors cancel exactly, so drift and noise share one w_eff
    and the marginal Fokker-Planck SDE identity is preserved.
    """
    torch.manual_seed(0)
    B, L = 4, 12
    x_t = torch.randn(B, L, 3)
    v = torch.randn(B, L, 3)
    eta, w_scale = 0.05, 1.0
    dt = 1e-3                      # cap = 0.5/dt = 500 >> c_raw: uncapped
    for t_val in [0.05, 0.2, 0.5, 0.8, 0.95]:
        t = torch.full((B,), t_val)
        c_eff, w_eff = stable_sde_coeffs(t_val, dt, eta, w_scale)
        assert c_eff == w_scale / (2.0 * (t_val + eta))   # uncapped
        drift = sde_drift(x_t, v, t, c_eff)
        score_term = drift - v
        # Uncancelled reference: (1/2) w_eff s with s = (t v - x_t)/(1 - t).
        s = (t[:, None, None] * v - x_t) / (1.0 - t_val)
        ref = 0.5 * w_eff * s
        assert torch.allclose(score_term, ref, atol=1e-5), \
            f"drift mismatch at t={t_val}: max " \
            f"{(score_term - ref).abs().max().item():.2e}"


def test_zero_com_preserved_across_sde_steps():
    """CoM over valid residues stays ~0 across Langevin steps."""
    torch.manual_seed(1)
    B, L = 3, 16
    valid = torch.ones(B, L)
    valid[0, :5] = 0                      # ragged validity
    x = zero_com(torch.randn(B, L, 3), valid)
    cfg = make_cfg()
    model = _OracleModel(torch.randn(B, L, 3))
    tokens = torch.zeros(B, L, 4)
    for k in range(5):
        t = torch.full((B,), 0.1 + 0.15 * k)
        v = model(tokens, x, t, valid)["velocity"]
        xi = zero_com(torch.randn(B, L, 3), valid)
        dt = 0.15
        c_eff, _ = stable_sde_coeffs(0.1 + 0.15 * k, dt, cfg.flow.sde_eta)
        x = x + dt * sde_drift(x, v, t, c_eff) \
            + 0.05 * math.sqrt(dt) * xi
        x = zero_com(x, valid)
        com = (x * valid[..., None]).sum(1) / valid.sum(1)[:, None]
        assert com.abs().max() < 1e-5


def test_oracle_ode_converges_exactly():
    """ODE sampler with v* = (x1 - x_t)/(1 - t) converges EXACTLY to
    coord_scale * x1 from a random x0 (Euler is exact on any grid because
    the field is constant along trajectories). x1 is zero-CoM, matching
    the data convention (the sampler re-centers after every step)."""
    torch.manual_seed(2)
    B, L = 2, 24
    valid = torch.ones(B, L)
    x1 = zero_com(torch.randn(B, L, 3), valid)
    model = _OracleModel(x1)
    cfg = make_cfg()
    tokens = torch.zeros(B, L, 4)
    out = sample(model, tokens, valid, cfg, num_samples=1, sampler="ode",
                 steps=25)
    pred = out[:, 0]
    assert torch.allclose(pred, x1 * cfg.data.coord_scale, atol=1e-3), \
        f"max err {(pred - x1 * 10.0).abs().max().item():.2e}"


def test_oracle_final_step_clean_estimate():
    """x_t + (1 - t)(x1 - eps) == x1 identically (final-step algebra)."""
    torch.manual_seed(3)
    for t_val in [0.3, 0.7, 0.99]:
        x1 = torch.randn(5, 3)
        eps = torch.randn(5, 3)
        x_t = t_val * x1 + (1 - t_val) * eps
        est = x_t + (1 - t_val) * (x1 - eps)
        assert torch.allclose(est, x1, atol=1e-6)


def test_grid_dense_near_one():
    """t_k = 1 - (1 - k/K)^1.5 grid is denser near t = 1 than uniform."""
    grid = ode_grid(50, 1.5).tolist()
    assert abs(grid[0]) < 1e-6 and abs(grid[-1] - 1.0) < 1e-6
    # Spacing in the last quarter vs the first quarter.
    late = sum(grid[i + 1] - grid[i] for i in range(37, 50))
    early = sum(grid[i + 1] - grid[i] for i in range(0, 13))
    assert late < early


def test_random_proper_rotation_determinant():
    R = random_proper_rotation(64, torch.device("cpu"))
    det = torch.linalg.det(R)
    assert torch.allclose(det, torch.ones_like(det), atol=1e-5)
    # Orthogonality.
    eye = torch.eye(3).expand(64, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    # Distinctness (uniform-ish sampling never repeats 64 draws).
    assert len({tuple(r.flatten().tolist()) for r in R}) == 64


def test_rotation_preserves_centering():
    x = zero_com(torch.randn(4, 10, 3), torch.ones(4, 10))
    R = random_proper_rotation(4, torch.device("cpu"))
    xr = apply_rotation(x, R)
    assert xr.sum(dim=1).abs().max() < 1e-5
