"""Paper-aligned SDE sampler: log grid, w(t)=0 landing, per-step CoM."""

from __future__ import annotations

import pytest
import torch

import mini_simplefold.flow as flow
from mini_simplefold.flow import (
    sample, sampler_grid, stable_sde_coeffs, zero_com,
)

from conftest import make_cfg


class _OracleModel(torch.nn.Module):
    """v* = (x1 - x_t)/(1 - t): Euler-exact on ANY grid from ANY x0."""

    def __init__(self, x1):
        super().__init__()
        self.x1 = x1
        self.use_plddt_head = False
        self.use_pair_bias = False

    def forward(self, esm_tokens, x_t, t, valid, x1_prev=None,
                segment_ids=None, has_prev=None, static_bias=None,
                residue_index=None):
        v = (self.x1 - x_t) / (1.0 - t[:, None, None]).clamp(min=1e-6)
        return {"velocity": v, "latents": None}


def test_log_grid_two_decade_active_plus_landing():
    """Phase-8 stable grid: S - 1 geometric steps span the ACTIVE
    interval u = 1 - t from (1 - t_eps) down to u_min = 0.01 (t = 0.99),
    then ONE deterministic landing step from t = 0.99 to 1.0. The
    Phase-<=7 4-decade grid placed t = 0.99 at k = S/2 (half the steps
    wasted where w = 0) with dt_0 = 0.045; the active grid halves it."""
    t_eps = 1e-4
    for S in (50, 100, 200):
        g = sampler_grid(S, "log", t_eps).tolist()
        assert len(g) == S + 1
        assert abs(g[0] - t_eps) < 1e-9          # starts at t_eps, never 0
        assert abs(g[S - 1] - 0.99) < 1e-6       # last ACTIVE node: t=0.99
        assert g[S] == 1.0                        # landing step pinned to 1
        assert all(b > a for a, b in zip(g, g[1:]))   # strictly ascending
        # No interior node inside the w = 0 zone [0.99, 1): every active
        # step has w(t) > 0 (the old grid had ~S/2 of them).
        assert all(t < 0.99 for t in g[:S - 1])
    # Step-0 size halved vs the 4-decade grid (0.045 -> ~0.023 at S=200).
    g = sampler_grid(200, "log", t_eps).tolist()
    dt0 = g[1] - g[0]
    assert dt0 < 0.025, f"dt_0 not halved: {dt0:.4f}"
    # Denser near t = 1 within the active interval: last-quarter active
    # spacing < first-quarter spacing.
    late = sum(g[i + 1] - g[i] for i in range(150, 199))
    early = sum(g[i + 1] - g[i] for i in range(0, 50))
    assert late < early


def test_sde_stability_cap_every_step():
    """1 - dt * c_eff >= 0.5 strictly at EVERY active step for
    S in {50, 100, 200} (the Phase-7 collapse had
    1 - dt_0/(t_0 + eta) = -3.45: Euler sign-flipped x_t at step 0)."""
    t_eps, eta, w_scale = 1e-4, 0.05, 1.0
    for S in (50, 100, 200):
        g = sampler_grid(S, "log", t_eps).tolist()
        for k in range(S):
            t_val, dt = g[k], g[k + 1] - g[k]
            c_eff, w_eff = stable_sde_coeffs(t_val, dt, eta, w_scale)
            if t_val >= 0.99:
                assert c_eff == 0.0 and w_eff == 0.0   # deterministic
                continue
            assert 1.0 - dt * c_eff >= 0.5 - 1e-12, \
                f"S={S} k={k} t={t_val:.4f}: 1 - dt*c = " \
                f"{1.0 - dt * c_eff:.4f} < 0.5"


def test_sde_drift_diffusion_consistency():
    """Exact Fokker-Planck consistency: the SAME w_eff drives the drift
    (through c_eff) and the noise magnitude, w_eff == 2*(1-t)*c_eff,
    including in the capped regime (c_eff = 0.5/dt)."""
    eta, w_scale = 0.05, 1.0
    for t_val, dt in [(1e-4, 0.023), (0.05, 0.02), (0.5, 0.01),
                     (0.9, 0.005), (1e-4, 0.0045)]:
        c_eff, w_eff = stable_sde_coeffs(t_val, dt, eta, w_scale)
        assert abs(w_eff - 2.0 * (1.0 - t_val) * c_eff) < 1e-15
        c_raw = w_scale / (2.0 * (t_val + eta))
        assert c_eff == min(c_raw, 0.5 / dt)
    # t >= 0.99: w_eff == 0 exactly (deterministic landing).
    for t_val in (0.99, 0.995, 1.0):
        c_eff, w_eff = stable_sde_coeffs(t_val, 0.01, eta, w_scale)
        assert c_eff == 0.0 and w_eff == 0.0


def test_power_grid_backwards_compatible():
    g = sampler_grid(50, "power", 1e-4, 1.5).tolist()
    assert abs(g[0]) < 1e-9 and abs(g[-1] - 1.0) < 1e-9


def test_sde_w_zero_for_t_above_099(monkeypatch):
    """w(t) = 0 for t >= 0.99: the Langevin score drift (and noise) is
    NEVER invoked at grid nodes >= 0.99 -- those steps are deterministic
    Euler updates for a clean landing on the data manifold."""
    calls = []
    orig = flow.sde_drift

    def spy(x_t, v, t, c_eff):
        calls.append(float(t[0]))
        return orig(x_t, v, t, c_eff)

    monkeypatch.setattr(flow, "sde_drift", spy)
    torch.manual_seed(0)
    B, L = 2, 16
    valid = torch.ones(B, L)
    model = _OracleModel(torch.randn(B, L, 3))
    cfg = make_cfg()
    cfg.flow.sampler = "sde"
    sample(model, torch.zeros(B, L, 4), valid, cfg, num_samples=1,
           sampler="sde", steps=100)
    grid = sampler_grid(100, cfg.flow.time_grid, cfg.flow.t_eps).tolist()
    assert calls, "SDE mode must invoke the drift somewhere"
    # Every drift call happened strictly below the w(t)=0 cutoff, and
    # every grid node >= 0.99 was skipped by the drift path.
    assert max(calls) < 0.99
    assert any(t >= 0.99 for t in grid[:-1])   # the grid does reach the
    # deterministic landing zone, so the test is meaningful.


def test_sde_recenters_com_after_every_step():
    """A velocity field with a huge nonzero CoM still yields samples whose
    CoM is re-centered to 0 at EVERY step (the model itself asserts the
    incoming x_t is zero-CoM; any missed re-centering raises)."""

    class _ComAssertModel(_OracleModel):
        def forward(self, esm_tokens, x_t, t, valid, x1_prev=None,
                    segment_ids=None, has_prev=None, static_bias=None,
                    residue_index=None):
            com = (x_t * valid[..., None]).sum(1) / valid.sum(1)[:, None]
            assert com.abs().max() < 1e-4, \
                f"non-zero CoM entering step: {com.abs().max():.2e}"
            v = torch.full_like(x_t, 3.0)      # constant nonzero-mean field
            return {"velocity": v, "latents": None}

    torch.manual_seed(1)
    B, L = 2, 16
    valid = torch.ones(B, L)
    valid[0, :5] = 0
    model = _ComAssertModel(torch.randn(B, L, 3))
    cfg = make_cfg()
    out = sample(model, torch.zeros(B, L, 4), valid, cfg, num_samples=1,
                 sampler="sde", steps=30)
    com = (out[:, 0] * valid[..., None].cpu()).sum(1) / \
        valid.sum(1)[:, None]
    assert com.abs().max() < 1e-4


def test_oracle_converges_on_log_grid():
    """Exact oracle field converges on the paper log grid (Euler-exact).
    x1 is zero-CoM (data convention; the sampler re-centers every step)."""
    torch.manual_seed(2)
    B, L = 2, 24
    valid = torch.ones(B, L)
    x1 = zero_com(torch.randn(B, L, 3), valid)
    model = _OracleModel(x1)
    cfg = make_cfg()
    out = sample(model, torch.zeros(B, L, 4), valid, cfg, num_samples=1,
                 sampler="ode", steps=200)
    assert torch.allclose(out[:, 0], x1 * cfg.data.coord_scale, atol=1e-3)


def test_oracle_sde_converges_low_tau():
    """Low-tau SDE on the oracle field lands near x1 (Langevin noise is
    small; the deterministic landing zone finishes the job)."""
    torch.manual_seed(3)
    B, L = 2, 24
    valid = torch.ones(B, L)
    x1 = zero_com(torch.randn(B, L, 3), valid)
    model = _OracleModel(x1)
    cfg = make_cfg()
    cfg.flow.tau = 0.01
    out = sample(model, torch.zeros(B, L, 4), valid, cfg, num_samples=1,
                 sampler="sde", tau=0.01, steps=200)
    err = (out[:, 0] - x1 * cfg.data.coord_scale).norm(dim=-1).mean()
    assert float(err) < 0.5, f"oracle SDE landing error {float(err):.2e}"
