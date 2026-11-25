"""Deep-ensemble Law-of-Total-Variance identity + risk-coverage."""

from __future__ import annotations

import numpy as np
import torch

from mini_simplefold.eval_ensemble import (
    lotv_pairwise, lotv_per_residue, protein_ensemble_metrics,
    risk_coverage,
)


def test_lotv_pairwise_identity():
    """Total == Aleatoric + Epistemic exactly (< 1e-5) on random ensembles."""
    rng = np.random.RandomState(0)
    for M, K, N in [(2, 4, 8), (3, 5, 12), (5, 16, 16)]:
        D = np.abs(rng.randn(M, K, N, N))
        D = 0.5 * (D + np.transpose(D, (0, 1, 3, 2)))   # symmetric distances
        out = lotv_pairwise(D)
        gap = abs(out["total_d"] - out["aleatoric_d"] - out["epistemic_d"])
        assert gap < 1e-5, f"LoTV identity gap {gap:.2e} (M={M}, K={K})"


def test_lotv_per_residue_identity():
    rng = np.random.RandomState(1)
    X = rng.randn(4, 6, 10, 3)
    out = lotv_per_residue(X)
    gap = np.abs(out["total_msd"] - out["aleatoric_msd"]
                 - out["epistemic_msd"]).max()
    assert gap < 1e-5


def test_lotv_degenerate_cases():
    # Identical samples: everything is 0.
    X = np.ones((3, 4, 8, 3))
    out = lotv_per_residue(X)
    assert float(out["total_msd"].max()) < 1e-12
    # K = 1 (deterministic models): aleatoric == 0, epistemic == total.
    rng = np.random.RandomState(2)
    D = np.abs(rng.randn(3, 1, 6, 6))
    D = 0.5 * (D + np.transpose(D, (0, 1, 3, 2)))
    o = lotv_pairwise(D)
    assert o["aleatoric_d"] == 0.0
    assert abs(o["total_d"] - o["epistemic_d"]) < 1e-8


def test_risk_coverage_monotone_and_counts():
    rng = np.random.RandomState(3)
    n = 50
    tm = rng.rand(n)
    conf = tm + 0.05 * rng.randn(n)      # confidence correlates with TM
    table = risk_coverage(tm, conf)
    assert [row["coverage"] for row in table] == [1.0, 0.8, 0.6, 0.4, 0.2]
    assert table[0]["n_proteins"] == 50 and table[-1]["n_proteins"] == 10
    tms = [row["mean_tm"] for row in table]
    # Perfectly ranked confidence: retained-mean TM is non-decreasing as
    # coverage shrinks (top-confidence subsets score at least as high).
    assert all(b >= a - 1e-12 for a, b in zip(tms, tms[1:]))
    # Anti-confidence ranking degrades.
    table_bad = risk_coverage(tm, -conf)
    assert table_bad[-1]["mean_tm"] <= table[-1]["mean_tm"] + 1e-12


def test_protein_ensemble_metrics_two_models():
    """Model 0 samples near the truth, model 1 is a displaced/blurred
    twin: epistemic > 0, aleatoric reflects within-model spread."""
    rng = np.random.RandomState(4)
    N = 24
    true = rng.randn(N, 3) * 5.0
    m0 = [true + 0.01 * rng.randn(N, 3) for _ in range(3)]   # tight
    m1 = [true + 2.0 + 0.5 * rng.randn(N, 3) for _ in range(3)]  # off
    met = protein_ensemble_metrics([m0, m1], true)
    assert met["tm_per_model_mean"][0] > met["tm_per_model_mean"][1]
    assert met["epistemic_rmsf_mean"] > 0
    assert met["aleatoric_rmsf_mean"] > 0
    # LoTV identity on the per-residue decomposition.
    tot = met["_total_msd"]
    ale = met["_aleatoric_msd"]
    epi = met["_epistemic_msd"]
    assert np.abs(tot - ale - epi).max() < 1e-5
    # Calibration: uncertainty correlates with true error on model 1's
    # displaced region (constant offset -> no per-residue signal; just
    # require finite correlations).
    assert np.isfinite(met["spearman_total_vs_err"])
