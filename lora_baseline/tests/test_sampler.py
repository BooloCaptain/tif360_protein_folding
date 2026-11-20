"""Regression test: packed micro-batches must be shuffled before yielding.

The original sampler streamed micro-batches in length-sorted order (longest
first), causing periodic sawtooth waves in tokens/step and distogram loss.
"""

from __future__ import annotations

import numpy as np

from ..data import MaxTokensBatchSampler


def _batch_max_lengths(sampler, n_batches: int):
    out = []
    for batch in sampler:
        out.append(max(sampler.lengths[b] for b in batch))
        if len(out) >= n_batches:
            break
    return out


def test_batches_not_yielded_in_sorted_order():
    lengths = np.repeat([200, 150, 100, 50, 30], 40)  # 200 proteins
    sampler = MaxTokensBatchSampler(lengths, max_tokens=2500,
                                     megabatch_size=200, shuffle=True, seed=42)
    maxes = _batch_max_lengths(sampler, 60)
    diffs = np.diff(maxes)
    # A sorted stream would be strictly non-increasing for the whole megabatch.
    assert (diffs > 0).sum() > 5, (
        f"Micro-batches appear to be yielded in length-sorted order: {maxes[:10]}..."
    )


def test_sampler_deterministic_given_seed():
    lengths = np.random.RandomState(0).randint(20, 300, size=500)
    s1 = MaxTokensBatchSampler(lengths, max_tokens=2500, seed=7)
    s2 = MaxTokensBatchSampler(lengths, max_tokens=2500, seed=7)
    b1 = [b for _, b in zip(range(20), s1)]
    b2 = [b for _, b in zip(range(20), s2)]
    assert b1 == b2, "Same seed must produce the same batch sequence"


def test_token_budget_respected():
    lengths = np.random.RandomState(1).randint(20, 300, size=500)
    sampler = MaxTokensBatchSampler(lengths, max_tokens=2500,
                                     megabatch_size=500, shuffle=True, seed=3)
    for batch, _ in zip(sampler, range(30)):
        budget = max(lengths[b] for b in batch) * len(batch)
        assert budget <= 2500, f"Batch exceeds token budget: {budget}"
