"""Token-budget batch sampler grouping proteins of similar length."""

from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


class MaxTokensBatchSampler(Sampler):
    """Infinite sampler: shuffle, sort megabatches by length, pack to a token budget.

    A batch is closed when `max_len_in_batch * (n + 1)` would exceed `max_tokens`,
    which keeps padding waste low for sequences of similar length.
    """

    def __init__(self, lengths, max_tokens: int = 2500, megabatch_size: int = 10000,
                 shuffle: bool = True, seed: int = 42):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.max_tokens = int(max_tokens)
        self.megabatch_size = int(megabatch_size)
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)
        self.indices = np.arange(len(self.lengths))

    def __iter__(self):
        while True:
            order = self.rng.permutation(self.indices) if self.shuffle else self.indices
            for i in range(0, len(order), self.megabatch_size):
                mega = order[i: i + self.megabatch_size]
                mega = mega[np.argsort(self.lengths[mega], kind="stable")]

                # Pack similar lengths together into token-budget micro-batches.
                batches, batch, batch_max = [], [], 0
                for idx in mega:
                    length = int(self.lengths[idx])
                    if batch and max(batch_max, length) * (len(batch) + 1) > self.max_tokens:
                        batches.append(batch)
                        batch, batch_max = [int(idx)], length
                    else:
                        batch.append(int(idx))
                        batch_max = max(batch_max, length)
                if batch:
                    batches.append(batch)

                # CRITICAL: shuffle the packed micro-batches before yielding.
                # Without this, batches stream in length-sorted order (longest
                # first), producing periodic length-bias waves in tokens/step
                # and in the distogram loss (long-range pairs are upweighted).
                if self.shuffle:
                    self.rng.shuffle(batches)
                yield from batches

    def __len__(self):
        return int(self.lengths.sum() // self.max_tokens + 1)
