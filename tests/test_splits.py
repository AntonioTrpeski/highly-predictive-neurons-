"""Tests for contiguous-time block cross-validation splits."""

from __future__ import annotations

import numpy as np

from predictive_neurons.splits import make_splits


def test_contiguous_time_splits_keep_blocks_disjoint():
    n_blocks = 20
    y = np.tile(np.arange(16), n_blocks)
    blocks = np.repeat(np.arange(n_blocks), 16)
    splits = make_splits(y, blocks, strategy="contiguous_time", n_splits=5)

    assert len(splits) == 5
    seen_test = set()
    for tr, te in splits:
        assert set(blocks[tr]).isdisjoint(set(blocks[te]))
        assert len(np.unique(y[te])) == 16
        seen_test.update(te.tolist())
    assert len(seen_test) == len(y)
