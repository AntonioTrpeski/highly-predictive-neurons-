"""Tests that all selection methods recover planted informative neurons."""

from __future__ import annotations

import numpy as np

from predictive_neurons.selection import rank_neurons


def _planted_dataset(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_samples, n_neurons, n_classes = 320, 40, 4
    y = np.tile(np.arange(n_classes), n_samples // n_classes)
    X = rng.normal(0, 1.0, size=(n_samples, n_neurons)).astype(np.float32)
    # Plant 4 strongly tuned neurons (columns 0..3), one per class.
    for c in range(n_classes):
        X[y == c, c] += 3.5
    return X, y


def test_selectors_recover_planted_neurons():
    X, y = _planted_dataset()
    planted = {0, 1, 2, 3}
    for method in ("anova_f", "mutual_info", "l2", "l1"):
        ranking = rank_neurons(X, y, method=method, l1_c=0.2, l2_c=0.2, seed=0)
        assert set(ranking[:4].tolist()) == planted, f"{method} failed to recover planted neurons"
