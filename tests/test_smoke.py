"""Smoke tests for config loading and angle discretization."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from predictive_neurons.config import Config
from predictive_neurons.data import angles_to_classes


def test_load_configs():
    root = Path(__file__).parents[1] / "configs"
    for name in ("v1_all.yaml", "v1_rop.yaml", "all_areas.yaml"):
        cfg = Config.load(root / name)
        assert cfg.cv.strategy == "contiguous_time"
        assert cfg.cv.n_splits == 5


def test_angles_to_classes():
    angles = np.arange(0.0, 360.0, 22.5)
    classes = angles_to_classes(angles)
    assert np.array_equal(classes, np.arange(16))
    assert angles_to_classes(np.array([359.0]))[0] == 0
