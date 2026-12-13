"""End-to-end synthetic study test (decoding curve, null significance, ablation, plots)."""

from __future__ import annotations

import numpy as np

from predictive_neurons.config import Config
from predictive_neurons.data import Dataset
from predictive_neurons.evaluation import angular_error_summary, run_study
from predictive_neurons.plots import write_all_plots


def test_angular_error_summary():
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 1, 15, 8])  # exact, +22.5, -22.5, 180
    summary = angular_error_summary(y_true, y_pred)
    assert summary["direction_accuracy"] == 0.25
    assert summary["orientation_accuracy"] == 0.5  # 0 and 8 share orientation
    assert np.isclose(summary["error_fraction_by_deg"]["22.5"], 2 / 3)
    assert np.isclose(summary["error_fraction_by_deg"]["180.0"], 1 / 3)


def test_run_study_end_to_end(tmp_path):
    rng = np.random.default_rng(7)
    n_blocks, n_neurons = 20, 60
    y = np.tile(np.arange(16), n_blocks)
    blocks = np.repeat(np.arange(n_blocks), 16)
    X = rng.normal(0, 1.0, size=(len(y), n_neurons)).astype(np.float32)

    # Plant 8 strongly direction-tuned neurons (cosine/sine basis across 0..7).
    angles = y * (2 * np.pi / 16)
    for j in range(8):
        pref = j * (2 * np.pi / 8)
        X[:, j] += 5.0 * np.cos(angles - pref)

    dataset = Dataset(
        X=X,
        y=y,
        neuron_ids=[str(i) for i in range(n_neurons)],
        block_ids=blocks,
    )
    cfg = Config.from_dict(
        {
            "name": "synthetic",
            "cv": {"strategy": "contiguous_time", "n_splits": 4, "seed": 0},
            "selection": {"methods": ["l2", "anova_f"], "subset_sizes": [8, 16]},
            "evaluation": {
                "n_random_draws": 10,
                "ablation_sizes": [8, 16],
                "ablation_selector": "l2",
                "include_jadbio": False,
            },
        }
    )

    report = run_study(dataset, cfg)
    row_l2_8 = next(r for r in report["subset_curve"] if r["method"] == "l2" and r["k"] == 8)
    assert row_l2_8["accuracy"] > row_l2_8["null_mean"] + 0.2
    assert row_l2_8["p_value"] < 0.1

    # Removing the 8 planted neurons should collapse accuracy to near chance.
    ablation = {r["removed_k"]: r["accuracy"] for r in report["ablation"]["rows"]}
    assert ablation[0] > 0.25
    assert ablation[8] < 0.12

    paths = write_all_plots(report, tmp_path)
    assert all(p.exists() for p in paths)
