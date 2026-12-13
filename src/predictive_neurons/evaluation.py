"""Leak-free nested CV evaluation: subset curves, random null, ablation, errors."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import Config
from .data import ANGLE_STEP_DEG, JADBIO_NEURONS, N_DIRECTIONS, Dataset
from .selection import rank_neurons
from .splits import make_splits

logger = logging.getLogger(__name__)


def build_decoder(kind: str, c: float, seed: int = 42) -> Pipeline:
    """Build a scaled classifier pipeline."""
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, max_iter=300, random_state=seed),
        )
    if kind == "rbf_svm":
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=c, random_state=seed),
        )
    raise ValueError(f"Unknown decoder kind: {kind!r}")


def mean_pairwise_jaccard(rankings: list[np.ndarray], k: int) -> float:
    """Mean pairwise Jaccard overlap of the top-k indices across folds."""
    sets = [set(r[:k].tolist()) for r in rankings]
    if len(sets) < 2:
        return 1.0
    overlaps = [
        len(sets[i] & sets[j]) / len(sets[i] | sets[j])
        for i in range(len(sets))
        for j in range(i + 1, len(sets))
    ]
    return float(np.mean(overlaps))


def angular_error_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Summarize circular angular errors for 16-direction decoding."""
    diff = np.abs(y_true - y_pred)
    circ_steps = np.minimum(diff, N_DIRECTIONS - diff)
    deg_errors = circ_steps * ANGLE_STEP_DEG
    wrong = circ_steps[circ_steps > 0]

    # Orientation accuracy collapses opposite directions (theta and theta + 180 deg).
    orient_acc = float(np.mean((y_true % (N_DIRECTIONS // 2)) == (y_pred % (N_DIRECTIONS // 2))))

    by_angle: dict[str, float] = {}
    for step in range(1, N_DIRECTIONS // 2 + 1):
        label = f"{step * ANGLE_STEP_DEG:.1f}"
        by_angle[label] = float(np.mean(wrong == step)) if len(wrong) else 0.0

    return {
        "direction_accuracy": float(np.mean(circ_steps == 0)),
        "orientation_accuracy": orient_acc,
        "mean_angular_error_deg": float(np.mean(deg_errors)),
        "n_errors": int(len(wrong)),
        "error_fraction_by_deg": by_angle,
    }


def eval_subset_cv(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    fold_indices: list[np.ndarray],
    decoder_kind: str,
    c: float,
    seed: int = 42,
) -> tuple[float, float, list[float]]:
    """Evaluate a per-fold neuron index subset across CV folds."""
    accs: list[float] = []
    for (tr, te), idx in zip(splits, fold_indices):
        clf = build_decoder(decoder_kind, c=c, seed=seed)
        clf.fit(X[tr][:, idx], y[tr])
        accs.append(float(accuracy_score(y[te], clf.predict(X[te][:, idx]))))
    return float(np.mean(accs)), float(np.std(accs)), accs


def random_subset_null(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    k: int,
    n_draws: int,
    decoder_kind: str,
    c: float,
    seed: int = 42,
) -> np.ndarray:
    """Empirical null distribution: CV accuracy of ``n_draws`` random k-subsets."""
    rng = np.random.default_rng(seed + k)
    n_neurons = X.shape[1]
    draws = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        idx = rng.choice(n_neurons, size=k, replace=False)
        mean_acc, _, _ = eval_subset_cv(
            X, y, splits, [idx] * len(splits), decoder_kind, c=c, seed=seed
        )
        draws[d] = mean_acc
    return draws


def empirical_significance(observed: float, null_draws: np.ndarray) -> dict[str, float]:
    """Empirical one-sided p-value (Phipson & Smyth) and z-score vs random null."""
    null_mean = float(np.mean(null_draws))
    null_std = float(np.std(null_draws, ddof=1)) if len(null_draws) > 1 else 0.0
    z_score = (observed - null_mean) / null_std if null_std > 0 else float("inf")
    p_value = float((1 + np.sum(null_draws >= observed)) / (1 + len(null_draws)))
    return {
        "null_mean": null_mean,
        "null_std": null_std,
        "z_score": float(z_score),
        "p_value": p_value,
    }


def run_study(dataset: Dataset, cfg: Config) -> dict[str, Any]:
    """Run the full leak-free decoding, significance, and ablation study."""
    X, y = dataset.X, dataset.y
    n_samples, n_neurons = X.shape
    splits = make_splits(
        y,
        dataset.block_ids,
        strategy=cfg.cv.strategy,
        n_splits=cfg.cv.n_splits,
        seed=cfg.cv.seed,
    )

    logger.info(
        "Dataset %s: %d segments x %d neurons | CV=%s (%d folds)",
        cfg.name, n_samples, n_neurons, cfg.cv.strategy, len(splits),
    )

    # 1. Full-population baseline + angular error analysis.
    full_accs: list[float] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    for tr, te in splits:
        clf = build_decoder(cfg.decoder.kind, c=cfg.decoder.full_c, seed=cfg.cv.seed)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        full_accs.append(float(accuracy_score(y[te], pred)))
        all_true.append(y[te])
        all_pred.append(pred)

    full_mean = float(np.mean(full_accs))
    full_std = float(np.std(full_accs))
    errors = angular_error_summary(np.concatenate(all_true), np.concatenate(all_pred))
    logger.info("Full population (%d neurons): %.4f +/- %.4f", n_neurons, full_mean, full_std)

    # 2. Compute per-fold neuron rankings strictly on each training fold.
    rankings: dict[str, list[np.ndarray]] = {}
    for method in cfg.selection.methods:
        logger.info("Ranking neurons on each training fold: %s", method)
        rankings[method] = [
            rank_neurons(
                X[tr],
                y[tr],
                method=method,
                l1_c=cfg.selection.l1_c,
                l2_c=cfg.selection.l2_c,
                seed=cfg.cv.seed,
            )
            for tr, _ in splits
        ]

    # 3. Decoding curve vs subset size k + random null significance.
    valid_ks = [k for k in cfg.selection.subset_sizes if k < n_neurons]
    curve_rows: list[dict[str, Any]] = []
    for k in valid_ks:
        dec_c = cfg.decoder.c if k <= 100 else cfg.decoder.full_c
        # Fewer random draws for very large k where runtime is higher and variance is tiny.
        n_draws = cfg.evaluation.n_random_draws if k <= 100 else min(10, cfg.evaluation.n_random_draws)
        null_draws = random_subset_null(
            X, y, splits, k=k, n_draws=n_draws,
            decoder_kind=cfg.decoder.kind, c=dec_c, seed=cfg.cv.seed,
        )
        for method in cfg.selection.methods:
            fold_idx = [r[:k] for r in rankings[method]]
            mean_acc, std_acc, _ = eval_subset_cv(
                X, y, splits, fold_idx, cfg.decoder.kind, c=dec_c, seed=cfg.cv.seed
            )
            sig = empirical_significance(mean_acc, null_draws)
            jaccard = mean_pairwise_jaccard(rankings[method], k)
            curve_rows.append(
                {
                    "k": int(k),
                    "pct_neurons": 100.0 * k / n_neurons,
                    "method": method,
                    "accuracy": mean_acc,
                    "accuracy_std": std_acc,
                    "pct_of_full": 100.0 * mean_acc / full_mean if full_mean > 0 else 0.0,
                    "jaccard_stability": jaccard,
                    "n_random_draws": int(n_draws),
                    **sig,
                }
            )
        logger.info(
            "k=%3d | null=%.3f+/-%.3f | %s",
            k,
            float(np.mean(null_draws)),
            float(np.std(null_draws)),
            " | ".join(
                f"{r['method']}={r['accuracy']:.3f}"
                for r in curve_rows[-len(cfg.selection.methods):]
            ),
        )

    # 4. Population ablation: remove top-k neurons per fold and decode from the rest.
    ablation_selector = cfg.evaluation.ablation_selector
    if ablation_selector not in rankings:
        ablation_selector = cfg.selection.methods[0]
    ablation_rows: list[dict[str, Any]] = [
        {
            "removed_k": 0,
            "remaining": n_neurons,
            "accuracy": full_mean,
            "accuracy_std": full_std,
            "drop_from_full": 0.0,
        }
    ]
    for k in cfg.evaluation.ablation_sizes:
        if k >= n_neurons - 1:
            continue
        keep_idx = [r[k:] for r in rankings[ablation_selector]]
        mean_acc, std_acc, _ = eval_subset_cv(
            X, y, splits, keep_idx, cfg.decoder.kind, c=cfg.decoder.full_c, seed=cfg.cv.seed
        )
        ablation_rows.append(
            {
                "removed_k": int(k),
                "remaining": int(n_neurons - k),
                "accuracy": mean_acc,
                "accuracy_std": std_acc,
                "drop_from_full": mean_acc - full_mean,
            }
        )

    # 5. Optional external comparison: JadBio-25.
    external: dict[str, Any] = {}
    if cfg.evaluation.include_jadbio:
        id_to_col = {nid: i for i, nid in enumerate(dataset.neuron_ids)}
        j_cols = np.array([id_to_col[n] for n in JADBIO_NEURONS if n in id_to_col], dtype=np.int64)
        if len(j_cols) == len(JADBIO_NEURONS):
            j_mean, j_std, _ = eval_subset_cv(
                X, y, splits, [j_cols] * len(splits), cfg.decoder.kind, c=cfg.decoder.c, seed=cfg.cv.seed
            )
            external["jadbio_25"] = {
                "k": int(len(j_cols)),
                "accuracy": j_mean,
                "accuracy_std": j_std,
                "pct_of_full": 100.0 * j_mean / full_mean if full_mean > 0 else 0.0,
                "note": "Externally selected prior to CV; shown for reference.",
            }

    # Lag-1 temporal autocorrelation across segments (median over neurons).
    ac1 = [
        float(np.corrcoef(X[:-1, j], X[1:, j])[0, 1])
        for j in range(n_neurons)
        if np.std(X[:-1, j]) > 0 and np.std(X[1:, j]) > 0
    ]

    return {
        "name": cfg.name,
        "n_segments": int(n_samples),
        "n_neurons": int(n_neurons),
        "cv_strategy": cfg.cv.strategy,
        "n_splits": len(splits),
        "decoder": cfg.decoder.kind,
        "median_lag1_autocorr": float(np.median(ac1)) if ac1 else 0.0,
        "full_population": {
            "accuracy": full_mean,
            "accuracy_std": full_std,
            "fold_accuracies": full_accs,
        },
        "angular_errors": errors,
        "subset_curve": curve_rows,
        "ablation": {
            "selector": ablation_selector,
            "rows": ablation_rows,
        },
        "external": external,
    }
