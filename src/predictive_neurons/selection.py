"""Leak-free neuron ranking methods (fit strictly on training folds)."""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def rank_neurons(
    X_train: np.ndarray,
    y_train: np.ndarray,
    method: str,
    *,
    l1_c: float = 0.05,
    l2_c: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """Return neuron column indices sorted from most to least predictive.

    Scaling and scoring are computed exclusively on ``(X_train, y_train)``.
    """
    X_scaled = StandardScaler().fit_transform(X_train)

    if method == "anova_f":
        scores, _ = f_classif(X_scaled, y_train)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        return np.argsort(scores)[::-1]

    if method == "mutual_info":
        scores = mutual_info_classif(X_scaled, y_train, random_state=seed)
        scores = np.nan_to_num(scores, nan=0.0)
        return np.argsort(scores)[::-1]

    if method == "l2":
        clf = LogisticRegression(C=l2_c, max_iter=300, random_state=seed)
        clf.fit(X_scaled, y_train)
        scores = np.mean(np.abs(clf.coef_), axis=0)
        return np.argsort(scores)[::-1]

    if method == "l1":
        clf = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=l1_c,
            max_iter=500,
            random_state=seed,
        )
        clf.fit(X_scaled, y_train)
        scores = np.mean(np.abs(clf.coef_), axis=0)
        return np.argsort(scores)[::-1]

    raise ValueError(f"Unknown selection method: {method!r}")
