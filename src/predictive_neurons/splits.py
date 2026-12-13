"""Cross-validation splits respecting temporal block structure."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold


def make_splits(
    y: np.ndarray,
    block_ids: np.ndarray,
    strategy: str = "contiguous_time",
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(train_idx, test_idx)`` folds.

    ``contiguous_time`` partitions the recording into ``n_splits`` contiguous
    time chunks of full 16-direction stimulus blocks, preventing temporal
    autocorrelation from leaking across train and test folds.
    """
    n = len(y)
    if strategy == "contiguous_time":
        unique_blocks = np.unique(block_ids)
        chunks = np.array_split(unique_blocks, n_splits)
        block_to_group = {
            int(b): g for g, chunk in enumerate(chunks) for b in chunk
        }
        groups = np.array([block_to_group[int(b)] for b in block_ids], dtype=np.int64)
        gkf = GroupKFold(n_splits=n_splits)
        return [(tr, te) for tr, te in gkf.split(np.zeros(n), y, groups)]

    if strategy == "stratified":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in skf.split(np.zeros(n), y)]

    raise ValueError(f"Unknown CV strategy: {strategy!r}")
