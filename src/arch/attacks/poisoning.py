"""Training-set poisoning helpers for research evaluation only."""

from __future__ import annotations

import numpy as np


def label_flip_poison(
    x_train: np.ndarray,
    y_train: np.ndarray,
    rate: float,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    y = y_train.copy()
    n = len(y)
    k = max(1, int(round(n * rate)))
    idx = rng.choice(n, size=k, replace=False)
    y[idx] = 1 - y[idx]
    return x_train.copy(), y, {"mode": "label_flip", "rate": rate, "n_poisoned": k, "idx": idx.tolist()}


def feature_trigger_poison(
    x_train: np.ndarray,
    y_train: np.ndarray,
    rate: float,
    *,
    seed: int = 42,
    trigger_feature: int = 3,
    trigger_value: float = 180.0,
    target_label: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Insert/overwrite a fraction of rows with a fixed feature trigger and target label.
    """
    rng = np.random.default_rng(seed)
    x = x_train.copy()
    y = y_train.copy()
    n = len(y)
    k = max(1, int(round(n * rate)))
    idx = rng.choice(n, size=k, replace=False)
    x[idx, trigger_feature] = trigger_value
    y[idx] = target_label
    return x, y, {
        "mode": "feature_trigger",
        "rate": rate,
        "n_poisoned": k,
        "trigger_feature": trigger_feature,
        "trigger_value": trigger_value,
        "target_label": target_label,
        "idx": idx.tolist(),
    }
