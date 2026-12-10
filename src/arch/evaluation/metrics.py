"""Discrimination and calibration metrics with bootstrap CIs."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    digit = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = digit == b
        if not np.any(mask):
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    point = float(metric_fn(y_true, y_prob))
    n = len(y_true)
    stats = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        stats.append(float(metric_fn(yt, yp)))
    if not stats:
        return {"estimate": point, "ci_low": None, "ci_high": None, "n_resamples": 0}
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return {
        "estimate": point,
        "ci_low": lo,
        "ci_high": hi,
        "n_resamples": len(stats),
    }


def summarize_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    def auroc(yt, yp):
        return float(roc_auc_score(yt, yp))

    def brier(yt, yp):
        return float(brier_score_loss(yt, yp))

    def ece(yt, yp):
        return expected_calibration_error(yt, yp)

    return {
        "auroc": bootstrap_ci(y_true, y_prob, auroc, n_resamples=n_bootstrap, seed=seed),
        "brier": bootstrap_ci(y_true, y_prob, brier, n_resamples=n_bootstrap, seed=seed),
        "ece": bootstrap_ci(y_true, y_prob, ece, n_resamples=n_bootstrap, seed=seed),
        "reliability": _reliability(y_true, y_prob),
    }


def _reliability(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    try:
        frac_pos, mean_pred = calibration_curve(
            y_true, y_prob, n_bins=n_bins, strategy="uniform"
        )
        return {
            "fraction_positives": frac_pos.tolist(),
            "mean_predicted_value": mean_pred.tolist(),
        }
    except ValueError:
        return {"fraction_positives": [], "mean_predicted_value": []}
