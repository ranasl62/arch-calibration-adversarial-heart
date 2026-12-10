"""Paired tests and multiple-testing helpers for ARCH tables."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054  # Phi^{-1}(0.975)
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = phat + z * z / (2.0 * n)
    half = z * np.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)
    return (float((centre - half) / denom), float((centre + half) / denom))


def mcnemar_exact(b: int, c: int) -> dict:
    """
    Exact McNemar on discordant pairs.
    b = successes only under condition A, c = successes only under condition B.
    """
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "pvalue": 1.0, "odds_ratio": None}
    # Two-sided exact binomial under H0: P(b)=P(c)=0.5
    p = float(binomtest(b, n=n, p=0.5, alternative="two-sided").pvalue)
    odds = (b / c) if c > 0 else float("inf")
    return {"b": b, "c": c, "n_discordant": n, "pvalue": p, "odds_ratio": odds}


def holm_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = min(1.0, factor * float(pvalues[idx]))
        running = max(running, val)
        adjusted[idx] = running
    return adjusted
