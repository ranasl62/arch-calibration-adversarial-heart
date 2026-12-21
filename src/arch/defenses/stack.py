"""Defense stack C0–C5 for ARCH research evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp

from arch.constraints.projector import ConstraintConfig, project_features
from arch.data.uci import FEATURE_NAMES
from arch.models.baselines import FittedModel, predict_proba_positive


@dataclass
class DefenseDecision:
    probs: np.ndarray
    abstain: np.ndarray
    rejected: np.ndarray
    drift_flag: bool


def noise_augment(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int,
    feature_names: list[str],
    config: ConstraintConfig | None,
    scale: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """C2 training set: the training fold plus one projected Gaussian-noise copy."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, scale, size=x_train.shape) * np.std(x_train, axis=0)
    x_aug = project_features(
        x_train + noise, x_train, feature_names=feature_names, config=config, constrained=True
    )
    return np.vstack([x_train, x_aug]), np.concatenate([y_train, y_train])


def is_plausible(
    x: np.ndarray,
    x_ref: np.ndarray,
    *,
    feature_names: list[str] | None = None,
    config: ConstraintConfig | None = None,
    atol: float = 1e-6,
) -> np.ndarray:
    """Row is plausible if projecting it does not change it (already feasible)."""
    feature_names = feature_names or FEATURE_NAMES
    x = np.asarray(x, dtype=float)
    projected = project_features(
        x, x_ref, feature_names=feature_names, config=config, constrained=True
    )
    return np.all(np.abs(projected - x) <= atol, axis=1)


def calibration_drift_ks(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    alpha: float = 0.05,
) -> tuple[bool, float]:
    stat = ks_2samp(ref_scores, new_scores)
    return bool(stat.pvalue < alpha), float(stat.pvalue)


def risk_abstain(probs: np.ndarray, margin: float = 0.15, center: float = 0.5) -> np.ndarray:
    """Abstain when probability is within ``margin`` of the decision threshold."""
    return np.abs(probs - center) < margin


def margin_for_coverage(ref_scores: np.ndarray, center: float, coverage: float) -> float:
    """Smallest band around ``center`` that abstains on (1 - coverage) of reference scores."""
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1]")
    if coverage == 1.0:
        return 0.0
    dist = np.abs(np.asarray(ref_scores, dtype=float) - center)
    return float(np.quantile(dist, 1.0 - coverage))


def apply_defense(
    model: FittedModel,
    x: np.ndarray,
    x_ref: np.ndarray,
    *,
    defense_id: str,
    ref_scores: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    config: ConstraintConfig | None = None,
    threshold: float = 0.5,
    abstain_margin: float = 0.15,
    drift_margin: float = 0.25,
) -> DefenseDecision:
    feature_names = feature_names or FEATURE_NAMES
    x = np.asarray(x, dtype=float)
    n = len(x)
    rejected = np.zeros(n, dtype=bool)
    abstain = np.zeros(n, dtype=bool)
    drift_flag = False

    use_plaus = defense_id in {"C1", "C5"}
    use_drift = defense_id in {"C3", "C5"}
    use_abs = defense_id in {"C4", "C5"}

    if use_plaus:
        rejected = ~is_plausible(x, x_ref, feature_names=feature_names, config=config)

    probs = predict_proba_positive(model, x)
    if use_drift and ref_scores is not None:
        drift_flag, _ = calibration_drift_ks(ref_scores, probs)
        if drift_flag:
            # On drift, abstain on uncertain cases more aggressively
            abstain = risk_abstain(probs, margin=drift_margin, center=threshold)
    if use_abs:
        abstain = abstain | risk_abstain(probs, margin=abstain_margin, center=threshold)

    # Rejected inputs: force abstain
    abstain = abstain | rejected
    return DefenseDecision(
        probs=probs, abstain=abstain, rejected=rejected, drift_flag=drift_flag
    )


def asr_with_defense(
    y_true: np.ndarray,
    clean_pred: np.ndarray,
    adv_pred: np.ndarray,
    abstain: np.ndarray,
) -> float:
    """ASR among originally correct, non-abstained adversarial predictions that flip."""
    eligible = (clean_pred == y_true) & (~abstain)
    if not np.any(eligible):
        return 0.0
    success = eligible & (adv_pred != y_true)
    return float(success.sum() / eligible.sum())
