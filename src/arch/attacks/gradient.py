"""White-box projected gradient attack on the base scores of differentiable ARCH models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from arch.attacks.evasion import _attack_summary
from arch.constraints.projector import ConstraintConfig, project_features
from arch.models.baselines import AvgProbaEnsemble, FittedModel, predict_proba_positive

_ACTIVATION_GRAD = {
    "relu": (lambda a: np.maximum(a, 0.0), lambda a: (a > 0).astype(float)),
    "tanh": (np.tanh, lambda a: 1.0 - np.tanh(a) ** 2),
    "logistic": (lambda a: 1.0 / (1.0 + np.exp(-a)), lambda a: (s := 1.0 / (1.0 + np.exp(-a))) * (1.0 - s)),
    "identity": (lambda a: a, lambda a: np.ones_like(a)),
}


def _unwrap(estimator: Any) -> Any:
    return estimator.estimator if isinstance(estimator, FrozenEstimator) else estimator


def _split_pipeline(estimator: Any) -> tuple[np.ndarray, np.ndarray, Any]:
    """(mean, scale, final classifier) with identity scaling when no StandardScaler is present."""
    estimator = _unwrap(estimator)
    if isinstance(estimator, Pipeline):
        *steps, (_, clf) = estimator.steps
        if len(steps) > 1:
            raise TypeError("only a single scaling step is supported")
        if steps:
            scaler = steps[0][1]
            return scaler.mean_, scaler.scale_, clf
        return None, None, clf
    return None, None, estimator


def logit_gradient(estimator: Any, x: np.ndarray) -> np.ndarray:
    """Gradient of the positive-class logit with respect to raw input features."""
    mean, scale, clf = _split_pipeline(estimator)
    x = np.asarray(x, dtype=float)
    z = x if mean is None else (x - mean) / scale
    inv = 1.0 if scale is None else 1.0 / scale
    if isinstance(clf, LogisticRegression):
        if clf.coef_.shape[0] != 1:
            raise TypeError("binary logistic regression required")
        return np.broadcast_to(clf.coef_[0] * inv, x.shape).copy()
    if isinstance(clf, MLPClassifier):
        if clf.n_outputs_ != 1:
            raise TypeError("binary MLP required")
        act, dact = _ACTIVATION_GRAD[clf.activation]
        pre, h = [], z
        for w, b in zip(clf.coefs_[:-1], clf.intercepts_[:-1]):
            a = h @ w + b
            pre.append(a)
            h = act(a)
        grad = np.broadcast_to(clf.coefs_[-1][:, 0], h.shape).copy()
        for w, a in zip(reversed(clf.coefs_[:-1]), reversed(pre)):
            grad = (grad * dact(a)) @ w.T
        return grad * inv
    raise TypeError(f"no analytic gradient for {type(clf).__name__}")


def differentiable_bases(model: FittedModel) -> list[Any]:
    """Pre-calibration estimators of ``model`` (or of its ensemble members) that admit gradients."""
    est = model.estimator
    members = est.members if isinstance(est, AvgProbaEnsemble) else [est]
    out = []
    for m in members:
        base = m.calibrated_classifiers_[0].estimator if hasattr(m, "calibrated_classifiers_") else m
        try:
            logit_gradient(base, np.zeros((1, _unwrap(base).n_features_in_)))
        except TypeError:
            continue
        out.append(base)
    return out


def _continuous_box(
    z: np.ndarray, ref: np.ndarray, *, constrained: bool, feature_names: list[str],
    config: ConstraintConfig | None, bounds: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Clip the unsnapped iterate to the feasible box so categorical fields can drift between codes."""
    lo, hi = bounds
    z = np.clip(z, lo, hi)
    if not constrained or config is None:
        return z
    col = {f: j for j, f in enumerate(feature_names)}
    for name in config.immutable:
        if name in col:
            z[:, col[name]] = ref[:, col[name]]
    for name, r in config.relative_bounds.items():
        if name in col:
            j = col[name]
            z[:, j] = np.clip(z[:, j], ref[:, j] - r, ref[:, j] + r)
    for name, (a, b) in config.ranges.items():
        if name in col:
            z[:, col[name]] = np.clip(z[:, col[name]], a, b)
    for name, codes in config.categorical_codebooks.items():
        if name in col:
            z[:, col[name]] = np.clip(z[:, col[name]], min(codes), max(codes))
    return z


def pgd_attack(
    model: FittedModel,
    x: np.ndarray,
    y: np.ndarray,
    *,
    gradient_sources: list[Any],
    constrained: bool = True,
    threshold: float = 0.5,
    feature_names: list[str],
    bounds: tuple[np.ndarray, np.ndarray],
    norm_scale: np.ndarray,
    config: ConstraintConfig | None = None,
    step: float = 0.05,
    n_steps: int = 100,
    margin: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """
    Signed-gradient PGD on the mean base logit of ``gradient_sources``; success judged on ``model``.

    The iterate moves ``step`` training-SD units per feature per step inside the feasible box and is
    projected (codebook snapping, integer rounding, heart-rate cap) only when evaluated, so
    categorical codes change once the continuous iterate crosses a midpoint between codes.
    When the sources are not ``model``'s own bases, this is a transfer attack.
    """
    if not gradient_sources:
        raise ValueError("at least one differentiable gradient source is required")
    if step <= 0 or n_steps < 1:
        raise ValueError("step must be > 0 and n_steps >= 1")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    if x.shape[0] != y.shape[0] or x.shape[1] != len(feature_names) or norm_scale.shape != (x.shape[1],):
        raise ValueError("x, y, feature_names and norm_scale have inconsistent shapes")

    def proj(cand: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return project_features(cand, ref, feature_names=feature_names, config=config, constrained=constrained)

    def succeeded(prob: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return np.where(labels == 1, prob < threshold - margin, prob >= threshold + margin)

    clean_pred = (predict_proba_positive(model, x) >= threshold).astype(int)
    eligible = clean_pred == y
    idx = np.flatnonzero(eligible)
    x_adv = x.copy()
    success = np.zeros(len(x), dtype=bool)
    steps_used = np.zeros(len(x), dtype=int)

    if idx.size:
        ref, lab = x[idx], y[idx]
        sign = np.where(lab == 1, -1.0, 1.0)[:, None]
        z = proj(ref, ref)
        best = z.copy()
        done = succeeded(predict_proba_positive(model, best), lab)
        for s in range(1, n_steps + 1):
            live = np.flatnonzero(~done)
            if live.size == 0:
                break
            grad = np.mean([logit_gradient(src, z[live]) for src in gradient_sources], axis=0)
            z[live] = _continuous_box(
                z[live] + step * norm_scale * np.sign(sign[live] * grad), ref[live],
                constrained=constrained, feature_names=feature_names, config=config, bounds=bounds,
            )
            cand = proj(z[live], ref[live])
            hit = succeeded(predict_proba_positive(model, cand), lab[live])
            best[live] = cand
            steps_used[idx[live]] = s
            done[live[hit]] = True
        success[idx] = done
        x_adv[idx] = best

    if constrained:
        x_adv = proj(x_adv, x)
    summary = _attack_summary(x, x_adv, eligible, success, eligible.copy(), constrained)
    summary["mean_steps"] = float(steps_used[idx].mean()) if idx.size else 0.0
    return x_adv, summary
