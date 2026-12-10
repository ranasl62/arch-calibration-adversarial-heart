"""Train calibrated tabular baselines for ARCH."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FittedModel:
    name: str
    estimator: Any
    calibration: str | None


def build_estimators(seed: int = 42) -> dict[str, Any]:
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    gbt = GradientBoostingClassifier(random_state=seed)
    nn = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=500,
                    random_state=seed,
                    early_stopping=True,
                    validation_fraction=0.15,
                ),
            ),
        ]
    )
    return {
        "logistic_regression": lr,
        "gradient_boosted_trees": gbt,
        "neural_network": nn,
    }


def fit_calibrated(
    name: str,
    estimator: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_calib: np.ndarray,
    y_calib: np.ndarray,
    method: str = "isotonic",
) -> FittedModel:
    estimator.fit(x_train, y_train)
    # sklearn 1.6+: wrap prefit estimator with FrozenEstimator (cv='prefit' removed)
    calibrated = CalibratedClassifierCV(
        FrozenEstimator(estimator),
        method=method,
    )
    calibrated.fit(x_calib, y_calib)
    return FittedModel(name=name, estimator=calibrated, calibration=method)


class AvgProbaEnsemble:
    """Average probabilities from already-calibrated members (picklable)."""

    def __init__(self, members: list[Any]):
        self.members = members
        self.classes_ = np.array([0, 1])

    def predict_proba(self, x):
        probs = [m.predict_proba(x) for m in self.members]
        return np.mean(probs, axis=0)

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


def fit_ensemble(fitted: list[FittedModel]) -> FittedModel:
    return FittedModel(
        name="calibrated_ensemble",
        estimator=AvgProbaEnsemble([m.estimator for m in fitted]),
        calibration="mean_of_calibrated",
    )


def predict_proba_positive(model: FittedModel, x: np.ndarray) -> np.ndarray:
    return model.estimator.predict_proba(x)[:, 1]
