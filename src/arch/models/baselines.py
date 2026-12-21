"""Train calibrated tabular baselines for ARCH."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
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


class RecalibratedEnsemble(AvgProbaEnsemble):
    """Mean of calibrated members followed by a second isotonic map fitted on the averaged score."""

    def __init__(self, members: list[Any], x_calib: np.ndarray, y_calib: np.ndarray):
        super().__init__(members)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.iso.fit(super().predict_proba(x_calib)[:, 1], y_calib)

    def predict_proba(self, x):
        p = self.iso.predict(super().predict_proba(x)[:, 1])
        return np.column_stack([1.0 - p, p])


def recalibrated_ensemble(fitted: list[FittedModel], x_calib: np.ndarray, y_calib: np.ndarray) -> FittedModel:
    return FittedModel(
        name="recalibrated_ensemble",
        estimator=RecalibratedEnsemble([m.estimator for m in fitted], x_calib, y_calib),
        calibration="isotonic_on_mean",
    )


def fit_ensemble(fitted: list[FittedModel]) -> FittedModel:
    return FittedModel(
        name="calibrated_ensemble",
        estimator=AvgProbaEnsemble([m.estimator for m in fitted]),
        calibration="mean_of_calibrated",
    )


def train_bundle(
    data: dict,
    seed: int = 42,
    calibration: str = "isotonic",
    x_train: np.ndarray | None = None,
    y_train: np.ndarray | None = None,
) -> list[FittedModel]:
    """Fit the three calibrated members on the training fold and append their ensemble."""
    x_train = data["x_train"] if x_train is None else x_train
    y_train = data["y_train"] if y_train is None else y_train
    fitted = [
        fit_calibrated(name, est, x_train, y_train, data["x_calib"], data["y_calib"], method=calibration)
        for name, est in build_estimators(seed=seed).items()
    ]
    fitted.append(fit_ensemble(fitted))
    return fitted


def uncalibrated(model: FittedModel) -> FittedModel:
    """Base (pre-calibration) score of a calibrated model or of the ensemble's members."""
    est = model.estimator
    members = est.members if isinstance(est, AvgProbaEnsemble) else [est]
    bases = [m.calibrated_classifiers_[0].estimator for m in members]
    return FittedModel(
        name=f"{model.name}_uncalibrated",
        estimator=AvgProbaEnsemble(bases),
        calibration=None,
    )


def predict_proba_positive(model: FittedModel, x: np.ndarray) -> np.ndarray:
    return model.estimator.predict_proba(x)[:, 1]
