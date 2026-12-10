"""Clinical feasibility projector for tabular CVD features."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import yaml

from arch.data.uci import FEATURE_NAMES

DEFAULT_CODEBOOKS: dict[str, list[float]] = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7],
}


@dataclass
class ConstraintConfig:
    immutable: list[str]
    ranges: dict[str, tuple[float, float]]
    integer_features: list[str]
    categorical_features: list[str]
    categorical_codebooks: dict[str, list[float]] = field(
        default_factory=lambda: dict(DEFAULT_CODEBOOKS)
    )
    relative_bounds: dict[str, float] = field(default_factory=dict)
    enforce_max_hr_vs_age: bool = True


def load_constraint_config(path) -> ConstraintConfig:
    raw = yaml.safe_load(path.read_text())
    ranges = {k: (float(v[0]), float(v[1])) for k, v in raw.get("plausible_ranges", {}).items()}
    relative = {k: float(v) for k, v in raw.get("relative_bounds", {}).items()}
    codebooks = {
        k: [float(x) for x in v]
        for k, v in raw.get("categorical_codebooks", DEFAULT_CODEBOOKS).items()
    }
    return ConstraintConfig(
        immutable=list(raw.get("immutable_features", [])),
        ranges=ranges,
        integer_features=list(raw.get("integer_features", [])),
        categorical_features=list(raw.get("categorical_features", [])),
        categorical_codebooks=codebooks,
        relative_bounds=relative,
        enforce_max_hr_vs_age=True,
    )


def _snap_to_codebook(values: np.ndarray, codes: list[float]) -> np.ndarray:
    codes_arr = np.asarray(codes, dtype=float)
    # Nearest codebook entry for each value.
    idx = np.argmin(np.abs(values.reshape(-1, 1) - codes_arr.reshape(1, -1)), axis=1)
    return codes_arr[idx]


def project_features(
    x: np.ndarray,
    x_ref: np.ndarray,
    *,
    feature_names: list[str] | None = None,
    config: ConstraintConfig | None = None,
    constrained: bool = True,
) -> np.ndarray:
    """
    Project adversarial candidates onto a clinically feasible set.
    Immutable features are copied from the reference row(s).
    """
    if not constrained:
        return np.asarray(x, dtype=float).copy()

    feature_names = feature_names or FEATURE_NAMES
    if config is None:
        config = ConstraintConfig(
            immutable=["age", "sex"],
            ranges={
                "trestbps": (94, 200),
                "chol": (126, 564),
                "thalach": (71, 202),
                "oldpeak": (0.0, 6.2),
            },
            integer_features=["age", "trestbps", "chol", "thalach", "ca"],
            categorical_features=["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"],
            categorical_codebooks=dict(DEFAULT_CODEBOOKS),
            relative_bounds={
                "trestbps": 25.0,
                "chol": 30.0,
                "thalach": 20.0,
                "oldpeak": 1.5,
            },
        )

    out = np.asarray(x, dtype=float).copy()
    ref = np.asarray(x_ref, dtype=float)
    if out.ndim == 1:
        out = out.reshape(1, -1)
        ref = ref.reshape(1, -1)
        squeeze = True
    else:
        squeeze = False

    name_to_idx = {n: i for i, n in enumerate(feature_names)}

    for name in config.immutable:
        if name in name_to_idx:
            j = name_to_idx[name]
            out[:, j] = ref[:, j]

    for name, radius in config.relative_bounds.items():
        if name in name_to_idx:
            j = name_to_idx[name]
            out[:, j] = np.clip(out[:, j], ref[:, j] - radius, ref[:, j] + radius)

    for name, (lo, hi) in config.ranges.items():
        if name in name_to_idx:
            j = name_to_idx[name]
            out[:, j] = np.clip(out[:, j], lo, hi)

    for name in config.integer_features:
        if name in name_to_idx:
            j = name_to_idx[name]
            out[:, j] = np.rint(out[:, j])

    for name, codes in config.categorical_codebooks.items():
        if name in name_to_idx:
            j = name_to_idx[name]
            out[:, j] = _snap_to_codebook(out[:, j], codes)

    # Remaining listed categoricals without an explicit codebook: nearest integer.
    for name in config.categorical_features:
        if name in name_to_idx and name not in config.categorical_codebooks:
            j = name_to_idx[name]
            out[:, j] = np.rint(out[:, j])

    if config.enforce_max_hr_vs_age and "thalach" in name_to_idx and "age" in name_to_idx:
        j_hr = name_to_idx["thalach"]
        j_age = name_to_idx["age"]
        max_hr = 220.0 - out[:, j_age]
        out[:, j_hr] = np.minimum(out[:, j_hr], max_hr)

    return out.reshape(-1) if squeeze else out
