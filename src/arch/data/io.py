"""Shared loaders for frozen train / calibration / test experiments."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from arch.data.splits import load_split_ids
from arch.data.uci import FEATURE_NAMES

BRFSS_FEATURE_NAMES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "Diabetes",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]


def load_frozen(data_path: Path, splits_path: Path, feature_names: list[str]) -> dict:
    if not data_path.exists() or not splits_path.exists():
        raise SystemExit(f"Frozen data missing: {data_path} / {splits_path}")
    df = pd.read_csv(data_path)
    missing = [c for c in feature_names + ["target"] if c not in df.columns]
    if missing:
        raise ValueError(f"{data_path.name} lacks columns: {missing}")
    splits = load_split_ids(splits_path)

    def subset(ids):
        part = df.iloc[ids].reset_index(drop=True)
        return (
            part[feature_names].to_numpy(dtype=float),
            part["target"].to_numpy(dtype=int),
            part,
        )

    x_train, y_train, train_df = subset(splits["train"])
    x_calib, y_calib, calib_df = subset(splits["calibration"])
    x_test, y_test, test_df = subset(splits["test"])
    return {
        "feature_names": list(feature_names),
        "x_train": x_train,
        "y_train": y_train,
        "x_calib": x_calib,
        "y_calib": y_calib,
        "x_test": x_test,
        "y_test": y_test,
        "train_df": train_df,
        "calib_df": calib_df,
        "test_df": test_df,
        "df": df,
        "splits": splits,
    }


def load_uci_primary(root: Path) -> dict:
    return load_frozen(
        root / "data" / "processed" / "uci_heart_clean.csv",
        root / "data" / "splits" / "uci_heart_splits.json",
        FEATURE_NAMES,
    )


def load_brfss_external(root: Path) -> dict:
    return load_frozen(
        root / "data" / "processed" / "brfss_indicators_clean.csv",
        root / "data" / "splits" / "brfss_indicators_splits.json",
        BRFSS_FEATURE_NAMES,
    )
