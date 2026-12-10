"""Load and clean UCI Heart Disease processed site files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

# Features reliably available across sites (ca/thal almost always missing outside Cleveland)
MULTISITE_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
]

SITE_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}


def load_site(path: Path, site: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=[*FEATURE_NAMES, "num"],
        na_values="?",
    )
    df["site"] = site
    for col in FEATURE_NAMES + ["num"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _with_target(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["target"] = (out["num"] > 0).astype(int)
    return out


def load_uci_cleveland(raw_dir: Path) -> pd.DataFrame:
    """Primary complete-case Cleveland set (standard ML subset)."""
    df = _with_target(load_site(raw_dir / SITE_FILES["cleveland"], "cleveland"))
    before = len(df)
    df = df.dropna(subset=FEATURE_NAMES + ["target"]).reset_index(drop=True)
    df = df.drop_duplicates(subset=FEATURE_NAMES + ["target"]).reset_index(drop=True)
    df.attrs["n_raw"] = before
    df.attrs["n_after_clean"] = len(df)
    df.attrs["feature_cols"] = FEATURE_NAMES
    return df


def load_uci_multisite_core(raw_dir: Path) -> pd.DataFrame:
    """
    All four sites on core features (no ca/thal).
    Use for secondary multi-site analysis; primary remains Cleveland.
    """
    frames = [
        load_site(raw_dir / filename, site) for site, filename in SITE_FILES.items()
    ]
    df = _with_target(pd.concat(frames, ignore_index=True))
    before = len(df)
    df = df.dropna(subset=MULTISITE_FEATURES + ["target"]).reset_index(drop=True)
    df = df.drop_duplicates(subset=MULTISITE_FEATURES + ["target"]).reset_index(drop=True)
    # Keep ca/thal columns if present but do not require them
    df.attrs["n_raw"] = before
    df.attrs["n_after_clean"] = len(df)
    df.attrs["feature_cols"] = MULTISITE_FEATURES
    return df


def load_uci_combined(raw_dir: Path) -> pd.DataFrame:
    """Backward-compatible alias: Cleveland complete cases."""
    return load_uci_cleveland(raw_dir)
