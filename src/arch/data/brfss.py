"""Load BRFSS-derived heart disease health indicators (external validation)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET_COL = "HeartDiseaseorAttack"


def load_brfss_indicators(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run scripts/download_data.py "
            "(or place the BRFSS2015 indicators CSV under data/raw/brfss/)."
        )
    df = pd.read_csv(csv_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected column {TARGET_COL} in {csv_path}")
    df = df.rename(columns={TARGET_COL: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    df["target"] = df["target"].astype(int)
    feature_cols = [c for c in df.columns if c != "target"]
    before = len(df)
    df = df.drop_duplicates(subset=feature_cols + ["target"]).reset_index(drop=True)
    df.attrs["n_raw"] = before
    df.attrs["n_after_clean"] = len(df)
    df.attrs["feature_cols"] = feature_cols
    return df
