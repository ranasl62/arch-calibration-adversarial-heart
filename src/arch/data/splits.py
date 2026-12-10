"""Freeze stratified train / calibration / test splits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def freeze_stratified_splits(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    seed: int = 42,
    test_size: float = 0.2,
    calib_size: float = 0.2,
    label_col: str = "target",
    dataset_name: str = "uci_heart",
) -> dict:
    """
    Split into train / calibration / test.
    calib_size is fraction of the *non-test* pool.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = df.index.to_series()
    train_calib_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=seed,
        stratify=df[label_col],
    )
    train_idx, calib_idx = train_test_split(
        train_calib_idx,
        test_size=calib_size,
        random_state=seed,
        stratify=df.loc[train_calib_idx, label_col],
    )

    splits = {
        "train": sorted(int(i) for i in train_idx),
        "calibration": sorted(int(i) for i in calib_idx),
        "test": sorted(int(i) for i in test_idx),
    }
    meta = {
        "dataset": dataset_name,
        "seed": seed,
        "test_size": test_size,
        "calib_size_of_non_test": calib_size,
        "n_rows": int(len(df)),
        "n_train": len(splits["train"]),
        "n_calibration": len(splits["calibration"]),
        "n_test": len(splits["test"]),
        "label_col": label_col,
        "class_counts": {
            str(k): int(v) for k, v in df[label_col].value_counts().sort_index().items()
        },
        "frozen": True,
        "note": "Do not change after freeze. Re-run only with a new seed + new filename.",
    }

    (out_dir / f"{dataset_name}_splits.json").write_text(
        json.dumps({"meta": meta, "splits": splits}, indent=2) + "\n"
    )
    # Also write index CSVs for easy inspection
    for name, ids in splits.items():
        pd.DataFrame({"row_id": ids}).to_csv(
            out_dir / f"{dataset_name}_{name}_ids.csv", index=False
        )
    return meta


def load_split_ids(splits_path: Path) -> dict:
    payload = json.loads(splits_path.read_text())
    return payload["splits"]
