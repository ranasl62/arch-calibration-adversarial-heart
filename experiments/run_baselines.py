#!/usr/bin/env python3
"""Train calibrated baselines on frozen UCI splits and write metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arch.data.splits import load_split_ids  # noqa: E402
from arch.data.uci import FEATURE_NAMES  # noqa: E402
from arch.evaluation.metrics import summarize_predictions  # noqa: E402
from arch.models.baselines import (  # noqa: E402
    build_estimators,
    fit_calibrated,
    fit_ensemble,
    predict_proba_positive,
)


def _subset(df: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    return df.iloc[ids].reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration", choices=["isotonic", "sigmoid"], default="isotonic")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    data_path = ROOT / "data" / "processed" / "uci_heart_clean.csv"
    splits_path = ROOT / "data" / "splits" / "uci_heart_splits.json"
    if not data_path.exists() or not splits_path.exists():
        raise SystemExit("Frozen data missing. Run scripts/freeze_splits.py first.")

    df = pd.read_csv(data_path)
    splits = load_split_ids(splits_path)
    train = _subset(df, splits["train"])
    calib = _subset(df, splits["calibration"])
    test = _subset(df, splits["test"])

    x_train = train[FEATURE_NAMES].to_numpy(dtype=float)
    y_train = train["target"].to_numpy(dtype=int)
    x_calib = calib[FEATURE_NAMES].to_numpy(dtype=float)
    y_calib = calib["target"].to_numpy(dtype=int)
    x_test = test[FEATURE_NAMES].to_numpy(dtype=float)
    y_test = test["target"].to_numpy(dtype=int)

    out_models = ROOT / "results" / "processed" / "models"
    out_tables = ROOT / "results" / "tables"
    out_models.mkdir(parents=True, exist_ok=True)
    out_tables.mkdir(parents=True, exist_ok=True)

    fitted = []
    rows = []
    for name, est in build_estimators(seed=args.seed).items():
        model = fit_calibrated(
            name,
            est,
            x_train,
            y_train,
            x_calib,
            y_calib,
            method=args.calibration,
        )
        fitted.append(model)
        joblib.dump(model, out_models / f"{name}_{args.calibration}.joblib")
        probs = predict_proba_positive(model, x_test)
        summary = summarize_predictions(
            y_test, probs, n_bootstrap=args.bootstrap, seed=args.seed
        )
        rows.append({"model": name, "calibration": args.calibration, **_flat(summary)})

    ensemble = fit_ensemble(fitted)
    joblib.dump(ensemble, out_models / f"calibrated_ensemble_{args.calibration}.joblib")
    probs = predict_proba_positive(ensemble, x_test)
    summary = summarize_predictions(
        y_test, probs, n_bootstrap=args.bootstrap, seed=args.seed
    )
    rows.append(
        {
            "model": "calibrated_ensemble",
            "calibration": args.calibration,
            **_flat(summary),
        }
    )

    table = pd.DataFrame(rows)
    csv_path = out_tables / f"baseline_metrics_{args.calibration}.csv"
    json_path = out_tables / f"baseline_metrics_{args.calibration}.json"
    table.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2) + "\n")
    print(table.to_string(index=False))
    print(f"wrote {csv_path}")
    return 0


def _flat(summary: dict) -> dict:
    out = {}
    for metric in ("auroc", "brier", "ece"):
        block = summary[metric]
        out[f"{metric}"] = block["estimate"]
        out[f"{metric}_ci_low"] = block["ci_low"]
        out[f"{metric}_ci_high"] = block["ci_high"]
    return out


if __name__ == "__main__":
    raise SystemExit(main())
