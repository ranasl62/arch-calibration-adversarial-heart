#!/usr/bin/env python3
"""Calibrated baselines over multiple seeds (frozen split indices held fixed)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arch.data.io import load_uci_primary  # noqa: E402
from arch.evaluation.metrics import summarize_predictions  # noqa: E402
from arch.models.baselines import (  # noqa: E402
    build_estimators,
    fit_calibrated,
    fit_ensemble,
    predict_proba_positive,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--calibration", default="isotonic", choices=["isotonic", "sigmoid"])
    args = parser.parse_args()

    data = load_uci_primary(ROOT)
    rows = []
    for seed in range(args.seeds):
        fitted = []
        for name, est in build_estimators(seed=seed).items():
            model = fit_calibrated(
                name,
                est,
                data["x_train"],
                data["y_train"],
                data["x_calib"],
                data["y_calib"],
                method=args.calibration,
            )
            fitted.append(model)
            probs = predict_proba_positive(model, data["x_test"])
            summary = summarize_predictions(
                data["y_test"], probs, n_bootstrap=args.bootstrap, seed=seed
            )
            rows.append(
                {
                    "seed": seed,
                    "model": name,
                    "calibration": args.calibration,
                    "auroc": summary["auroc"]["estimate"],
                    "brier": summary["brier"]["estimate"],
                    "ece": summary["ece"]["estimate"],
                }
            )
        ens = fit_ensemble(fitted)
        probs = predict_proba_positive(ens, data["x_test"])
        summary = summarize_predictions(
            data["y_test"], probs, n_bootstrap=args.bootstrap, seed=seed
        )
        rows.append(
            {
                "seed": seed,
                "model": "calibrated_ensemble",
                "calibration": args.calibration,
                "auroc": summary["auroc"]["estimate"],
                "brier": summary["brier"]["estimate"],
                "ece": summary["ece"]["estimate"],
            }
        )

    df = pd.DataFrame(rows)
    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    detail = out_dir / f"multiseed_baselines_{args.calibration}.csv"
    df.to_csv(detail, index=False)

    agg = (
        df.groupby(["model", "calibration"], as_index=False)
        .agg(
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            brier_mean=("brier", "mean"),
            brier_std=("brier", "std"),
            ece_mean=("ece", "mean"),
            ece_std=("ece", "std"),
            n_seeds=("seed", "count"),
        )
    )
    summary_path = out_dir / f"multiseed_baselines_{args.calibration}_summary.csv"
    agg.to_csv(summary_path, index=False)
    (out_dir / f"multiseed_baselines_{args.calibration}_summary.json").write_text(
        agg.to_json(orient="records", indent=2) + "\n"
    )
    print(agg.to_string(index=False))
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
