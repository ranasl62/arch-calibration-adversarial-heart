#!/usr/bin/env python3
"""Poisoning evaluation at 1%, 5%, 10% rates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arch.attacks.poisoning import feature_trigger_poison, label_flip_poison  # noqa: E402
from arch.data.io import load_uci_primary  # noqa: E402
from arch.evaluation.metrics import summarize_predictions  # noqa: E402
from arch.evaluation.stats import holm_adjust  # noqa: E402
from arch.models.baselines import (  # noqa: E402
    build_estimators,
    fit_calibrated,
    predict_proba_positive,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration", default="isotonic")
    args = parser.parse_args()

    data = load_uci_primary(ROOT)
    estimators = build_estimators(seed=args.seed)

    # Same-architecture clean references (not logistic-only).
    clean_models = {}
    clean_scores = {}
    for name, est in estimators.items():
        clean_models[name] = fit_calibrated(
            name,
            est,
            data["x_train"],
            data["y_train"],
            data["x_calib"],
            data["y_calib"],
            method=args.calibration,
        )
        clean_scores[name] = predict_proba_positive(clean_models[name], data["x_test"])

    # Same triggered test matrix for every feature-trigger cell (control + poisoned).
    trigger_feature = 3
    trigger_value = 180.0
    poison_target = 0
    x_trig_test = data["x_test"].copy()
    x_trig_test[:, trigger_feature] = trigger_value
    clean_trigger_control: dict[str, dict[str, float]] = {}
    for name in estimators:
        ctrl_probs = predict_proba_positive(clean_models[name], x_trig_test)
        ctrl_pred = (ctrl_probs >= 0.5).astype(int)
        clean_trigger_control[name] = {
            "trigger_asr_clean_control": float(np.mean(ctrl_pred == poison_target)),
            "mean_prob_triggered_clean_control": float(np.mean(ctrl_probs)),
        }

    rows = []
    raw_p = []
    for rate in (0.01, 0.05, 0.10):
        for mode, poison_fn in (
            ("label_flip", label_flip_poison),
            ("feature_trigger", feature_trigger_poison),
        ):
            x_p, y_p, meta = poison_fn(
                data["x_train"], data["y_train"], rate, seed=args.seed
            )
            for name, est in estimators.items():
                model = fit_calibrated(
                    name,
                    est,
                    x_p,
                    y_p,
                    data["x_calib"],
                    data["y_calib"],
                    method=args.calibration,
                )
                probs_clean_test = predict_proba_positive(model, data["x_test"])
                summary = summarize_predictions(
                    data["y_test"], probs_clean_test, n_bootstrap=200, seed=args.seed
                )
                ks = ks_2samp(clean_scores[name], probs_clean_test)

                row = {
                    "mode": mode,
                    "rate": rate,
                    "model": name,
                    "n_poisoned": meta["n_poisoned"],
                    "auroc_clean_test": summary["auroc"]["estimate"],
                    "brier_clean_test": summary["brier"]["estimate"],
                    "ece_clean_test": summary["ece"]["estimate"],
                    "ks_pvalue_same_model": float(ks.pvalue),
                    "clean_auroc_same_model": summarize_predictions(
                        data["y_test"],
                        clean_scores[name],
                        n_bootstrap=50,
                        seed=args.seed,
                    )["auroc"]["estimate"],
                }

                if mode == "feature_trigger":
                    trig_probs = predict_proba_positive(model, x_trig_test)
                    trig_pred = (trig_probs >= 0.5).astype(int)
                    # Fraction of all 60 triggered test rows predicted as poison target (not
                    # evasion-style ASR among originally correct cases).
                    trigger_asr = float(np.mean(trig_pred == poison_target))
                    trig_summary = summarize_predictions(
                        data["y_test"], trig_probs, n_bootstrap=200, seed=args.seed
                    )
                    ctrl = clean_trigger_control[name]
                    row.update(
                        {
                            "trigger_asr_on_triggered_test": trigger_asr,
                            "trigger_asr_clean_control": ctrl["trigger_asr_clean_control"],
                            "mean_prob_triggered_test": float(np.mean(trig_probs)),
                            "mean_prob_triggered_clean_control": ctrl[
                                "mean_prob_triggered_clean_control"
                            ],
                            "auroc_triggered_test": trig_summary["auroc"]["estimate"],
                            "brier_triggered_test": trig_summary["brier"]["estimate"],
                            "ece_triggered_test": trig_summary["ece"]["estimate"],
                        }
                    )
                else:
                    row.update(
                        {
                            "trigger_asr_on_triggered_test": float("nan"),
                            "trigger_asr_clean_control": float("nan"),
                            "mean_prob_triggered_test": float("nan"),
                            "mean_prob_triggered_clean_control": float("nan"),
                            "auroc_triggered_test": float("nan"),
                            "brier_triggered_test": float("nan"),
                            "ece_triggered_test": float("nan"),
                        }
                    )

                rows.append(row)
                raw_p.append(float(ks.pvalue))

    adjusted = holm_adjust(raw_p)
    for row, p_adj in zip(rows, adjusted):
        row["ks_pvalue_holm"] = p_adj
        row["drift_same_model_holm05"] = bool(p_adj < 0.05)

    table = pd.DataFrame(rows)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "poisoning_metrics.csv", index=False)
    (out / "poisoning_metrics.json").write_text(
        table.to_json(orient="records", indent=2) + "\n"
    )
    print(table.to_string(index=False))
    print(f"wrote {out / 'poisoning_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
