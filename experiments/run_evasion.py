#!/usr/bin/env python3
"""Evasion evaluation with and without clinical constraints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arch.attacks.evasion import constrained_random_search_attack  # noqa: E402
from arch.constraints.projector import load_constraint_config  # noqa: E402
from arch.data.io import load_uci_primary  # noqa: E402
from arch.evaluation.metrics import summarize_predictions  # noqa: E402
from arch.evaluation.stats import mcnemar_exact, wilson_interval  # noqa: E402
from arch.models.baselines import (  # noqa: E402
    build_estimators,
    fit_calibrated,
    fit_ensemble,
    predict_proba_positive,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration", default="isotonic")
    parser.add_argument("--n-restarts", type=int, default=20)
    parser.add_argument("--n-steps", type=int, default=40)
    args = parser.parse_args()

    data = load_uci_primary(ROOT)
    config = load_constraint_config(ROOT / "configs" / "constraints.yaml")

    fitted = []
    for name, est in build_estimators(seed=args.seed).items():
        fitted.append(
            fit_calibrated(
                name,
                est,
                data["x_train"],
                data["y_train"],
                data["x_calib"],
                data["y_calib"],
                method=args.calibration,
            )
        )
    fitted.append(fit_ensemble(fitted[:3]))

    rows = []
    paired = []
    out_raw = ROOT / "results" / "raw"
    out_raw.mkdir(parents=True, exist_ok=True)
    success_by_model: dict[str, dict[str, np.ndarray]] = {}

    for model in fitted:
        clean_probs = predict_proba_positive(model, data["x_test"])
        clean_metrics = summarize_predictions(
            data["y_test"], clean_probs, n_bootstrap=200, seed=args.seed
        )
        success_by_model[model.name] = {}
        for constrained in (True, False):
            x_adv, attack_info = constrained_random_search_attack(
                model,
                data["x_test"],
                data["y_test"],
                constrained=constrained,
                n_restarts=args.n_restarts,
                n_steps=args.n_steps,
                seed=args.seed,
                feature_names=data["feature_names"],
                config=config,
            )
            adv_probs = predict_proba_positive(model, x_adv)
            adv_metrics = summarize_predictions(
                data["y_test"], adv_probs, n_bootstrap=200, seed=args.seed
            )
            n_succ = attack_info["n_success"]
            n_elig = attack_info["n_eligible"]
            asr_lo, asr_hi = wilson_interval(n_succ, n_elig)
            row = {
                "model": model.name,
                "constrained": constrained,
                "asr": attack_info["asr"],
                "asr_wilson_low": asr_lo,
                "asr_wilson_high": asr_hi,
                "n_eligible": n_elig,
                "n_success": n_succ,
                "n_rewritten": attack_info["n_rewritten"],
                "mean_l2": attack_info["mean_l2"],
                "mean_l2_flips": attack_info["mean_l2_flips"],
                "clean_auroc": clean_metrics["auroc"]["estimate"],
                "clean_brier": clean_metrics["brier"]["estimate"],
                "clean_ece": clean_metrics["ece"]["estimate"],
                "adv_auroc": adv_metrics["auroc"]["estimate"],
                "adv_brier": adv_metrics["brier"]["estimate"],
                "adv_ece": adv_metrics["ece"]["estimate"],
                "delta_auroc": clean_metrics["auroc"]["estimate"]
                - adv_metrics["auroc"]["estimate"],
                "delta_brier": adv_metrics["brier"]["estimate"]
                - clean_metrics["brier"]["estimate"],
                "delta_ece": adv_metrics["ece"]["estimate"]
                - clean_metrics["ece"]["estimate"],
                "n_restarts": args.n_restarts,
                "n_steps": args.n_steps,
            }
            rows.append(row)
            success_by_model[model.name]["con" if constrained else "uncon"] = attack_info[
                "success_mask"
            ]
            np.save(
                out_raw / f"x_adv_{model.name}_{'con' if constrained else 'uncon'}.npy",
                x_adv,
            )

        con = success_by_model[model.name]["con"]
        uncon = success_by_model[model.name]["uncon"]
        clean_pred = (clean_probs >= 0.5).astype(int)
        elig = clean_pred == data["y_test"]
        only_con = int(np.sum(elig & con & ~uncon))
        only_uncon = int(np.sum(elig & ~con & uncon))
        both = int(np.sum(elig & con & uncon))
        neither = int(np.sum(elig & ~con & ~uncon))
        # McNemar: discordant pairs with unconstrained-only as b, constrained-only as c.
        mc = mcnemar_exact(only_uncon, only_con)
        paired.append(
            {
                "model": model.name,
                "n_eligible": int(elig.sum()),
                "both_success": both,
                "only_unconstrained": only_uncon,
                "only_constrained": only_con,
                "neither": neither,
                "mcnemar_pvalue": mc["pvalue"],
            }
        )

    table = pd.DataFrame(rows)
    paired_table = pd.DataFrame(paired)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "evasion_metrics.csv", index=False)
    (out / "evasion_metrics.json").write_text(table.to_json(orient="records", indent=2) + "\n")
    paired_table.to_csv(out / "evasion_mcnemar.csv", index=False)
    (out / "evasion_mcnemar.json").write_text(
        paired_table.to_json(orient="records", indent=2) + "\n"
    )
    print(table.to_string(index=False))
    print(paired_table.to_string(index=False))
    print(f"wrote {out / 'evasion_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
