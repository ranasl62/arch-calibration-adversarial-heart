#!/usr/bin/env python3
"""Defense ablations C0–C5 under constrained evasion (primary contrast)."""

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
from arch.data.uci import FEATURE_NAMES  # noqa: E402
from arch.defenses.stack import apply_defense, asr_with_defense, noise_augment  # noqa: E402
from arch.evaluation.metrics import expected_calibration_error, summarize_predictions  # noqa: E402
from arch.evaluation.stats import newcombe_difference  # noqa: E402
from arch.models.baselines import (  # noqa: E402
    build_estimators,
    fit_calibrated,
    fit_ensemble,
    predict_proba_positive,
)


def train_bundle(data, seed, calibration, noise_augmented: bool, config):
    x_train, y_train = data["x_train"], data["y_train"]
    if noise_augmented:
        x_train, y_train = noise_augment(
            x_train, y_train, seed=seed, feature_names=FEATURE_NAMES, config=config
        )

    fitted = []
    for name, est in build_estimators(seed=seed).items():
        fitted.append(
            fit_calibrated(
                name,
                est,
                x_train,
                y_train,
                data["x_calib"],
                data["y_calib"],
                method=calibration,
            )
        )
    fitted.append(fit_ensemble(fitted[:3]))
    return fitted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration", default="isotonic")
    args = parser.parse_args()

    data = load_uci_primary(ROOT)
    config = load_constraint_config(ROOT / "configs" / "constraints.yaml")

    rows = []
    for defense_id in ["C0", "C1", "C2", "C3", "C4", "C5"]:
        models = train_bundle(
            data, args.seed, args.calibration, defense_id in {"C2", "C5"}, config
        )
        # Primary model for defense contrast: calibrated ensemble
        model = models[-1]
        ref_scores = predict_proba_positive(model, data["x_calib"])
        clean_pred = (predict_proba_positive(model, data["x_test"]) >= 0.5).astype(int)

        x_adv, attack_info = constrained_random_search_attack(
            model,
            data["x_test"],
            data["y_test"],
            constrained=True,
            n_restarts=20,
            n_steps=40,
            seed=args.seed,
            feature_names=FEATURE_NAMES,
            config=config,
        )
        decision = apply_defense(
            model,
            x_adv,
            data["x_test"],
            defense_id=defense_id,
            ref_scores=ref_scores,
            feature_names=FEATURE_NAMES,
            config=config,
        )
        adv_pred = (decision.probs >= 0.5).astype(int)
        # For ECE, use non-abstained predictions only
        mask = ~decision.abstain
        if mask.sum() >= 5 and len(np.unique(data["y_test"][mask])) > 1:
            ece = expected_calibration_error(data["y_test"][mask], decision.probs[mask])
            auroc = summarize_predictions(
                data["y_test"][mask],
                decision.probs[mask],
                n_bootstrap=100,
                seed=args.seed,
            )["auroc"]["estimate"]
        else:
            ece = float("nan")
            auroc = float("nan")

        asr = asr_with_defense(data["y_test"], clean_pred, adv_pred, decision.abstain)
        coverage = float((~decision.abstain).mean())
        elig_cov = (clean_pred == data["y_test"]) & ~decision.abstain
        rows.append(
            {
                "defense": defense_id,
                "model": model.name,
                "asr": asr,
                "n_eligible_covered": int(elig_cov.sum()),
                "n_success_covered": int(np.sum(elig_cov & (adv_pred != data["y_test"]))),
                "ece": ece,
                "auroc_covered": auroc,
                "coverage": coverage,
                "reject_rate": float(decision.rejected.mean()),
                "drift_flag": decision.drift_flag,
                "raw_attack_asr": attack_info["asr"],
            }
        )

    table = pd.DataFrame(rows)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "defense_ablation.csv", index=False)
    (out / "defense_ablation.json").write_text(
        table.to_json(orient="records", indent=2) + "\n"
    )

    # Primary contrast C0 vs C5
    c0 = table.loc[table.defense == "C0"].iloc[0]
    c5 = table.loc[table.defense == "C5"].iloc[0]
    delta, lo, hi = newcombe_difference(
        int(c0["n_success_covered"]), int(c0["n_eligible_covered"]),
        int(c5["n_success_covered"]), int(c5["n_eligible_covered"]),
    )
    contrast = {
        "primary_contrast": "C0_vs_C5",
        "delta_asr": delta,
        "delta_asr_newcombe_low": lo,
        "delta_asr_newcombe_high": hi,
        "delta_ece": float(c0["ece"] - c5["ece"])
        if pd.notna(c0["ece"]) and pd.notna(c5["ece"])
        else None,
        "c0_asr": float(c0["asr"]),
        "c5_asr": float(c5["asr"]),
        "c0_ece": float(c0["ece"]) if pd.notna(c0["ece"]) else None,
        "c5_ece": float(c5["ece"]) if pd.notna(c5["ece"]) else None,
        "c5_coverage": float(c5["coverage"]),
    }
    (out / "primary_contrast_C0_C5.json").write_text(json.dumps(contrast, indent=2) + "\n")
    print(table.to_string(index=False))
    print(json.dumps(contrast, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
