#!/usr/bin/env python3
"""Reliability (calibration) curves for the clean isotonic models on Cleveland and BRFSS.

Retrains the seed-42 bundle used for the locked baseline tables, checks that test AUROC
reproduces them, and writes per-bin reliability data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arch.data.io import load_brfss_external, load_uci_primary  # noqa: E402
from arch.models.baselines import build_estimators, fit_calibrated, fit_ensemble, predict_proba_positive  # noqa: E402

TABLES = ROOT / "results" / "tables"
COHORTS = {
    "cleveland": (load_uci_primary, TABLES / "baseline_metrics_isotonic.csv", 5),
    "brfss": (load_brfss_external, TABLES / "brfss" / "baseline_metrics_isotonic.csv", 10),
}
AUROC_TOLERANCE = 1e-6
SEED = 42


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            rows.append({"bin": b, "bin_low": edges[b], "bin_high": edges[b + 1], "n": int(mask.sum()),
                         "mean_predicted": float(p[mask].mean()), "fraction_positive": float(y[mask].mean())})
    return pd.DataFrame(rows)


def run_cohort(name: str) -> pd.DataFrame:
    loader, locked_path, n_bins = COHORTS[name]
    data = loader(ROOT)
    fitted = [fit_calibrated(n, est, data["x_train"], data["y_train"], data["x_calib"], data["y_calib"])
              for n, est in build_estimators(seed=SEED).items()]
    fitted.append(fit_ensemble(fitted))
    locked = pd.read_csv(locked_path).set_index("model")
    frames = []
    for model in fitted:
        p = predict_proba_positive(model, data["x_test"])
        auroc = roc_auc_score(data["y_test"], p)
        expected = float(locked.at[model.name, "auroc"])
        if abs(auroc - expected) > AUROC_TOLERANCE:
            raise SystemExit(f"{name}/{model.name}: AUROC {auroc:.6f} does not reproduce locked {expected:.6f}")
        frames.append(reliability_bins(data["y_test"], p, n_bins).assign(cohort=name, model=model.name))
        print(f"{name} {model.name}: AUROC {auroc:.3f} reproduced")
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    table = pd.concat([run_cohort(c) for c in COHORTS], ignore_index=True)
    out = TABLES / "reliability_isotonic.csv"
    table.to_csv(out, index=False)
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
