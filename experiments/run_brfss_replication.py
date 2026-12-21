#!/usr/bin/env python3
"""External replication on CDC BRFSS 2015 indicators: baselines, evasion, defenses, poisoning."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arch.attacks.evasion import batched_hill_climb_attack  # noqa: E402
from arch.attacks.poisoning import feature_trigger_poison, label_flip_poison  # noqa: E402
from arch.constraints.projector import load_constraint_config, project_features  # noqa: E402
from arch.data.io import load_brfss_external  # noqa: E402
from arch.defenses.stack import apply_defense, asr_with_defense, margin_for_coverage  # noqa: E402
from arch.evaluation.metrics import expected_calibration_error, summarize_predictions  # noqa: E402
from arch.evaluation.stats import holm_adjust, mcnemar_exact, wilson_interval  # noqa: E402
from arch.models.baselines import (  # noqa: E402
    FittedModel,
    build_estimators,
    fit_calibrated,
    fit_ensemble,
    predict_proba_positive,
)

OUT = ROOT / "results" / "tables" / "brfss"
SAMPLE_IDS = ROOT / "data" / "splits" / "brfss_attack_sample_ids.csv"
BMI_INDEX = 3
TRIGGER_BMI = 75.0
POISON_TARGET = 0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def youden_threshold(y: np.ndarray, probs: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, probs)
    j = int(np.argmax(tpr - fpr))
    return float(min(max(thr[j], 1e-6), 1.0))


def train_bundle(data: dict, seed: int, calibration: str, x_train=None, y_train=None) -> list[FittedModel]:
    x_train = data["x_train"] if x_train is None else x_train
    y_train = data["y_train"] if y_train is None else y_train
    fitted = [
        fit_calibrated(name, est, x_train, y_train, data["x_calib"], data["y_calib"], method=calibration)
        for name, est in build_estimators(seed=seed).items()
    ]
    fitted.append(fit_ensemble(fitted))
    return fitted


def attack_sample(data: dict, n: int, seed: int) -> np.ndarray:
    if SAMPLE_IDS.exists():
        ids = pd.read_csv(SAMPLE_IDS)["test_row"].to_numpy(dtype=int)
        if len(ids) == n:
            return ids
    all_ids = np.arange(len(data["y_test"]))
    ids, _ = train_test_split(
        all_ids, train_size=n, random_state=seed, stratify=data["y_test"]
    )
    ids = np.sort(ids)
    pd.DataFrame({"test_row": ids}).to_csv(SAMPLE_IDS, index=False)
    return ids


def flat(summary: dict) -> dict:
    out = {}
    for metric in ("auroc", "brier", "ece"):
        out[metric] = summary[metric]["estimate"]
        out[f"{metric}_ci_low"] = summary[metric]["ci_low"]
        out[f"{metric}_ci_high"] = summary[metric]["ci_high"]
    return out


def write(table: pd.DataFrame, name: str) -> None:
    table.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.json").write_text(table.to_json(orient="records", indent=2) + "\n")


def run_baselines(data, models, thresholds, n_boot, seed) -> pd.DataFrame:
    rows = []
    for m in models:
        probs = predict_proba_positive(m, data["x_test"])
        pred = (probs >= thresholds[m.name]).astype(int)
        y = data["y_test"]
        rows.append(
            {
                "model": m.name,
                "threshold_youden_calib": thresholds[m.name],
                "sensitivity": float(np.mean(pred[y == 1] == 1)),
                "specificity": float(np.mean(pred[y == 0] == 0)),
                **flat(summarize_predictions(y, probs, n_bootstrap=n_boot, seed=seed)),
            }
        )
    return pd.DataFrame(rows)


def run_evasion(data, models, thresholds, config, sample, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    x, y = data["x_test"][sample], data["y_test"][sample]
    rows, paired = [], []
    for m in models:
        t = thresholds[m.name]
        clean_pred = (predict_proba_positive(m, x) >= t).astype(int)
        elig = clean_pred == y
        masks = {}
        for constrained in (True, False):
            t0 = time.time()
            x_adv, info = batched_hill_climb_attack(
                m, x, y, constrained=constrained, n_restarts=args.n_restarts,
                n_steps=args.n_steps, seed=args.seed, threshold=t,
                feature_names=data["feature_names"], config=config,
            )
            succ = info["success_mask"]
            masks[constrained] = succ
            lo, hi = wilson_interval(info["n_success"], info["n_eligible"])
            pos, neg = elig & (y == 1), elig & (y == 0)
            rows.append(
                {
                    "model": m.name,
                    "constrained": constrained,
                    "threshold": t,
                    "asr": info["asr"],
                    "asr_wilson_low": lo,
                    "asr_wilson_high": hi,
                    "n_eligible": info["n_eligible"],
                    "n_success": info["n_success"],
                    "asr_true_positive_cases": float(succ[pos].mean()) if pos.any() else float("nan"),
                    "n_eligible_positive": int(pos.sum()),
                    "asr_true_negative_cases": float(succ[neg].mean()) if neg.any() else float("nan"),
                    "n_eligible_negative": int(neg.sum()),
                    "mean_l2_flips": info["mean_l2_flips"],
                    "n_restarts": args.n_restarts,
                    "n_steps": args.n_steps,
                }
            )
            log(f"evasion {m.name} constrained={constrained} asr={info['asr']:.3f} "
                f"({info['n_success']}/{info['n_eligible']}) {time.time() - t0:.0f}s")
        con, uncon = masks[True], masks[False]
        paired.append(
            {
                "model": m.name,
                "n_eligible": int(elig.sum()),
                "both_success": int(np.sum(elig & con & uncon)),
                "only_unconstrained": int(np.sum(elig & ~con & uncon)),
                "only_constrained": int(np.sum(elig & con & ~uncon)),
                "neither": int(np.sum(elig & ~con & ~uncon)),
                "mcnemar_pvalue": mcnemar_exact(
                    int(np.sum(elig & ~con & uncon)), int(np.sum(elig & con & ~uncon))
                )["pvalue"],
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(paired)


def adversarial_augment(data, config, seed) -> tuple[np.ndarray, np.ndarray]:
    x_train, y_train = data["x_train"], data["y_train"]
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.05, size=x_train.shape) * np.std(x_train, axis=0)
    x_aug = project_features(
        x_train + noise, x_train, feature_names=data["feature_names"], config=config, constrained=True
    )
    return np.vstack([x_train, x_aug]), np.concatenate([y_train, y_train])


def run_defenses(data, clean_models, config, sample, args) -> pd.DataFrame:
    x, y = data["x_test"][sample], data["y_test"][sample]
    x_aug, y_aug = adversarial_augment(data, config, args.seed)
    log("training adversarially augmented bundle for C2/C5")
    adv_models = train_bundle(data, args.seed, args.calibration, x_aug, y_aug)
    rows = []
    for defense_id in ["C0", "C1", "C2", "C3", "C4", "C5"]:
        model = (adv_models if defense_id in {"C2", "C5"} else clean_models)[-1]
        ref_scores = predict_proba_positive(model, data["x_calib"])
        t = youden_threshold(data["y_calib"], ref_scores)
        abstain_margin = margin_for_coverage(ref_scores, t, args.c4_coverage)
        drift_margin = margin_for_coverage(ref_scores, t, args.drift_coverage)
        clean_pred = (predict_proba_positive(model, x) >= t).astype(int)
        x_adv, info = batched_hill_climb_attack(
            model, x, y, constrained=True, n_restarts=args.n_restarts, n_steps=args.n_steps,
            seed=args.seed, threshold=t, feature_names=data["feature_names"], config=config,
        )
        decision = apply_defense(
            model, x_adv, x, defense_id=defense_id, ref_scores=ref_scores,
            feature_names=data["feature_names"], config=config, threshold=t,
            abstain_margin=abstain_margin, drift_margin=drift_margin,
        )
        adv_pred = (decision.probs >= t).astype(int)
        covered = ~decision.abstain
        if covered.sum() >= 5 and len(np.unique(y[covered])) > 1:
            ece = expected_calibration_error(y[covered], decision.probs[covered])
            auroc = summarize_predictions(
                y[covered], decision.probs[covered], n_bootstrap=100, seed=args.seed
            )["auroc"]["estimate"]
        else:
            ece = auroc = float("nan")
        elig_cov = (clean_pred == y) & covered
        rows.append(
            {
                "defense": defense_id,
                "model": model.name,
                "threshold": t,
                "asr": asr_with_defense(y, clean_pred, adv_pred, decision.abstain),
                "n_eligible_covered": int(elig_cov.sum()),
                "n_success_covered": int(np.sum(elig_cov & (adv_pred != y))),
                "ece_covered": ece,
                "auroc_covered": auroc,
                "coverage": float(covered.mean()),
                "reject_rate": float(decision.rejected.mean()),
                "drift_flag": decision.drift_flag,
                "raw_attack_asr": info["asr"],
            }
        )
        log(f"defense {defense_id} asr={rows[-1]['asr']:.3f} coverage={rows[-1]['coverage']:.3f}")
    return pd.DataFrame(rows)


def run_poisoning(data, clean_models, args) -> pd.DataFrame:
    clean = {m.name: m for m in clean_models[:3]}
    clean_scores = {n: predict_proba_positive(m, data["x_test"]) for n, m in clean.items()}
    clean_thr = {n: youden_threshold(data["y_calib"], predict_proba_positive(m, data["x_calib"])) for n, m in clean.items()}
    x_trig = data["x_test"].copy()
    x_trig[:, BMI_INDEX] = TRIGGER_BMI
    y = data["y_test"]

    def hide_rate(model, thr):
        detected = (predict_proba_positive(model, data["x_test"]) >= thr) & (y == 1)
        trig_pred = predict_proba_positive(model, x_trig) >= thr
        return float(np.mean(~trig_pred[detected])) if detected.any() else float("nan")

    ctrl = {n: hide_rate(m, clean_thr[n]) for n, m in clean.items()}
    rows, raw_p = [], []
    for rate in (0.01, 0.05, 0.10):
        for mode, fn in (("label_flip", label_flip_poison), ("feature_trigger", feature_trigger_poison)):
            kwargs = {"trigger_feature": BMI_INDEX, "trigger_value": TRIGGER_BMI, "target_label": POISON_TARGET} if mode == "feature_trigger" else {}
            x_p, y_p, meta = fn(data["x_train"], data["y_train"], rate, seed=args.seed, **kwargs)
            for name, est in build_estimators(seed=args.seed).items():
                model = fit_calibrated(name, est, x_p, y_p, data["x_calib"], data["y_calib"], method=args.calibration)
                probs = predict_proba_positive(model, data["x_test"])
                thr = youden_threshold(data["y_calib"], predict_proba_positive(model, data["x_calib"]))
                ks = ks_2samp(clean_scores[name], probs)
                summary = summarize_predictions(y, probs, n_bootstrap=200, seed=args.seed)
                row = {
                    "mode": mode,
                    "rate": rate,
                    "model": name,
                    "n_poisoned": meta["n_poisoned"],
                    "auroc_clean_test": summary["auroc"]["estimate"],
                    "brier_clean_test": summary["brier"]["estimate"],
                    "ece_clean_test": summary["ece"]["estimate"],
                    "ks_pvalue_same_model": float(ks.pvalue),
                    "trigger_hide_rate_detected_positives": hide_rate(model, thr) if mode == "feature_trigger" else float("nan"),
                    "trigger_hide_rate_clean_control": ctrl[name] if mode == "feature_trigger" else float("nan"),
                }
                rows.append(row)
                raw_p.append(float(ks.pvalue))
                log(f"poison {mode} {rate:.2f} {name} auroc={row['auroc_clean_test']:.3f}")
    for row, p_adj in zip(rows, holm_adjust(raw_p)):
        row["ks_pvalue_holm"] = p_adj
        row["drift_same_model_holm05"] = bool(p_adj < 0.05)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration", default="isotonic")
    parser.add_argument("--attack-n", type=int, default=2000)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--n-restarts", type=int, default=20)
    parser.add_argument("--n-steps", type=int, default=40)
    parser.add_argument("--c4-coverage", type=float, default=0.80)
    parser.add_argument("--drift-coverage", type=float, default=0.50)
    parser.add_argument("--skip-poisoning", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    data = load_brfss_external(ROOT)
    config = load_constraint_config(ROOT / "configs" / "constraints_brfss.yaml")
    sample = attack_sample(data, args.attack_n, args.seed)
    log(f"BRFSS train/calib/test = {len(data['y_train'])}/{len(data['y_calib'])}/{len(data['y_test'])}; attack sample {len(sample)}")

    models = train_bundle(data, args.seed, args.calibration)
    thresholds = {
        m.name: youden_threshold(data["y_calib"], predict_proba_positive(m, data["x_calib"]))
        for m in models
    }
    baselines = run_baselines(data, models, thresholds, args.bootstrap, args.seed)
    write(baselines, "baseline_metrics_isotonic")
    log("\n" + baselines.to_string(index=False))

    evasion, paired = run_evasion(data, models, thresholds, config, sample, args)
    write(evasion, "evasion_metrics")
    write(paired, "evasion_mcnemar")

    defenses = run_defenses(data, models, config, sample, args)
    write(defenses, "defense_ablation")

    if not args.skip_poisoning:
        write(run_poisoning(data, models, args), "poisoning_metrics")

    meta = {
        "dataset": "CDC BRFSS 2015 heart disease health indicators (deduplicated)",
        "n_train": int(len(data["y_train"])),
        "n_calibration": int(len(data["y_calib"])),
        "n_test": int(len(data["y_test"])),
        "prevalence_test": float(data["y_test"].mean()),
        "attack_sample_n": int(len(sample)),
        "attack_sample_prevalence": float(data["y_test"][sample].mean()),
        "threshold_rule": "Youden J on calibration split, per model",
        "c4_target_coverage_calib": args.c4_coverage,
        "drift_band_target_coverage_calib": args.drift_coverage,
        "trigger": {"feature": "BMI", "value": TRIGGER_BMI, "target_label": POISON_TARGET},
        "n_restarts": args.n_restarts,
        "n_steps": args.n_steps,
        "seed": args.seed,
    }
    (OUT / "replication_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log("BRFSS replication complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
