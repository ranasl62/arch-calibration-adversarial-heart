#!/usr/bin/env python3
"""Robustness checks for the ARCH protocol.

Analyses (per cohort unless noted):
  budget      constrained vs unconstrained ASR at matched standardized-L2 budgets
  adaptive    defense ablation against an attacker that targets the abstention band
  drift       KS drift-flag rate on batches with a varying share of attacked records
  basescore   attack guided by the uncalibrated base score, success on calibrated output
  coordinate  greedy feasible coordinate search (stronger query attack), incl. C4 adaptive
  attackseeds hill-climb ASR across ten attack seeds (Cleveland)
  gradient    white-box PGD on differentiable base scores (transfer for trees)
  advtrain    adversarial training on coordinate-search examples, then adaptive re-attack
  coordbudget coordinate search under matched standardized-L2 budgets, incl. round-limit counts
  boxes       coordinate search and hill-climb with numeric relative boxes scaled 0.5x / 1x / 2x
  recalens    ensemble recalibrated after averaging: clean metrics and C4 under attack
  thresholds  decision thresholds and abstention half-widths per model
  feasible    hill-climb and coordinate search across feasible-set variants (one summary table)
  poisonseeds repeated poisoning draws (Cleveland)
  frozen      constrained evasion with ca/thal immutable (Cleveland)
  trigger     share of triggered records rejected by the plausibility check (C1)
  ecebins     clean ECE under 5/10/15 equal-width bins (Cleveland)
  stdl2       standardized L2 of the released Table 2 adversarial matrices (Cleveland)
  integrity   codebook legality and per-feature deltas of those matrices (Cleveland)
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arch.attacks.evasion import (  # noqa: E402
    batched_hill_climb_attack,
    constrained_random_search_attack,
    coordinate_search_attack,
)
from arch.attacks.gradient import differentiable_bases, pgd_attack  # noqa: E402
from arch.attacks.poisoning import feature_trigger_poison, label_flip_poison  # noqa: E402
from arch.constraints.projector import ConstraintConfig, load_constraint_config, project_features  # noqa: E402
from arch.data.io import load_brfss_external, load_uci_primary  # noqa: E402
from arch.data.uci import FEATURE_NAMES  # noqa: E402
from arch.defenses.stack import (  # noqa: E402
    apply_defense,
    is_plausible,
    margin_for_coverage,
    noise_augment,
)
from arch.evaluation.metrics import expected_calibration_error, summarize_predictions  # noqa: E402
from arch.evaluation.stats import wilson_interval  # noqa: E402
from arch.models.baselines import (  # noqa: E402
    FittedModel,
    build_estimators,
    fit_calibrated,
    fit_ensemble,
    predict_proba_positive,
    recalibrated_ensemble,
    train_bundle,
    uncalibrated,
)

OUT = ROOT / "results" / "tables" / "revision"
BUDGETS = [0.5, 1.0, 2.0, 3.0, 5.0, None]
CONTAMINATION = [0.0, 0.05, 0.10, 0.25, 0.50, 1.0]
DEFENSES = ["C0", "C1", "C2", "C3", "C4", "C5"]
RATES = (0.01, 0.05, 0.10)
POISON_SEEDS = [42] + list(range(19))


@dataclass
class Cohort:
    name: str
    data: dict
    config: ConstraintConfig
    rows: np.ndarray
    feature_names: list[str]
    youden: bool
    trigger_feature: int
    trigger_value: float
    c4_coverage: float = 0.80
    drift_coverage: float = 0.50

    @property
    def x(self) -> np.ndarray:
        return self.data["x_test"][self.rows]

    @property
    def y(self) -> np.ndarray:
        return self.data["y_test"][self.rows]

    @property
    def norm_scale(self) -> np.ndarray:
        return np.maximum(np.std(self.data["x_train"], axis=0), 1e-3)

    def threshold(self, model: FittedModel) -> float:
        if not self.youden:
            return 0.5
        probs = predict_proba_positive(model, self.data["x_calib"])
        fpr, tpr, thr = roc_curve(self.data["y_calib"], probs)
        return float(min(max(thr[int(np.argmax(tpr - fpr))], 1e-6), 1.0))

    def margins(self, model: FittedModel, threshold: float) -> tuple[float, float]:
        if not self.youden:
            return 0.15, 0.25
        ref = predict_proba_positive(model, self.data["x_calib"])
        return (
            margin_for_coverage(ref, threshold, self.c4_coverage),
            margin_for_coverage(ref, threshold, self.drift_coverage),
        )


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write(table: pd.DataFrame, cohort: str, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{cohort}_{name}.csv"
    table.to_csv(path, index=False)
    log(f"wrote {path.relative_to(ROOT)}\n{table.to_string(index=False)}")


def load_cohort(name: str) -> Cohort:
    if name == "cleveland":
        data = load_uci_primary(ROOT)
        return Cohort(
            name, data, load_constraint_config(ROOT / "configs" / "constraints.yaml"),
            np.arange(len(data["y_test"])), FEATURE_NAMES, youden=False,
            trigger_feature=3, trigger_value=180.0,
        )
    data = load_brfss_external(ROOT)
    rows = pd.read_csv(ROOT / "data" / "splits" / "brfss_attack_sample_ids.csv")["test_row"].to_numpy(dtype=int)
    return Cohort(
        name, data, load_constraint_config(ROOT / "configs" / "constraints_brfss.yaml"),
        rows, data["feature_names"], youden=True, trigger_feature=3, trigger_value=75.0,
    )


def attack(cohort: Cohort, model: FittedModel, threshold: float, *, constrained: bool, seed: int, **kwargs):
    return batched_hill_climb_attack(
        model, cohort.x, cohort.y, constrained=constrained, seed=seed, threshold=threshold,
        feature_names=cohort.feature_names, config=cohort.config,
        norm_scale=cohort.norm_scale, **kwargs,
    )


def asr_row(info: dict) -> dict:
    lo, hi = wilson_interval(info["n_success"], info["n_eligible"])
    return {
        "n_success": info["n_success"], "n_eligible": info["n_eligible"],
        "asr": info["asr"], "asr_wilson_low": lo, "asr_wilson_high": hi,
    }


def std_l2(cohort: Cohort, x_adv: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float("nan")
    return float(np.mean(np.linalg.norm((x_adv[mask] - cohort.x[mask]) / cohort.norm_scale, axis=1)))


def run_budget(cohort: Cohort, models: list[FittedModel], seed: int) -> None:
    rows = []
    for m in models:
        t = cohort.threshold(m)
        for budget in BUDGETS:
            for constrained in (True, False):
                x_adv, info = attack(cohort, m, t, constrained=constrained, seed=seed, budget=budget)
                rows.append({
                    "model": m.name, "budget": "inf" if budget is None else budget,
                    "constrained": constrained, **asr_row(info),
                    "std_l2_flips": std_l2(cohort, x_adv, info["success_mask"]),
                })
                log(f"budget {m.name} eps={budget} con={constrained} asr={info['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "matched_budget")


def defense_outcome(cohort, model, x_adv, threshold, defense_id, margins) -> dict:
    abstain_margin, drift_margin = margins
    ref = predict_proba_positive(model, cohort.data["x_calib"])
    decision = apply_defense(
        model, x_adv, cohort.x, defense_id=defense_id, ref_scores=ref,
        feature_names=cohort.feature_names, config=cohort.config, threshold=threshold,
        abstain_margin=abstain_margin, drift_margin=drift_margin,
    )
    clean_pred = (predict_proba_positive(model, cohort.x) >= threshold).astype(int)
    adv_pred = (decision.probs >= threshold).astype(int)
    covered = ~decision.abstain
    elig = (clean_pred == cohort.y) & covered
    k, n = int(np.sum(elig & (adv_pred != cohort.y))), int(elig.sum())
    lo, hi = wilson_interval(k, n) if n else (float("nan"), float("nan"))
    return {
        "n_success_covered": k, "n_eligible_covered": n, "asr": k / n if n else 0.0,
        "asr_wilson_low": lo, "asr_wilson_high": hi,
        "coverage": float(covered.mean()), "drift_flag": decision.drift_flag,
    }


def run_adaptive(cohort: Cohort, clean: list[FittedModel], augmented: list[FittedModel], seed: int) -> None:
    rows = []
    for defense_id in DEFENSES:
        model = (augmented if defense_id in {"C2", "C5"} else clean)[-1]
        t = cohort.threshold(model)
        margins = cohort.margins(model, t)
        target = {"C3": margins[1], "C4": margins[0], "C5": max(margins)}.get(defense_id, 0.0)
        for attacker, margin in (("non_adaptive", 0.0), ("adaptive", target)):
            x_adv, info = attack(cohort, model, t, constrained=True, seed=seed, margin=margin)
            rows.append({
                "defense": defense_id, "attacker": attacker, "target_margin": margin,
                "raw_attack_asr": info["asr"],
                **defense_outcome(cohort, model, x_adv, t, defense_id, margins),
            })
            log(f"adaptive {defense_id} {attacker} m={margin:.3f} asr={rows[-1]['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "adaptive_defense")


def run_drift(cohort: Cohort, clean: list[FittedModel], seed: int, n_batches: int, batch_sizes: list[int]) -> None:
    model = clean[-1]
    t = cohort.threshold(model)
    ref = predict_proba_positive(model, cohort.data["x_calib"])
    x_adv, _ = attack(cohort, model, t, constrained=True, seed=seed)
    clean_scores = predict_proba_positive(model, cohort.x)
    adv_scores = predict_proba_positive(model, x_adv)
    rng = np.random.default_rng(seed)
    rows = []
    for size in batch_sizes:
        for q in CONTAMINATION:
            n_adv = int(round(q * size))
            fired = 0
            for _ in range(n_batches):
                idx = rng.integers(0, len(clean_scores), size=size)
                scores = clean_scores[idx].copy()
                scores[:n_adv] = adv_scores[idx[:n_adv]]
                fired += ks_2samp(ref, scores).pvalue < 0.05
            lo, hi = wilson_interval(fired, n_batches)
            rows.append({
                "batch_size": size, "attacked_share": q, "n_batches": n_batches,
                "flag_rate": fired / n_batches, "flag_wilson_low": lo, "flag_wilson_high": hi,
            })
            log(f"drift n={size} q={q} flag={fired / n_batches:.3f}")
    write(pd.DataFrame(rows), cohort.name, "drift_mixed_batches")


def run_basescore(cohort: Cohort, models: list[FittedModel], seed: int) -> None:
    rows = []
    for m in models:
        t = cohort.threshold(m)
        levels = int(np.unique(np.round(predict_proba_positive(m, cohort.x), 12)).size)
        for constrained in (True, False):
            for guide, score_model in (("calibrated", None), ("uncalibrated", uncalibrated(m))):
                _, info = attack(cohort, m, t, constrained=constrained, seed=seed, score_model=score_model)
                rows.append({
                    "model": m.name, "constrained": constrained, "guide": guide,
                    "distinct_calibrated_levels": levels, **asr_row(info),
                })
                log(f"basescore {m.name} con={constrained} {guide} asr={info['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "base_score_attack")


def run_attack_seeds(cohort: Cohort, models: list[FittedModel], n_seeds: int = 10) -> None:
    rows = []
    for m in models:
        t = cohort.threshold(m)
        for constrained in (True, False):
            for seed in range(n_seeds):
                _, info = attack(cohort, m, t, constrained=constrained, seed=seed)
                rows.append({"model": m.name, "constrained": constrained, "attack_seed": seed, **asr_row(info)})
        log(f"attack seeds {m.name} done")
    raw = pd.DataFrame(rows)
    write(raw, cohort.name, "attack_seeds_raw")
    summary = raw.groupby(["model", "constrained"]).agg(
        n_seeds=("attack_seed", "nunique"), asr_mean=("asr", "mean"),
        asr_min=("asr", "min"), asr_max=("asr", "max"), n_eligible=("n_eligible", "first"),
    ).reset_index()
    write(summary, cohort.name, "attack_seeds")


def train_bounds(cohort: Cohort) -> tuple[np.ndarray, np.ndarray]:
    x_train = cohort.data["x_train"]
    return x_train.min(axis=0), x_train.max(axis=0)


def fields_changed(cohort: Cohort, x_adv: np.ndarray, mask: np.ndarray) -> float:
    changed = (np.abs(x_adv - cohort.x) > 1e-9)[mask].sum(axis=1)
    return float(np.median(changed)) if changed.size else float("nan")


def coordinate(cohort: Cohort, model: FittedModel, x: np.ndarray, y: np.ndarray, threshold: float, *,
               constrained: bool = True, config: ConstraintConfig | None = None, margin: float = 0.0,
               budget: float | None = None):
    return coordinate_search_attack(
        model, x, y, constrained=constrained, threshold=threshold,
        feature_names=cohort.feature_names, bounds=train_bounds(cohort), config=config or cohort.config,
        margin=margin, tie_model=uncalibrated(model), budget=budget, norm_scale=cohort.norm_scale,
    )


def run_coordinate(cohort: Cohort, models: list[FittedModel]) -> None:
    numeric_only = replace(
        cohort.config,
        immutable=list(dict.fromkeys(cohort.config.immutable + list(cohort.config.categorical_codebooks))),
    )
    feasible_sets = [("declared", True, cohort.config)]
    if cohort.name == "cleveland":
        imaging = replace(cohort.config, immutable=list(cohort.config.immutable) + ["ca", "thal"])
        feasible_sets.append(("imaging_frozen", True, imaging))
    feasible_sets += [("numeric_only", True, numeric_only), ("none", False, cohort.config)]

    def run(m: FittedModel, t: float, constrained: bool, config=cohort.config, margin: float = 0.0):
        return coordinate(cohort, m, cohort.x, cohort.y, t, constrained=constrained, config=config, margin=margin)

    rows = []
    for m in models:
        t = cohort.threshold(m)
        for mutable, constrained, config in feasible_sets:
            x_adv, info = run(m, t, constrained, config)
            rows.append({
                "model": m.name, "mutable_set": mutable, "constrained": constrained, **asr_row(info),
                "std_l2_flips": std_l2(cohort, x_adv, info["success_mask"]),
                "median_fields_changed": fields_changed(cohort, x_adv, info["success_mask"]),
                "mean_queries": info["mean_queries"],
            })
            log(f"coordinate {m.name} {mutable} asr={info['asr']:.3f} q={info['mean_queries']:.0f}")
    write(pd.DataFrame(rows), cohort.name, "coordinate_attack")

    ensemble = models[-1]
    t = cohort.threshold(ensemble)
    margins = cohort.margins(ensemble, t)
    rows = []
    for attacker, margin in (("non_adaptive", 0.0), ("adaptive", margins[0])):
        x_adv, info = run(ensemble, t, True, margin=margin)
        rows.append({
            "defense": "C4", "attacker": attacker, "target_margin": margin,
            "raw_attack_asr": info["asr"],
            **defense_outcome(cohort, ensemble, x_adv, t, "C4", margins),
        })
        log(f"coordinate C4 {attacker} asr={rows[-1]['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "coordinate_defense")


def run_gradient(cohort: Cohort, models: list[FittedModel]) -> None:
    transfer = differentiable_bases(models[-1])
    feasible_sets = [("declared", True, cohort.config)]
    if cohort.name == "cleveland":
        feasible_sets.append(("imaging_frozen", True,
                              replace(cohort.config, immutable=list(cohort.config.immutable) + ["ca", "thal"])))
    feasible_sets.append(("none", False, cohort.config))
    rows = []
    for m in models:
        own = differentiable_bases(m)
        if not own:
            source, sources = "transfer from LR and NN", transfer
        elif m is models[-1]:
            source, sources = "LR and NN members", own
        else:
            source, sources = "own gradient", own
        t = cohort.threshold(m)
        for mutable, constrained, config in feasible_sets:
            x_adv, info = pgd_attack(
                m, cohort.x, cohort.y, gradient_sources=sources, constrained=constrained, threshold=t,
                feature_names=cohort.feature_names, bounds=train_bounds(cohort),
                norm_scale=cohort.norm_scale, config=config,
            )
            rows.append({
                "model": m.name, "mutable_set": mutable, "gradient_source": source, **asr_row(info),
                "std_l2_flips": std_l2(cohort, x_adv, info["success_mask"]),
                "median_fields_changed": fields_changed(cohort, x_adv, info["success_mask"]),
                "mean_steps": info["mean_steps"],
            })
            log(f"gradient {m.name} {mutable} asr={info['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "gradient_attack")


def adversarial_bundle(
    cohort: Cohort, clean: list[FittedModel], seed: int, max_rows: int | None, rounds: int
) -> list[FittedModel]:
    data = cohort.data
    x_tr, y_tr = data["x_train"], data["y_train"]
    if max_rows is not None and len(y_tr) > max_rows:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_rows, random_state=seed)
        sub, _ = next(splitter.split(x_tr, y_tr))
        x_src, y_src = x_tr[sub], y_tr[sub]
    else:
        x_src, y_src = x_tr, y_tr
    start = project_features(x_src, x_src, feature_names=cohort.feature_names, config=cohort.config)
    members = list(clean[:3])
    pool = {m.name: ([], []) for m in members}
    for r in range(1, rounds + 1):
        estimators = build_estimators(seed=seed)
        for i, m in enumerate(members):
            x_adv, info = coordinate(cohort, m, x_src, y_src, cohort.threshold(m))
            moved = np.any(np.abs(x_adv - start) > 1e-9, axis=1)
            pool[m.name][0].append(x_adv[moved])
            pool[m.name][1].append(y_src[moved])
            log(f"advtrain round {r} {m.name}: {int(moved.sum())} adversarial rows ({info['n_success']} flips)")
            members[i] = fit_calibrated(
                m.name, estimators[m.name], np.vstack([x_tr, *pool[m.name][0]]),
                np.concatenate([y_tr, *pool[m.name][1]]), data["x_calib"], data["y_calib"],
            )
    members.append(fit_ensemble(members))
    return members


def run_advtrain(cohort: Cohort, clean: list[FittedModel], seed: int, max_rows: int | None, rounds: int) -> None:
    hardened = adversarial_bundle(cohort, clean, seed, max_rows, rounds)
    x_test, y_test = cohort.data["x_test"], cohort.data["y_test"]
    rows = []
    for training, bundle in (("standard", clean), ("adversarial", hardened)):
        for m in bundle:
            t = cohort.threshold(m)
            clean_metrics = summarize_predictions(y_test, predict_proba_positive(m, x_test), n_bootstrap=0)
            _, coord = coordinate(cohort, m, cohort.x, cohort.y, t)
            _, hill = attack(cohort, m, t, constrained=True, seed=seed)
            rows.append({
                "training": training, "rounds": rounds if training == "adversarial" else 0, "model": m.name,
                **{k: clean_metrics[k]["estimate"] for k in ("auroc", "brier", "ece")},
                "coord_n_success": coord["n_success"], "coord_n_eligible": coord["n_eligible"],
                "coord_asr": coord["asr"], "hill_n_success": hill["n_success"],
                "hill_n_eligible": hill["n_eligible"], "hill_asr": hill["asr"],
            })
            log(f"advtrain {training} {m.name} coord={coord['asr']:.3f} hill={hill['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "adversarial_training")


def run_coord_budget(cohort: Cohort, models: list[FittedModel]) -> None:
    rows = []
    for m in models:
        t = cohort.threshold(m)
        for budget in BUDGETS:
            for constrained in (True, False):
                x_adv, info = coordinate(cohort, m, cohort.x, cohort.y, t, constrained=constrained, budget=budget)
                rows.append({
                    "model": m.name, "budget": "inf" if budget is None else budget, "constrained": constrained,
                    **asr_row(info), "std_l2_flips": std_l2(cohort, x_adv, info["success_mask"]),
                    "mean_queries": info["mean_queries"], "n_round_limit": info["n_round_limit"],
                })
                log(f"coordbudget {m.name} eps={budget} con={constrained} asr={info['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "coordinate_budget")


def run_boxes(cohort: Cohort, models: list[FittedModel], seed: int) -> None:
    rows = []
    for scale in (0.5, 1.0, 2.0):
        config = replace(cohort.config, relative_bounds={k: v * scale for k, v in cohort.config.relative_bounds.items()})
        scaled = replace(cohort, config=config)
        for m in models:
            t = cohort.threshold(m)
            _, coord = coordinate(cohort, m, cohort.x, cohort.y, t, config=config)
            _, hill = attack(scaled, m, t, constrained=True, seed=seed)
            rows.append({
                "box_scale": scale, "model": m.name,
                "coord_n_success": coord["n_success"], "coord_n_eligible": coord["n_eligible"], "coord_asr": coord["asr"],
                "hill_n_success": hill["n_success"], "hill_n_eligible": hill["n_eligible"], "hill_asr": hill["asr"],
            })
            log(f"boxes x{scale} {m.name} coord={coord['asr']:.3f} hill={hill['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "box_sensitivity")


def feasible_variants(cohort: Cohort) -> list[tuple[str, ConstraintConfig]]:
    cfg = cohort.config
    variants = [("declared", cfg)]
    if cohort.name == "cleveland":
        variants.append(("imaging_frozen", replace(cfg, immutable=list(cfg.immutable) + ["ca", "thal"])))
    variants.append(("numeric_only", replace(
        cfg, immutable=list(dict.fromkeys(cfg.immutable + list(cfg.categorical_codebooks))))))
    for scale in (0.5, 2.0):
        variants.append((f"boxes_x{scale:g}", replace(
            cfg, relative_bounds={k: v * scale for k, v in cfg.relative_bounds.items()})))
    return variants


def run_feasible_summary(cohort: Cohort, models: list[FittedModel], seed: int) -> None:
    rows = []
    for variant, config in feasible_variants(cohort):
        scoped = replace(cohort, config=config)
        for m in models:
            t = cohort.threshold(m)
            _, hill = attack(scoped, m, t, constrained=True, seed=seed)
            _, coord = coordinate(cohort, m, cohort.x, cohort.y, t, config=config)
            rows.append({
                "variant": variant, "model": m.name,
                "hill_n_success": hill["n_success"], "hill_n_eligible": hill["n_eligible"], "hill_asr": hill["asr"],
                "coord_n_success": coord["n_success"], "coord_n_eligible": coord["n_eligible"],
                "coord_asr": coord["asr"],
            })
            log(f"feasible {variant} {m.name} hill={hill['asr']:.3f} coord={coord['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "feasible_set_sensitivity")


def run_recalibrated_ensemble(cohort: Cohort, clean: list[FittedModel], seed: int) -> None:
    data = cohort.data
    rows = []
    for m in (clean[-1], recalibrated_ensemble(clean[:3], data["x_calib"], data["y_calib"])):
        t = cohort.threshold(m)
        margins = cohort.margins(m, t)
        metrics = summarize_predictions(data["y_test"], predict_proba_positive(m, data["x_test"]), n_bootstrap=0)
        base = {"model": m.name, "threshold": t, "c4_half_width": margins[0],
                **{k: metrics[k]["estimate"] for k in ("auroc", "brier", "ece")}}
        for attacker, margin in (("non_adaptive", 0.0), ("adaptive", margins[0])):
            x_adv, info = attack(cohort, m, t, constrained=True, seed=seed, margin=margin)
            rows.append({**base, "attack": "hill_climb", "attacker": attacker, "raw_attack_asr": info["asr"],
                         **defense_outcome(cohort, m, x_adv, t, "C4", margins)})
        x_adv, info = coordinate(cohort, m, cohort.x, cohort.y, t)
        rows.append({**base, "attack": "coordinate", "attacker": "non_adaptive", "raw_attack_asr": info["asr"],
                     **defense_outcome(cohort, m, x_adv, t, "C4", margins)})
        log(f"recalens {m.name} ece={base['ece']:.3f} done")
    write(pd.DataFrame(rows), cohort.name, "recalibrated_ensemble")


def run_thresholds(cohort: Cohort, clean: list[FittedModel], augmented: list[FittedModel]) -> None:
    rows = []
    for bundle, label in ((clean, "standard"), (augmented, "noise_augmented")):
        for m in bundle:
            t = cohort.threshold(m)
            c4, drift = cohort.margins(m, t)
            rows.append({"training": label, "model": m.name, "threshold": t,
                         "c4_half_width": c4, "drift_half_width": drift})
    write(pd.DataFrame(rows), cohort.name, "thresholds")


def hide_rate(model: FittedModel, x: np.ndarray, x_trig: np.ndarray, y: np.ndarray, t: float) -> float:
    detected = (predict_proba_positive(model, x) >= t) & (y == 1)
    trig_pred = predict_proba_positive(model, x_trig) >= t
    return float(np.mean(~trig_pred[detected])) if detected.any() else float("nan")


def run_poison_seeds(cohort: Cohort, clean: list[FittedModel]) -> None:
    data = cohort.data
    x_test, y_test = data["x_test"], data["y_test"]
    x_trig = x_test.copy()
    x_trig[:, cohort.trigger_feature] = cohort.trigger_value
    ctrl = {
        m.name: {
            "trigger_asr": float(np.mean(predict_proba_positive(m, x_trig) < 0.5)),
            "hide": hide_rate(m, x_test, x_trig, y_test, 0.5),
        }
        for m in clean[:3]
    }
    rows = []
    for poison_seed in POISON_SEEDS:
        for rate in RATES:
            for mode, fn in (("label_flip", label_flip_poison), ("feature_trigger", feature_trigger_poison)):
                x_p, y_p, meta = fn(data["x_train"], data["y_train"], rate, seed=poison_seed)
                for name, est in build_estimators(seed=42).items():
                    model = fit_calibrated(name, est, x_p, y_p, data["x_calib"], data["y_calib"])
                    probs = predict_proba_positive(model, x_test)
                    row = {
                        "poison_seed": poison_seed, "mode": mode, "rate": rate, "model": name,
                        "n_poisoned": meta["n_poisoned"],
                        "auroc_clean_test": summarize_predictions(y_test, probs, n_bootstrap=0)["auroc"]["estimate"],
                        "trigger_asr": float("nan"), "trigger_asr_control": float("nan"),
                        "hide_rate": float("nan"), "hide_rate_control": float("nan"),
                    }
                    if mode == "feature_trigger":
                        row.update({
                            "trigger_asr": float(np.mean(predict_proba_positive(model, x_trig) < 0.5)),
                            "trigger_asr_control": ctrl[name]["trigger_asr"],
                            "hide_rate": hide_rate(model, x_test, x_trig, y_test, 0.5),
                            "hide_rate_control": ctrl[name]["hide"],
                        })
                    rows.append(row)
        log(f"poison seed {poison_seed} done")
    raw = pd.DataFrame(rows)
    write(raw, cohort.name, "poisoning_seeds_raw")
    trig = raw[raw["mode"] == "feature_trigger"].assign(excess=lambda d: d.trigger_asr - d.trigger_asr_control)
    summary = trig.groupby(["rate", "model"]).agg(
        n_seeds=("poison_seed", "nunique"),
        trigger_asr_mean=("trigger_asr", "mean"),
        trigger_asr_p025=("trigger_asr", lambda s: s.quantile(0.025)),
        trigger_asr_p975=("trigger_asr", lambda s: s.quantile(0.975)),
        trigger_asr_control=("trigger_asr_control", "first"),
        share_above_control=("excess", lambda s: float(np.mean(s > 0))),
        hide_rate_mean=("hide_rate", "mean"),
        hide_rate_p025=("hide_rate", lambda s: s.quantile(0.025)),
        hide_rate_p975=("hide_rate", lambda s: s.quantile(0.975)),
        hide_rate_control=("hide_rate_control", "first"),
        auroc_mean=("auroc_clean_test", "mean"),
    ).reset_index()
    flips = raw[raw["mode"] == "label_flip"].groupby(["rate", "model"]).agg(
        auroc_mean=("auroc_clean_test", "mean"),
        auroc_p025=("auroc_clean_test", lambda s: s.quantile(0.025)),
        auroc_p975=("auroc_clean_test", lambda s: s.quantile(0.975)),
    ).reset_index()
    write(summary, cohort.name, "poisoning_seeds_trigger")
    write(flips, cohort.name, "poisoning_seeds_label_flip")


def run_frozen(cohort: Cohort, models: list[FittedModel], seed: int) -> None:
    frozen = replace(cohort.config, immutable=list(cohort.config.immutable) + ["ca", "thal"])
    rows = []
    for m in models:
        _, info = constrained_random_search_attack(
            m, cohort.x, cohort.y, constrained=True, seed=seed,
            feature_names=cohort.feature_names, config=frozen,
        )
        rows.append({"model": m.name, "immutable": "age, sex, ca, thal", **asr_row(info)})
        log(f"frozen {m.name} asr={info['asr']:.3f}")
    write(pd.DataFrame(rows), cohort.name, "frozen_ca_thal")


def run_trigger_plausibility(cohort: Cohort, clean: list[FittedModel]) -> None:
    x, y = cohort.data["x_test"], cohort.data["y_test"]
    x_trig = x.copy()
    x_trig[:, cohort.trigger_feature] = cohort.trigger_value
    rejected = ~is_plausible(x_trig, x, feature_names=cohort.feature_names, config=cohort.config)
    rows = [{"subset": "all test records", "n": len(y), "rejected_share": float(rejected.mean())}]
    for m in clean[:3]:
        t = cohort.threshold(m)
        detected = (predict_proba_positive(m, x) >= t) & (y == 1)
        rows.append({
            "subset": f"detected positives ({m.name})", "n": int(detected.sum()),
            "rejected_share": float(rejected[detected].mean()),
        })
    write(pd.DataFrame(rows), cohort.name, "trigger_plausibility")


def run_ece_bins(cohort: Cohort, models: list[FittedModel]) -> None:
    rows = []
    x, y = cohort.data["x_test"], cohort.data["y_test"]
    for m in models:
        probs = predict_proba_positive(m, x)
        rows.append({"model": m.name, **{
            f"ece_{b}_bins": expected_calibration_error(y, probs, n_bins=b) for b in (5, 10, 15)
        }})
    write(pd.DataFrame(rows), cohort.name, "ece_bins")


def run_std_l2(cohort: Cohort, models: list[FittedModel]) -> None:
    ev = pd.read_csv(ROOT / "results" / "tables" / "evasion_metrics.csv")
    rows = []
    for m in models:
        t = cohort.threshold(m)
        eligible = (predict_proba_positive(m, cohort.x) >= t).astype(int) == cohort.y
        for constrained, suffix in ((True, "con"), (False, "uncon")):
            x_adv = np.load(ROOT / "results" / "raw" / f"x_adv_{m.name}_{suffix}.npy")
            flipped = eligible & ((predict_proba_positive(m, x_adv) >= t).astype(int) != cohort.y)
            n_success = int(ev[(ev.model == m.name) & (ev.constrained == constrained)].n_success.iloc[0])
            if int(flipped.sum()) != n_success:
                raise RuntimeError(f"{m.name}/{suffix}: {int(flipped.sum())} flips vs locked {n_success}")
            rows.append({
                "model": m.name, "constrained": constrained,
                "std_l2_all": float(np.mean(np.linalg.norm((x_adv - cohort.x) / cohort.norm_scale, axis=1))),
                "std_l2_flips": std_l2(cohort, x_adv, flipped),
            })
    write(pd.DataFrame(rows), cohort.name, "std_l2")


def run_integrity(cohort: Cohort, models: list[FittedModel]) -> None:
    names, cfg = cohort.feature_names, cohort.config
    col = {f: i for i, f in enumerate(names)}
    integrity, deltas = [], []
    for m in models:
        for constrained, suffix in ((True, "con"), (False, "uncon")):
            x_adv = np.load(ROOT / "results" / "raw" / f"x_adv_{m.name}_{suffix}.npy")
            delta = np.abs(x_adv - cohort.x)
            for f in names:
                d = delta[:, col[f]]
                deltas.append({
                    "model": m.name, "constrained": constrained, "feature": f,
                    "mean_abs_delta": float(d.mean()), "median_abs_delta": float(np.median(d)),
                    "max_abs_delta": float(d.max()), "frac_changed": float(np.mean(d > 0)),
                })
            if constrained:
                bad = [f for f, codes in cfg.categorical_codebooks.items()
                       if not np.isin(x_adv[:, col[f]], codes).all()]
                integrity.append({
                    "model": m.name, "codebook_ok": not bad,
                    **{f"{f}_immutable": bool(np.array_equal(x_adv[:, col[f]], cohort.x[:, col[f]]))
                       for f in cfg.immutable},
                    "bad": str(bad),
                })
    out = ROOT / "results" / "tables" / "extended"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(integrity).to_csv(out / "table_constraint_integrity.csv", index=False)
    pd.DataFrame(deltas).to_csv(out / "table_feature_abs_delta.csv", index=False)
    log("wrote results/tables/extended/table_constraint_integrity.csv and table_feature_abs_delta.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", choices=["cleveland", "brfss"], required=True)
    parser.add_argument("--only", nargs="*", default=None, help="subset of analyses to run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift-batches", type=int, default=500)
    parser.add_argument("--advtrain-rows", type=int, default=5000,
                        help="training records attacked for adversarial training (cohorts larger than this)")
    parser.add_argument("--advtrain-rounds", type=int, default=3)
    args = parser.parse_args()

    cohort = load_cohort(args.cohort)
    cleveland = cohort.name == "cleveland"
    available = ["budget", "adaptive", "drift", "basescore", "coordinate", "gradient", "advtrain", "trigger",
                 "coordbudget", "boxes", "recalens", "thresholds", "feasible"]
    if cleveland:
        available += ["poisonseeds", "frozen", "ecebins", "stdl2", "integrity", "attackseeds"]
    todo = args.only or available
    unknown = set(todo) - set(available)
    if unknown:
        parser.error(f"not available for {cohort.name}: {sorted(unknown)}")

    log(f"{cohort.name}: training clean bundle")
    clean = train_bundle(cohort.data, seed=args.seed)
    if "budget" in todo:
        run_budget(cohort, clean, args.seed)
    if {"adaptive", "thresholds"} & set(todo):
        log("training noise-augmented bundle")
        x_aug, y_aug = noise_augment(
            cohort.data["x_train"], cohort.data["y_train"], seed=args.seed,
            feature_names=cohort.feature_names, config=cohort.config,
        )
        augmented = train_bundle(cohort.data, args.seed, x_train=x_aug, y_train=y_aug)
        if "adaptive" in todo:
            run_adaptive(cohort, clean, augmented, args.seed)
        if "thresholds" in todo:
            run_thresholds(cohort, clean, augmented)
    if "drift" in todo:
        run_drift(cohort, clean, args.seed, args.drift_batches, [60] if cleveland else [200, 2000])
    if "basescore" in todo:
        run_basescore(cohort, clean, args.seed)
    if "coordinate" in todo:
        run_coordinate(cohort, clean)
    if "gradient" in todo:
        run_gradient(cohort, clean)
    if "advtrain" in todo:
        run_advtrain(cohort, clean, args.seed, args.advtrain_rows, args.advtrain_rounds)
    if "coordbudget" in todo:
        run_coord_budget(cohort, clean)
    if "boxes" in todo:
        run_boxes(cohort, clean, args.seed)
    if "feasible" in todo:
        run_feasible_summary(cohort, clean, args.seed)
    if "recalens" in todo:
        run_recalibrated_ensemble(cohort, clean, args.seed)
    if "attackseeds" in todo:
        run_attack_seeds(cohort, clean)
    if "trigger" in todo:
        run_trigger_plausibility(cohort, clean)
    if "poisonseeds" in todo:
        run_poison_seeds(cohort, clean)
    if "frozen" in todo:
        run_frozen(cohort, clean, args.seed)
    if "ecebins" in todo:
        run_ece_bins(cohort, clean)
    if "stdl2" in todo:
        run_std_l2(cohort, clean)
    if "integrity" in todo:
        run_integrity(cohort, clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
