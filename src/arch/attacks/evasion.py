"""Clinically constrained / unconstrained evasion for research evaluation only."""

from __future__ import annotations

import numpy as np

from arch.constraints.projector import ConstraintConfig, project_features
from arch.data.uci import FEATURE_NAMES
from arch.models.baselines import FittedModel, predict_proba_positive


def _predict_label(model: FittedModel, x: np.ndarray) -> np.ndarray:
    return (predict_proba_positive(model, x) >= 0.5).astype(int)


def _attacker_score(prob: float, y: int) -> float:
    """Higher is better for the attacker (push probability toward the wrong class)."""
    return (1.0 - prob) if int(y) == 1 else float(prob)


def constrained_random_search_attack(
    model: FittedModel,
    x: np.ndarray,
    y: np.ndarray,
    *,
    constrained: bool = True,
    n_restarts: int = 20,
    n_steps: int = 40,
    step_scale: float = 0.15,
    seed: int = 42,
    feature_names: list[str] | None = None,
    config: ConstraintConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Black-box multi-restart hill-climb that tries to flip the predicted class.

    Each Gaussian trial is accepted only when the attacker score does not decrease.
    Under constrained mode every candidate (including the restart seed) is projected,
    and the returned row is always that best projected candidate—not only on flips.
    """
    feature_names = feature_names or FEATURE_NAMES
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    x_adv = x.copy()
    clean_pred = _predict_label(model, x)
    success = np.zeros(len(x), dtype=bool)
    rewritten = np.zeros(len(x), dtype=bool)

    scales = np.maximum(np.std(x, axis=0), 1e-3)

    mutable = np.ones(x.shape[1], dtype=bool)
    if constrained and config is not None:
        for name in config.immutable:
            if name in feature_names:
                mutable[feature_names.index(name)] = False
    elif constrained:
        for name in ("age", "sex"):
            if name in feature_names:
                mutable[feature_names.index(name)] = False

    for i in range(len(x)):
        if clean_pred[i] != y[i]:
            continue  # only attack correctly classified

        start = project_features(
            x[i],
            x[i],
            feature_names=feature_names,
            config=config,
            constrained=constrained,
        )
        best = start.copy()
        best_prob = float(predict_proba_positive(model, best.reshape(1, -1))[0])
        best_score = _attacker_score(best_prob, y[i])
        flipped = int(_predict_label(model, best.reshape(1, -1))[0]) != y[i]

        for _ in range(n_restarts):
            if flipped:
                break
            cand = start.copy()
            cand_prob = float(predict_proba_positive(model, cand.reshape(1, -1))[0])
            cand_score = _attacker_score(cand_prob, y[i])
            for _step in range(n_steps):
                noise = rng.normal(0.0, 1.0, size=x.shape[1]) * scales * step_scale
                noise = noise * mutable
                trial = project_features(
                    cand + noise,
                    x[i],
                    feature_names=feature_names,
                    config=config,
                    constrained=constrained,
                )
                trial_prob = float(predict_proba_positive(model, trial.reshape(1, -1))[0])
                trial_score = _attacker_score(trial_prob, y[i])
                # Greedy hill-climb: keep the trial only if the attacker score improves.
                if trial_score + 1e-12 < cand_score:
                    continue
                cand = trial
                cand_score = trial_score
                cand_prob = trial_prob
                if trial_score > best_score + 1e-12 or (
                    abs(trial_score - best_score) <= 1e-12
                    and np.linalg.norm(trial - x[i]) < np.linalg.norm(best - x[i])
                ):
                    best = trial
                    best_score = trial_score
                if int(_predict_label(model, trial.reshape(1, -1))[0]) != y[i]:
                    best = trial
                    best_score = trial_score
                    flipped = True
                    break

        x_adv[i] = best
        success[i] = flipped
        rewritten[i] = True

    # Constrained matrices are fully projected, including rows the search skipped.
    if constrained:
        x_adv = project_features(
            x_adv,
            x,
            feature_names=feature_names,
            config=config,
            constrained=True,
        )

    return x_adv, _attack_summary(x, x_adv, clean_pred == y, success, rewritten, constrained)


def _attack_summary(
    x: np.ndarray,
    x_adv: np.ndarray,
    eligible_mask: np.ndarray,
    success: np.ndarray,
    rewritten: np.ndarray,
    constrained: bool,
) -> dict:
    eligible = int(eligible_mask.sum())
    asr = float(success.sum() / eligible) if eligible else 0.0
    l2_all = float(np.mean(np.linalg.norm(x_adv - x, axis=1)))
    if success.any():
        l2_flips = float(np.mean(np.linalg.norm(x_adv[success] - x[success], axis=1)))
    else:
        l2_flips = 0.0
    return {
        "asr": asr,
        "n_eligible": eligible,
        "n_success": int(success.sum()),
        "mean_l2": l2_all,
        "mean_l2_flips": l2_flips,
        "n_rewritten": int(rewritten.sum()),
        "success_mask": success,
        "constrained": constrained,
    }


def _coordinate_candidates(
    ref: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    constrained: bool,
    feature_names: list[str],
    config: ConstraintConfig | None,
    grid_size: int,
) -> list[tuple[int, np.ndarray]]:
    """(feature index, per-row candidate values of shape (rows,)) for every single-field edit."""
    lo, hi = bounds
    rows = ref.shape[0]
    immutable = set(config.immutable) if constrained and config else set()
    codebooks = config.categorical_codebooks if constrained and config else {}
    relative = config.relative_bounds if constrained and config else {}
    out: list[tuple[int, np.ndarray]] = []
    for j, name in enumerate(feature_names):
        if name in immutable:
            continue
        if name in codebooks:
            values = [np.full(rows, float(v)) for v in codebooks[name]]
        elif name in relative:
            r = relative[name]
            values = [ref[:, j] + off for off in np.linspace(-r, r, grid_size)]
        else:
            values = [np.full(rows, v) for v in np.linspace(lo[j], hi[j], grid_size)]
        out.extend((j, v) for v in values)
    return out


def coordinate_search_attack(
    model: FittedModel,
    x: np.ndarray,
    y: np.ndarray,
    *,
    constrained: bool = True,
    threshold: float = 0.5,
    feature_names: list[str],
    bounds: tuple[np.ndarray, np.ndarray],
    config: ConstraintConfig | None = None,
    grid_size: int = 11,
    max_rounds: int = 12,
    margin: float = 0.0,
    tie_model: FittedModel | None = None,
    budget: float | None = None,
    norm_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Greedy feasible coordinate search: a deterministic query-based attack.

    Each round evaluates every single-field edit of the current record (all codebook values
    for categorical fields, ``grid_size`` points across the relative box or ``bounds`` for
    numeric fields), projects each candidate, and keeps the edit that most increases the
    attacker score. ``tie_model`` (e.g. the uncalibrated base model) breaks ties on flat
    regions of an isotonic output; success is always judged on ``model``. The search stops
    on success, when no edit improves the score, or after ``max_rounds`` rounds. With ``budget``,
    projected candidates farther than ``budget`` from the clean record in L2 over ``norm_scale``
    units are discarded. ``n_round_limit`` counts records still improving when the rounds ran out.
    """
    if grid_size < 2 or max_rounds < 1:
        raise ValueError("grid_size must be >= 2 and max_rounds >= 1")
    if budget is not None and (budget <= 0 or norm_scale is None):
        raise ValueError("budget must be > 0 and requires norm_scale")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    if x.shape[0] != y.shape[0] or x.shape[1] != len(feature_names):
        raise ValueError("x, y and feature_names have inconsistent shapes")

    def proj(cand: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return project_features(
            cand, ref, feature_names=feature_names, config=config, constrained=constrained
        )

    def objective(cand: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prob = predict_proba_positive(model, cand)
        score = np.where(labels == 1, 1.0 - prob, prob)
        if tie_model is not None:
            tie = predict_proba_positive(tie_model, cand)
            score = score + 1e-4 * np.where(labels == 1, 1.0 - tie, tie)
        return score, prob

    def succeeded(prob: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return np.where(labels == 1, prob < threshold - margin, prob >= threshold + margin)

    clean_pred = (predict_proba_positive(model, x) >= threshold).astype(int)
    eligible = clean_pred == y
    idx = np.flatnonzero(eligible)
    x_adv = x.copy()
    success = np.zeros(len(x), dtype=bool)
    queries = np.zeros(len(x), dtype=int)

    if idx.size:
        ref = x[idx]
        lab = y[idx]
        cur = proj(ref, ref)
        cur_score, cur_prob = objective(cur, lab)
        done = succeeded(cur_prob, lab)
        for _ in range(max_rounds):
            live = np.flatnonzero(~done)
            if live.size == 0:
                break
            cands = _coordinate_candidates(
                ref[live], bounds, constrained=constrained, feature_names=feature_names,
                config=config, grid_size=grid_size,
            )
            trials = np.repeat(cur[live][None], len(cands), axis=0)
            for c, (j, values) in enumerate(cands):
                trials[c, :, j] = values
            flat = proj(trials.reshape(-1, x.shape[1]), np.tile(ref[live], (len(cands), 1)))
            scores, probs = objective(flat, np.tile(lab[live], len(cands)))
            scores = scores.reshape(len(cands), live.size)
            probs = probs.reshape(len(cands), live.size)
            if budget is not None:
                dist = np.linalg.norm((flat - np.tile(ref[live], (len(cands), 1))) / norm_scale, axis=1)
                scores = np.where(dist.reshape(len(cands), live.size) <= budget + 1e-9, scores, -np.inf)
            queries[idx[live]] += len(cands)

            best = np.argmax(scores, axis=0)
            cols = np.arange(live.size)
            improved = scores[best, cols] > cur_score[live] + 1e-12
            move = live[improved]
            cur[move] = flat.reshape(len(cands), live.size, -1)[best[improved], cols[improved]]
            cur_score[move] = scores[best[improved], cols[improved]]
            cur_prob[move] = probs[best[improved], cols[improved]]
            done[live[~improved]] = True
            done[move] |= succeeded(cur_prob[move], lab[move])

        flipped = succeeded(cur_prob, lab)
        x_adv[idx] = cur
        success[idx] = flipped

    if constrained:
        x_adv = proj(x_adv, x)
    summary = _attack_summary(x, x_adv, eligible, success, eligible.copy(), constrained)
    summary["mean_queries"] = float(queries[idx].mean()) if idx.size else 0.0
    summary["n_round_limit"] = int((~done).sum()) if idx.size else 0
    return x_adv, summary


def batched_hill_climb_attack(
    model: FittedModel,
    x: np.ndarray,
    y: np.ndarray,
    *,
    constrained: bool = True,
    n_restarts: int = 20,
    n_steps: int = 40,
    step_scale: float = 0.15,
    seed: int = 42,
    threshold: float = 0.5,
    feature_names: list[str],
    config: ConstraintConfig | None = None,
    budget: float | None = None,
    norm_scale: np.ndarray | None = None,
    margin: float = 0.0,
    score_model: FittedModel | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Row-batched form of ``constrained_random_search_attack`` for large test sets.

    Same search per row (projected start, Gaussian trials scaled by feature SD, greedy
    acceptance of non-decreasing attacker score, early stop on success, best projected
    candidate returned) with a configurable decision threshold. Only the random stream
    differs, because trials are drawn for all live rows at once.

    Optional extensions:
    - ``budget``: standardized L2 radius; trials are shrunk onto the ball and rejected if
      projection pushes them outside it. ``norm_scale`` gives the per-feature scale
      (defaults to the SD of ``x``).
    - ``margin``: success requires crossing the threshold by at least this amount, i.e. an
      attacker that knows a symmetric abstention band of that half-width.
    - ``score_model``: model whose probabilities drive acceptance (e.g. an uncalibrated
      base score); success is always judged on ``model``.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    if norm_scale is None:
        norm_scale = np.maximum(np.std(x, axis=0), 1e-3)
    guide = score_model or model

    def proj(cand: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return project_features(
            cand, ref, feature_names=feature_names, config=config, constrained=constrained
        )

    def score(prob: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return np.where(labels == 1, 1.0 - prob, prob)

    def succeeded(prob: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return np.where(labels == 1, prob < threshold - margin, prob >= threshold + margin)

    def std_norm(delta: np.ndarray) -> np.ndarray:
        return np.linalg.norm(delta / norm_scale, axis=1)

    def shrink(trial: np.ndarray, ref: np.ndarray) -> np.ndarray:
        if budget is None:
            return trial
        dist = std_norm(trial - ref)
        factor = np.where(dist > budget, budget / np.maximum(dist, 1e-12), 1.0)
        return ref + (trial - ref) * factor[:, None]

    clean_pred = (predict_proba_positive(model, x) >= threshold).astype(int)
    eligible = clean_pred == y
    idx = np.flatnonzero(eligible)
    x_adv = x.copy()
    success = np.zeros(len(x), dtype=bool)
    rewritten = eligible.copy()
    if idx.size == 0:
        return x_adv, _attack_summary(x, x_adv, eligible, success, rewritten, constrained)

    ref = x[idx]
    lab = y[idx]
    scales = np.maximum(np.std(x, axis=0), 1e-3) * step_scale
    mutable = np.ones(x.shape[1], dtype=bool)
    if constrained and config is not None:
        for name in config.immutable:
            if name in feature_names:
                mutable[feature_names.index(name)] = False

    start = proj(ref, ref)
    start_score = score(predict_proba_positive(guide, start), lab)
    best = start.copy()
    best_score = start_score.copy()
    flipped = succeeded(predict_proba_positive(model, start), lab)

    for _ in range(n_restarts):
        live = np.flatnonzero(~flipped)
        if live.size == 0:
            break
        cand = start[live].copy()
        cand_score = start_score[live].copy()
        for _step in range(n_steps):
            if live.size == 0:
                break
            noise = rng.normal(0.0, 1.0, size=cand.shape) * scales * mutable
            trial = proj(shrink(cand + noise, ref[live]), ref[live])
            trial_prob = predict_proba_positive(model, trial)
            trial_score = (
                score(trial_prob, lab[live])
                if score_model is None
                else score(predict_proba_positive(score_model, trial), lab[live])
            )
            accept = trial_score + 1e-12 >= cand_score
            if budget is not None:
                accept &= std_norm(trial - ref[live]) <= budget * (1 + 1e-9)
            cand[accept] = trial[accept]
            cand_score[accept] = trial_score[accept]

            closer = np.linalg.norm(trial - ref[live], axis=1) < np.linalg.norm(
                best[live] - ref[live], axis=1
            )
            better = accept & (
                (trial_score > best_score[live] + 1e-12)
                | ((np.abs(trial_score - best_score[live]) <= 1e-12) & closer)
            )
            flip = accept & succeeded(trial_prob, lab[live])
            update = better | flip
            best[live[update]] = trial[update]
            best_score[live[update]] = trial_score[update]
            flipped[live[flip]] = True

            keep = ~flip
            live, cand, cand_score = live[keep], cand[keep], cand_score[keep]

    x_adv[idx] = best
    success[idx] = flipped
    if constrained:
        x_adv = proj(x_adv, x)
    return x_adv, _attack_summary(x, x_adv, eligible, success, rewritten, constrained)

