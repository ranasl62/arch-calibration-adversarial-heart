from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from arch.attacks.evasion import batched_hill_climb_attack, coordinate_search_attack
from arch.constraints.projector import load_constraint_config, project_features
from arch.data.uci import FEATURE_NAMES
from arch.evaluation.stats import newcombe_difference
from arch.models.baselines import FittedModel, predict_proba_positive


def test_newcombe_matches_published_example():
    diff, lower, upper = newcombe_difference(56, 70, 48, 80)
    assert diff == pytest.approx(0.2)
    assert lower == pytest.approx(0.0524, abs=5e-4)
    assert upper == pytest.approx(0.3339, abs=5e-4)


@pytest.fixture(scope="module")
def toy_model():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, len(FEATURE_NAMES)))
    y = (x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.5, size=200) > 0).astype(int)
    model = FittedModel("toy", LogisticRegression().fit(x, y), None)
    return model, x[:60], y[:60]


def attack(model, x, y, **kwargs):
    return batched_hill_climb_attack(
        model, x, y, constrained=False, n_restarts=4, n_steps=20, feature_names=FEATURE_NAMES, **kwargs
    )


def test_budget_keeps_every_row_inside_ball(toy_model):
    model, x, y = toy_model
    scale = np.std(x, axis=0)
    x_adv, info = attack(model, x, y, budget=0.5, norm_scale=scale)
    assert np.all(np.linalg.norm((x_adv - x) / scale, axis=1) <= 0.5 + 1e-9)
    _, free = attack(model, x, y)
    assert info["n_success"] <= free["n_success"]


@pytest.fixture(scope="module")
def cleveland_like():
    rng = np.random.default_rng(1)
    n = 200
    x = np.column_stack([
        rng.integers(30, 77, n), rng.integers(0, 2, n), rng.integers(1, 5, n), rng.integers(94, 200, n),
        rng.integers(126, 400, n), rng.integers(0, 2, n), rng.integers(0, 3, n), rng.integers(90, 190, n),
        rng.integers(0, 2, n), rng.uniform(0, 4, n).round(1), rng.integers(1, 4, n), rng.integers(0, 4, n),
        rng.choice([3, 6, 7], n),
    ]).astype(float)
    y = ((x[:, 2] == 4) + (x[:, 11] > 0) + (x[:, 12] == 7) + rng.normal(0, 0.5, n) > 1.2).astype(int)
    model = FittedModel("toy", LogisticRegression(max_iter=2000).fit(x, y), None)
    return model, x[:60], y[:60], (x.min(axis=0), x.max(axis=0))


def test_coordinate_search_stays_feasible_and_beats_hill_climb(cleveland_like):
    model, x, y, bounds = cleveland_like
    cfg = load_constraint_config(Path(__file__).resolve().parents[1] / "configs" / "constraints.yaml")
    x_adv, info = coordinate_search_attack(
        model, x, y, feature_names=FEATURE_NAMES, bounds=bounds, config=cfg, max_rounds=6,
    )
    reprojected = project_features(x_adv, x, feature_names=FEATURE_NAMES, config=cfg)
    assert np.array_equal(reprojected, x_adv)
    for name in cfg.immutable:
        j = FEATURE_NAMES.index(name)
        assert np.array_equal(x_adv[:, j], x[:, j])
    _, hill = batched_hill_climb_attack(
        model, x, y, constrained=True, n_restarts=4, n_steps=20, feature_names=FEATURE_NAMES, config=cfg,
    )
    assert info["n_success"] >= hill["n_success"]
    assert 0 < info["mean_queries"] <= 6 * 80


def test_coordinate_search_rejects_bad_arguments(cleveland_like):
    model, x, y, bounds = cleveland_like
    with pytest.raises(ValueError):
        coordinate_search_attack(model, x, y, feature_names=FEATURE_NAMES, bounds=bounds, grid_size=1)
    with pytest.raises(ValueError):
        coordinate_search_attack(model, x[:, :5], y, feature_names=FEATURE_NAMES, bounds=bounds)


def test_margin_successes_clear_the_band(toy_model):
    model, x, y = toy_model
    x_adv, info = attack(model, x, y, margin=0.15)
    prob = predict_proba_positive(model, x_adv)
    success = info["success_mask"]
    assert success.any()
    assert np.all(np.where(y[success] == 1, prob[success] < 0.35, prob[success] >= 0.65))


def test_coordinate_budget_keeps_rows_inside_ball(cleveland_like):
    model, x, y, bounds = cleveland_like
    scale = np.std(x, axis=0)
    x_adv, info = coordinate_search_attack(
        model, x, y, constrained=False, feature_names=FEATURE_NAMES, bounds=bounds,
        max_rounds=6, budget=1.0, norm_scale=scale,
    )
    assert np.all(np.linalg.norm((x_adv - x) / scale, axis=1) <= 1.0 + 1e-9)
    _, free = coordinate_search_attack(
        model, x, y, constrained=False, feature_names=FEATURE_NAMES, bounds=bounds, max_rounds=6,
    )
    assert info["n_success"] <= free["n_success"]
    assert 0 <= info["n_round_limit"] <= info["n_eligible"]
    with pytest.raises(ValueError):
        coordinate_search_attack(model, x, y, feature_names=FEATURE_NAMES, bounds=bounds, budget=1.0)


def test_recalibrated_ensemble_is_monotone_in_mean_score(cleveland_like):
    from arch.models.baselines import RecalibratedEnsemble

    model, x, y, _ = cleveland_like
    ens = RecalibratedEnsemble([model.estimator], x, y)
    raw = model.estimator.predict_proba(x)[:, 1]
    rec = ens.predict_proba(x)
    assert np.allclose(rec.sum(axis=1), 1.0) and np.all((rec >= 0) & (rec <= 1))
    order = np.argsort(raw)
    assert np.all(np.diff(rec[order, 1]) >= -1e-12)
