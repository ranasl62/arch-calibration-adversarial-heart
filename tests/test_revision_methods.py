import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from arch.attacks.evasion import batched_hill_climb_attack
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


def test_margin_successes_clear_the_band(toy_model):
    model, x, y = toy_model
    x_adv, info = attack(model, x, y, margin=0.15)
    prob = predict_proba_positive(model, x_adv)
    success = info["success_mask"]
    assert success.any()
    assert np.all(np.where(y[success] == 1, prob[success] < 0.35, prob[success] >= 0.65))
