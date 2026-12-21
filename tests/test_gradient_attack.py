from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from arch.attacks.gradient import differentiable_bases, logit_gradient, pgd_attack
from arch.constraints.projector import load_constraint_config, project_features
from arch.data.uci import FEATURE_NAMES
from arch.models.baselines import fit_calibrated, fit_ensemble


def _logit(est, x):
    p = np.clip(est.predict_proba(x)[:, 1], 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 5)) * [1, 10, 0.1, 5, 2] + [0, 50, 1, 20, 3]
    y = (x[:, 0] + 0.1 * x[:, 1] - 8 * x[:, 2] + rng.normal(0, 0.5, 300) > -3).astype(int)
    return x, y


@pytest.mark.parametrize("clf", [
    LogisticRegression(max_iter=2000),
    MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
    MLPClassifier(hidden_layer_sizes=(8,), activation="tanh", max_iter=2000, random_state=0),
])
def test_logit_gradient_matches_finite_differences(data, clf):
    x, y = data
    est = Pipeline([("scaler", StandardScaler()), ("clf", clf)]).fit(x, y)
    pts = x[:10]
    grad = logit_gradient(est, pts)
    h = 1e-5 * np.std(x, axis=0)
    for j in range(x.shape[1]):
        e = np.zeros(x.shape[1])
        e[j] = h[j]
        fd = (_logit(est, pts + e) - _logit(est, pts - e)) / (2 * h[j])
        np.testing.assert_allclose(grad[:, j], fd, rtol=1e-3, atol=1e-6)


def test_trees_have_no_gradient(data):
    x, y = data
    with pytest.raises(TypeError):
        logit_gradient(GradientBoostingClassifier(n_estimators=5).fit(x, y), x[:2])


@pytest.fixture(scope="module")
def cleveland_bundle():
    rng = np.random.default_rng(1)
    n = 240
    x = np.column_stack([
        rng.integers(30, 77, n), rng.integers(0, 2, n), rng.integers(1, 5, n), rng.integers(94, 200, n),
        rng.integers(126, 400, n), rng.integers(0, 2, n), rng.integers(0, 3, n), rng.integers(90, 190, n),
        rng.integers(0, 2, n), rng.uniform(0, 4, n).round(1), rng.integers(1, 4, n), rng.integers(0, 4, n),
        rng.choice([3, 6, 7], n),
    ]).astype(float)
    y = ((x[:, 2] == 4) + (x[:, 11] > 0) + (x[:, 12] == 7) + rng.normal(0, 0.5, n) > 1.2).astype(int)
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
    gbt = GradientBoostingClassifier(n_estimators=20, random_state=0)
    members = [fit_calibrated(name, est, x[:160], y[:160], x[160:200], y[160:200])
               for name, est in (("lr", lr), ("gbt", gbt))]
    return fit_ensemble(members), x[200:], y[200:], x[:160]


def test_pgd_stays_feasible_and_uses_only_differentiable_members(cleveland_bundle):
    model, x, y, x_train = cleveland_bundle
    sources = differentiable_bases(model)
    assert len(sources) == 1
    cfg = load_constraint_config(Path(__file__).resolve().parents[1] / "configs" / "constraints.yaml")
    x_adv, info = pgd_attack(
        model, x, y, gradient_sources=sources, feature_names=FEATURE_NAMES,
        bounds=(x_train.min(axis=0), x_train.max(axis=0)), norm_scale=np.std(x_train, axis=0),
        config=cfg, n_steps=40,
    )
    assert np.array_equal(project_features(x_adv, x, feature_names=FEATURE_NAMES, config=cfg), x_adv)
    for name in cfg.immutable:
        j = FEATURE_NAMES.index(name)
        assert np.array_equal(x_adv[:, j], x[:, j])
    assert info["n_success"] > 0 and 0 < info["mean_steps"] <= 40


def test_pgd_rejects_bad_arguments(cleveland_bundle):
    model, x, y, x_train = cleveland_bundle
    kw = dict(feature_names=FEATURE_NAMES, bounds=(x_train.min(axis=0), x_train.max(axis=0)),
              norm_scale=np.std(x_train, axis=0))
    with pytest.raises(ValueError):
        pgd_attack(model, x, y, gradient_sources=[], **kw)
    with pytest.raises(ValueError):
        pgd_attack(model, x, y, gradient_sources=differentiable_bases(model), step=0, **kw)
