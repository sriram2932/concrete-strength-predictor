"""Tests for the four models, on a small slice of the real data.

These are smoke tests, not a full training run. They check that each
model trains, predicts the right shape, and lands in a sensible
range. The full comparison lives in test_train.py.
"""

import os

import numpy as np
import pytest

from concrete_strength_predictor.data import load_dataset, split_features_target
from concrete_strength_predictor.features import FeatureBuilder
from concrete_strength_predictor.models import (
    TorchRegressor,
    train_gradient_boosting,
    train_mlp,
    train_random_forest,
    train_ridge,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "concrete.csv")


@pytest.fixture(scope="module")
def small_data():
    rows = load_dataset(DATA_PATH)[:200]
    x, y, _ = split_features_target(rows)
    builder = FeatureBuilder()
    x_f = builder.fit_transform(x)
    return x_f, y


def test_ridge_trains_and_predicts(small_data):
    x_f, y = small_data
    model, info = train_ridge(x_f, y)
    preds = model.predict(x_f)
    assert preds.shape == (200,)
    assert 0 < preds.min() < preds.max() < 150
    assert info["alpha"] in [0.1, 1.0, 10.0, 100.0, 1000.0]
    assert info["cv_mae_mpa"] > 0


def test_random_forest_trains_and_predicts(small_data):
    x_f, y = small_data
    model, info = train_random_forest(x_f, y)
    preds = model.predict(x_f)
    assert preds.shape == (200,)
    assert info["n_estimators"] == 300
    assert info["cv_mae_mpa"] > 0


def test_gradient_boosting_trains_and_predicts(small_data):
    x_f, y = small_data
    model, info = train_gradient_boosting(x_f, y)
    preds = model.predict(x_f)
    assert preds.shape == (200,)
    assert info["cv_mae_mpa"] > 0


def test_mlp_trains_and_predicts(small_data):
    x_f, y = small_data
    model, info = train_mlp(x_f[:160], y[:160], x_f[160:], y[160:])
    preds = model.predict(x_f[160:])
    assert preds.shape == (40,)
    assert np.all(np.isfinite(preds))
    assert info["best_epoch"] is not None
    assert info["best_epoch"] >= 1


def test_mlp_state_round_trip(small_data):
    x_f, y = small_data
    model = TorchRegressor(input_dim=x_f.shape[1])
    model.fit(x_f[:160], y[:160], x_val=x_f[160:], y_val=y[160:], max_epochs=20)
    before = model.predict(x_f[160:])
    restored = TorchRegressor.from_state(model.state_dict())
    after = restored.predict(x_f[160:])
    assert np.allclose(before, after)


def test_mlp_without_validation_set(small_data):
    x_f, y = small_data
    model = TorchRegressor(input_dim=x_f.shape[1])
    model.fit(x_f[:100], y[:100], max_epochs=10)
    assert model.best_epoch == 10
    assert model.predict(x_f[:5]).shape == (5,)
