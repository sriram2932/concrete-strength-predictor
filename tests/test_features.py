"""Tests for the feature engineering."""

import numpy as np

from concrete_strength_predictor.features import (
    FEATURE_NAMES,
    FeatureBuilder,
    engineer_features,
)

# One mix: cement 300, slag 50, fly ash 0, water 175, superplasticizer
# 5, coarse 1000, fine 700, age 28 days.
MIX = np.array([[300.0, 50.0, 0.0, 175.0, 5.0, 1000.0, 700.0, 28.0]])


def test_feature_count_and_names():
    assert len(FEATURE_NAMES) == 14
    assert FEATURE_NAMES[0] == "cement"
    assert "water_binder_ratio" in FEATURE_NAMES
    assert "log_age" in FEATURE_NAMES


def test_water_binder_ratio():
    feats = engineer_features(MIX)
    idx = FEATURE_NAMES.index("water_binder_ratio")
    # 175 / (300 + 50 + 0) = 0.5
    assert feats[0, idx] == 0.5


def test_total_binder_and_shares():
    feats = engineer_features(MIX)
    assert feats[0, FEATURE_NAMES.index("total_binder")] == 350.0
    assert feats[0, FEATURE_NAMES.index("slag_share")] == 50.0 / 350.0
    assert feats[0, FEATURE_NAMES.index("fly_ash_share")] == 0.0


def test_coarse_fine_ratio_and_log_age():
    feats = engineer_features(MIX)
    assert feats[0, FEATURE_NAMES.index("coarse_fine_ratio")] == 1000.0 / 700.0
    assert feats[0, FEATURE_NAMES.index("log_age")] == np.log1p(28.0)


def test_raw_columns_pass_through():
    feats = engineer_features(MIX)
    assert list(feats[0, :8]) == list(MIX[0])


def test_wrong_column_count_raises():
    import pytest

    with pytest.raises(ValueError):
        engineer_features(np.array([[1.0, 2.0, 3.0]]))


def test_builder_scales_to_zero_mean():
    rng = np.random.default_rng(0)
    x = rng.uniform(low=[100, 0, 0, 120, 0, 800, 600, 1],
                    high=[500, 200, 200, 220, 30, 1100, 900, 365],
                    size=(200, 8))
    builder = FeatureBuilder()
    scaled = builder.fit_transform(x)
    assert scaled.shape == (200, 14)
    assert np.allclose(scaled.mean(axis=0), 0.0, atol=1e-8)
    assert np.allclose(scaled.std(axis=0), 1.0, atol=1e-6)


def test_builder_transform_matches_fit():
    builder = FeatureBuilder()
    scaled = builder.fit_transform(MIX)
    again = builder.transform(MIX)
    assert np.allclose(scaled, again)
