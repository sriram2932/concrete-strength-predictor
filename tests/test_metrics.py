"""Tests for the error measures."""

import numpy as np
import pytest

from concrete_strength_predictor.metrics import (
    baseline_scores,
    mae,
    mean_baseline,
    r2,
    rmse,
    score_all,
)


def test_mae_known_values():
    assert mae([10, 20, 30], [12, 18, 33]) == 7.0 / 3.0


def test_mae_perfect_is_zero():
    assert mae([5, 5, 5], [5, 5, 5]) == 0.0


def test_rmse_known_values():
    # A single error of 5 gives RMSE 5. Two errors of 3 and 4 give
    # sqrt((9 + 16) / 2), about 3.54.
    assert rmse([0], [5]) == 5.0
    assert rmse([0, 0], [3, 4]) == pytest.approx(3.5355, abs=0.001)


def test_rmse_punishes_big_miss_more_than_mae():
    small_spread = rmse([0, 0], [2, 2])
    one_big = rmse([0, 0], [0, 4])
    assert mae([0, 0], [2, 2]) == mae([0, 0], [0, 4])
    assert one_big > small_spread


def test_r2_perfect_is_one():
    assert r2([1, 2, 3], [1, 2, 3]) == 1.0


def test_r2_mean_prediction_is_zero():
    assert r2([10, 20, 30], [20, 20, 20]) == 0.0


def test_r2_worse_than_mean_is_negative():
    assert r2([10, 20, 30], [30, 10, 20]) < 0.0


def test_score_all_keys():
    scores = score_all([10, 20], [11, 19])
    assert set(scores) == {"mae_mpa", "rmse_mpa", "r2"}
    assert scores["mae_mpa"] == 1.0


def test_mean_baseline():
    assert mean_baseline([10, 20, 30]) == 20.0
    # Predicting 20 for 12, 22 and 28 misses by 8, 2 and 8.
    scores = baseline_scores([10, 20, 30], [12, 22, 28])
    assert scores["mae_mpa"] == 6.0
    # R-squared is 0 only against the test mean. Against the train
    # mean of 20 it is very slightly negative here.
    assert scores["r2"] == pytest.approx(-0.0102, abs=0.001)


def test_metrics_accept_numpy_arrays():
    scores = score_all(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert scores["mae_mpa"] == 0.0
    assert scores["r2"] == 1.0
