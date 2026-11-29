"""Error measures, written out plainly so the tests can check them.

All of them are in MPa, the same unit as the strength itself, except
R-squared, which has no unit. A mean baseline is included so every
model has something to beat: predicting the average strength for
every mix.
"""

import numpy as np


def mae(actual, predicted):
    """Mean absolute error: the average miss, in MPa."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual, predicted):
    """Root mean squared error: punishes big misses more than MAE."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def r2(actual, predicted):
    """R-squared: 1 is perfect, 0 means no better than the mean."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    total = np.sum((actual - np.mean(actual)) ** 2)
    if total == 0:
        return 0.0
    residual = np.sum((actual - predicted) ** 2)
    return float(1.0 - residual / total)


def score_all(actual, predicted):
    """Return MAE, RMSE and R-squared in one dict."""
    return {
        "mae_mpa": mae(actual, predicted),
        "rmse_mpa": rmse(actual, predicted),
        "r2": r2(actual, predicted),
    }


def mean_baseline(train_y):
    """The mean of the training strengths, as a constant predictor."""
    return float(np.mean(train_y))


def baseline_scores(train_y, test_y):
    """Scores for predicting the training mean for every test mix."""
    constant = np.full_like(np.asarray(test_y, dtype=float), mean_baseline(train_y))
    return score_all(test_y, constant)
