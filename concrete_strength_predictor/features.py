"""Turning a concrete mix into features a model can learn from.

The eight raw inputs go in as they are, plus five features a quantity
surveyor or site engineer would reach for by hand:

- Water to binder ratio. Water divided by cement plus slag plus fly
  ash. This is the single most famous number in concrete: lower
  usually means stronger, up to a point.
- Total binder. Cement plus slag plus fly ash, the glue in the mix.
- Slag share and fly ash share. What fraction of the binder is a
  replacement material rather than cement. These change how strength
  grows with age.
- Coarse to fine aggregate ratio. How the stone and sand balance.
- Log age. Strength grows fast in the first days and then flattens,
  so the log of the age in days matches the shape of the curve
  better than raw days.

Everything is standardised at the end, so a feature measured in
hundreds of kilos does not swamp one measured in single digits.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler

RAW_FEATURES = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age_days",
]

ENGINEERED_FEATURES = [
    "water_binder_ratio",
    "total_binder",
    "slag_share",
    "fly_ash_share",
    "coarse_fine_ratio",
    "log_age",
]

FEATURE_NAMES = RAW_FEATURES + ENGINEERED_FEATURES


def engineer_features(x):
    """Build the engineered features from the raw 8 column matrix.

    x is a numpy array with columns in the order of RAW_FEATURES.
    Returns a matrix with the 8 raw columns followed by the 6
    engineered ones, in the order of FEATURE_NAMES.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.shape[1] != len(RAW_FEATURES):
        raise ValueError(
            f"Expected {len(RAW_FEATURES)} columns, got {x.shape[1]}."
        )
    cement = x[:, 0]
    slag = x[:, 1]
    fly_ash = x[:, 2]
    water = x[:, 3]
    coarse = x[:, 5]
    fine = x[:, 6]
    age = x[:, 7]

    binder = cement + slag + fly_ash
    water_binder = water / binder
    slag_share = slag / binder
    fly_ash_share = fly_ash / binder
    coarse_fine = coarse / np.where(fine == 0, 1.0, fine)
    log_age = np.log1p(age)

    engineered = np.column_stack(
        [water_binder, binder, slag_share, fly_ash_share, coarse_fine, log_age]
    )
    return np.hstack([x, engineered])


class FeatureBuilder:
    """Fit-once feature builder shared by every model in this repo."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.n_features = len(FEATURE_NAMES)

    def fit(self, x):
        """Learn the feature scales from the training matrix."""
        self.scaler.fit(engineer_features(x))
        return self

    def transform(self, x):
        """Turn a raw matrix into scaled features."""
        return self.scaler.transform(engineer_features(x))

    def fit_transform(self, x):
        """Fit on x and return its scaled feature matrix."""
        self.fit(x)
        return self.transform(x)


def build_features(x):
    """Build a fitted FeatureBuilder and the feature matrix for x."""
    builder = FeatureBuilder()
    matrix = builder.fit_transform(x)
    return builder, matrix
