"""The four models compared in this repo.

- Ridge regression, with its alpha picked by 5-fold cross-validation.
  The simple linear baseline. If it wins, the data is mostly linear.
- Random forest, 300 trees. The usual strong default for tabular data.
- Gradient boosting (histogram based). Often the best of the three
  tree free options on a dataset this size, and quick to train.
- A small PyTorch neural net, two hidden layers with dropout, trained
  with Adam and early stopping on the validation set. It is here for
  the comparison, not because a net is expected to win on 1030 rows.

Every sklearn model is tuned by 5-fold cross-validation on the
training set only. The net is tuned by early stopping on the
validation set, and the number of epochs it ran for is recorded so
the final refit can use the same count without peeking at the test
set.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import mae

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
RF_DEPTHS = [None, 10, 20]
GB_LEARNING_RATES = [0.05, 0.1]
GB_DEPTHS = [None, 5]


def _cv_mae(model, x, y):
    """5-fold cross-validated MAE, lower is better."""
    scores = cross_val_score(
        model, x, y, cv=5, scoring="neg_mean_absolute_error"
    )
    return float(-np.mean(scores))


def train_ridge(x, y):
    """Ridge with alpha picked by 5-fold CV. Returns model and CV MAE."""
    search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": RIDGE_ALPHAS},
        cv=5,
        scoring="neg_mean_absolute_error",
    )
    search.fit(x, y)
    model = search.best_estimator_
    return model, {
        "cv_mae_mpa": float(-search.best_score_),
        "alpha": search.best_params_["ridge__alpha"],
    }


def train_random_forest(x, y):
    """Random forest, depth picked by 5-fold CV."""
    search = GridSearchCV(
        RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        {"max_depth": RF_DEPTHS},
        cv=5,
        scoring="neg_mean_absolute_error",
    )
    search.fit(x, y)
    model = search.best_estimator_
    return model, {
        "cv_mae_mpa": float(-search.best_score_),
        "max_depth": search.best_params_["max_depth"],
        "n_estimators": 300,
    }


def train_gradient_boosting(x, y):
    """Histogram gradient boosting, tuned by 5-fold CV."""
    search = GridSearchCV(
        HistGradientBoostingRegressor(random_state=42),
        {
            "learning_rate": GB_LEARNING_RATES,
            "max_depth": GB_DEPTHS,
        },
        cv=5,
        scoring="neg_mean_absolute_error",
    )
    search.fit(x, y)
    model = search.best_estimator_
    return model, {
        "cv_mae_mpa": float(-search.best_score_),
        "learning_rate": search.best_params_["learning_rate"],
        "max_depth": search.best_params_["max_depth"],
    }


class TorchRegressor:
    """A small feed-forward net wrapped to look like a sklearn model.

    Inputs are already scaled by the FeatureBuilder. The target is
    standardised inside fit, so the net learns in a friendly range,
    and predictions are converted back to MPa.
    """

    def __init__(self, input_dim, hidden=(64, 32), dropout=0.1, seed=42):
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        self.input_dim = input_dim
        self.hidden = hidden
        self.dropout = dropout
        self.seed = seed
        self.device = "cpu"
        layers = []
        prev = input_dim
        for width in hidden:
            layers.append(nn.Linear(prev, width))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        self.y_mean = 0.0
        self.y_std = 1.0
        self.best_epoch = None

    def fit(self, x, y, x_val=None, y_val=None, max_epochs=400, patience=40):
        """Train with Adam and early stopping on the validation set.

        If no validation set is given, train for max_epochs with no
        early stopping. Returns self.
        """
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        x_t = torch.tensor(np.asarray(x, dtype=np.float32))
        y_raw = np.asarray(y, dtype=np.float32)
        self.y_mean = float(np.mean(y_raw))
        self.y_std = float(np.std(y_raw)) or 1.0
        y_t = torch.tensor((y_raw - self.y_mean) / self.y_std).reshape(-1, 1)

        has_val = x_val is not None and y_val is not None
        if has_val:
            x_v = torch.tensor(np.asarray(x_val, dtype=np.float32))
            y_v = torch.tensor(np.asarray(y_val, dtype=np.float32))

        loss_fn = nn.MSELoss()
        optimiser = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        best_loss = float("inf")
        best_state = None
        best_epoch = max_epochs
        quiet = 0
        for epoch in range(1, max_epochs + 1):
            self.net.train()
            optimiser.zero_grad()
            pred = self.net(x_t)
            loss = loss_fn(pred, y_t)
            loss.backward()
            optimiser.step()
            if has_val:
                self.net.eval()
                with torch.no_grad():
                    val_pred = self.net(x_v)
                    val_loss = float(loss_fn(val_pred, y_v.reshape(-1, 1)))
                if val_loss < best_loss - 1e-6:
                    best_loss = val_loss
                    best_state = {
                        k: v.detach().clone()
                        for k, v in self.net.state_dict().items()
                    }
                    best_epoch = epoch
                    quiet = 0
                else:
                    quiet += 1
                    if quiet >= patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_epoch = best_epoch
        return self

    def predict(self, x):
        """Predict strengths in MPa."""
        import torch

        self.net.eval()
        x_t = torch.tensor(np.asarray(x, dtype=np.float32))
        with torch.no_grad():
            out = self.net(x_t).numpy().reshape(-1)
        return out * self.y_std + self.y_mean

    def state_dict(self):
        """Everything needed to rebuild this model later."""
        return {
            "input_dim": self.input_dim,
            "hidden": self.hidden,
            "dropout": self.dropout,
            "seed": self.seed,
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "best_epoch": self.best_epoch,
            "net_state": self.net.state_dict(),
        }

    @classmethod
    def from_state(cls, state):
        """Rebuild a TorchRegressor from a saved state dict."""
        model = cls(
            input_dim=state["input_dim"],
            hidden=tuple(state["hidden"]),
            dropout=state["dropout"],
            seed=state["seed"],
        )
        model.net.load_state_dict(state["net_state"])
        model.y_mean = state["y_mean"]
        model.y_std = state["y_std"]
        model.best_epoch = state["best_epoch"]
        return model


def train_mlp(x, y, x_val, y_val):
    """Train the small net with early stopping on the validation set."""
    model = TorchRegressor(input_dim=x.shape[1])
    model.fit(x, y, x_val=x_val, y_val=y_val)
    val_mae = mae(y_val, model.predict(x_val))
    return model, {
        "val_mae_mpa": val_mae,
        "best_epoch": model.best_epoch,
        "hidden": list(model.hidden),
    }
