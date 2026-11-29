"""The full training pipeline, in the order a real project follows.

1. Load the data and split it before anything is trained: 60 percent
   train, 20 percent validation, 20 percent test. The split is
   stratified by age band, so every set holds a fair share of young,
   28 day and old mixes.
2. Fit the feature builder on the training set only.
3. Train four models. Ridge, random forest and gradient boosting pick
   their settings by 5-fold cross-validation on train. The net uses
   early stopping on the validation set.
4. Score every model on the validation set. The lowest validation
   MAE wins.
5. Refit the winner on train plus validation, so the saved model has
   seen everything except the test mixes. For the net, the refit runs
   for the same number of epochs the first run stopped at, with no
   early stopping, so the test set is never used to decide when to
   stop.
6. Score the winner once on the test set and save the model, the
   feature builder and a results file.
"""

import json
import os

import joblib
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from .data import load_dataset, split_features_target
from .features import FeatureBuilder
from .metrics import baseline_scores, score_all
from .models import (
    TorchRegressor,
    train_gradient_boosting,
    train_mlp,
    train_random_forest,
    train_ridge,
)

TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2
SEED = 42

# Age bands for stratification. Most mixes are tested at 28 days, so
# a plain random split could easily starve one set of young or old
# mixes.
AGE_BANDS = [(1, 7), (8, 28), (29, 90), (91, 365)]


def age_band(age_days):
    """Which age band a mix falls in, for stratified splitting."""
    for index, (low, high) in enumerate(AGE_BANDS):
        if low <= age_days <= high:
            return index
    return len(AGE_BANDS) - 1


def split_data(x, y, seed=SEED):
    """Stratified 60/20/20 split into train, validation and test."""
    bands = np.array([age_band(a) for a in x[:, 7]])
    first = StratifiedShuffleSplit(
        n_splits=1, test_size=0.4, random_state=seed
    )
    train_idx, rest_idx = next(first.split(x, bands))
    second = StratifiedShuffleSplit(
        n_splits=1, test_size=0.5, random_state=seed
    )
    val_rel, test_rel = next(second.split(x[rest_idx], bands[rest_idx]))
    val_idx = rest_idx[val_rel]
    test_idx = rest_idx[test_rel]
    return (
        (x[train_idx], y[train_idx]),
        (x[val_idx], y[val_idx]),
        (x[test_idx], y[test_idx]),
    )


def save_bundle(path, kind, model, feature_builder):
    """Save a trained model plus its feature builder.

    Sklearn models go through joblib. The torch net is saved with
    torch, since its weights are tensors.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if kind == "mlp":
        import torch

        torch.save(
            {
                "kind": "mlp",
                "model_state": model.state_dict(),
                "scaler_mean": feature_builder.scaler.mean_,
                "scaler_scale": feature_builder.scaler.scale_,
            },
            path,
        )
    else:
        joblib.dump(
            {"kind": kind, "model": model, "feature_builder": feature_builder},
            path,
        )


def load_bundle(path):
    """Load a bundle saved by save_bundle. Returns kind, model, builder."""
    if path.endswith(".pt"):
        import torch

        saved = torch.load(path, map_location="cpu", weights_only=False)
        builder = FeatureBuilder()
        builder.scaler.mean_ = saved["scaler_mean"]
        builder.scaler.scale_ = saved["scaler_scale"]
        builder.scaler.n_features_in_ = len(saved["scaler_mean"])
        model = TorchRegressor.from_state(saved["model_state"])
        return "mlp", model, builder
    saved = joblib.load(path)
    return saved["kind"], saved["model"], saved["feature_builder"]


def run_training(data_path, output_dir="models", seed=SEED, verbose=True):
    """Run the whole pipeline and return the results dict."""
    rows = load_dataset(data_path)
    x, y, _ = split_features_target(rows)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split_data(
        x, y, seed=seed
    )

    builder = FeatureBuilder()
    x_train_f = builder.fit_transform(x_train)
    x_val_f = builder.transform(x_val)
    x_test_f = builder.transform(x_test)

    results = {
        "n_rows": len(rows),
        "n_train": len(x_train),
        "n_validation": len(x_val),
        "n_test": len(x_test),
        "seed": seed,
        "baseline": baseline_scores(y_train, y_test),
        "models": {},
    }

    trained = {}

    ridge, ridge_info = train_ridge(x_train_f, y_train)
    trained["ridge"] = (ridge, ridge_info)
    results["models"]["ridge"] = {
        **ridge_info,
        "validation": score_all(y_val, ridge.predict(x_val_f)),
    }

    forest, forest_info = train_random_forest(x_train_f, y_train)
    trained["random_forest"] = (forest, forest_info)
    results["models"]["random_forest"] = {
        **forest_info,
        "validation": score_all(y_val, forest.predict(x_val_f)),
    }

    boosting, boosting_info = train_gradient_boosting(x_train_f, y_train)
    trained["gradient_boosting"] = (boosting, boosting_info)
    results["models"]["gradient_boosting"] = {
        **boosting_info,
        "validation": score_all(y_val, boosting.predict(x_val_f)),
    }

    net, net_info = train_mlp(x_train_f, y_train, x_val_f, y_val)
    trained["mlp"] = (net, net_info)
    results["models"]["mlp"] = {
        **net_info,
        "validation": score_all(y_val, net.predict(x_val_f)),
    }

    winner_name = min(
        results["models"],
        key=lambda name: results["models"][name]["validation"]["mae_mpa"],
    )
    results["winner"] = winner_name

    # Refit the winner on train plus validation, then test once.
    x_full = np.vstack([x_train_f, x_val_f])
    y_full = np.concatenate([y_train, y_val])
    winner_model, _ = trained[winner_name]
    if winner_name == "mlp":
        final_model = TorchRegressor(input_dim=x_full.shape[1])
        final_model.fit(
            x_full, y_full, max_epochs=winner_model.best_epoch or 200
        )
        model_path = os.path.join(output_dir, "best_model.pt")
    elif winner_name == "ridge":
        final_model, _ = train_ridge(x_full, y_full)
        model_path = os.path.join(output_dir, "best_model.joblib")
    elif winner_name == "random_forest":
        final_model, _ = train_random_forest(x_full, y_full)
        model_path = os.path.join(output_dir, "best_model.joblib")
    else:
        final_model, _ = train_gradient_boosting(x_full, y_full)
        model_path = os.path.join(output_dir, "best_model.joblib")

    test_scores = score_all(y_test, final_model.predict(x_test_f))
    results["test"] = test_scores
    results["test_mean_actual_mpa"] = float(np.mean(y_test))
    save_bundle(model_path, winner_name, final_model, builder)
    results["model_path"] = model_path

    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "w") as handle:
        json.dump(results, handle, indent=2, default=str)
    results["results_path"] = results_path

    if verbose:
        print(f"Rows: {len(rows)} (train {len(x_train)}, "
              f"validation {len(x_val)}, test {len(x_test)})")
        for name, info in results["models"].items():
            val = info["validation"]
            print(f"{name}: CV/val MAE {info.get('cv_mae_mpa', info.get('val_mae_mpa')):.2f} MPa, "
                  f"validation MAE {val['mae_mpa']:.2f} MPa, R2 {val['r2']:.3f}")
        print(f"Winner on validation: {winner_name}")
        print(f"Test: MAE {test_scores['mae_mpa']:.2f} MPa, "
              f"RMSE {test_scores['rmse_mpa']:.2f} MPa, R2 {test_scores['r2']:.3f}")
        print(f"Mean baseline test MAE: {results['baseline']['mae_mpa']:.2f} MPa")
        print(f"Model saved to {model_path}")
    return results
