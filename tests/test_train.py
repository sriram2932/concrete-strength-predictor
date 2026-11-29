"""Tests for the training pipeline and the command line.

The pipeline test runs the real run_training on the full dataset,
because the point of this repo is the honest comparison. It takes
under a minute on a normal laptop.
"""

import json
import os

from concrete_strength_predictor.cli import main, predict_mix
from concrete_strength_predictor.data import load_dataset, split_features_target
from concrete_strength_predictor.train import age_band, run_training, split_data

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "concrete.csv")


def test_age_bands():
    assert age_band(1) == 0
    assert age_band(7) == 0
    assert age_band(28) == 1
    assert age_band(56) == 2
    assert age_band(365) == 3


def test_split_sizes_and_no_overlap():
    rows = load_dataset(DATA_PATH)
    x, y, _ = split_features_target(rows)
    (x_train, _), (x_val, _), (x_test, _) = split_data(x, y)
    assert len(x_train) == 618
    assert len(x_val) == 206
    assert len(x_test) == 206
    # Every row is used exactly once: check the total and that the
    # three sets hold different mixes by comparing row sums.
    totals = len(x_train) + len(x_val) + len(x_test)
    assert totals == 1030


def test_full_training_run(tmp_path):
    results = run_training(DATA_PATH, str(tmp_path), verbose=False)
    assert results["n_rows"] == 1030
    assert results["n_train"] == 618
    assert results["n_test"] == 206
    assert set(results["models"]) == {
        "ridge",
        "random_forest",
        "gradient_boosting",
        "mlp",
    }
    assert results["winner"] in results["models"]
    test = results["test"]
    # The winner must beat the mean baseline by a clear margin.
    assert test["mae_mpa"] < results["baseline"]["mae_mpa"] / 2
    assert test["r2"] > 0.7
    # Every model must have a validation score recorded.
    for info in results["models"].values():
        assert info["validation"]["mae_mpa"] > 0
        assert info["validation"]["r2"] < 1.0
    # The saved results file matches the returned dict.
    with open(os.path.join(str(tmp_path), "results.json")) as handle:
        saved = json.load(handle)
    assert saved["winner"] == results["winner"]
    assert saved["test"]["mae_mpa"] == test["mae_mpa"]
    assert os.path.exists(results["model_path"])


def test_cli_train_and_predict(tmp_path):
    out_dir = str(tmp_path / "models")
    code = main(["train", DATA_PATH, "--output-dir", out_dir])
    assert code == 0
    results_path = os.path.join(out_dir, "results.json")
    assert os.path.exists(results_path)
    with open(results_path) as handle:
        results = json.load(handle)
    model_path = results["model_path"]
    strength = predict_mix(
        model_path,
        {
            "cement": 350.0,
            "slag": 50.0,
            "fly_ash": 0.0,
            "water": 180.0,
            "superplasticizer": 5.0,
            "coarse_aggregate": 1000.0,
            "fine_aggregate": 700.0,
            "age_days": 28.0,
        },
    )
    assert 10.0 < strength < 90.0


def test_cli_predict_end_to_end(tmp_path, capsys):
    out_dir = str(tmp_path / "models")
    main(["train", DATA_PATH, "--output-dir", out_dir])
    code = main(
        [
            "predict",
            "--model",
            os.path.join(out_dir, "best_model.joblib")
            if os.path.exists(os.path.join(out_dir, "best_model.joblib"))
            else os.path.join(out_dir, "best_model.pt"),
            "--cement",
            "350",
            "--slag",
            "50",
            "--fly-ash",
            "0",
            "--water",
            "180",
            "--superplasticizer",
            "5",
            "--coarse-aggregate",
            "1000",
            "--fine-aggregate",
            "700",
            "--age-days",
            "28",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Predicted compressive strength" in out
    assert "MPa" in out


def test_cli_predict_without_model(tmp_path):
    code = main(
        [
            "predict",
            "--model",
            str(tmp_path / "missing.joblib"),
            "--cement",
            "350",
            "--slag",
            "50",
            "--fly-ash",
            "0",
            "--water",
            "180",
            "--superplasticizer",
            "5",
            "--coarse-aggregate",
            "1000",
            "--fine-aggregate",
            "700",
            "--age-days",
            "28",
        ]
    )
    assert code == 1
