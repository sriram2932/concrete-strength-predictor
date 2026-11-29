"""Command line interface.

Train all four models and save the winner:

    python -m concrete_strength_predictor train data/concrete.csv

Predict the strength of one mix, in MPa. Amounts are kg per cubic
metre, age is in days:

    python -m concrete_strength_predictor predict --cement 350 --slag 50 \\
        --fly-ash 0 --water 180 --superplasticizer 5 \\
        --coarse-aggregate 1000 --fine-aggregate 700 --age-days 28
"""

import argparse
import json
import os
import sys

from .data import FEATURE_COLUMNS
from .features import RAW_FEATURES
from .train import load_bundle, run_training


def build_parser():
    """Build the argument parser for the train and predict commands."""
    parser = argparse.ArgumentParser(
        prog="concrete_strength_predictor",
        description="Predict concrete compressive strength from a mix.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train all models and save the best.")
    train.add_argument("data", help="Path to the concrete CSV file.")
    train.add_argument(
        "--output-dir", default="models", help="Where to save the model."
    )
    train.add_argument("--seed", type=int, default=42, help="Random seed.")

    predict = sub.add_parser("predict", help="Predict one mix strength.")
    predict.add_argument(
        "--model",
        default=None,
        help="Path to a saved model. Defaults to models/best_model.joblib, "
        "or models/best_model.pt if that is the file that exists.",
    )
    for column in RAW_FEATURES:
        predict.add_argument(f"--{column.replace('_', '-')}", type=float, required=True)

    return parser


def find_model(path):
    """Resolve the model path, defaulting to the saved best model."""
    if path:
        return path
    for candidate in ("models/best_model.joblib", "models/best_model.pt"):
        if os.path.exists(candidate):
            return candidate
    return "models/best_model.joblib"


def predict_mix(model_path, mix):
    """Load a saved model and predict the strength of one mix."""
    kind, model, builder = load_bundle(model_path)
    import numpy as np

    x = np.array([[mix[c] for c in RAW_FEATURES]], dtype=float)
    features = builder.transform(x)
    return float(model.predict(features)[0])


def main(argv=None):
    """Entry point for the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        results = run_training(args.data, args.output_dir, seed=args.seed)
        print(json.dumps(results["test"], indent=2))
        return 0
    if args.command == "predict":
        model_path = find_model(args.model)
        if not os.path.exists(model_path):
            print(f"No saved model at {model_path}. Train one first.", file=sys.stderr)
            return 1
        mix = {c: getattr(args, c.replace("-", "_")) for c in RAW_FEATURES}
        strength = predict_mix(model_path, mix)
        print(f"Predicted compressive strength: {strength:.2f} MPa")
        print("This is a model estimate from lab data, not a design value. "
              "Check it against a real mix design before using it.")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
