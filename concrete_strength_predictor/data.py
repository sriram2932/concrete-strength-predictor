"""Loading and checking the concrete dataset.

The data is the UCI Concrete Compressive Strength dataset: 1030 lab
tested mixes, eight inputs and one target. Every value is a number and
there are no missing values, but this module still checks that, so a
damaged or half edited file fails loudly instead of training quietly
on bad data.
"""

import csv

FEATURE_COLUMNS = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age_days",
]

TARGET_COLUMN = "strength_mpa"

ALL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# A mix cannot have a negative amount of anything, and age is at
# least one day. Cement must be present, otherwise it is not a mix.
MIN_VALUES = {
    "cement": 1.0,
    "slag": 0.0,
    "fly_ash": 0.0,
    "water": 1.0,
    "superplasticizer": 0.0,
    "coarse_aggregate": 0.0,
    "fine_aggregate": 0.0,
    "age_days": 1.0,
    "strength_mpa": 0.0,
}


class DataError(ValueError):
    """Raised when the dataset file is missing, malformed or invalid."""


def load_dataset(path):
    """Load a concrete CSV and return a list of row dicts.

    Each row maps every column name to a float. Raises DataError if
    the file is missing, a column is missing, a value is not a number,
    or a value breaks the range rules in MIN_VALUES.
    """
    try:
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DataError(f"{path} has no header row.")
            missing = [c for c in ALL_COLUMNS if c not in reader.fieldnames]
            if missing:
                raise DataError(
                    f"{path} is missing columns: {', '.join(missing)}."
                )
            rows = []
            for line_no, raw in enumerate(reader, start=2):
                row = {}
                for column in ALL_COLUMNS:
                    value = raw.get(column)
                    if value is None or str(value).strip() == "":
                        raise DataError(
                            f"Line {line_no}: {column} is empty."
                        )
                    try:
                        number = float(value)
                    except ValueError:
                        raise DataError(
                            f"Line {line_no}: {column} is not a number: {value!r}."
                        )
                    if number < MIN_VALUES[column]:
                        raise DataError(
                            f"Line {line_no}: {column} is {number}, "
                            f"below the minimum {MIN_VALUES[column]}."
                        )
                    row[column] = number
                rows.append(row)
    except FileNotFoundError:
        raise DataError(f"Dataset file not found: {path}.")
    if not rows:
        raise DataError(f"{path} has a header but no data rows.")
    return rows


def split_features_target(rows):
    """Split row dicts into an X matrix, a y vector and feature names."""
    import numpy as np

    x = [[row[c] for c in FEATURE_COLUMNS] for row in rows]
    y = [row[TARGET_COLUMN] for row in rows]
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float), list(FEATURE_COLUMNS)


def describe(rows):
    """Return a small summary of the dataset: rows, ranges, means."""
    import numpy as np

    _, y, _ = split_features_target(rows)
    summary = {
        "n_rows": len(rows),
        "target_mean_mpa": float(np.mean(y)),
        "target_min_mpa": float(np.min(y)),
        "target_max_mpa": float(np.max(y)),
    }
    for column in FEATURE_COLUMNS:
        values = [row[column] for row in rows]
        summary[column] = {
            "min": float(min(values)),
            "max": float(max(values)),
            "mean": float(sum(values) / len(values)),
        }
    return summary
