"""Tests for loading and validating the concrete dataset."""

import os

import pytest

from concrete_strength_predictor.data import (
    ALL_COLUMNS,
    DataError,
    describe,
    load_dataset,
    split_features_target,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "concrete.csv")


def test_loads_real_dataset():
    rows = load_dataset(DATA_PATH)
    assert len(rows) == 1030
    assert set(rows[0]) == set(ALL_COLUMNS)
    assert rows[0]["cement"] == 540.0
    assert rows[0]["strength_mpa"] == pytest.approx(79.986, abs=0.001)


def test_no_missing_or_negative_values():
    rows = load_dataset(DATA_PATH)
    for row in rows:
        for column, value in row.items():
            assert value >= 0
    assert all(row["cement"] > 0 for row in rows)
    assert all(row["age_days"] >= 1 for row in rows)


def test_split_features_target_shapes():
    rows = load_dataset(DATA_PATH)
    x, y, names = split_features_target(rows)
    assert x.shape == (1030, 8)
    assert y.shape == (1030,)
    assert names[0] == "cement"
    assert names[-1] == "age_days"


def test_describe_ranges():
    rows = load_dataset(DATA_PATH)
    summary = describe(rows)
    assert summary["n_rows"] == 1030
    assert summary["target_min_mpa"] > 2.0
    assert summary["target_max_mpa"] < 85.0
    assert 30 < summary["target_mean_mpa"] < 40


def test_missing_file_raises():
    with pytest.raises(DataError):
        load_dataset("no-such-file.csv")


def test_missing_column_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("cement,slag\n100,0\n")
    with pytest.raises(DataError):
        load_dataset(str(bad))


def test_empty_value_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    header = ",".join(ALL_COLUMNS)
    values = ["100", "0", "0", "150", "0", "900", "700", "28", ""]
    bad.write_text(header + "\n" + ",".join(values) + "\n")
    with pytest.raises(DataError):
        load_dataset(str(bad))


def test_non_numeric_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    header = ",".join(ALL_COLUMNS)
    values = ["100", "0", "0", "150", "0", "900", "700", "28", "strong"]
    bad.write_text(header + "\n" + ",".join(values) + "\n")
    with pytest.raises(DataError):
        load_dataset(str(bad))


def test_negative_cement_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    header = ",".join(ALL_COLUMNS)
    values = ["-5", "0", "0", "150", "0", "900", "700", "28", "30"]
    bad.write_text(header + "\n" + ",".join(values) + "\n")
    with pytest.raises(DataError):
        load_dataset(str(bad))
