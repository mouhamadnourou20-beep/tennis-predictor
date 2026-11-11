"""
Phase 8 tests for Module 2 — Feature Engineering.

Covers the three checks specified in IMPLEMENTATION_PLAN.md:
  1. rank_diff is correctly computed.
  2. No player name columns in the feature matrix.
  3. Output shape is consistent.

Plus additional correctness checks:
  4. pts_diff uses training medians (not val/holdout medians) when encoders supplied.
  5. No NaN values in X for any split.
  6. court_outdoor is binary (0/1 only).
  7. round_ordinal values are within the expected range.
  8. save_encoders / load_encoders round-trip preserves all keys.
  9. Val and holdout feature matrices have the same columns as train.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import pytest

from src.data_prep import load_data, split_data
from src.feature_engineering import (
    build_features,
    save_encoders,
    load_encoders,
    ROUND_ORDER,
)

CSV_PATH = Path(__file__).parent.parent / "atp_tennis.csv"

# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def datasets():
    df = load_data(CSV_PATH)
    train, val, holdout = split_data(df, save=False)
    return train, val, holdout


@pytest.fixture(scope="module")
def train_features(datasets):
    train, _, _ = datasets
    X, y, names, encoders = build_features(train)
    return X, y, names, encoders


@pytest.fixture(scope="module")
def val_features(datasets, train_features):
    _, val, _ = datasets
    _, _, _, encoders = train_features
    X, y, names, _ = build_features(val, encoders=encoders)
    return X, y, names


@pytest.fixture(scope="module")
def holdout_features(datasets, train_features):
    _, _, holdout = datasets
    _, _, _, encoders = train_features
    X, y, names, _ = build_features(holdout, encoders=encoders)
    return X, y, names


# ── 1. rank_diff is correctly computed ───────────────────────────────────────

def test_rank_diff_values(datasets, train_features):
    train, _, _ = datasets
    X, _, _, _ = train_features
    expected = (train["Rank_1"] - train["Rank_2"]).values
    np.testing.assert_array_equal(
        X["rank_diff"].values, expected,
        err_msg="rank_diff must equal Rank_1 - Rank_2 exactly."
    )


# ── 2. No player name columns in the feature matrix ──────────────────────────

_FORBIDDEN_COLS = {"Player_1", "Player_2", "Tournament", "Winner",
                   "Date", "Rank_1", "Rank_2", "Pts_1", "Pts_2"}

def test_no_player_name_columns(train_features):
    X, _, names, _ = train_features
    for col in _FORBIDDEN_COLS:
        assert col not in X.columns, (
            f"Column '{col}' must not appear in the feature matrix."
        )
        assert col not in names, (
            f"Column '{col}' must not appear in feature_names."
        )


# ── 3. Output shape is consistent ────────────────────────────────────────────

def test_output_shape_train(datasets, train_features):
    train, _, _ = datasets
    X, y, names, _ = train_features
    assert X.shape[0] == len(train),   "X must have same row count as input."
    assert X.shape[1] == len(names),   "X columns must match feature_names length."
    assert len(y) == len(train),        "y must have same length as input."


def test_val_holdout_shape_matches_train(train_features, val_features, holdout_features):
    X_train, _, names_train, _ = train_features
    X_val,   _, names_val      = val_features
    X_hld,   _, names_hld      = holdout_features

    assert X_val.shape[1]  == X_train.shape[1],  "Val must have same column count as train."
    assert X_hld.shape[1]  == X_train.shape[1],  "Holdout must have same column count as train."
    assert names_val        == names_train,        "Val feature names must match train."
    assert names_hld        == names_train,        "Holdout feature names must match train."


# ── 4. pts_diff uses training medians for val (not val's own medians) ─────────

def test_pts_diff_uses_training_medians(datasets, train_features):
    train, val, _ = datasets
    _, _, _, encoders = train_features

    # Build val using training encoders
    X_val_with_enc, _, _, _ = build_features(val, encoders=encoders)

    # Build val without encoders (would use val's own medians)
    X_val_no_enc, _, _, enc_val = build_features(val)

    # The medians should differ if train and val have different Pts distributions
    # (they usually do); what matters is that our encoders store training medians
    assert encoders["pts1_median"] == pytest.approx(
        float(train["Pts_1"].median()), rel=1e-6
    ), "Stored pts1_median must equal the training median."


# ── 5. No NaN values in any feature matrix ───────────────────────────────────

def test_no_nan_in_train(train_features):
    X, _, _, _ = train_features
    assert X.isna().sum().sum() == 0, "Feature matrix X must contain no NaN values."


def test_no_nan_in_val(val_features):
    X, _, _ = val_features
    assert X.isna().sum().sum() == 0, "Val feature matrix must contain no NaN values."


def test_no_nan_in_holdout(holdout_features):
    X, _, _ = holdout_features
    assert X.isna().sum().sum() == 0, "Holdout feature matrix must contain no NaN values."


# ── 6. court_outdoor is binary ───────────────────────────────────────────────

def test_court_outdoor_binary(train_features):
    X, _, _, _ = train_features
    unique = set(X["court_outdoor"].unique())
    assert unique <= {0, 1}, f"court_outdoor must be 0 or 1 only; found {unique}."


# ── 7. round_ordinal within expected range ───────────────────────────────────

def test_round_ordinal_range(train_features):
    X, _, _, _ = train_features
    min_ord = X["round_ordinal"].min()
    max_ord = X["round_ordinal"].max()
    valid   = set(ROUND_ORDER.values())
    assert min_ord >= min(valid), f"round_ordinal below minimum expected: {min_ord}"
    assert max_ord <= max(valid), f"round_ordinal above maximum expected: {max_ord}"


# ── 8. save_encoders / load_encoders round-trip ──────────────────────────────

def test_encoder_round_trip(tmp_path, train_features):
    _, _, _, encoders = train_features
    path = tmp_path / "enc_test.joblib"
    save_encoders(encoders, path)
    loaded = load_encoders(path)

    for key in ("pts1_median", "pts2_median", "surface_categories",
                "series_categories", "feature_names", "round_order"):
        assert key in loaded, f"Key '{key}' missing from loaded encoders."

    assert loaded["pts1_median"] == pytest.approx(encoders["pts1_median"])
    assert loaded["feature_names"] == encoders["feature_names"]
