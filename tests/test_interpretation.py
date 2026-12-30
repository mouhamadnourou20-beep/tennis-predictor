"""
Tests for Module 4 — Model Interpretation.

Checks:
  1. get_importances returns a DataFrame with the correct columns and row count.
  2. Built-in importances sum to ~1.0.
  3. All feature names from the encoder appear in the output.
  4. The top feature by permutation importance is a player-strength difference.
  5. plot_importances saves a PNG file when save_path is provided.
  6. plot_importances does not raise when save_path=None (print-only mode).
  7. perm_std values are non-negative.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import pytest

from src.data_prep import load_data, split_data
from src.feature_engineering import build_features
from src.model import train_model
from src.interpretation import get_importances, plot_importances

CSV_PATH = Path(__file__).parent.parent / "atp_tennis.csv"

# ── Shared fixtures (module-scoped — train once) ──────────────────────────────

@pytest.fixture(scope="module")
def val_data():
    df = load_data(CSV_PATH)
    train, val, _ = split_data(df, save=False)
    model, encoders = train_model(train)
    X_val, y_val, feat_names, _ = build_features(val, encoders=encoders)
    return model, X_val, y_val, feat_names


@pytest.fixture(scope="module")
def importance_df(val_data):
    model, X_val, y_val, feat_names = val_data
    return get_importances(model, X_val, y_val, feat_names, n_repeats=5)


# ── 1. Correct DataFrame schema and row count ─────────────────────────────────

def test_importance_df_schema(importance_df, val_data):
    _, _, _, feat_names = val_data
    expected_cols = {"feature", "builtin_importance", "perm_importance", "perm_std"}
    assert expected_cols.issubset(set(importance_df.columns)), (
        f"Missing columns: {expected_cols - set(importance_df.columns)}"
    )
    assert len(importance_df) == len(feat_names), (
        "Row count must equal number of features."
    )


# ── 2. Built-in importances sum to ~1.0 ───────────────────────────────────────

def test_builtin_importances_sum_to_one(importance_df):
    total = importance_df["builtin_importance"].sum()
    assert abs(total - 1.0) < 1e-4, (
        f"Built-in importances must sum to 1.0; got {total:.6f}."
    )


# ── 3. All feature names present ──────────────────────────────────────────────

def test_all_features_present(importance_df, val_data):
    _, _, _, feat_names = val_data
    returned = set(importance_df["feature"].tolist())
    expected = set(feat_names)
    assert returned == expected, (
        f"Feature name mismatch.\n  Missing: {expected - returned}\n  Extra:   {returned - expected}"
    )


# ── 4. A strength measure is the top permutation-importance feature ───────────

def test_top_feature_measures_strength(importance_df):
    top_feature = importance_df.sort_values("perm_importance", ascending=False).iloc[0]["feature"]
    strength = {"rank_diff", "log_rank_diff", "pts_diff", "elo_diff", "surface_elo_diff"}
    assert top_feature in strength, (
        f"Expected a strength difference as top feature; got '{top_feature}'."
    )


# ── 5. plot_importances saves a PNG when save_path is given ───────────────────

def test_plot_saves_png(tmp_path, importance_df):
    out = tmp_path / "test_importance.png"
    plot_importances(importance_df, save_path=out)
    assert out.exists(), "PNG file must exist after plot_importances() with save_path."
    assert out.stat().st_size > 0, "Saved PNG must not be empty."


# ── 6. plot_importances does not raise with save_path=None ───────────────────

def test_plot_no_save(importance_df):
    # Should print tables but not write any file — must not raise
    plot_importances(importance_df, save_path=None)


# ── 7. perm_std values are non-negative ───────────────────────────────────────

def test_perm_std_non_negative(importance_df):
    neg = (importance_df["perm_std"] < 0).sum()
    assert neg == 0, f"{neg} feature(s) have negative perm_std values."
