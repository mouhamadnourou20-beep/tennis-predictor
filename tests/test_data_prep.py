"""
Phase 8 tests for Module 1 — Data Preparation.

Covers the four checks specified in IMPLEMENTATION_PLAN.md:
  1. Leakage columns are absent from the cleaned output.
  2. -1 sentinels in Pts_1 / Pts_2 are replaced with NaN.
  3. Split sizes approximately match 70 / 15 / 15.
  4. p1_wins column contains only 0 and 1.
"""

from pathlib import Path
import pandas as pd
import pytest

from src.data_prep import load_data, split_data, LEAKAGE_COLS

CSV_PATH = Path(__file__).parent.parent / "atp_tennis.csv"


@pytest.fixture(scope="module")
def cleaned_df():
    """Return the cleaned DataFrame once for the whole module."""
    return load_data(CSV_PATH)


@pytest.fixture(scope="module")
def splits(cleaned_df):
    """Return (train, val, holdout) without writing to disk."""
    return split_data(cleaned_df, save=False)


# ── 1. Leakage columns are absent ────────────────────────────────────────────

def test_leakage_columns_absent(cleaned_df):
    for col in LEAKAGE_COLS:
        assert col not in cleaned_df.columns, (
            f"Leakage column '{col}' must not appear in cleaned output."
        )


# ── 2. -1 sentinels replaced with NaN in Pts columns ─────────────────────────

def test_pts_sentinels_replaced(cleaned_df):
    for col in ("Pts_1", "Pts_2"):
        assert (cleaned_df[col] == -1).sum() == 0, (
            f"Column '{col}' still contains -1 sentinel values."
        )


# ── 3. Split sizes approximately match 70 / 15 / 15 ─────────────────────────

def test_split_sizes(splits):
    train, val, holdout = splits
    total = len(train) + len(val) + len(holdout)

    assert total > 0, "Total rows after splitting must be > 0."

    train_pct   = len(train)   / total
    val_pct     = len(val)     / total
    holdout_pct = len(holdout) / total

    # Allow ±2 percentage points of tolerance
    assert abs(train_pct   - 0.70) < 0.02, f"Train fraction off: {train_pct:.3f}"
    assert abs(val_pct     - 0.15) < 0.02, f"Val fraction off: {val_pct:.3f}"
    assert abs(holdout_pct - 0.15) < 0.02, f"Holdout fraction off: {holdout_pct:.3f}"


# ── 4. p1_wins contains only 0 and 1 ─────────────────────────────────────────

def test_p1_wins_binary(cleaned_df):
    assert "p1_wins" in cleaned_df.columns, "Column 'p1_wins' must be present."
    unique_vals = set(cleaned_df["p1_wins"].unique())
    assert unique_vals <= {0, 1}, (
        f"p1_wins should contain only 0 and 1; found {unique_vals}."
    )


# ── Bonus: chronological ordering is preserved ───────────────────────────────

def test_chronological_order(cleaned_df):
    dates = cleaned_df["Date"]
    assert dates.is_monotonic_increasing, (
        "Cleaned DataFrame must be sorted in ascending Date order."
    )


# ── Bonus: no rows with missing Rank survive cleaning ────────────────────────

def test_no_missing_ranks(cleaned_df):
    assert cleaned_df["Rank_1"].isna().sum() == 0, "Rank_1 must have no NaN after cleaning."
    assert cleaned_df["Rank_2"].isna().sum() == 0, "Rank_2 must have no NaN after cleaning."
