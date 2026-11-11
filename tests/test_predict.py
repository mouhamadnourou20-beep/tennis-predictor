"""
Phase 8 tests for Module 5 — Live Prediction Challenge.

Covers the two checks specified in IMPLEMENTATION_PLAN.md:
  1. Prediction report covers the expected number of matches.
  2. Predicted probabilities are in [0, 1].

Plus additional correctness checks:
  3. results_df has all required columns.
  4. correct column is binary (0 or 1).
  5. summary dict contains accuracy, brier_score, and n.
  6. accuracy and brier_score are in valid numeric ranges.
  7. Sampling is reproducible — same random_state produces same rows.
  8. n > holdout size is clipped to holdout size without error.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_prep import load_data, split_data
from src.model import train_model
from src.predict import run_prediction_challenge

CSV_PATH = Path(__file__).parent.parent / "atp_tennis.csv"
SAMPLE_N = 20

# ── Shared fixtures (module-scoped — train once) ──────────────────────────────

@pytest.fixture(scope="module")
def challenge_data():
    df = load_data(CSV_PATH)
    train, _, holdout = split_data(df, save=False)
    model, encoders   = train_model(train)
    results, summary  = run_prediction_challenge(
        holdout, model, encoders, n=SAMPLE_N, random_state=42
    )
    return results, summary, holdout, model, encoders


# ── 1. Report covers the expected number of matches ──────────────────────────

def test_report_covers_n_matches(challenge_data):
    results, summary, *_ = challenge_data
    assert len(results) == SAMPLE_N, (
        f"Expected {SAMPLE_N} rows in results; got {len(results)}."
    )
    assert summary["n"] == SAMPLE_N, (
        f"summary['n'] must equal {SAMPLE_N}; got {summary['n']}."
    )


# ── 2. Predicted probabilities are in [0, 1] ─────────────────────────────────

def test_predicted_probs_in_range(challenge_data):
    results, *_ = challenge_data
    assert (results["p1_win_prob"] >= 0).all(), "p1_win_prob must be >= 0."
    assert (results["p1_win_prob"] <= 1).all(), "p1_win_prob must be <= 1."
    assert (results["p2_win_prob"] >= 0).all(), "p2_win_prob must be >= 0."
    assert (results["p2_win_prob"] <= 1).all(), "p2_win_prob must be <= 1."


# ── 3. results_df has all required columns ────────────────────────────────────

def test_results_columns(challenge_data):
    results, *_ = challenge_data
    required = {
        "match", "player_1", "player_2",
        "p1_win_prob", "p2_win_prob",
        "predicted_winner", "actual_winner",
        "correct", "p1_wins_actual",
    }
    missing = required - set(results.columns)
    assert not missing, f"Missing columns in results_df: {missing}"


# ── 4. correct column is binary ───────────────────────────────────────────────

def test_correct_is_binary(challenge_data):
    results, *_ = challenge_data
    unique = set(results["correct"].unique())
    assert unique <= {0, 1}, f"'correct' must contain only 0 and 1; found {unique}."


# ── 5. summary dict has required keys ────────────────────────────────────────

def test_summary_keys(challenge_data):
    _, summary, *_ = challenge_data
    for key in ("n", "accuracy", "brier_score"):
        assert key in summary, f"Key '{key}' missing from summary dict."


# ── 6. accuracy and brier_score in valid ranges ───────────────────────────────

def test_summary_value_ranges(challenge_data):
    _, summary, *_ = challenge_data
    assert 0.0 <= summary["accuracy"]    <= 1.0, "accuracy must be in [0, 1]."
    assert 0.0 <= summary["brier_score"] <= 1.0, "brier_score must be in [0, 1]."


# ── 7. Reproducible sampling with same random_state ──────────────────────────

def test_reproducible_sampling(challenge_data):
    results_a, _, holdout, model, encoders = challenge_data
    results_b, _ = run_prediction_challenge(
        holdout, model, encoders, n=SAMPLE_N, random_state=42
    )
    pd.testing.assert_frame_equal(
        results_a.reset_index(drop=True),
        results_b.reset_index(drop=True),
        check_dtype=False,
        obj="Results should be identical for the same random_state.",
    )


# ── 8. n > holdout size is clipped gracefully ────────────────────────────────

def test_n_larger_than_holdout(challenge_data):
    _, _, holdout, model, encoders = challenge_data
    # Request more matches than available — must not raise
    tiny_holdout = holdout.head(5)
    results, summary = run_prediction_challenge(
        tiny_holdout, model, encoders, n=1000, random_state=0
    )
    assert len(results) == 5, (
        f"When n > len(holdout), should return all {5} rows; got {len(results)}."
    )
    assert summary["n"] == 5
