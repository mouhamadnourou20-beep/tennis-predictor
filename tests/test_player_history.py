"""Tests for player history features and order-independent predictions."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_prep import load_data, split_data
from src.feature_engineering import build_features
from src.model import predict_p1_proba, train_model
from src.player_history import HISTORY_COLS, START_ELO, add_history_features

CSV_PATH = Path(__file__).parent.parent / "atp_tennis.csv"


def _matches(winners):
    """A toy rivalry between A and B, one match per day."""
    return pd.DataFrame({
        "Player_1": "A", "Player_2": "B", "Winner": winners, "Surface": "Hard",
        "Date": pd.date_range("2020-01-01", periods=len(winners)),
    })


def test_first_match_starts_neutral():
    first = add_history_features(_matches(["A"]))[0].iloc[0]
    assert first["p1_elo"] == first["p2_elo"] == START_ELO
    assert first["p1_matches"] == first["p1_h2h_wins"] == 0


def test_history_reflects_past_results():
    last = add_history_features(_matches(["A", "A", "B"]))[0].iloc[-1]
    assert last["p1_elo"] > START_ELO > last["p2_elo"]
    assert (last["p1_h2h_wins"], last["p2_h2h_wins"]) == (2, 0)
    assert (last["p1_form"], last["p2_form"]) == (1.0, 0.0)


def test_features_ignore_current_and_future_results():
    original = add_history_features(_matches(["A", "A", "A", "A"]))[0]
    changed = add_history_features(_matches(["A", "A", "B", "B"]))[0]
    pd.testing.assert_frame_equal(
        original.loc[:2, HISTORY_COLS], changed.loc[:2, HISTORY_COLS]
    )


def test_prediction_does_not_depend_on_player_order():
    train, val, _ = split_data(load_data(CSV_PATH), save=False)
    model, encoders = train_model(train)

    swapped = val.rename(columns={
        c: re.sub(r"^(p|Player_|Rank_|Pts_)([12])", lambda m: m[1] + "21"[int(m[2]) - 1], c)
        for c in val.columns if c.startswith(("Player_", "Rank_", "Pts_", "p1_", "p2_"))
        and c != "p1_wins"
    })
    forward = predict_p1_proba(model, build_features(val, encoders=encoders)[0])
    backward = predict_p1_proba(model, build_features(swapped, encoders=encoders)[0])

    np.testing.assert_allclose(forward, 1.0 - backward, atol=1e-9)
