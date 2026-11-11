"""
Module 5 — Live Prediction Challenge
Simulates a "live" prediction scenario using the held-out 15% of matches
that the model has never seen during training or validation.

Public API
----------
run_prediction_challenge(holdout_df, model, encoders, n=20, random_state=42)
    Samples *n* matches from *holdout_df*, predicts win probabilities,
    prints a match-by-match report, and returns a results DataFrame plus
    a summary dict containing accuracy and brier_score.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


def run_prediction_challenge(
    holdout_df: pd.DataFrame,
    model,
    encoders: dict,
    n: int = 20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Sample *n* held-out matches, predict outcomes, and print a report.

    Parameters
    ----------
    holdout_df : pd.DataFrame
        Cleaned holdout split — output of ``split_data()``.
        Must contain Player_1, Player_2, Winner, p1_wins, and all feature cols.
    model : RandomForestClassifier
        Fitted model returned by ``train_model()``.
    encoders : dict
        Encoder state returned by ``train_model()`` / ``build_features()``.
    n : int, optional
        Number of matches to sample (default 20).
    random_state : int, optional
        RNG seed for reproducible sampling.

    Returns
    -------
    results_df : pd.DataFrame
        One row per sampled match with columns:
        match, player_1, player_2, p1_win_prob, p2_win_prob, predicted_winner,
        actual_winner, correct, p1_wins_actual.
    summary : dict
        ``{"n": int, "accuracy": float, "brier_score": float}``
    """
    from src.feature_engineering import build_features

    # ── Sample matches ────────────────────────────────────────────────────────
    sample = holdout_df.sample(n=min(n, len(holdout_df)), random_state=random_state)
    sample = sample.reset_index(drop=True)

    # ── Build feature matrix for the sample ──────────────────────────────────
    X_sample, y_sample, _, _ = build_features(sample, encoders=encoders)

    # ── Predict ───────────────────────────────────────────────────────────────
    proba        = model.predict_proba(X_sample)   # shape (n, 2)
    p1_win_proba = proba[:, 1]                     # probability that p1_wins==1
    p2_win_proba = proba[:, 0]
    y_pred       = model.predict(X_sample)         # 0 or 1

    # ── Assemble results DataFrame ────────────────────────────────────────────
    predicted_winner = np.where(y_pred == 1, sample["Player_1"], sample["Player_2"])
    correct          = (y_pred == y_sample.values).astype(int)

    results_df = pd.DataFrame({
        "match":           range(1, len(sample) + 1),
        "player_1":        sample["Player_1"].values,
        "player_2":        sample["Player_2"].values,
        "p1_win_prob":     p1_win_proba,
        "p2_win_prob":     p2_win_proba,
        "predicted_winner": predicted_winner,
        "actual_winner":   sample["Winner"].values,
        "correct":         correct,
        "p1_wins_actual":  y_sample.values,
    })

    # ── Metrics ───────────────────────────────────────────────────────────────
    accuracy    = float(correct.mean())
    brier       = float(brier_score_loss(y_sample.values, p1_win_proba))

    summary = {"n": len(results_df), "accuracy": accuracy, "brier_score": brier}

    # ── Print report ──────────────────────────────────────────────────────────
    _print_report(results_df, summary)

    return results_df, summary


def _print_report(results_df: pd.DataFrame, summary: dict) -> None:
    """Print the match-by-match prediction report to stdout."""
    print()
    print("=" * 72)
    print("  Live Prediction Challenge — Held-Out Matches")
    print("  (historical data the model has never seen)")
    print("=" * 72)
    print(
        f"  {'#':>2}  {'Player 1':<22} {'Player 2':<22} "
        f"{'P1 Prob':>7}  {'Predicted':<22} {'Actual':<22} {'✓'}"
    )
    print(f"  {'-'*2}  {'-'*22} {'-'*22} {'-'*7}  {'-'*22} {'-'*22} {'-'}")

    for _, row in results_df.iterrows():
        tick = "✓" if row["correct"] else "✗"
        print(
            f"  {int(row['match']):>2}  {row['player_1']:<22} {row['player_2']:<22} "
            f"{row['p1_win_prob']:>7.1%}  {row['predicted_winner']:<22} "
            f"{row['actual_winner']:<22} {tick}"
        )

    print("=" * 72)
    print(f"  Matches sampled : {summary['n']}")
    print(f"  Accuracy        : {summary['accuracy']:.1%}  "
          f"({int(summary['accuracy'] * summary['n'])}/{summary['n']} correct)")
    print(f"  Brier score     : {summary['brier_score']:.4f}  "
          f"(lower = better calibration; random ≈ 0.25)")
    print("=" * 72)
    print()


if __name__ == "__main__":
    import joblib
    from src.data_prep import load_data, split_data

    csv_path = Path(__file__).parent.parent / "atp_tennis.csv"
    model    = joblib.load(Path(__file__).parent.parent / "models" / "rf_model.joblib")
    encoders = joblib.load(Path(__file__).parent.parent / "models" / "encoders.joblib")

    df = load_data(csv_path)
    _, _, holdout = split_data(df, save=False)

    results, summary = run_prediction_challenge(holdout, model, encoders, n=20)
