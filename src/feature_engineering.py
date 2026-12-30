"""
Module 2 — Feature Engineering
Builds the numeric feature matrix from a cleaned DataFrame.

Public API
----------
build_features(df, encoders=None)
    Returns (X, y, feature_names).
    If *encoders* is None, medians and the round-ordinal map are derived
    from *df* (training mode).  Pass a saved encoders dict for inference.

save_encoders(encoders, path)
    Persists the encoders dict with joblib.

load_encoders(path)
    Loads a previously saved encoders dict.
"""

from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd

ENCODERS_PATH = Path(__file__).parent.parent / "models" / "encoders.joblib"

# ── Ordinal map for Round ─────────────────────────────────────────────────────
# Higher number = later / more prestigious round.
# Round Robin is a group stage; treated as equivalent to 2nd/3rd Round level.
ROUND_ORDER = {
    "1st Round":    1,
    "2nd Round":    2,
    "Round Robin":  2,   # group-stage equivalent
    "3rd Round":    3,
    "4th Round":    4,
    "Quarterfinals": 5,
    "Semifinals":   6,
    "The Final":    7,
}

# Player-1-minus-player-2 features: swapping the players negates each of them
DIFF_COLS = [
    "rank_diff", "log_rank_diff", "pts_diff", "elo_diff", "surface_elo_diff",
    "form_diff", "fatigue_diff", "experience_diff", "h2h_diff",
]

# Columns that must never appear in the feature matrix
_EXCLUDE_COLS = {
    "Player_1", "Player_2", "Tournament", "Winner",
    "Date", "Rank_1", "Rank_2", "Pts_1", "Pts_2",
    "p1_wins",
}


def build_features(
    df: pd.DataFrame,
    encoders: Optional[dict] = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Build the numeric feature matrix from a cleaned DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``load_data()`` — must contain at minimum:
        Rank_1, Rank_2, Pts_1, Pts_2, Surface, Round, Series, Court, Best of, p1_wins
        and the player history columns (``HISTORY_COLS``).
    encoders : dict, optional
        Dict produced by a previous call in training mode.  Supply this when
        transforming validation / holdout / inference data so medians and
        category lists are identical to those used during training.
        If None, derived from *df* (training mode).

    Returns
    -------
    X : pd.DataFrame
        Numeric feature matrix (no player names, no raw ranks).
    y : pd.Series
        Binary target (p1_wins).
    feature_names : list[str]
        Ordered list of column names in X (mirrors X.columns).
    encoders : dict
        Fitted encoder state — pass to future calls for val/holdout/inference.
    """
    df = df.copy()

    # ── 1. rank_diff ──────────────────────────────────────────────────────────
    df["rank_diff"] = df["Rank_1"] - df["Rank_2"]

    # ── 2. pts_diff and history differences ─────────────────────────
    if encoders is None:
        pts1_median = float(df["Pts_1"].median())
        pts2_median = float(df["Pts_2"].median())
    else:
        pts1_median = encoders["pts1_median"]
        pts2_median = encoders["pts2_median"]

    # Unknown points on either side count as "no difference", so that swapping
    # the two players exactly negates the feature.
    df["pts_diff"] = (df["Pts_1"] - df["Pts_2"]).fillna(0.0)

    df["log_rank_diff"] = np.log(df["Rank_1"]) - np.log(df["Rank_2"])
    df["elo_diff"] = df["p1_elo"] - df["p2_elo"]
    df["surface_elo_diff"] = df["p1_surface_elo"] - df["p2_surface_elo"]
    df["form_diff"] = df["p1_form"] - df["p2_form"]
    df["fatigue_diff"] = df["p1_recent_matches"] - df["p2_recent_matches"]
    df["experience_diff"] = np.log1p(df["p1_matches"]) - np.log1p(df["p2_matches"])
    df["h2h_diff"] = df["p1_h2h_wins"] - df["p2_h2h_wins"]

    # ── 3a. Surface → one-hot ─────────────────────────────────────────────────
    if encoders is None:
        surface_categories = sorted(df["Surface"].dropna().unique().tolist())
    else:
        surface_categories = encoders["surface_categories"]

    for cat in surface_categories:
        df[f"surface_{cat.lower()}"] = (df["Surface"] == cat).astype(int)

    # ── 3b. Round → ordinal ───────────────────────────────────────────────────
    df["round_ordinal"] = df["Round"].map(ROUND_ORDER).fillna(1).astype(int)

    # ── 3c. Series → one-hot ─────────────────────────────────────────────────
    if encoders is None:
        series_categories = sorted(df["Series"].dropna().unique().tolist())
    else:
        series_categories = encoders["series_categories"]

    for cat in series_categories:
        col = "series_" + cat.lower().replace(" ", "_")
        df[col] = (df["Series"] == cat).astype(int)

    # ── 3d. Court → binary (Outdoor=1, Indoor=0) ──────────────────────────────
    df["court_outdoor"] = (df["Court"] == "Outdoor").astype(int)

    # ── 4. Best of (already numeric) ─────────────────────────────────────────
    # No transformation needed.

    # ── 5. Assemble feature matrix ────────────────────────────────────────────
    feature_cols = (
        list(DIFF_COLS)
        + ["Best of", "round_ordinal", "court_outdoor"]
        + [f"surface_{c.lower()}" for c in surface_categories]
        + ["series_" + c.lower().replace(" ", "_") for c in series_categories]
    )

    X = df[feature_cols].copy()
    y = df["p1_wins"]

    # Build encoders dict (idempotent — same structure whether training or not)
    fitted_encoders = {
        "pts1_median":        pts1_median,
        "pts2_median":        pts2_median,
        "surface_categories": surface_categories,
        "series_categories":  series_categories,
        "feature_names":      feature_cols,
        "round_order":        ROUND_ORDER,
    }

    return X, y, feature_cols, fitted_encoders


def save_encoders(encoders: dict, path: str | Path = ENCODERS_PATH) -> None:
    """Persist the encoders dict to *path* using joblib.

    Parameters
    ----------
    encoders : dict
        Return value of ``build_features()``.
    path : path-like, optional
        Destination file.  Parent directory is created automatically.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoders, path)


def load_encoders(path: str | Path = ENCODERS_PATH) -> dict:
    """Load a previously saved encoders dict from *path*.

    Parameters
    ----------
    path : path-like, optional
        Source file produced by ``save_encoders()``.

    Returns
    -------
    dict
    """
    return joblib.load(Path(path))


if __name__ == "__main__":
    from src.data_prep import load_data, split_data

    csv_path = Path(__file__).parent.parent / "atp_tennis.csv"
    df = load_data(csv_path)
    train, val, holdout = split_data(df, save=False)

    # Fit on training data
    X_train, y_train, feat_names, encoders = build_features(train)
    print(f"Train  — X shape: {X_train.shape},  y shape: {y_train.shape}")
    print(f"Features ({len(feat_names)}): {feat_names}")

    # Transform val / holdout using training encoders
    X_val,     y_val,     _, _ = build_features(val,     encoders=encoders)
    X_holdout, y_holdout, _, _ = build_features(holdout, encoders=encoders)
    print(f"Val     — X shape: {X_val.shape}")
    print(f"Holdout — X shape: {X_holdout.shape}")

    # Persist encoders
    save_encoders(encoders)
    print(f"Encoders saved to {ENCODERS_PATH}")

    # Verify no NaN in any feature matrix
    for name, X in [("Train", X_train), ("Val", X_val), ("Holdout", X_holdout)]:
        n_nan = X.isna().sum().sum()
        print(f"  {name} NaN count: {n_nan}")

    print("Done.")
