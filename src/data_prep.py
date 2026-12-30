"""
Module 1 — Data Preparation
Loads atp_tennis.csv, cleans it, and produces chronologically split
train / validation / holdout CSV files in data/processed/.
"""

from pathlib import Path
import pandas as pd

from src.player_history import add_history_features

# Columns that would cause data leakage or are post-match results
LEAKAGE_COLS = ["Odd_1", "Odd_2", "Score"]

# Sentinel value used for unknown rankings / points in early rows
SENTINEL = -1

# Chronological split proportions
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# Holdout gets the remaining 15%

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load and clean the raw ATP CSV.

    Steps
    -----
    1. Parse ``Date`` as datetime.
    2. Drop leakage columns (Odd_1, Odd_2, Score).
    3. Replace -1 sentinels in Pts_1/Pts_2 with NaN.
    4. Replace -1 sentinels in Rank_1/Rank_2 with NaN,
       then drop rows where either rank is NaN/invalid.
    5. Derive binary target: p1_wins = 1 if Winner == Player_1 else 0.
    6. Sort chronologically by Date.
    7. Add pre-match player history (Elo, form, workload, head-to-head).

    Parameters
    ----------
    csv_path : path-like
        Path to ``atp_tennis.csv``.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe sorted by Date with leakage columns removed
        and ``p1_wins`` column added.
    """
    df = pd.read_csv(csv_path, parse_dates=["Date"])

    # Drop leakage columns
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])

    # Replace -1 sentinels with NaN for points columns
    for col in ("Pts_1", "Pts_2"):
        if col in df.columns:
            df[col] = df[col].where(df[col] != SENTINEL, other=pd.NA)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace -1 sentinels with NaN for rank columns, then drop missing
    for col in ("Rank_1", "Rank_2"):
        if col in df.columns:
            df[col] = df[col].where(df[col] != SENTINEL, other=pd.NA)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Rank_1", "Rank_2"])

    # Derive binary target
    df["p1_wins"] = (df["Winner"] == df["Player_1"]).astype(int)

    # Sort chronologically
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)

    df, _ = add_history_features(df)

    return df


def split_data(
    df: pd.DataFrame,
    output_dir: str | Path = PROCESSED_DIR,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a cleaned DataFrame chronologically into train/val/holdout.

    The split uses row indices after chronological sorting so it is
    strictly time-based — no shuffling.

    Split ratios: 70% train | 15% validation | 15% holdout

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe (output of ``load_data``).
    output_dir : path-like, optional
        Directory where CSV splits are written.
    save : bool, optional
        If True, write train.csv / val.csv / holdout.csv to *output_dir*.

    Returns
    -------
    (train, val, holdout) : tuple of DataFrames
    """
    n = len(df)
    train_end = int(n * TRAIN_FRAC)
    val_end   = train_end + int(n * VAL_FRAC)

    train   = df.iloc[:train_end].copy()
    val     = df.iloc[train_end:val_end].copy()
    holdout = df.iloc[val_end:].copy()

    if save:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        train.to_csv(output_dir / "train.csv",   index=False)
        val.to_csv(output_dir / "val.csv",       index=False)
        holdout.to_csv(output_dir / "holdout.csv", index=False)

    return train, val, holdout


if __name__ == "__main__":
    import sys

    csv_path = Path(__file__).parent.parent / "atp_tennis.csv"
    print(f"Loading {csv_path} …")
    df = load_data(csv_path)
    print(f"  Rows after cleaning: {len(df):,}")

    train, val, holdout = split_data(df)
    print(f"  Train   : {len(train):,} rows  ({len(train)/len(df)*100:.1f}%)")
    print(f"  Val     : {len(val):,} rows  ({len(val)/len(df)*100:.1f}%)")
    print(f"  Holdout : {len(holdout):,} rows  ({len(holdout)/len(df)*100:.1f}%)")
    print(f"  Saved splits to {PROCESSED_DIR}")
    print("Done.")
