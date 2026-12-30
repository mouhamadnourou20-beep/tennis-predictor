"""
Module 3 — Model Building
Trains a Random Forest classifier on the engineered feature matrix and
evaluates it on the validation set.

Public API
----------
train_model(train_df, encoders=None)
    Fits a RandomForestClassifier; returns (model, encoders).

evaluate_model(model, val_df, encoders)
    Prints accuracy, ROC-AUC, and classification report; returns metrics dict.

load_model(path)
    Loads a serialised model artifact.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
)

from src.feature_engineering import DIFF_COLS, build_features, save_encoders

MODEL_PATH = Path(__file__).parent.parent / "models" / "rf_model.joblib"

# Hyperparameters fixed by the plan
RF_PARAMS = dict(n_estimators=100, max_depth=10, random_state=42)


def train_model(
    train_df: pd.DataFrame,
    encoders: dict | None = None,
) -> tuple[RandomForestClassifier, dict]:
    """Fit a Random Forest on *train_df*.

    Parameters
    ----------
    train_df : pd.DataFrame
        Cleaned training split (output of ``load_data`` / ``split_data``).
    encoders : dict, optional
        Pre-fitted encoder state from ``build_features``.  If None, encoders
        are derived from *train_df* (normal training mode).

    Returns
    -------
    model : RandomForestClassifier
        Fitted classifier.
    encoders : dict
        Encoder state — pass to ``evaluate_model`` and ``build_features``
        for all subsequent splits.
    """
    X_train, y_train, _, encoders = build_features(train_df, encoders=encoders)

    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X_train, y_train)

    return model, encoders


def predict_p1_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Probability that player 1 wins, independent of the order of the players.

    Averages the forward prediction with the complement of the swapped one, so
    that P(A beats B) == 1 - P(B beats A).
    """
    swapped = X.copy()
    swapped[DIFF_COLS] = -swapped[DIFF_COLS]
    return (model.predict_proba(X)[:, 1] + 1.0 - model.predict_proba(swapped)[:, 1]) / 2.0


def evaluate_model(
    model: RandomForestClassifier,
    val_df: pd.DataFrame,
    encoders: dict,
) -> dict:
    """Evaluate *model* on *val_df* and print a summary.

    Parameters
    ----------
    model : RandomForestClassifier
        Fitted model returned by ``train_model``.
    val_df : pd.DataFrame
        Cleaned validation split.
    encoders : dict
        Encoder state returned by ``train_model`` / ``build_features``.

    Returns
    -------
    dict
        ``{"accuracy": float, "roc_auc": float, "report": str}``
    """
    X_val, y_val, _, _ = build_features(val_df, encoders=encoders)

    y_proba     = predict_p1_proba(model, X_val)
    y_pred      = (y_proba >= 0.5).astype(int)

    accuracy    = accuracy_score(y_val, y_pred)
    roc_auc     = roc_auc_score(y_val, y_proba)
    report      = classification_report(y_val, y_pred, target_names=["p2_wins", "p1_wins"])

    print("=" * 56)
    print("  Model Evaluation — Validation Set")
    print("=" * 56)
    print(f"  Accuracy : {accuracy:.4f}")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print()
    print(report)
    print("=" * 56)

    return {"accuracy": accuracy, "roc_auc": roc_auc, "report": report}


def save_model(
    model: RandomForestClassifier,
    path: str | Path = MODEL_PATH,
) -> None:
    """Persist *model* to *path* with joblib.

    Parameters
    ----------
    model : RandomForestClassifier
    path : path-like, optional
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path = MODEL_PATH) -> RandomForestClassifier:
    """Load a serialised model from *path*.

    Parameters
    ----------
    path : path-like, optional

    Returns
    -------
    RandomForestClassifier
    """
    return joblib.load(Path(path))


if __name__ == "__main__":
    from src.data_prep import load_data, split_data
    from src.feature_engineering import save_encoders, ENCODERS_PATH

    csv_path = Path(__file__).parent.parent / "atp_tennis.csv"

    print("Loading and splitting data …")
    df = load_data(csv_path)
    train, val, _ = split_data(df, save=False)

    print("Training model …")
    model, encoders = train_model(train)

    metrics = evaluate_model(model, val, encoders)

    print("Saving model and encoders …")
    save_model(model)
    save_encoders(encoders)
    print(f"  Model   → {MODEL_PATH}")
    print(f"  Encoders→ {ENCODERS_PATH}")
    print("Done.")
