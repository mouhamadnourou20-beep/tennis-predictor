"""
Module 4 — Model Interpretation
Computes and displays two complementary feature-importance measures:

  1. Built-in (impurity-based) importances — fast, from model.feature_importances_.
  2. Permutation importances — slower but measures actual accuracy impact on the
     validation set; less biased toward high-cardinality features.

Public API
----------
get_importances(model, X_val, y_val, feature_names, n_repeats=10, random_state=42)
    Returns a DataFrame with columns:
      feature, builtin_importance, perm_importance, perm_std

plot_importances(importance_df, save_path=None, top_n=17)
    Prints sorted tables to stdout and optionally saves a side-by-side bar chart
    to *save_path* (defaults to data/processed/feature_importance.png).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe in all environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

CHART_PATH = Path(__file__).parent.parent / "data" / "processed" / "feature_importance.png"


def get_importances(
    model,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_names: list[str],
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute built-in and permutation feature importances.

    Parameters
    ----------
    model : RandomForestClassifier
        Fitted classifier.
    X_val : pd.DataFrame
        Validation feature matrix (same shape used during training).
    y_val : pd.Series
        Validation labels.
    feature_names : list[str]
        Ordered feature names (matches X_val columns).
    n_repeats : int, optional
        Number of shuffles per feature for permutation importance.
    random_state : int, optional

    Returns
    -------
    pd.DataFrame
        Columns: feature, builtin_importance, perm_importance, perm_std.
        Sorted descending by perm_importance.
    """
    # 1. Built-in (impurity reduction) importances
    builtin = model.feature_importances_

    # 2. Permutation importances on the validation set
    perm_result = permutation_importance(
        model, X_val, y_val,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="accuracy",
    )

    df = pd.DataFrame({
        "feature":           feature_names,
        "builtin_importance": builtin,
        "perm_importance":    perm_result.importances_mean,
        "perm_std":           perm_result.importances_std,
    })

    df = df.sort_values("perm_importance", ascending=False).reset_index(drop=True)
    return df


def plot_importances(
    importance_df: pd.DataFrame,
    save_path: str | Path | None = CHART_PATH,
    top_n: int | None = None,
) -> None:
    """Print sorted importance tables and save a comparison bar chart.

    Parameters
    ----------
    importance_df : pd.DataFrame
        Output of ``get_importances()``.
    save_path : path-like or None, optional
        If provided, save a PNG bar chart to this path.
        Defaults to ``data/processed/feature_importance.png``.
        Pass ``None`` to skip saving.
    top_n : int or None, optional
        If set, only display/plot the top-N features by permutation importance.
        Defaults to all features.
    """
    df = importance_df.copy()
    if top_n is not None:
        df = df.head(top_n)

    # ── Print built-in importances (sorted descending) ───────────────────────
    builtin_sorted = df.sort_values("builtin_importance", ascending=False)
    print("\n── Built-in (Impurity) Feature Importances ──────────────────")
    print(f"  {'Feature':<30} {'Importance':>10}")
    print(f"  {'-'*30} {'-'*10}")
    for _, row in builtin_sorted.iterrows():
        print(f"  {row['feature']:<30} {row['builtin_importance']:>10.4f}")

    # ── Print permutation importances (sorted descending) ────────────────────
    perm_sorted = df.sort_values("perm_importance", ascending=False)
    print("\n── Permutation Feature Importances (Validation Set) ─────────")
    print(f"  {'Feature':<30} {'Mean':>8}  {'Std':>8}")
    print(f"  {'-'*30} {'-'*8}  {'-'*8}")
    for _, row in perm_sorted.iterrows():
        print(f"  {row['feature']:<30} {row['perm_importance']:>8.4f}  {row['perm_std']:>8.4f}")
    print()

    # ── Save bar chart ────────────────────────────────────────────────────────
    if save_path is None:
        return

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(df)
    y_pos = np.arange(n)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(5, n * 0.45)))

    # Left panel — built-in
    builtin_plot = df.sort_values("builtin_importance")
    ax1.barh(y_pos, builtin_plot["builtin_importance"], color="#3b82d4", height=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(builtin_plot["feature"], fontsize=9)
    ax1.set_xlabel("Importance (impurity reduction)")
    ax1.set_title("Built-in Feature Importances", fontsize=11, fontweight="bold")
    ax1.invert_yaxis()

    # Right panel — permutation
    perm_plot = df.sort_values("perm_importance")
    ax2.barh(
        y_pos, perm_plot["perm_importance"],
        xerr=perm_plot["perm_std"],
        color="#7c5cd8", height=0.6,
        error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#555"},
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(perm_plot["feature"], fontsize=9)
    ax2.set_xlabel("Mean accuracy decrease")
    ax2.set_title("Permutation Feature Importances", fontsize=11, fontweight="bold")
    ax2.invert_yaxis()

    fig.suptitle("ATP Tennis Predictor — Feature Importance Comparison", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Chart saved → {save_path}")


if __name__ == "__main__":
    import joblib
    from src.data_prep import load_data, split_data
    from src.feature_engineering import build_features

    csv_path = Path(__file__).parent.parent / "atp_tennis.csv"
    model    = joblib.load(Path(__file__).parent.parent / "models" / "rf_model.joblib")
    encoders = joblib.load(Path(__file__).parent.parent / "models" / "encoders.joblib")

    print("Loading validation set …")
    df = load_data(csv_path)
    _, val, _ = split_data(df, save=False)
    X_val, y_val, feat_names, _ = build_features(val, encoders=encoders)

    print("Computing permutation importances (this may take a moment) …")
    imp_df = get_importances(model, X_val, y_val, feat_names)

    plot_importances(imp_df)
    print("Done.")
