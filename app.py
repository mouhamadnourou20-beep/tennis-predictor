"""
Module 6 — Streamlit Web UI
Interactive dashboard: select two ATP players, set match context,
and see predicted win probabilities from the trained Random Forest.

Launch with:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ── Paths ──────────────────────────────────────────────────────────────────────
_ROOT       = Path(__file__).parent
_MODEL_PATH = _ROOT / "models" / "rf_model.joblib"
_ENC_PATH   = _ROOT / "models" / "encoders.joblib"
_TRAIN_CSV  = _ROOT / "data" / "processed" / "train.csv"
_VAL_CSV    = _ROOT / "data" / "processed" / "val.csv"

# ── Round ordinal map (mirrors feature_engineering.py) ────────────────────────
_ROUND_ORDER = {
    "1st Round":     1,
    "2nd Round":     2,
    "Round Robin":   2,
    "3rd Round":     3,
    "4th Round":     4,
    "Quarterfinals": 5,
    "Semifinals":    6,
    "The Final":     7,
}

# ── Cached loaders ─────────────────────────────────────────────────────────────

@st.cache_resource
def load_model_and_encoders():
    model    = joblib.load(_MODEL_PATH)
    encoders = joblib.load(_ENC_PATH)
    return model, encoders


@st.cache_data
def load_player_lookup() -> pd.DataFrame:
    """Return a DataFrame indexed by player name with columns rank and pts.

    Derived from train + val splits so the lookup is based only on data the
    model was built with — holdout players are kept if they also appear in
    train/val.
    """
    frames = []
    for csv_path in (_TRAIN_CSV, _VAL_CSV):
        df = pd.read_csv(csv_path, parse_dates=["Date"])
        p1 = df[["Player_1", "Rank_1", "Pts_1", "Date"]].rename(
            columns={"Player_1": "player", "Rank_1": "rank", "Pts_1": "pts"}
        )
        p2 = df[["Player_2", "Rank_2", "Pts_2", "Date"]].rename(
            columns={"Player_2": "player", "Rank_2": "rank", "Pts_2": "pts"}
        )
        frames.extend([p1, p2])

    combined = pd.concat(frames).sort_values("Date")
    latest   = (
        combined.dropna(subset=["rank"])
        .groupby("player")
        .last()[["rank", "pts"]]
    )
    return latest


@st.cache_data
def load_val_metrics() -> dict:
    """Re-derive accuracy and ROC-AUC from saved artifacts on the val set."""
    from sklearn.metrics import accuracy_score, roc_auc_score
    from src.feature_engineering import build_features

    model, encoders = load_model_and_encoders()
    val_df  = pd.read_csv(_VAL_CSV, parse_dates=["Date"])
    X_val, y_val, _, _ = build_features(val_df, encoders=encoders)

    y_pred  = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    return {
        "accuracy": accuracy_score(y_val, y_pred),
        "roc_auc":  roc_auc_score(y_val, y_proba),
    }


# ── Prediction helper ──────────────────────────────────────────────────────────

def _build_single_row(
    rank1: float, pts1: float,
    rank2: float, pts2: float,
    surface: str, round_: str, series: str, court: str, best_of: int,
    encoders: dict,
) -> pd.DataFrame:
    """Construct a single-row feature DataFrame for inference."""
    pts1_imp = pts1 if not np.isnan(pts1) else encoders["pts1_median"]
    pts2_imp = pts2 if not np.isnan(pts2) else encoders["pts2_median"]

    row: dict = {
        "rank_diff":     rank1 - rank2,
        "pts_diff":      pts1_imp - pts2_imp,
        "Best of":       best_of,
        "round_ordinal": _ROUND_ORDER.get(round_, 1),
        "court_outdoor": int(court == "Outdoor"),
    }

    for cat in encoders["surface_categories"]:
        row[f"surface_{cat.lower()}"] = int(surface == cat)

    for cat in encoders["series_categories"]:
        col = "series_" + cat.lower().replace(" ", "_")
        row[col] = int(series == cat)

    return pd.DataFrame([row])[encoders["feature_names"]]


def predict_match(
    player1: str, player2: str,
    surface: str, round_: str, series: str, court: str, best_of: int,
    rank1_override: int | None, rank2_override: int | None,
    player_lookup: pd.DataFrame,
    model, encoders: dict,
) -> tuple[float, float]:
    """Return (p1_win_prob, p2_win_prob)."""

    def _get(player: str, override_rank: int | None) -> tuple[float, float]:
        if player in player_lookup.index:
            row = player_lookup.loc[player]
            rank = float(override_rank) if override_rank is not None else float(row["rank"])
            pts  = float(row["pts"]) if not pd.isna(row["pts"]) else float("nan")
        else:
            rank = float(override_rank) if override_rank is not None else float("nan")
            pts  = float("nan")
        return rank, pts

    rank1, pts1 = _get(player1, rank1_override)
    rank2, pts2 = _get(player2, rank2_override)

    X = _build_single_row(rank1, pts1, rank2, pts2,
                          surface, round_, series, court, best_of, encoders)
    proba = model.predict_proba(X)[0]
    return float(proba[1]), float(proba[0])   # p1_win_prob, p2_win_prob


# ── Page layout ────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="ATP Tennis Predictor",
        page_icon="🎾",
        layout="wide",
    )

    model, encoders = load_model_and_encoders()
    player_lookup   = load_player_lookup()

    player_names  = sorted(player_lookup.index.tolist())
    surface_opts  = sorted(encoders["surface_categories"])
    series_opts   = sorted(encoders["series_categories"])
    round_opts    = list(_ROUND_ORDER.keys())
    court_opts    = ["Outdoor", "Indoor"]

    # ── Sidebar — model info ──────────────────────────────────────────────────
    with st.sidebar:
        st.header("🤖 Model Info")
        st.caption("Random Forest Classifier")
        st.caption("Train: 48,351 matches  |  Val: 10,361 matches")
        st.caption("Chronological split (no data leakage)")
        st.divider()

        st.subheader("Validation Metrics")
        with st.spinner("Loading metrics…"):
            metrics = load_val_metrics()
        col_a, col_b = st.columns(2)
        col_a.metric("Accuracy",  f"{metrics['accuracy']:.1%}")
        col_b.metric("ROC-AUC",   f"{metrics['roc_auc']:.3f}")

        st.divider()
        st.subheader("Key Features")
        st.markdown(
            "- `rank_diff` — most predictive\n"
            "- `pts_diff` — secondary signal\n"
            "- Context features (surface, series, round) contribute marginally"
        )
        st.caption("See `data/processed/feature_importance.png` for full chart.")

    # ── Main panel ────────────────────────────────────────────────────────────
    st.title("🎾 ATP Tennis Match Predictor")
    st.markdown(
        "Select two players and set the match context below, "
        "then click **Predict** to see win probabilities."
    )

    st.divider()

    # ── Player selection ──────────────────────────────────────────────────────
    st.subheader("Players")
    pcol1, pcol2 = st.columns(2)

    with pcol1:
        player1 = st.selectbox(
            "Player 1",
            options=player_names,
            index=player_names.index("Djokovic N.") if "Djokovic N." in player_names else 0,
        )
        p1_known = player1 in player_lookup.index
        if p1_known:
            p1_rank_display = int(player_lookup.loc[player1, "rank"])
            st.caption(f"Latest recorded rank: **{p1_rank_display}**")
        else:
            st.caption("Player not in dataset — enter rank manually.")

        rank1_override = None
        if not p1_known or st.checkbox("Override rank for Player 1", key="or1"):
            rank1_override = st.number_input(
                "Player 1 rank", min_value=1, max_value=2000, value=50, key="r1"
            )

    with pcol2:
        player2 = st.selectbox(
            "Player 2",
            options=player_names,
            index=player_names.index("Federer R.") if "Federer R." in player_names else 1,
        )
        p2_known = player2 in player_lookup.index
        if p2_known:
            p2_rank_display = int(player_lookup.loc[player2, "rank"])
            st.caption(f"Latest recorded rank: **{p2_rank_display}**")
        else:
            st.caption("Player not in dataset — enter rank manually.")

        rank2_override = None
        if not p2_known or st.checkbox("Override rank for Player 2", key="or2"):
            rank2_override = st.number_input(
                "Player 2 rank", min_value=1, max_value=2000, value=50, key="r2"
            )

    # ── Match context ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Match Context")
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)

    surface = mc1.selectbox("Surface",  surface_opts,
                            index=surface_opts.index("Hard") if "Hard" in surface_opts else 0)
    round_  = mc2.selectbox("Round",    round_opts,
                            index=0)
    series  = mc3.selectbox("Series",   series_opts,
                            index=series_opts.index("Grand Slam") if "Grand Slam" in series_opts else 0)
    court   = mc4.selectbox("Court",    court_opts)
    best_of = mc5.selectbox("Best of",  [3, 5], index=0)

    # ── Predict button ────────────────────────────────────────────────────────
    st.divider()
    predict_clicked = st.button("⚡ Predict", type="primary", use_container_width=False)

    if predict_clicked:
        if player1 == player2:
            st.warning("Please select two different players.")
        else:
            with st.spinner("Calculating…"):
                p1_prob, p2_prob = predict_match(
                    player1, player2,
                    surface, round_, series, court, best_of,
                    rank1_override, rank2_override,
                    player_lookup, model, encoders,
                )

            st.divider()
            st.subheader("Prediction")

            res1, res2 = st.columns(2)

            # ── Player 1 result ───────────────────────────────────────────────
            with res1:
                st.markdown(f"### {player1}")
                st.progress(p1_prob, text=f"**{p1_prob:.1%}** win probability")

            # ── Player 2 result ───────────────────────────────────────────────
            with res2:
                st.markdown(f"### {player2}")
                st.progress(p2_prob, text=f"**{p2_prob:.1%}** win probability")

            # ── Interpretation ────────────────────────────────────────────────
            st.divider()
            if abs(p1_prob - p2_prob) < 0.05:
                st.info(
                    f"⚖️  This is a very close match — the model gives "
                    f"**{player1}** {p1_prob:.1%} and **{player2}** {p2_prob:.1%}."
                )
            elif p1_prob > p2_prob:
                st.success(
                    f"✅  **{player1}** is favoured with a **{p1_prob:.1%}** win probability."
                )
            else:
                st.success(
                    f"✅  **{player2}** is favoured with a **{p2_prob:.1%}** win probability."
                )

            # ── Rank context ──────────────────────────────────────────────────
            r1 = rank1_override or (
                int(player_lookup.loc[player1, "rank"]) if player1 in player_lookup.index else "?"
            )
            r2 = rank2_override or (
                int(player_lookup.loc[player2, "rank"]) if player2 in player_lookup.index else "?"
            )
            st.caption(
                f"Ranks used — {player1}: #{r1}  |  {player2}: #{r2}  "
                f"|  {surface} · {round_} · {series} · {court} · Best of {best_of}"
            )

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "Model trained on ATP match data 2000–2023. "
        "Predictions are based on historical rankings — not live data. "
        "Betting odds excluded to avoid data leakage."
    )


if __name__ == "__main__":
    main()
