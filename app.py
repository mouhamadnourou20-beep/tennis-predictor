"""
Module 6 — Streamlit Web UI
Interactive dashboard: select two ATP players, set match context,
and see predicted win probabilities from the trained Random Forest.

Launch with:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, roc_auc_score

from src.data_prep import load_data, split_data
from src.feature_engineering import ROUND_ORDER, build_features
from src.model import predict_p1_proba
from src.player_history import add_history_features

# ── Paths ──────────────────────────────────────────────────────────────────────
_ROOT       = Path(__file__).parent
_MODEL_PATH = _ROOT / "models" / "rf_model.joblib"
_ENC_PATH   = _ROOT / "models" / "encoders.joblib"
_DATA_CSV   = _ROOT / "atp_tennis.csv"

# ── Cached loaders ─────────────────────────────────────────────────────────────

@st.cache_resource
def load_model_and_encoders():
    model    = joblib.load(_MODEL_PATH)
    encoders = joblib.load(_ENC_PATH)
    return model, encoders


@st.cache_resource
def load_data_and_history():
    """Return (matches, final player history, latest rank/points per player).

    Built from every match in the CSV, so ranks and form are as recent as the
    file itself.
    """
    df = load_data(_DATA_CSV)
    _, history = add_history_features(df)

    sides = [
        df[[f"Player_{i}", f"Rank_{i}", f"Pts_{i}", "Date"]].set_axis(
            ["player", "rank", "pts", "date"], axis=1
        )
        for i in (1, 2)
    ]
    latest = (
        pd.concat(sides)
        .sort_values("date", kind="stable")
        .drop_duplicates("player", keep="last")
        .set_index("player")
    )
    return df, history, latest


@st.cache_data
def load_holdout_metrics() -> dict:
    """Accuracy and ROC-AUC on the most recent matches, never used in training."""
    model, encoders = load_model_and_encoders()
    df, _, _ = load_data_and_history()
    _, _, holdout = split_data(df, save=False)

    X, y, _, _ = build_features(holdout, encoders=encoders)
    proba = predict_p1_proba(model, X)

    return {
        "accuracy": accuracy_score(y, proba >= 0.5),
        "rank_accuracy": accuracy_score(y, holdout["Rank_1"] < holdout["Rank_2"]),
        "roc_auc": roc_auc_score(y, proba),
        "start": holdout["Date"].min(),
        "end": holdout["Date"].max(),
    }


# ── Prediction helper ──────────────────────────────────────────────────────────

def predict_match(
    player1: str, player2: str,
    surface: str, round_: str, series: str, court: str, best_of: int,
    rank1_override: int | None, rank2_override: int | None,
    player_lookup: pd.DataFrame, history, as_of: pd.Timestamp,
    model, encoders: dict,
) -> tuple[float, float]:
    """Return (p1_win_prob, p2_win_prob) for a match played on *as_of*."""
    row = {
        "Surface": surface, "Round": round_, "Series": series,
        "Court": court, "Best of": best_of, "p1_wins": 0,
        **history.snapshot(player1, player2, surface, as_of),
    }
    for i, (player, override) in enumerate(
        ((player1, rank1_override), (player2, rank2_override)), 1
    ):
        row[f"Rank_{i}"] = override if override is not None else player_lookup.loc[player, "rank"]
        row[f"Pts_{i}"] = player_lookup.loc[player, "pts"]

    frame = pd.DataFrame([row]).astype({f"{c}_{i}": float for c in ("Rank", "Pts") for i in (1, 2)})
    X, _, _, _ = build_features(frame, encoders=encoders)
    p1 = float(predict_p1_proba(model, X)[0])
    return p1, 1.0 - p1


# ── Page layout ────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="ATP Tennis Predictor",
        page_icon="🎾",
        layout="wide",
    )

    model, encoders = load_model_and_encoders()
    df, history, player_lookup = load_data_and_history()
    last_date = df["Date"].max()
    as_of     = last_date + pd.Timedelta(days=1)

    player_names  = sorted(player_lookup.index.tolist())
    surface_opts  = sorted(encoders["surface_categories"])
    series_opts   = sorted(encoders["series_categories"])
    round_opts    = list(ROUND_ORDER.keys())
    court_opts    = ["Outdoor", "Indoor"]

    # ── Sidebar — model info ──────────────────────────────────────────────────
    with st.sidebar:
        st.header("🤖 Model Info")
        st.caption("Random Forest Classifier")
        st.caption("Chronological split: past matches only")
        st.divider()

        st.subheader("Holdout Metrics")
        with st.spinner("Loading metrics…"):
            metrics = load_holdout_metrics()
        col_a, col_b = st.columns(2)
        col_a.metric("Accuracy",  f"{metrics['accuracy']:.1%}")
        col_b.metric("ROC-AUC",   f"{metrics['roc_auc']:.3f}")
        st.caption(
            f"{metrics['start']:%b %Y} to {metrics['end']:%b %Y}. "
            f"Picking the better-ranked player: {metrics['rank_accuracy']:.1%}."
        )

        st.divider()
        st.subheader("Key Features")
        st.markdown(
            "- Elo, overall and per surface\n"
            "- Ranking and points\n"
            "- Recent form, workload, head-to-head"
        )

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
        st.caption(
            f"Latest recorded rank: **{int(player_lookup.loc[player1, 'rank'])}** "
            f"(last match {player_lookup.loc[player1, 'date']:%d/%m/%Y})"
        )

        rank1_override = None
        if st.checkbox("Override rank for Player 1", key="or1"):
            rank1_override = st.number_input(
                "Player 1 rank", min_value=1, max_value=2000, value=50, key="r1"
            )

    with pcol2:
        player2 = st.selectbox(
            "Player 2",
            options=player_names,
            index=player_names.index("Federer R.") if "Federer R." in player_names else 1,
        )
        st.caption(
            f"Latest recorded rank: **{int(player_lookup.loc[player2, 'rank'])}** "
            f"(last match {player_lookup.loc[player2, 'date']:%d/%m/%Y})"
        )

        rank2_override = None
        if st.checkbox("Override rank for Player 2", key="or2"):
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
                    player_lookup, history, as_of, model, encoders,
                )

            st.divider()
            st.subheader("Prediction")

            res1, res2 = st.columns(2)

            inactive = [
                p for p in (player1, player2)
                if (last_date - player_lookup.loc[p, "date"]).days > 180
            ]
            if inactive:
                st.warning(
                    f"No match in over six months for {', '.join(inactive)}: "
                    "this prediction relies on outdated form and ranking."
                )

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
            r1 = rank1_override or int(player_lookup.loc[player1, "rank"])
            r2 = rank2_override or int(player_lookup.loc[player2, "rank"])
            st.caption(
                f"Ranks used — {player1}: #{r1}  |  {player2}: #{r2}  "
                f"|  {surface} · {round_} · {series} · {court} · Best of {best_of}"
            )

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        f"ATP data {df['Date'].min():%Y} to {last_date:%d/%m/%Y}. "
        "Rankings and form are those of that date, not live data. "
        "These probabilities are estimates and are not betting advice: the model "
        "is less accurate than bookmaker odds."
    )


if __name__ == "__main__":
    main()
