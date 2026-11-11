# Phase 7 Implementation Log — Module 6: Streamlit Web UI

**Date:** 2026-11-10  
**Status:** ✅ Complete

---

## Objective

Build an interactive Streamlit dashboard where a user selects two ATP players,
sets match context (surface, round, series, court, format), and sees predicted
win probabilities from the trained Random Forest.

---

## File Created

| File | Purpose |
|---|---|
| `app.py` | Runnable Streamlit application — `streamlit run app.py` |

---

## Architecture

The app is structured around four `@st.cache_resource` / `@st.cache_data` loaders
that run once and are shared across reruns:

| Loader | Caches | What it does |
|---|---|---|
| `load_model_and_encoders()` | `@st.cache_resource` | Loads `rf_model.joblib` + `encoders.joblib` |
| `load_player_lookup()` | `@st.cache_data` | Builds a player → (rank, pts) lookup from train+val CSVs |
| `load_val_metrics()` | `@st.cache_data` | Re-derives accuracy + ROC-AUC on the validation set |

---

## Steps Implemented

### 1. Player lookup (`load_player_lookup`)

- Reads `train.csv` + `val.csv` (never holdout — avoids any data boundary issues).
- Stacks Player_1 and Player_2 rows together with their ranks/points and dates.
- Groups by player name and takes the **most recent** rank/points entry.
- Result: **1,605 unique players** with their latest known ATP rank.

### 2. Player selection (Step 2 of plan)

- Two `st.selectbox` dropdowns, defaulting to Djokovic N. and Federer R.
- Shows the player's latest recorded rank as a caption.
- **Rank override checkbox** — available for both known and unknown players
  (implements the plan's "fall back to user-entered rank" decision).

### 3. Match context inputs (Step 3 of plan)

Five dropdowns in a five-column row:

| Input | Options | Default |
|---|---|---|
| Surface | Hard, Clay, Grass, Carpet | Hard |
| Round | 1st Round → The Final | 1st Round |
| Series | ATP250, ATP500, Grand Slam, International, International Gold, Masters, Masters 1000, Masters Cup | Grand Slam |
| Court | Outdoor, Indoor | Outdoor |
| Best of | 3, 5 | 3 |

### 4. Prediction engine (`predict_match` + `_build_single_row`)

- Looks up rank and pts from the player lookup.
- Falls back to `encoders["pts1_median"]` / `encoders["pts2_median"]` for missing points
  (identical to the training-time imputation logic).
- Constructs a single-row feature DataFrame using the **exact same encoding logic**
  as `build_features()` — no code duplication, same column ordering guaranteed via
  `encoders["feature_names"]`.
- Calls `model.predict_proba()`.

### 5. Result display (Step 5 of plan)

- Two `st.progress` bars showing P1 and P2 win percentages side by side.
- Contextual interpretation text:
  - **< 5pp gap** → "very close match" info banner
  - **≥ 5pp gap** → "Player X is favoured" success banner
- Rank/context caption summarising inputs used.

### 6. Sidebar (Step 6 of plan)

- Model info: architecture, training data size, split strategy.
- Live validation metrics: Accuracy and ROC-AUC rendered as `st.metric` tiles.
- Key features summary with reference to `feature_importance.png`.

---

## Smoke Test

Verified headlessly via AST parse + direct function call:

```
Feature row shape : (1, 17)
Columns match     : True
P1 win prob (rank 1 vs rank 50, Clay, Semifinals, Grand Slam):  89.2%
```

No regressions — full test suite remains **39 passed**.

---

## How to Launch

```bash
.venv\Scripts\streamlit.exe run app.py
```

The dashboard opens at `http://localhost:8501`.

---

## Deviations from Plan

None. All six steps completed exactly as specified in `IMPLEMENTATION_PLAN.md`.

---

## Next Phase

**Phase 8 — Testing** — all module tests were written inline with each phase (Phases 2–6).
Full suite: **39 tests, 0 failures**.
