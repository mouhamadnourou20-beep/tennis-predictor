# ATP Tennis Match Outcome Predictor — Implementation Plan

## Overview

This document describes the phased implementation plan for a machine learning web application that predicts the win probability of a match between two ATP players. The app is built with Python, scikit-learn, and Streamlit.

---

## Dataset Summary

**File:** `atp_tennis.csv`  
**Columns (17 total):**

| Column | Type | Description |
|---|---|---|
| `Tournament` | string | Tournament name (high cardinality) |
| `Date` | date string | Match date — used for chronological splitting |
| `Series` | string | Tournament tier (e.g. Grand Slam, Masters) |
| `Court` | string | Indoor / Outdoor |
| `Surface` | string | Hard, Clay, Grass, Carpet |
| `Round` | string | Round of play (1st Round, QF, SF, F, etc.) |
| `Best of` | integer | Match format (3 or 5 sets) |
| `Player_1` | string | First player name — **UI only, not a model feature** |
| `Player_2` | string | Second player name — **UI only, not a model feature** |
| `Winner` | string | Name of the match winner |
| `Rank_1` | integer | ATP ranking of Player_1 at time of match |
| `Rank_2` | integer | ATP ranking of Player_2 at time of match |
| `Pts_1` | integer | Ranking points for Player_1 (-1 = missing sentinel) |
| `Pts_2` | integer | Ranking points for Player_2 (-1 = missing sentinel) |
| `Odd_1` | float | Betting odds for Player_1 (**EXCLUDED — data leakage**) |
| `Odd_2` | float | Betting odds for Player_2 (**EXCLUDED — data leakage**) |
| `Score` | string | Final match score (**EXCLUDED — post-match result**) |

**Target variable:** `p1_wins` = 1 if `Winner == Player_1`, else 0.

**Leakage flags:**
- `Odd_1`, `Odd_2` — betting market odds encode post-market knowledge; excluded entirely.
- `Score` — the match result itself; excluded entirely.
- `Pts_1`, `Pts_2` — many early rows use `-1` as a sentinel; treat `-1` as missing and impute or drop; use with caution as a feature.

**Data quality notes:**
- `-1` sentinel used for missing `Pts` and `Odds` values (common in pre-2003 data).
- `Player_1`, `Player_2`, `Tournament` are high-cardinality strings — not used as model features.
- `Date` must be parsed as a datetime for chronological splitting.

---

## Assumptions

- Player names are used **only** in the Streamlit UI for selection; they are never passed to the model.
- Rankings (`Rank_1`, `Rank_2`) are treated as pre-match information and are valid features.
- `Pts_1` / `Pts_2` will be used as features after replacing `-1` sentinels with `NaN` and imputing with the column median.
- Betting odds (`Odd_1`, `Odd_2`) are excluded to avoid data leakage and unrealistic performance.
- The "Live Prediction Challenge" (Module 5) uses held-out historical matches — the dataset is historical only.
- A chronological (time-based) train/test split is used throughout to simulate real-world deployment.

---

## Tech Stack

| Component | Choice | Justification |
|---|---|---|
| Language | Python 3.15 | Already installed |
| Data handling | pandas | Standard for tabular data |
| ML | scikit-learn | RandomForestClassifier, encoders, metrics |
| Model interpretation | scikit-learn `permutation_importance` | Built-in, no extra dependency |
| Web UI | **Streamlit** | Minimal boilerplate; builds interactive UI in pure Python; ideal for ML demos. Alternative: Flask (requires HTML templates — more setup overhead for a workshop). |
| Serialisation | joblib | Saves/loads trained model artifacts |
| Dependency management | `venv` + `requirements.txt` | Beginner-friendly, no extra tooling |
| Testing | pytest | Lightweight, already planned for installation |

---

## Project Structure

```
tennis-predictor/
├── atp_tennis.csv              # Raw dataset
├── IMPLEMENTATION_PLAN.md      # This document
├── requirements.txt            # All dependencies
├── app.py                      # Streamlit web UI (Module 6)
├── data/
│   └── processed/              # Cleaned and split data (auto-generated)
├── models/
│   └── rf_model.joblib         # Trained model artifact (auto-generated)
├── src/
│   ├── data_prep.py            # Module 1 — cleaning, splitting
│   ├── feature_engineering.py  # Module 2 — feature construction
│   ├── model.py                # Module 3 — training and evaluation
│   ├── interpretation.py       # Module 4 — feature importance
│   └── predict.py              # Module 5 — prediction challenge
└── tests/
    ├── test_data_prep.py
    ├── test_feature_engineering.py
    ├── test_model.py
    └── test_predict.py
```

---

## Phases

---

### Phase 1 — Project Setup

**Objective:** Bootstrap the project environment and install all dependencies.

**Steps:**
1. Activate the existing `.venv` virtual environment.
2. Create `requirements.txt` with all required packages.
3. Install all dependencies via `pip install -r requirements.txt`.
4. Create the project folder structure (`data/processed/`, `models/`, `src/`, `tests/`).
5. Verify all imports work with a smoke-test script.

**Deliverable:** Active venv with all packages installed; folder skeleton in place.

---

### Phase 2 — Module 1: Data Preparation (`src/data_prep.py`)

**Objective:** Load the raw CSV, clean it, and produce chronologically split train/validation/holdout sets.

**Steps:**
1. Load `atp_tennis.csv` with pandas.
2. Parse `Date` as `datetime`.
3. Drop leakage columns: `Odd_1`, `Odd_2`, `Score`.
4. Replace `-1` sentinel values in `Pts_1`, `Pts_2` with `NaN`.
5. Drop rows where `Rank_1` or `Rank_2` is missing/invalid.
6. Derive the binary target: `p1_wins = (Winner == Player_1).astype(int)`.
7. Sort by `Date` and split chronologically:
   - **Train:** earliest 70% of rows
   - **Validation:** next 15%
   - **Holdout:** most recent 15% (used in Module 5)
8. Save splits to `data/processed/`.

**Deliverable:** `data/processed/train.csv`, `val.csv`, `holdout.csv`; `load_data()` and `split_data()` functions.

---

### Phase 3 — Module 2: Feature Engineering (`src/feature_engineering.py`)

**Objective:** Build the numeric feature matrix from cleaned data.

**Steps:**
1. Compute `rank_diff = Rank_1 - Rank_2` (positive = Player_1 ranked lower/worse).
2. Compute `pts_diff = Pts_1 - Pts_2` (after imputing `NaN` with median).
3. Encode categorical features:
   - `Surface` → one-hot (4 categories: Hard, Clay, Grass, Carpet)
   - `Round` → ordinal (1st Round < R32 < R16 < QF < SF < F)
   - `Series` → one-hot (Grand Slam, Masters, etc.)
   - `Court` → binary (Indoor=0, Outdoor=1)
4. Include `Best of` as a numeric feature.
5. **Exclude:** `Player_1`, `Player_2`, `Tournament`, `Winner`, `Date`, `Rank_1`, `Rank_2` raw values (rank_diff replaces them).
6. Return feature matrix `X` and target vector `y`.

**Deliverable:** `build_features(df)` function returning `(X, y, feature_names)`; fitted encoders saved for inference.

---

### Phase 4 — Module 3: Model Building (`src/model.py`)

**Objective:** Train a Random Forest classifier and evaluate it.

**Steps:**
1. Load train and validation splits; apply `build_features()`.
2. Train `RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)`.
3. Evaluate on validation set:
   - Accuracy
   - ROC-AUC score
   - Classification report (precision, recall, F1)
4. Save trained model to `models/rf_model.joblib`.
5. Print evaluation summary to stdout.

**Deliverable:** `train_model()` and `evaluate_model()` functions; `models/rf_model.joblib` artifact; printed metrics.

---

### Phase 5 — Module 4: Model Interpretation (`src/interpretation.py`)

**Objective:** Understand which features drive predictions using two complementary methods.

**Steps:**
1. Load trained model and validation features.
2. Extract **built-in feature importances** (`model.feature_importances_`) — based on impurity reduction.
3. Compute **permutation importances** (`sklearn.inspection.permutation_importance`) on validation set — measures actual impact on accuracy.
4. Display both as sorted tables.
5. Optionally save a bar chart comparison to `data/processed/feature_importance.png`.

**Deliverable:** `plot_importances()` function; printed/saved comparison of built-in vs. permutation importance.

---

### Phase 6 — Module 5: Live Prediction Challenge (`src/predict.py`)

**Objective:** Simulate a "live" prediction scenario using the held-out dataset.

**Note:** The dataset is entirely historical. "Live prediction" here means selecting matches from the held-out 15% that the model has never seen, predicting outcomes, and comparing predictions to actual results.

**Steps:**
1. Load holdout set; apply `build_features()`.
2. For a sample of N matches (e.g. 20), predict `predict_proba()` for each.
3. Display predicted win probability for Player_1 vs. actual outcome.
4. Compute:
   - Accuracy on the sample
   - Brier score (calibration quality)
5. Print a match-by-match prediction report.

**Deliverable:** `run_prediction_challenge()` function; printed prediction report with predicted probabilities vs. actual outcomes.

---

### Phase 7 — Module 6: Streamlit Web UI (`app.py`)

**Objective:** Build an interactive web dashboard where a user selects two players and sees win probabilities.

**Steps:**
1. Load the cleaned dataset; extract the most recent ranking for each player.
2. Render two `st.selectbox` dropdowns for Player_1 and Player_2.
3. Add context inputs: Surface, Round, Series, Court, Best of.
4. On button click:
   a. Look up latest `Rank_1`, `Rank_2`, `Pts_1`, `Pts_2` for each selected player.
   b. Construct a single-row feature DataFrame using `build_features()` logic (no player names).
   c. Load `models/rf_model.joblib` and call `predict_proba()`.
5. Display:
   - Win probability for each player as a progress bar.
   - A brief interpretation (e.g. "Player A is favoured with 68% win probability").
6. Add a sidebar with model performance metrics (accuracy, ROC-AUC from Phase 4).

**Deliverable:** Runnable `app.py`; launch with `streamlit run app.py`.

---

### Phase 8 — Testing

**Objective:** Validate correctness of all modules with pytest.

**Steps:**
1. `tests/test_data_prep.py`:
   - Leakage columns are absent from output.
   - `-1` sentinels are replaced with `NaN`.
   - Split sizes approximately match 70/15/15.
   - `p1_wins` column contains only 0 and 1.
2. `tests/test_feature_engineering.py`:
   - `rank_diff` is correctly computed.
   - No player name columns in feature matrix.
   - Output shape is consistent.
3. `tests/test_model.py`:
   - Model file is saved after training.
   - Validation accuracy is above a minimum threshold (e.g. > 0.55).
   - `predict_proba` output sums to 1.0 per row.
4. `tests/test_predict.py`:
   - Prediction report covers expected number of matches.
   - Predicted probabilities are in [0, 1].

**Deliverable:** All pytest tests pass with `pytest tests/`.

---

## Risks & Trade-offs

| # | Risk | Recommended Approach |
|---|---|---|
| 1 | **Data leakage via odds/score** | Exclude `Odd_1`, `Odd_2`, `Score` entirely before any feature construction. |
| 2 | **Random vs. time-based split** | Always sort by `Date` and split chronologically — never use `train_test_split` with `shuffle=True`. |
| 3 | **High-cardinality encoding** | Never encode `Player_1`, `Player_2`, or `Tournament` as model features; use only numeric rank and points differentials. |

---

## Open Questions (Resolved)

| Question | Decision |
|---|---|
| Should betting odds be used as features? | **No** — excluded to avoid leakage and unrealistic performance. |
| Should `Pts_1`/`Pts_2` be used? | **Yes, with caution** — replace `-1` with `NaN`, impute with median, use `pts_diff`. |
| How does "live prediction" work without live data? | Uses held-out historical matches the model has never seen — clearly labelled as simulated. |
| How to handle players not in training data? | Fall back to a user-entered rank if player not found in dataset history. |
