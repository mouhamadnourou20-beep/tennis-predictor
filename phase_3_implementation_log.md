# Phase 3 Implementation Log — Module 2: Feature Engineering

**Date:** 2026-11-10  
**Status:** ✅ Complete

---

## Objective

Build a fully numeric feature matrix from the cleaned DataFrame, with a fitted-encoders
mechanism so that validation, holdout, and inference data are transformed identically to
the training data (no leakage from future splits).

---

## Files Created

| File | Purpose |
|---|---|
| `src/feature_engineering.py` | Module 2 — `build_features()`, `save_encoders()`, `load_encoders()` |
| `models/encoders.joblib` | Serialised encoder state (medians, category lists, feature names) |
| `tests/test_feature_engineering.py` | 11 pytest tests covering all Phase 8 feature-engineering checks |

---

## Feature Matrix — 17 columns

| # | Feature | Source | Encoding |
|---|---|---|---|
| 1 | `rank_diff` | `Rank_1 − Rank_2` | numeric diff |
| 2 | `pts_diff` | `Pts_1 − Pts_2` (NaN imputed with training median) | numeric diff |
| 3 | `Best of` | raw column | numeric (3 or 5) |
| 4 | `round_ordinal` | `Round` | ordinal 1–7 |
| 5 | `court_outdoor` | `Court` | binary (Outdoor=1) |
| 6–9 | `surface_carpet/clay/grass/hard` | `Surface` | one-hot (4) |
| 10–17 | `series_atp250/atp500/grand_slam/international/international_gold/masters/masters_1000/masters_cup` | `Series` | one-hot (8) |

---

## Design Decisions

### Round ordinal mapping

The `Round` column uses non-standard names in this dataset. The mapping chosen:

| Raw value | Ordinal |
|---|---|
| `1st Round` | 1 |
| `2nd Round` | 2 |
| `Round Robin` | 2 (group stage — equivalent prestige) |
| `3rd Round` | 3 |
| `4th Round` | 4 |
| `Quarterfinals` | 5 |
| `Semifinals` | 6 |
| `The Final` | 7 |

Any unseen value defaults to `1` (most conservative / earliest round).

### Encoder pattern (training vs. inference)

`build_features()` returns a fourth value — `encoders` — containing:
- `pts1_median`, `pts2_median` — derived from training data only
- `surface_categories`, `series_categories` — sorted lists from training data
- `feature_names` — ordered column list

When transforming val/holdout/inference, the caller passes `encoders=` so medians
and column ordering are fixed. This prevents any leakage from future data into
imputation values, and guarantees identical column layout for all splits.

### One-hot vs. OrdinalEncoder

Scikit-learn encoders were intentionally **not** used here. Plain pandas boolean
comparisons produce identical results with no fitted-state dependencies, making
the encoding logic easy to inspect, test, and reproduce without joblib for the
category lists themselves. Only medians and the sorted category lists are persisted.

---

## Smoke-Test Results

```
Train   — X shape: (48351, 17)
Val     — X shape: (10361, 17)
Holdout — X shape: (10362, 17)
Encoders saved to models/encoders.joblib
  Train NaN count: 0
  Val NaN count: 0
  Holdout NaN count: 0
```

---

## Test Results — All Passed ✅

11 pytest tests in `tests/test_feature_engineering.py`:

| Test | Check |
|---|---|
| `test_rank_diff_values` | `rank_diff == Rank_1 − Rank_2` exactly |
| `test_no_player_name_columns` | Forbidden columns absent from X and feature_names |
| `test_output_shape_train` | Row count matches input; column count matches feature_names |
| `test_val_holdout_shape_matches_train` | Val/holdout have same shape and column names as train |
| `test_pts_diff_uses_training_medians` | Stored `pts1_median` equals training-set median |
| `test_no_nan_in_train` | Zero NaN in train X |
| `test_no_nan_in_val` | Zero NaN in val X |
| `test_no_nan_in_holdout` | Zero NaN in holdout X |
| `test_court_outdoor_binary` | `court_outdoor` ∈ {0, 1} |
| `test_round_ordinal_range` | `round_ordinal` within known min/max |
| `test_encoder_round_trip` | `save_encoders` / `load_encoders` preserves all keys and values |

Full suite (phases 2 + 3): **17 passed in 3.42s**

---

## Deviations from Plan

None. All steps completed exactly as specified in `IMPLEMENTATION_PLAN.md`.

---

## Next Phase

**Phase 4 — Module 3: Model Building** (`src/model.py`)
