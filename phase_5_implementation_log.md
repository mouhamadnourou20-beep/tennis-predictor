# Phase 5 Implementation Log — Module 4: Model Interpretation

**Date:** 2026-11-10  
**Status:** ✅ Complete

---

## Objective

Understand which features drive predictions by computing and comparing two complementary
importance measures: built-in (impurity-based) importances and permutation importances on
the held-out validation set.

---

## Files Created

| File | Purpose |
|---|---|
| `src/interpretation.py` | Module 4 — `get_importances()`, `plot_importances()` |
| `data/processed/feature_importance.png` | Side-by-side bar chart of both importance types |
| `tests/test_interpretation.py` | 7 pytest tests |

---

## Steps Executed

### 1. `get_importances()` Implementation

- Reads `model.feature_importances_` directly for built-in importances.
- Calls `sklearn.inspection.permutation_importance` with `n_repeats=10, scoring="accuracy"` on the validation set.
- Returns a `pd.DataFrame` with columns `feature`, `builtin_importance`, `perm_importance`, `perm_std`, sorted descending by `perm_importance`.

### 2. `plot_importances()` Implementation

- Prints two sorted tables to stdout: built-in (fastest to high-cardinality bias) and permutation (actual accuracy impact).
- Saves a 14×N-inch side-by-side horizontal bar chart to `data/processed/feature_importance.png`.
- Uses `matplotlib.use("Agg")` — safe in headless/server environments (no display required).
- `save_path=None` disables file output for testing / programmatic use.

---

## Feature Importance Results

### Built-in (Impurity Reduction) — sorted descending

| Feature | Importance |
|---|---|
| `rank_diff` | **0.5267** |
| `pts_diff` | **0.3919** |
| `round_ordinal` | 0.0314 |
| `Best of` | 0.0065 |
| `series_grand_slam` | 0.0054 |
| `surface_hard` | 0.0042 |
| … (remaining 11 features) | < 0.005 each |

### Permutation (Validation Set) — sorted descending

| Feature | Mean Δ Accuracy | Std |
|---|---|---|
| `rank_diff` | **+0.0741** | 0.0029 |
| `pts_diff` | **+0.0159** | 0.0033 |
| `court_outdoor` | +0.0001 | 0.0003 |
| `surface_grass` | +0.0001 | 0.0007 |
| All other 13 features | ≈ 0.0000 or slightly negative | — |

### Key Insight

Both methods agree: **`rank_diff` and `pts_diff` are the only features with meaningful
predictive power.** The categorical context features (surface, series, court, round, format)
contribute negligibly. This makes sense — ATP rankings already encode player quality on
different surfaces and conditions implicitly. The permutation negatives for surface/series
features reflect sampling noise, not genuine information.

---

## Test Results — All Passed ✅

7 pytest tests in `tests/test_interpretation.py`:

| Test | Check |
|---|---|
| `test_importance_df_schema` | Correct columns; row count equals number of features |
| `test_builtin_importances_sum_to_one` | Sum of built-in importances ≈ 1.0 (±1e-4) |
| `test_all_features_present` | All 17 feature names appear in output |
| `test_rank_diff_is_top_feature` | `rank_diff` is top-ranked by permutation importance |
| `test_plot_saves_png` | PNG file created and non-empty when `save_path` given |
| `test_plot_no_save` | No exception when `save_path=None` |
| `test_perm_std_non_negative` | All `perm_std` values ≥ 0 |

Full suite (phases 2–5): **31 passed in 53.04s**

---

## Deviations from Plan

None. All steps completed exactly as specified in `IMPLEMENTATION_PLAN.md`.

---

## Next Phase

**Phase 6 — Module 5: Live Prediction Challenge** (`src/predict.py`)
