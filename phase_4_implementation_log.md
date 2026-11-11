# Phase 4 Implementation Log — Module 3: Model Building

**Date:** 2026-11-10  
**Status:** ✅ Complete

---

## Objective

Train a Random Forest classifier on the engineered feature matrix, evaluate it on the
validation set, and persist both the model artifact and the encoder state for use by
all downstream modules.

---

## Files Created

| File | Purpose |
|---|---|
| `src/model.py` | Module 3 — `train_model()`, `evaluate_model()`, `save_model()`, `load_model()` |
| `models/rf_model.joblib` | Serialised `RandomForestClassifier` artifact |
| `tests/test_model.py` | 7 pytest tests covering all Phase 8 model checks |

---

## Steps Executed

### 1. `train_model()` Implementation

- Calls `build_features(train_df)` in training mode (derives encoder state from train).
- Instantiates `RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)` exactly as specified.
- Returns `(model, encoders)` — the encoder dict is propagated to all downstream callers.

### 2. `evaluate_model()` Implementation

- Applies `build_features(val_df, encoders=encoders)` to ensure identical transformation.
- Computes and prints:
  - Accuracy (`accuracy_score`)
  - ROC-AUC (`roc_auc_score`)
  - Full classification report (`classification_report`)
- Returns a `dict` with `accuracy`, `roc_auc`, and `report` for use by the Streamlit UI sidebar (Phase 7).

### 3. Model and Encoder Persistence

- `save_model()` / `load_model()` — joblib round-trip for the classifier.
- `save_encoders()` re-exported from `feature_engineering` for convenience; called in `__main__` to keep both artifacts in sync.

---

## Validation Set Metrics

| Metric | Value |
|---|---|
| **Accuracy** | **0.6258** (62.6%) |
| **ROC-AUC** | **0.6872** (68.7%) |

Classification report (10,361 validation rows):

```
              precision    recall  f1-score   support

     p2_wins       0.63      0.62      0.62      5180
     p1_wins       0.62      0.63      0.63      5181

    accuracy                           0.63     10361
   macro avg       0.63      0.63      0.63     10361
weighted avg       0.63      0.63      0.63     10361
```

The model comfortably exceeds the > 0.55 accuracy threshold.  The balanced
class distribution (5180 vs 5181) confirms the target is well balanced.

---

## Test Results — All Passed ✅

7 pytest tests in `tests/test_model.py`:

| Test | Check |
|---|---|
| `test_model_file_saved` | `save_model()` writes a non-empty file |
| `test_validation_accuracy_above_threshold` | Accuracy > 0.55 |
| `test_predict_proba_sums_to_one` | All rows of `predict_proba` sum to 1.0 (±1e-6) |
| `test_model_type_and_hyperparams` | Instance is RF; n_estimators=100, max_depth=10, random_state=42 |
| `test_evaluate_model_keys_and_ranges` | Dict keys present; accuracy and ROC-AUC ∈ [0, 1] |
| `test_load_model_functional` | Round-tripped model produces identical predictions |
| `test_predictions_binary` | All predictions are in {0, 1} |

Full suite (phases 2 + 3 + 4): **24 passed in 13.57s**

---

## Deviations from Plan

None. Hyperparameters, evaluation metrics, and artifact path all match the plan exactly.

---

## Next Phase

**Phase 5 — Module 4: Model Interpretation** (`src/interpretation.py`)
