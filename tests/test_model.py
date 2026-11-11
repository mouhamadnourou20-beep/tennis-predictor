"""
Phase 8 tests for Module 3 — Model Building.

Covers the three checks specified in IMPLEMENTATION_PLAN.md:
  1. Model file is saved after training.
  2. Validation accuracy is above the minimum threshold (> 0.55).
  3. predict_proba output sums to 1.0 per row.

Plus additional correctness checks:
  4. Model artifact is a RandomForestClassifier with the correct hyperparameters.
  5. evaluate_model returns a dict with the expected keys and valid value ranges.
  6. load_model re-loads a functional model (predict works after load).
  7. Predictions are binary (0 or 1).
"""

from pathlib import Path
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.data_prep import load_data, split_data
from src.model import (
    train_model,
    evaluate_model,
    save_model,
    load_model,
    RF_PARAMS,
    MODEL_PATH,
)

CSV_PATH = Path(__file__).parent.parent / "atp_tennis.csv"

# ── Shared fixtures (module-scoped to avoid re-training) ─────────────────────

@pytest.fixture(scope="module")
def datasets():
    df = load_data(CSV_PATH)
    train, val, _ = split_data(df, save=False)
    return train, val


@pytest.fixture(scope="module")
def trained(datasets):
    train, _ = datasets
    model, encoders = train_model(train)
    return model, encoders


@pytest.fixture(scope="module")
def metrics(trained, datasets):
    model, encoders = trained
    _, val = datasets
    return evaluate_model(model, val, encoders)


# ── 1. Model file is saved after training ────────────────────────────────────

def test_model_file_saved(tmp_path, trained):
    model, _ = trained
    dest = tmp_path / "test_rf.joblib"
    save_model(model, dest)
    assert dest.exists(), "Model file must exist after save_model()."
    assert dest.stat().st_size > 0, "Saved model file must not be empty."


# ── 2. Validation accuracy > 0.55 ────────────────────────────────────────────

def test_validation_accuracy_above_threshold(metrics):
    acc = metrics["accuracy"]
    assert acc > 0.55, (
        f"Validation accuracy {acc:.4f} is below the minimum threshold of 0.55."
    )


# ── 3. predict_proba sums to 1.0 per row ─────────────────────────────────────

def test_predict_proba_sums_to_one(trained, datasets):
    model, encoders = trained
    _, val = datasets
    from src.feature_engineering import build_features
    X_val, _, _, _ = build_features(val, encoders=encoders)
    proba = model.predict_proba(X_val)
    row_sums = proba.sum(axis=1)
    np.testing.assert_allclose(
        row_sums, np.ones(len(row_sums)), atol=1e-6,
        err_msg="Each row of predict_proba must sum to 1.0."
    )


# ── 4. Correct model type and hyperparameters ─────────────────────────────────

def test_model_type_and_hyperparams(trained):
    model, _ = trained
    assert isinstance(model, RandomForestClassifier), (
        "Trained model must be a RandomForestClassifier."
    )
    assert model.n_estimators == RF_PARAMS["n_estimators"]
    assert model.max_depth    == RF_PARAMS["max_depth"]
    assert model.random_state == RF_PARAMS["random_state"]


# ── 5. evaluate_model returns expected keys and valid ranges ──────────────────

def test_evaluate_model_keys_and_ranges(metrics):
    assert "accuracy" in metrics
    assert "roc_auc"  in metrics
    assert "report"   in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0, "Accuracy must be in [0, 1]."
    assert 0.0 <= metrics["roc_auc"]  <= 1.0, "ROC-AUC must be in [0, 1]."
    assert isinstance(metrics["report"], str) and len(metrics["report"]) > 0


# ── 6. load_model restores a functional model ─────────────────────────────────

def test_load_model_functional(tmp_path, trained, datasets):
    model, encoders = trained
    _, val = datasets
    path = tmp_path / "roundtrip.joblib"
    save_model(model, path)
    loaded = load_model(path)

    from src.feature_engineering import build_features
    X_val, _, _, _ = build_features(val, encoders=encoders)
    preds_original = model.predict(X_val)
    preds_loaded   = loaded.predict(X_val)
    np.testing.assert_array_equal(
        preds_original, preds_loaded,
        err_msg="Loaded model must produce identical predictions to the original."
    )


# ── 7. Predictions are binary (0 or 1) ───────────────────────────────────────

def test_predictions_binary(trained, datasets):
    model, encoders = trained
    _, val = datasets
    from src.feature_engineering import build_features
    X_val, _, _, _ = build_features(val, encoders=encoders)
    preds = model.predict(X_val)
    unique = set(preds)
    assert unique <= {0, 1}, f"Predictions must be 0 or 1 only; found {unique}."
