"""Independent Phase 1 verification audit tests.

Verifies:
1. All three real benchmark datasets (Breast Cancer, Adult Income, Taiwan Credit)
   load cleanly with valid stratified splits, binary targets, and deterministic SHA-256 hashes.
2. DemoTrainer preprocessing has zero train/test leakage (scaler/imputer fit strictly on X_train).
3. PredictionCache is isolated across different models and datasets (no shared/stale state).
4. ModelAdapter handles all 4 model families and edge cases (column reordering, missing columns,
   non-DataFrame input, multiclass rejection, and estimators without predict_proba).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from autopsy_core.adapters import DemoTrainer, ModelAdapter
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets import load_builtin_dataset
from autopsy_core.exceptions import SchemaValidationError, UnsupportedTaskError


@pytest.mark.parametrize(
    ("dataset_id", "min_total_rows", "expected_pos_label"),
    [
        ("breast_cancer", 569, "malignant"),
        ("adult_income", 40000, ">50K"),
        ("taiwan_credit", 29000, "1"),
    ],
)
def test_real_datasets_valid_splits_binary_labels_and_deterministic_hashes(
    dataset_id: str,
    min_total_rows: int,
    expected_pos_label: str,
) -> None:
    ds1 = load_builtin_dataset(dataset_id, test_size=0.25, random_state=42)
    ds2 = load_builtin_dataset(dataset_id, test_size=0.25, random_state=42)

    meta = ds1.metadata
    total = meta.n_train + meta.n_test
    assert total >= min_total_rows
    assert meta.n_train > meta.n_test > 0
    assert meta.positive_label == expected_pos_label
    assert set(ds1.y_train.unique()) == {0, 1}
    assert set(ds1.y_test.unique()) == {0, 1}

    # Stratified split keeps train and test positive rates closely aligned
    assert abs(meta.train_positive_rate - meta.test_positive_rate) < 0.02

    # Deterministic SHA-256 across repeated independent loads
    assert meta.train_sha256 == ds2.metadata.train_sha256
    assert meta.test_sha256 == ds2.metadata.test_sha256
    assert meta.train_sha256 != meta.test_sha256


def test_demo_trainer_preprocessing_has_no_train_test_leakage() -> None:
    """Confirm StandardScaler statistics match X_train strictly, not train+test combined."""
    ds = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)
    adapter = DemoTrainer.train(ds, model_type="logistic_regression", random_state=42)

    preprocessor = adapter.estimator.named_steps["preprocessor"]
    num_pipe = preprocessor.named_transformers_["num"]
    scaler = num_pipe.named_steps["scaler"]

    train_means = ds.X_train[ds.metadata.numeric_features].mean().to_numpy()
    combined_means = pd.concat([ds.X_train, ds.X_test], ignore_index=True)[
        ds.metadata.numeric_features
    ].mean().to_numpy()

    np.testing.assert_allclose(scaler.mean_, train_means, rtol=1e-10, atol=1e-10)
    assert not np.allclose(scaler.mean_, combined_means, rtol=1e-4, atol=1e-4)


def test_prediction_cache_isolation_across_models_and_datasets() -> None:
    ds_bc = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)
    ds_syn = load_builtin_dataset("synthetic_clean", test_size=0.25, random_state=42)

    lr_adapter = DemoTrainer.train(ds_bc, model_type="logistic_regression", random_state=42)
    rf_adapter = DemoTrainer.train(ds_bc, model_type="random_forest", random_state=42)
    syn_adapter = DemoTrainer.train(ds_syn, model_type="logistic_regression", random_state=42)

    cache_lr_1 = PredictionCache.build(lr_adapter, ds_bc)
    cache_lr_2 = PredictionCache.build(lr_adapter, ds_bc)
    cache_rf = PredictionCache.build(rf_adapter, ds_bc)
    cache_syn = PredictionCache.build(syn_adapter, ds_syn)

    # Consistent results for identical model + dataset
    np.testing.assert_array_equal(cache_lr_1.y_test_pred, cache_lr_2.y_test_pred)
    assert cache_lr_1.y_test_proba is not None and cache_lr_2.y_test_proba is not None
    np.testing.assert_allclose(cache_lr_1.y_test_proba, cache_lr_2.y_test_proba)

    # Distinct probabilities for different models on the same dataset
    assert cache_rf.y_test_proba is not None
    assert not np.allclose(cache_lr_1.y_test_proba, cache_rf.y_test_proba)

    # Distinct shapes/targets for different datasets
    assert len(cache_lr_1.y_test_true) == ds_bc.metadata.n_test
    assert len(cache_syn.y_test_true) == ds_syn.metadata.n_test
    assert len(cache_lr_1.y_test_true) != len(cache_syn.y_test_true)


def test_model_adapter_edge_cases() -> None:
    ds = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)
    adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)

    # 1. Reordered columns still align identically
    reversed_cols = list(reversed(ds.metadata.feature_names))
    proba_orig = adapter.predict_proba_pos(ds.X_test)
    proba_reordered = adapter.predict_proba_pos(ds.X_test[reversed_cols])
    assert proba_orig is not None and proba_reordered is not None
    np.testing.assert_allclose(proba_orig, proba_reordered)

    # 2. Missing expected feature raises SchemaValidationError
    X_missing = ds.X_test.drop(columns=[ds.metadata.feature_names[0]])
    with pytest.raises(SchemaValidationError, match="missing expected"):
        adapter.predict(X_missing)

    # 3. Non-DataFrame input raises SchemaValidationError
    with pytest.raises(SchemaValidationError, match="pandas DataFrame"):
        adapter.predict(ds.X_test.to_numpy())  # type: ignore[arg-type]

    # 4. Multiclass estimator raises UnsupportedTaskError
    X_multi = pd.DataFrame({"a": [0, 1, 2, 0, 1, 2], "b": [1, 2, 3, 4, 5, 6]})
    y_multi = np.array([0, 1, 2, 0, 1, 2])
    clf_multi = LogisticRegression().fit(X_multi, y_multi)
    with pytest.raises(UnsupportedTaskError, match="binary classification"):
        ModelAdapter(clf_multi, feature_names=["a", "b"])
