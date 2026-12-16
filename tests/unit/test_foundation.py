"""Phase 1 verification tests: schemas, binary validation, datasets, adapter, cache, and API contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import RidgeClassifier

from autopsy_core.adapters import DemoTrainer, ModelAdapter
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets import (
    list_builtin_datasets,
    load_builtin_dataset,
    validate_binary_dataset,
)
from autopsy_core.exceptions import SchemaValidationError, UnsupportedTaskError
from autopsy_core.schemas import ModelFamily, TaskType
from backend.main import create_app


def test_builtin_registry_lists_expected_datasets() -> None:
    ids = {d.dataset_id for d in list_builtin_datasets()}
    assert {"breast_cancer", "adult_income", "taiwan_credit", "synthetic_clean"} <= ids


def test_breast_cancer_loads_deterministically() -> None:
    ds1 = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)
    ds2 = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)

    assert ds1.metadata.task_type == TaskType.BINARY_CLASSIFICATION
    assert ds1.metadata.n_train + ds1.metadata.n_test == 569
    assert ds1.metadata.n_features == 30
    assert ds1.metadata.positive_label == "malignant"
    assert set(ds1.y_train.unique()) == {0, 1}
    assert ds1.metadata.train_sha256 == ds2.metadata.train_sha256
    assert ds1.metadata.test_sha256 == ds2.metadata.test_sha256


def test_multiclass_target_raises_unsupported_task_error() -> None:
    df = pd.DataFrame({"x1": [1, 2, 3, 4, 5, 6], "y": [0, 1, 2, 0, 1, 2]})
    with pytest.raises(UnsupportedTaskError, match="multiclass"):
        validate_binary_dataset(df.iloc[:3], df.iloc[3:], target_col="y")


def test_regression_target_raises_unsupported_task_error() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.normal(size=30), "y": rng.normal(size=30)})
    with pytest.raises(UnsupportedTaskError, match="regression"):
        validate_binary_dataset(df.iloc[:20], df.iloc[20:], target_col="y")


def test_schema_validation_catches_column_mismatch_and_nan_target() -> None:
    df_train = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8], "y": [0, 1, 0, 1]})
    df_test_bad = pd.DataFrame({"a": [1, 2], "c": [5, 6], "y": [0, 1]})
    with pytest.raises(SchemaValidationError, match="mismatch"):
        validate_binary_dataset(df_train, df_test_bad, target_col="y")

    df_nan = pd.DataFrame({"a": [1, 2, 3, 4], "y": [0, 1, np.nan, 1]})
    with pytest.raises(SchemaValidationError, match="missing"):
        validate_binary_dataset(df_nan.iloc[:2], df_nan.iloc[2:], target_col="y")


@pytest.mark.parametrize(
    ("model_type", "expected_family"),
    [
        ("logistic_regression", ModelFamily.LINEAR),
        ("random_forest", ModelFamily.TREE),
        ("hist_gradient_boosting", ModelFamily.TREE),
        ("mlp_classifier", ModelFamily.NEURAL),
    ],
)
def test_demo_trainer_and_model_adapter_all_families(
    model_type: str,
    expected_family: ModelFamily,
) -> None:
    ds = load_builtin_dataset("synthetic_clean", test_size=0.25, random_state=42)
    adapter = DemoTrainer.train(ds, model_type=model_type, random_state=42)
    meta = adapter.extract_metadata()

    assert meta.model_family == expected_family
    assert meta.is_pipeline is True
    assert meta.supports_predict_proba is True

    proba = adapter.predict_proba_pos(ds.X_test)
    assert proba is not None
    assert proba.shape == (len(ds.X_test),)
    assert np.all((proba >= 0.0) & (proba <= 1.0))

    cache = PredictionCache.build(adapter, ds, decision_threshold=0.5)
    assert np.array_equal(cache.test_is_error, cache.test_fp_mask | cache.test_fn_mask)
    assert (cache.test_fp_mask & cache.test_fn_mask).sum() == 0


def test_adapter_handles_model_without_predict_proba() -> None:
    ds = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)
    clf = RidgeClassifier(random_state=42).fit(ds.X_train, ds.y_train)
    adapter = ModelAdapter(clf, feature_names=ds.metadata.feature_names)

    assert adapter.supports_predict_proba is False
    assert adapter.predict_proba_pos(ds.X_test) is None

    cache = PredictionCache.build(adapter, ds)
    assert cache.y_test_proba is None
    assert cache.y_test_pred.shape == (len(ds.X_test),)


def test_fastapi_contract_endpoints() -> None:
    client = TestClient(create_app())

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["supported_tasks"] == ["binary_classification"]

    datasets = client.get("/api/datasets")
    assert datasets.status_code == 200
    assert any(d["dataset_id"] == "breast_cancer" for d in datasets.json())

    models = client.get("/api/models")
    assert models.status_code == 200
    assert any(m["model_type"] == "random_forest" for m in models.json())

    run_resp = client.post(
        "/api/runs",
        json={"dataset_id": "synthetic_clean", "model_type": "logistic_regression"},
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["dataset"]["dataset_id"] == "synthetic_clean"
    assert body["model"]["model_family"] == "linear"
    assert body["sections"]["prediction_summary"]["n_test"] == 300

    bad_task = client.post(
        "/api/runs",
        json={"dataset_id": "breast_cancer", "task_type": "regression"},
    )
    assert bad_task.status_code == 400
    assert "binary_classification" in bad_task.json()["detail"]
