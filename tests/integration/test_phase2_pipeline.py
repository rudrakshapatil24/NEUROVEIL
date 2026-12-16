"""Phase 2 integration & reproducibility tests on real datasets and FastAPI endpoint."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from autopsy_core.pipeline import run_autopsy
from autopsy_core.schemas import RunConfig
from backend.main import create_app


@pytest.mark.parametrize("dataset_id", ["breast_cancer", "synthetic_clean"])
def test_pipeline_end_to_end_and_deterministic_reproducibility(dataset_id: str) -> None:
    cfg = RunConfig(
        dataset_id=dataset_id,
        model_type="random_forest",
        random_state=42,
        n_bootstrap=80,
    )
    r1 = run_autopsy(cfg, run_id="repro001")
    r2 = run_autopsy(cfg, run_id="repro001")

    assert {"dataset_health", "model_inspection", "performance", "prediction_summary"} <= set(
        r1.sections.keys()
    )
    assert r1.metadata.train_sha256 == r2.metadata.train_sha256
    assert r1.metadata.test_sha256 == r2.metadata.test_sha256

    # Verify byte-identical serialization (ignoring wall-clock timestamp & training_time_sec)
    d1 = r1.model_dump()
    d2 = r2.model_dump()
    d1["metadata"].pop("created_at_utc")
    d2["metadata"].pop("created_at_utc")
    d1["model"].pop("training_time_sec")
    d2["model"].pop("training_time_sec")
    d1["sections"]["model_inspection"]["model_card"].pop("training_time_sec")
    d2["sections"]["model_inspection"]["model_card"].pop("training_time_sec")

    assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)


def test_fastapi_runs_endpoint_returns_m1_m2_m3_sections() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/api/runs",
        json={
            "dataset_id": "breast_cancer",
            "model_type": "logistic_regression",
            "n_bootstrap": 60,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert "dataset_health" in body["sections"]
    assert "model_inspection" in body["sections"]
    assert "performance" in body["sections"]
    assert body["sections"]["performance"]["test_metrics"]["roc_auc"] > 0.95
    assert body["sections"]["dataset_health"]["summary"]["n_features"] == 30
    assert body["sections"]["model_inspection"]["baselines"]["majority_class"]["metrics"]["accuracy"] is not None
