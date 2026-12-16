"""Phase 3 integration tests: full M1–M7 pipeline + non-blocking FastAPI endpoints."""

from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from autopsy_core.pipeline import run_autopsy
from autopsy_core.schemas import RunConfig
from backend.main import create_app


def test_phase3_full_pipeline_sections_and_determinism() -> None:
    cfg = RunConfig(
        dataset_id="breast_cancer",
        model_type="random_forest",
        random_state=42,
        n_bootstrap=60,
        shap_max_background=40,
        shap_max_eval_rows=60,
    )
    r1 = run_autopsy(cfg, run_id="p3repro")
    r2 = run_autopsy(cfg, run_id="p3repro")

    expected_sections = {
        "prediction_summary",
        "dataset_health",
        "model_inspection",
        "performance",
        "feature_importance",
        "local_investigator",
        "fairness",
        "reliability",
    }
    assert expected_sections <= set(r1.sections.keys())
    assert r1.sections["feature_importance"]["shap_global"]["explainer_type"] == "TreeSHAP"
    assert r1.sections["local_investigator"]["mode"] == "on_demand"
    assert r1.sections["fairness"]["status"] == "no_sensitive_features"
    assert r1.sections["reliability"]["calibration"]["available"] is True

    d1 = r1.model_dump()
    d2 = r2.model_dump()
    for d in (d1, d2):
        d["metadata"].pop("created_at_utc")
        d["model"].pop("training_time_sec")
        d["sections"]["model_inspection"]["model_card"].pop("training_time_sec")
    assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)


def test_fastapi_async_run_and_on_demand_explain_row() -> None:
    client = TestClient(create_app())

    # 1. Submit non-blocking async run
    resp = client.post(
        "/api/runs/async",
        json={
            "dataset_id": "synthetic_clean",
            "model_type": "random_forest",
            "n_bootstrap": 50,
            "shap_max_background": 30,
            "shap_max_eval_rows": 50,
            "lime_num_samples": 250,
            "lime_n_seeds": 3,
        },
    )
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]

    # Poll until completed (with generous ceiling)
    status = "queued"
    for _ in range(120):
        st_resp = client.get(f"/api/runs/{run_id}/status")
        assert st_resp.status_code == 200
        status = st_resp.json()["status"]
        if status in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert status == "completed"

    # Fetch full result
    res_resp = client.get(f"/api/runs/{run_id}")
    assert res_resp.status_code == 200
    body = res_resp.json()
    assert "feature_importance" in body["sections"]
    assert "fairness" in body["sections"]
    assert "reliability" in body["sections"]

    # 2. On-demand M5 Local Investigator endpoint
    exp_resp = client.post(
        f"/api/runs/{run_id}/explain-row",
        json={"row_index": 0, "top_k": 5},
    )
    assert exp_resp.status_code == 200
    exp_body = exp_resp.json()
    assert exp_body["explanation"]["shap_waterfall"]["available"] is True
    assert exp_body["explanation"]["lime_explanation"]["available"] is True
    assert exp_body["explanation"]["trust_indicator"]["trust_level"] in ("high", "medium", "low")
    assert "NOT proof" in exp_body["explanation"]["trust_indicator"]["disclaimer"]
