"""Phase 4 verification tests: Root-Cause Engine, Autopsy Bench (6 injectors), and Offline M8 Reports."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from autopsy_core.adapters import DemoTrainer
from autopsy_core.bench import (
    FAULT_INJECTORS,
    apply_fault_injector,
    export_bench_results,
    run_autopsy_bench,
)
from autopsy_core.datasets import load_builtin_dataset
from autopsy_core.modules.root_cause import ROOT_CAUSE_DISCLAIMER
from autopsy_core.pipeline import run_autopsy
from autopsy_core.report import export_run_json, render_html_report, save_report_bundle
from autopsy_core.schemas import RunConfig
from backend.main import create_app


@pytest.mark.parametrize("fault_id", sorted(FAULT_INJECTORS.keys()))
def test_all_six_fault_injectors_pass_independent_validation(fault_id: str) -> None:
    ds = load_builtin_dataset("synthetic_clean", test_size=0.25, random_state=42)
    base_adapter = (
        DemoTrainer.train(ds, model_type="random_forest", random_state=42)
        if fault_id == "probability_miscalibration"
        else None
    )
    scenario = apply_fault_injector(
        fault_id=fault_id,
        base_dataset=ds,
        severity=0.85,
        random_state=142,
        base_adapter=base_adapter,
    )
    assert scenario.injector_validated is True, f"{fault_id} failed validation: {scenario.validation_metrics}"
    assert scenario.validation_metrics


def test_root_cause_engine_clean_control_has_no_false_hypotheses() -> None:
    cfg = RunConfig(
        dataset_id="synthetic_clean",
        model_type="random_forest",
        random_state=42,
        n_bootstrap=50,
        shap_max_eval_rows=60,
    )
    res = run_autopsy(cfg)
    rc = res.sections["root_causes"]
    assert rc["disclaimer"] == ROOT_CAUSE_DISCLAIMER
    assert rc["n_hypotheses"] == 0
    assert not any(f.module == "root_cause" for f in res.findings)


def test_root_cause_engine_detects_planted_leakage_shift_and_miscalibration() -> None:
    ds = load_builtin_dataset("synthetic_clean", test_size=0.25, random_state=42)
    cfg = RunConfig(
        dataset_id="synthetic_clean",
        model_type="random_forest",
        random_state=42,
        n_bootstrap=50,
        shap_max_eval_rows=60,
    )

    # 1. Leakage
    leak_sc = apply_fault_injector("noisy_target_leak", ds, severity=0.9, random_state=142)
    leak_res = run_autopsy(cfg, dataset=leak_sc.dataset)
    leak_hyps = leak_res.sections["root_causes"]["hypotheses"]
    assert leak_hyps and leak_hyps[0]["cause_type"] == "target_or_feature_leakage"
    assert leak_hyps[0]["status"] == "candidate_association"
    assert "NOT proof of causation" in leak_hyps[0]["epistemic_note"]

    # 2. Covariate shift
    shift_sc = apply_fault_injector("test_covariate_shift", ds, severity=0.9, random_state=142)
    shift_res = run_autopsy(cfg, dataset=shift_sc.dataset)
    shift_types = [h["cause_type"] for h in shift_res.sections["root_causes"]["hypotheses"]]
    assert "covariate_shift" in shift_types

    # 3. Miscalibration
    base_adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)
    cal_sc = apply_fault_injector(
        "probability_miscalibration", ds, severity=0.9, random_state=142, base_adapter=base_adapter
    )
    cal_res = run_autopsy(cfg, dataset=cal_sc.dataset, adapter=cal_sc.adapter_override)
    cal_types = [h["cause_type"] for h in cal_res.sections["root_causes"]["hypotheses"]]
    assert "local_miscalibration_or_overconfidence" in cal_types


def test_autopsy_bench_end_to_end_and_exports(tmp_path: Path) -> None:
    summary = run_autopsy_bench(
        dataset_id="synthetic_clean",
        model_type="random_forest",
        seeds=(42, 43),
        severity=0.85,
        n_bootstrap=50,
        shap_max_eval_rows=50,
    )
    assert summary.n_clean_controls == 2
    assert summary.n_fault_trials == 12  # 6 injectors x 2 seeds
    assert summary.overall_detector_recall >= 0.80
    assert summary.clean_control_fpr["DATA-007"] == 0.0
    assert summary.clean_control_fpr["DATA-003"] == 0.0
    assert summary.clean_control_fpr["RCE-001"] == 0.0

    paths = export_bench_results(summary, tmp_path)
    assert paths["json"].exists() and paths["csv"].exists() and paths["markdown"].exists()
    parsed = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert parsed["n_fault_trials"] == 12
    assert "Autopsy Bench" in paths["markdown"].read_text(encoding="utf-8")


def test_offline_html_and_json_report_generator_and_api(tmp_path: Path) -> None:
    cfg = RunConfig(
        dataset_id="synthetic_clean",
        model_type="logistic_regression",
        random_state=42,
        n_bootstrap=50,
        shap_max_eval_rows=50,
    )
    res = run_autopsy(cfg, run_id="rep001")

    html_out = render_html_report(res)
    assert "<!DOCTYPE html>" in html_out
    assert "NEUROVEIL" in html_out
    assert "See beyond the predictions." in html_out
    assert "@media print" in html_out
    assert "<svg " in html_out
    assert "No Universal Fairness Score" in html_out
    assert "NOT proof of causation" in html_out
    assert res.metadata.train_sha256[:16] in html_out
    # Guarantee 100% offline: no external http/https script or stylesheet links
    assert not re.search(r"<(script|link)[^>]+https?://", html_out, flags=re.IGNORECASE)

    json_out = export_run_json(res)
    parsed = json.loads(json_out)
    assert parsed["metadata"]["run_id"] == "rep001"
    assert "root_causes" in parsed["sections"]

    bundle = save_report_bundle(res, tmp_path)
    assert bundle["html"].exists() and bundle["json"].exists()

    # Verify FastAPI report & bench endpoints
    client = TestClient(create_app())
    r = client.post(
        "/api/runs",
        json={
            "dataset_id": "synthetic_clean",
            "model_type": "logistic_regression",
            "n_bootstrap": 50,
            "shap_max_eval_rows": 50,
        },
    )
    assert r.status_code == 200
    run_id = r.json()["metadata"]["run_id"]

    rep_html = client.get(f"/api/runs/{run_id}/report.html")
    assert rep_html.status_code == 200
    assert "text/html" in rep_html.headers["content-type"]
    assert "NEUROVEIL" in rep_html.text
    assert "See beyond the predictions." in rep_html.text

    rep_json = client.get(f"/api/runs/{run_id}/report.json")
    assert rep_json.status_code == 200
    assert rep_json.json()["metadata"]["run_id"] == run_id

    inj = client.get("/api/bench/injectors")
    assert inj.status_code == 200
    assert len(inj.json()) == 6


def test_fast_bootstrap_roc_pr_auc_matches_sklearn_oracle_with_ties() -> None:
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    from autopsy_core.modules.performance import _fast_binary_roc_pr_auc

    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0])
    scores = np.array([0.1, 0.9, 0.4, 0.4, 0.8, 0.4, 0.7, 0.2, 0.2, 0.95, 0.6, 0.1])
    roc_fast, pr_fast = _fast_binary_roc_pr_auc(y, scores)
    assert abs(roc_fast - float(roc_auc_score(y, scores))) < 1e-12
    assert abs(pr_fast - float(average_precision_score(y, scores))) < 1e-12


def test_root_cause_detects_train_test_duplicates_and_async_bench_api() -> None:
    import time

    ds = load_builtin_dataset("synthetic_clean", test_size=0.25, random_state=42)
    cfg = RunConfig(
        dataset_id="synthetic_clean",
        model_type="random_forest",
        random_state=42,
        n_bootstrap=50,
        shap_max_eval_rows=50,
    )
    dup_sc = apply_fault_injector("train_test_duplicates", ds, severity=0.85, random_state=142)
    dup_res = run_autopsy(cfg, dataset=dup_sc.dataset)
    dup_hyps = dup_res.sections["root_causes"]["hypotheses"]
    assert dup_hyps and dup_hyps[0]["cause_type"] == "target_or_feature_leakage"

    # Verify async Autopsy Bench API lifecycle (single fast fault + 404 unknown job)
    client = TestClient(create_app())
    assert client.get("/api/bench/nonexistent/status").status_code == 404
    start = client.post(
        "/api/bench/run/async",
        json={
            "dataset_id": "synthetic_clean",
            "model_type": "logistic_regression",
            "seeds": [42],
            "severity": 0.85,
            "fault_ids": ["noisy_target_leak"],
        },
    )
    assert start.status_code == 202
    bench_id = start.json()["bench_id"]
    deadline = time.perf_counter() + 45.0
    status_body = {}
    while time.perf_counter() < deadline:
        st = client.get(f"/api/bench/{bench_id}/status")
        assert st.status_code == 200
        status_body = st.json()
        if status_body["status"] in ("completed", "failed"):
            break
        time.sleep(0.25)
    assert status_body.get("status") == "completed", status_body
    res = client.get(f"/api/bench/{bench_id}")
    assert res.status_code == 200
    assert res.json()["overall_detector_recall"] == 1.0

