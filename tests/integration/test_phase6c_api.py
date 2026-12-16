"""Sub-phase 6C FastAPI integration and security tests for uploads, DEMO_MODE, and Workflows A & B."""

from __future__ import annotations

import io
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import skops.io as skops_io
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from backend.main import create_app


def _make_csv_bytes(n: int = 120, seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    grp = rng.choice(["A", "B"], size=n)
    y = np.where(1.5 * x1 - x2 > 0.0, "pos", "neg")
    df = pd.DataFrame({"x1": x1, "x2": x2, "group": grp, "target": y})
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _poll_run(client: TestClient, run_id: str, timeout_sec: float = 30.0) -> dict:
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        st = client.get(f"/api/runs/{run_id}/status")
        assert st.status_code == 200
        body = st.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.15)
    raise AssertionError(f"Run {run_id} did not finish within {timeout_sec}s")


def _custom_fn(arr: np.ndarray) -> np.ndarray:
    return arr + 1.0


def test_demo_mode_blocks_all_upload_and_custom_endpoints() -> None:
    app = create_app(demo_mode=True)
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert health["demo_mode"] is True

    r_csv = client.post(
        "/api/uploads/csv",
        files={"file": ("data.csv", _make_csv_bytes(), "text/csv")},
        data={"role": "dataset"},
    )
    assert r_csv.status_code == 403

    r_mod = client.post(
        "/api/uploads/model",
        files={"file": ("m.skops", b"fake", "application/octet-stream")},
    )
    assert r_mod.status_code == 403

    r_custom = client.post(
        "/api/runs/custom/async",
        json={"upload_id": "0123456789abcdef", "target_col": "target"},
    )
    assert r_custom.status_code == 403


def test_path_traversal_and_security_rejections_via_api(tmp_path: Path) -> None:
    client = TestClient(create_app(demo_mode=False))

    # Path traversal filename is sanitized and never exposes server temp path
    r = client.post(
        "/api/uploads/csv",
        files={"file": ("../../etc/passwd\\evil.csv", _make_csv_bytes(60), "text/csv")},
        data={"role": "dataset"},
    )
    assert r.status_code == 200
    body = r.json()
    assert ".." not in body["filename"]
    assert "\\" not in body["filename"]
    assert "/" not in body["filename"]
    assert "neuroveil_uploads_" not in str(body)

    # Clean up via DELETE
    d = client.delete(f"/api/uploads/{body['upload_id']}")
    assert d.status_code == 200
    assert d.json()["deleted"] is True

    # .joblib rejected with 403 without opt-in
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"x1": rng.normal(0, 1, 50), "x2": rng.normal(0, 1, 50)})
    y = (X["x1"] > 0).astype(int)
    clf = LogisticRegression(random_state=42).fit(X, y)
    jl_path = tmp_path / "m.joblib"
    joblib.dump(clf, jl_path)

    r_jl = client.post(
        "/api/uploads/model",
        files={"file": ("m.joblib", jl_path.read_bytes(), "application/octet-stream")},
        data={"allow_unsafe_pickle": "false"},
    )
    assert r_jl.status_code == 403

    # .skops with unreviewed FunctionTransformer rejected with 422
    bad_pipe = Pipeline([("fn", FunctionTransformer(_custom_fn)), ("clf", LogisticRegression())]).fit(X, y)
    bad_skops = tmp_path / "bad.skops"
    skops_io.dump(bad_pipe, bad_skops)
    r_bad = client.post(
        "/api/uploads/model",
        files={"file": ("bad.skops", bad_skops.read_bytes(), "application/octet-stream")},
    )
    assert r_bad.status_code == 422
    assert "strict allowlist" in r_bad.json()["detail"]


def test_workflow_a_custom_csv_api_end_to_end() -> None:
    client = TestClient(create_app(demo_mode=False))

    up = client.post(
        "/api/uploads/csv",
        files={"file": ("churn.csv", _make_csv_bytes(120), "text/csv")},
        data={"role": "dataset"},
    )
    assert up.status_code == 200
    prof = up.json()
    assert "target" in prof["candidate_binary_targets"]

    start = client.post(
        "/api/runs/custom/async",
        json={
            "upload_id": prof["upload_id"],
            "target_col": "target",
            "positive_label": "pos",
            "sensitive_features": ["group"],
            "model_type": "logistic_regression",
            "n_bootstrap": 50,
            "shap_max_eval_rows": 50,
            "shap_max_background": 40,
        },
    )
    assert start.status_code == 202
    run_id = start.json()["run_id"]

    final_status = _poll_run(client, run_id)
    assert final_status["status"] == "completed", final_status.get("error")

    res = client.get(f"/api/runs/{run_id}").json()
    assert res["dataset"]["source"] == "custom_csv"
    assert res["dataset"]["has_train_split"] is True

    rep = client.get(f"/api/runs/{run_id}/report.html")
    assert rep.status_code == 200
    assert "NEUROVEIL" in rep.text


def test_workflow_b_byom_api_end_to_end(tmp_path: Path) -> None:
    client = TestClient(create_app(demo_mode=False))

    rng = np.random.default_rng(5)
    X_tr = pd.DataFrame({"x1": rng.normal(0, 1, 100), "x2": rng.normal(0, 1, 100)})
    y_tr = np.where(1.5 * X_tr["x1"] - X_tr["x2"] > 0, "pos", "neg")
    pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(random_state=42))]).fit(X_tr, y_tr)
    model_path = tmp_path / "lr_byom.skops"
    skops_io.dump(pipe, model_path)

    up_m = client.post(
        "/api/uploads/model",
        files={"file": ("lr_byom.skops", model_path.read_bytes(), "application/octet-stream")},
    )
    assert up_m.status_code == 200
    m_prof = up_m.json()
    assert m_prof["security_status"] == "verified_skops_allowlist"
    assert m_prof["expected_features"] == ["x1", "x2"]

    up_csv = client.post(
        "/api/uploads/csv",
        files={"file": ("eval.csv", _make_csv_bytes(80, seed=99), "text/csv")},
        data={"role": "eval"},
    )
    assert up_csv.status_code == 200
    e_prof = up_csv.json()

    compat = client.post(
        "/api/uploads/validate-compatibility",
        json={
            "model_upload_id": m_prof["model_upload_id"],
            "eval_upload_id": e_prof["upload_id"],
            "target_col": "target",
            "positive_label": "pos",
        },
    )
    assert compat.status_code == 200
    assert compat.json()["compatible"] is True
    assert compat.json()["has_train_split"] is False

    start = client.post(
        "/api/runs/byom/async",
        json={
            "model_upload_id": m_prof["model_upload_id"],
            "eval_upload_id": e_prof["upload_id"],
            "target_col": "target",
            "positive_label": "pos",
            "n_bootstrap": 50,
            "shap_max_eval_rows": 50,
            "shap_max_background": 40,
        },
    )
    assert start.status_code == 202
    run_id = start.json()["run_id"]

    final_status = _poll_run(client, run_id)
    assert final_status["status"] == "completed", final_status.get("error")

    res = client.get(f"/api/runs/{run_id}").json()
    assert res["dataset"]["source"] == "byom_eval"
    assert res["dataset"]["has_train_split"] is False
    assert res["model"]["source"] == "byom_skops"

    row_resp = client.post(f"/api/runs/{run_id}/explain-row", json={"row_index": 0, "top_k": 2})
    assert row_resp.status_code == 200
    assert row_resp.json()["explanation"]["trust_indicator"]["training_ood_available"] is False
