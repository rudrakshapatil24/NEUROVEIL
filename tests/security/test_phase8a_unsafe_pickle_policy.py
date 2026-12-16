"""Phase 8A security tests: server-side ALLOW_UNSAFE_PICKLE enforcement."""

from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import skops.io as skops_io
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from backend.main import _parse_bool_env, create_app


def _fitted_lr() -> LogisticRegression:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x1": rng.normal(0, 1, 50), "x2": rng.normal(0, 1, 50)})
    y = (X["x1"] > 0).astype(int)
    return LogisticRegression(random_state=42).fit(X, y)


def _custom_fn(arr: np.ndarray) -> np.ndarray:
    return arr * 2.0


def test_default_server_config_blocks_joblib_and_pkl_even_with_client_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ALLOW_UNSAFE_PICKLE", raising=False)
    monkeypatch.delenv("DEMO_MODE", raising=False)

    # Verify load_model_securely is NOT invoked for blocked pickle/joblib uploads
    def _must_not_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("load_model_securely must not be called when ALLOW_UNSAFE_PICKLE=false")

    monkeypatch.setattr("backend.main.load_model_securely", _must_not_run)

    client = TestClient(create_app())
    health = client.get("/api/health").json()
    assert health["demo_mode"] is False
    assert health["allow_unsafe_pickle"] is False

    for fname in ("model.joblib", "model.pkl"):
        # Even when client explicitly sends allow_unsafe_pickle=true, server must block with 403
        resp = client.post(
            "/api/uploads/model",
            files={"file": (fname, b"dummy-bytes-never-deserialized", "application/octet-stream")},
            data={"allow_unsafe_pickle": "true"},
        )
        assert resp.status_code == 403
        assert "ALLOW_UNSAFE_PICKLE=false" in resp.json()["detail"]


def test_invalid_env_values_fail_closed_to_false(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad_val in ("maybe", "enabled", "2", "true_ish", "on"):
        monkeypatch.setenv("ALLOW_UNSAFE_PICKLE", bad_val)
        assert _parse_bool_env("ALLOW_UNSAFE_PICKLE", default=False) is False

        client = TestClient(create_app())
        assert client.get("/api/health").json()["allow_unsafe_pickle"] is False

        resp = client.post(
            "/api/uploads/model",
            files={"file": ("m.joblib", b"dummy", "application/octet-stream")},
            data={"allow_unsafe_pickle": "true"},
        )
        assert resp.status_code == 403


def test_server_allow_unsafe_pickle_true_preserves_explicit_opt_in_workflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ALLOW_UNSAFE_PICKLE", "true")
    monkeypatch.setenv("DEMO_MODE", "false")

    clf = _fitted_lr()
    jl_path = tmp_path / "lr.joblib"
    pkl_path = tmp_path / "lr.pkl"
    joblib.dump(clf, jl_path)
    with pkl_path.open("wb") as fh:
        pickle.dump(clf, fh)

    client = TestClient(create_app())
    assert client.get("/api/health").json()["allow_unsafe_pickle"] is True

    # Still blocked when client does NOT explicitly opt in
    r_no_ack = client.post(
        "/api/uploads/model",
        files={"file": ("lr.joblib", jl_path.read_bytes(), "application/octet-stream")},
        data={"allow_unsafe_pickle": "false"},
    )
    assert r_no_ack.status_code == 403

    # Allowed when BOTH server policy AND explicit client opt-in are true, with non-sandbox warning
    for fname, raw in (("lr.joblib", jl_path.read_bytes()), ("lr.pkl", pkl_path.read_bytes())):
        r_ok = client.post(
            "/api/uploads/model",
            files={"file": (fname, raw, "application/octet-stream")},
            data={"allow_unsafe_pickle": "true"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["security_status"] == "unsafe_pickle_opt_in"
        assert any("NOT an OS-level security sandbox" in w for w in body["warnings"])
        client.delete(f"/api/uploads/{body['model_upload_id']}")


def test_demo_mode_blocks_uploads_even_if_allow_unsafe_pickle_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("ALLOW_UNSAFE_PICKLE", "true")

    client = TestClient(create_app())
    health = client.get("/api/health").json()
    assert health["demo_mode"] is True
    assert health["allow_unsafe_pickle"] is False

    resp = client.post(
        "/api/uploads/model",
        files={"file": ("m.joblib", b"dummy", "application/octet-stream")},
        data={"allow_unsafe_pickle": "true"},
    )
    assert resp.status_code == 403
    assert "DEMO_MODE" in resp.json()["detail"]


def test_skops_loading_and_strict_allowlist_unchanged_when_unsafe_pickle_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ALLOW_UNSAFE_PICKLE", "false")
    monkeypatch.setenv("DEMO_MODE", "false")

    clf = _fitted_lr()
    good_path = tmp_path / "good.skops"
    skops_io.dump(clf, good_path)

    rng = np.random.default_rng(1)
    X = pd.DataFrame({"x1": rng.normal(0, 1, 40), "x2": rng.normal(0, 1, 40)})
    y = (X["x1"] > 0).astype(int)
    bad_pipe = Pipeline([("fn", FunctionTransformer(_custom_fn)), ("clf", LogisticRegression())]).fit(X, y)
    bad_path = tmp_path / "bad.skops"
    skops_io.dump(bad_pipe, bad_path)

    client = TestClient(create_app())

    r_good = client.post(
        "/api/uploads/model",
        files={"file": ("good.skops", good_path.read_bytes(), "application/octet-stream")},
    )
    assert r_good.status_code == 200
    assert r_good.json()["security_status"] == "verified_skops_allowlist"
    client.delete(f"/api/uploads/{r_good.json()['model_upload_id']}")

    r_bad = client.post(
        "/api/uploads/model",
        files={"file": ("bad.skops", bad_path.read_bytes(), "application/octet-stream")},
    )
    assert r_bad.status_code == 422
    assert "strict allowlist" in r_bad.json()["detail"]
