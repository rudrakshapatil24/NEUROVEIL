"""Phase 8D security tests: safe error handling and reliable upload cleanup.

Covers:
1. Safe API error responses (no raw paths, tracebacks, or raw ValueError/RuntimeError
   leakage; safe domain validation messages preserved; server-side traceback logging).
2. Background worker failure safety (sanitized polling error, no stuck queued/running
   states, capacity released even if logging fails).
3. Upload temporary-file cleanup (partial write failures, registration failures,
   validation & unexpected profiling/model-load failures, sibling isolation, TTL
   expiration, and cleanup-error non-masking).
"""

from __future__ import annotations

import asyncio
import logging
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from autopsy_core.adapters import LoadedModelArtifact
from autopsy_core.exceptions import AutopsyError, SchemaValidationError
from autopsy_core.schemas import CompatibilityCheckResult
from backend import main as backend_main
from backend.main import GENERIC_INTERNAL_ERROR, GENERIC_JOB_ERROR, create_app
from backend.security import API_CONTENT_SECURITY_POLICY
from backend.upload_store import UploadStore

# ---------------------------------------------------------------------------
# 1. Safe API Error Handling (Requirements 1–6)
# ---------------------------------------------------------------------------


def test_unexpected_api_exception_sanitized_and_logged_with_traceback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(rate_limit_per_min=100)
    secret_path = r"C:\Users\secret_user\private_key.pem"

    def _boom_autopsy(*args: Any, **kwargs: Any) -> Any:
        raise AutopsyError(f"Failed reading {secret_path} with SECRET_TOKEN=xyz987")

    monkeypatch.setattr(backend_main, "run_autopsy_with_artifacts", _boom_autopsy)

    with (
        caplog.at_level(logging.ERROR, logger="neuroveil.api"),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        resp = client.post(
            "/api/runs",
            json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
        )

    assert resp.status_code == 500
    body = resp.json()
    assert body == {"detail": GENERIC_INTERNAL_ERROR}
    assert secret_path not in resp.text
    assert "SECRET_TOKEN" not in resp.text
    assert "Traceback" not in resp.text
    # Server-side log captured the exception with traceback
    assert any(rec.exc_info is not None for rec in caplog.records)


def test_unhandled_runtime_error_uses_global_json_handler_without_leaking_internals(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(rate_limit_per_min=100)

    def _boom_datasets() -> Any:
        raise RuntimeError("/var/internal/db_password=supersecret")

    monkeypatch.setattr(backend_main, "list_builtin_datasets", _boom_datasets)

    with (
        caplog.at_level(logging.ERROR, logger="neuroveil.api"),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        resp = client.get("/api/datasets")

    assert resp.status_code == 500
    assert resp.json() == {"detail": GENERIC_INTERNAL_ERROR}
    assert "supersecret" not in resp.text
    assert "/var/internal" not in resp.text
    assert "Traceback" not in resp.text
    assert any(rec.exc_info is not None for rec in caplog.records)


def test_unexpected_value_error_not_exposed_while_safe_validation_errors_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100)

    # Unexpected ValueError with internal path must NOT be leaked verbatim
    def _boom_bench(**kwargs: Any) -> Any:
        raise ValueError(r"Internal matrix mismatch at C:\internal\bench.py line 99")

    monkeypatch.setattr(backend_main, "run_autopsy_bench", _boom_bench)

    # Recognized safe domain validation error retains its user-facing message
    def _bad_schema(*args: Any, **kwargs: Any) -> Any:
        raise SchemaValidationError("Target column must contain exactly 2 classes.")

    monkeypatch.setattr(backend_main, "run_autopsy_with_artifacts", _bad_schema)

    with TestClient(app) as client:
        r_val = client.post(
            "/api/bench/run",
            json={
                "dataset_id": "breast_cancer",
                "model_type": "logistic_regression",
                "seeds": [42],
            },
        )
        assert r_val.status_code == 400
        assert r_val.json()["detail"] == "Invalid benchmark configuration parameters."
        assert r"C:\internal" not in r_val.text

        r_safe = client.post(
            "/api/runs",
            json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
        )
        assert r_safe.status_code == 400
        assert "Target column must contain exactly 2 classes." in r_safe.json()["detail"]


# ---------------------------------------------------------------------------
# 2. Background Worker Error Safety (Requirements 7–11)
# ---------------------------------------------------------------------------


def test_background_worker_unexpected_error_sanitized_and_releases_capacity(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(rate_limit_per_min=100, max_active_jobs=2, max_pending_jobs=4)

    def _boom_run(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(r"Crash in C:\secret\worker.py: AWS_SECRET=leakme")

    monkeypatch.setattr(backend_main, "run_autopsy_with_artifacts", _boom_run)

    with caplog.at_level(logging.ERROR, logger="neuroveil.api"), TestClient(app) as client:
        r_sub = client.post(
            "/api/runs/async",
            json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
        )
        assert r_sub.status_code == 202
        run_id = r_sub.json()["run_id"]

        # Poll until terminal failed state
        deadline = time.monotonic() + 5.0
        status_body: dict[str, Any] = {}
        while time.monotonic() < deadline:
            status_body = client.get(f"/api/runs/{run_id}/status").json()
            if status_body.get("status") in ("failed", "completed"):
                break
            time.sleep(0.02)

    assert status_body["run_id"] == run_id
    assert status_body["status"] == "failed"
    assert status_body["progress_pct"] == 100
    assert status_body["error"] == GENERIC_JOB_ERROR
    assert "AWS_SECRET" not in status_body["error"]
    assert r"C:\secret" not in status_body["error"]

    # Capacity returned to 0 active / 0 pending
    ctrl = app.state.exec_controller
    deadline = time.monotonic() + 2.0
    while (ctrl.stats()["active"] > 0 or ctrl.stats()["pending"] > 0) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ctrl.stats()["active"] == 0
    assert ctrl.stats()["pending"] == 0
    assert any(rec.exc_info is not None for rec in caplog.records)


def test_background_worker_marks_failed_even_if_logger_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100, max_active_jobs=2, max_pending_jobs=4)

    def _boom_bench(**kwargs: Any) -> Any:
        raise RuntimeError("sensitive internal traceback detail")

    def _broken_logger(*args: Any, **kwargs: Any) -> None:
        raise OSError("log sink full")

    monkeypatch.setattr(backend_main, "run_autopsy_bench", _boom_bench)
    monkeypatch.setattr(backend_main.logger, "exception", _broken_logger)

    with TestClient(app) as client:
        r_sub = client.post(
            "/api/bench/run/async",
            json={
                "dataset_id": "breast_cancer",
                "model_type": "logistic_regression",
                "seeds": [42],
            },
        )
        assert r_sub.status_code == 202
        bench_id = r_sub.json()["bench_id"]

        deadline = time.monotonic() + 5.0
        body: dict[str, Any] = {}
        while time.monotonic() < deadline:
            body = client.get(f"/api/bench/{bench_id}/status").json()
            if body.get("status") in ("failed", "completed"):
                break
            time.sleep(0.02)

    assert body["status"] == "failed"
    assert body["error"] == GENERIC_JOB_ERROR
    assert "sensitive internal" not in body["error"]
    ctrl = app.state.exec_controller
    deadline = time.monotonic() + 2.0
    while ctrl.stats()["active"] > 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ctrl.stats()["active"] == 0


# ---------------------------------------------------------------------------
# 3. Upload Temporary-File Cleanup & Ownership Safety (Requirements 12–18)
# ---------------------------------------------------------------------------


def test_upload_store_cleans_partial_write_and_registration_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = UploadStore(max_items=5, ttl_seconds=60)
    try:
        # Case A: Stream read fails midway after writing first chunk
        class _FailingUpload:
            filename = "partial.csv"

            def __init__(self) -> None:
                self._calls = 0

            async def read(self, size: int = -1) -> bytes:
                self._calls += 1
                if self._calls == 1:
                    return b"a,b,target\n1,2,0\n"
                raise OSError("simulated network disconnect")

            async def close(self) -> None:
                return None

        with pytest.raises(OSError, match="simulated network disconnect"):
            asyncio.run(
                store.save_upload(
                    _FailingUpload(),  # type: ignore[arg-type]
                    kind="csv",
                    role="dataset",
                    allowed_extensions=("csv",),
                    max_bytes=1024 * 1024,
                )
            )
        assert list(store._root.iterdir()) == []
        assert len(store._items) == 0

        # Case B: Registration fails after file is completely written
        good_upload = UploadFile(file=BytesIO(b"a,b,target\n1,2,0\n"), filename="regfail.csv")
        monkeypatch.setattr(
            store,
            "_purge_expired_locked",
            lambda: (_ for _ in ()).throw(RuntimeError("simulated registration crash")),
        )
        with pytest.raises(RuntimeError, match="simulated registration crash"):
            asyncio.run(
                store.save_upload(
                    good_upload,
                    kind="csv",
                    role="dataset",
                    allowed_extensions=("csv",),
                    max_bytes=1024 * 1024,
                )
            )
        assert list(store._root.iterdir()) == []
        assert len(store._items) == 0
    finally:
        store.cleanup_all()


def test_upload_store_cleanup_error_does_not_mask_original_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = UploadStore(max_items=5, ttl_seconds=60)
    try:
        # Force unlink to raise PermissionError during cleanup of an empty file upload
        def _fail_unlink(self: Path, missing_ok: bool = False) -> None:
            raise PermissionError("file locked by antivirus")

        monkeypatch.setattr(Path, "unlink", _fail_unlink)
        empty_upload = UploadFile(file=BytesIO(b""), filename="empty.csv")

        # Original UploadValidationError MUST surface, NOT PermissionError
        with pytest.raises(Exception, match="empty"):
            asyncio.run(
                store.save_upload(
                    empty_upload,
                    kind="csv",
                    role="dataset",
                    allowed_extensions=("csv",),
                    max_bytes=1024,
                )
            )
    finally:
        monkeypatch.undo()
        store.cleanup_all()


def test_upload_store_ttl_expiration_and_sibling_isolation() -> None:
    store = UploadStore(max_items=5, ttl_seconds=1)
    try:
        u1 = UploadFile(file=BytesIO(b"x,y\n1,0\n"), filename="first.csv")
        u2 = UploadFile(file=BytesIO(b"x,y\n2,1\n"), filename="second.csv")
        rec1 = asyncio.run(
            store.save_upload(u1, kind="csv", role="dataset", allowed_extensions=("csv",), max_bytes=1024)
        )
        rec2 = asyncio.run(
            store.save_upload(u2, kind="csv", role="dataset", allowed_extensions=("csv",), max_bytes=1024)
        )
        assert rec1.file_path.exists()
        assert rec2.file_path.exists()

        # Deleting rec1 MUST NOT affect rec2
        assert store.delete(rec1.upload_id) is True
        assert not rec1.file_path.exists()
        assert rec2.file_path.exists()
        assert store.get(rec2.upload_id) is not None

        # Force rec2 expiration and confirm get() purges metadata + file
        rec2.created_monotonic -= 10.0
        assert store.get(rec2.upload_id) is None
        assert not rec2.file_path.exists()
        assert len(store._items) == 0
    finally:
        store.cleanup_all()


def test_api_upload_unexpected_failure_cleans_up_without_affecting_existing_uploads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100, demo_mode=False)
    upload_store: UploadStore = app.state.upload_store
    valid_csv = b"f1,f2,target\n1.0,2.0,0\n2.0,3.0,1\n3.0,4.0,0\n4.0,5.0,1\n"

    with TestClient(app) as client:
        # 1. Successfully register a valid CSV upload first
        r_ok = client.post(
            "/api/uploads/csv",
            files={"file": ("good.csv", valid_csv, "text/csv")},
            data={"role": "dataset"},
        )
        assert r_ok.status_code == 200
        good_id = r_ok.json()["upload_id"]
        good_rec = upload_store.get(good_id)
        assert good_rec is not None and good_rec.file_path.exists()

        # 2. Simulate an unexpected RuntimeError during CSV profiling on a second upload
        monkeypatch.setattr(
            backend_main,
            "profile_csv",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(r"C:\secret\parser_crash")),
        )
        r_fail_csv = client.post(
            "/api/uploads/csv",
            files={"file": ("bad.csv", valid_csv, "text/csv")},
            data={"role": "dataset"},
        )
        assert r_fail_csv.status_code == 500
        assert r_fail_csv.json() == {"detail": GENERIC_INTERNAL_ERROR}
        assert r"C:\secret" not in r_fail_csv.text

        # 3. Simulate an unexpected RuntimeError during model loading
        monkeypatch.setattr(
            backend_main,
            "load_model_securely",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(r"C:\secret\model_crash")),
        )
        r_fail_model = client.post(
            "/api/uploads/model",
            files={"file": ("broken.skops", b"not-a-valid-skops", "application/octet-stream")},
        )
        assert r_fail_model.status_code == 500
        assert r_fail_model.json() == {"detail": GENERIC_INTERNAL_ERROR}
        assert r"C:\secret" not in r_fail_model.text

        # Only the original valid upload remains in metadata and on disk!
        assert list(upload_store._items.keys()) == [good_id]
        assert len(list(upload_store._root.iterdir())) == 1
        assert good_rec.file_path.exists()


# ---------------------------------------------------------------------------
# 4. Corrective-Pass Regression Tests (A–D)
# ---------------------------------------------------------------------------


def test_unhandled_500_response_includes_all_security_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100)
    monkeypatch.setattr(
        backend_main,
        "list_builtin_datasets",
        lambda: (_ for _ in ()).throw(RuntimeError(r"C:\secret\unhandled_boom")),
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/api/datasets")

    assert resp.status_code == 500
    assert resp.json() == {"detail": GENERIC_INTERNAL_ERROR}
    assert r"C:\secret" not in resp.text
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "no-referrer"
    assert resp.headers.get("permissions-policy") == "camera=(), microphone=(), geolocation=()"
    assert resp.headers.get("content-security-policy") == API_CONTENT_SECURITY_POLICY


def test_explain_row_sanitizes_index_error_and_autopsy_error() -> None:
    app = create_app(rate_limit_per_min=100, max_active_jobs=2, max_pending_jobs=4)

    class _FakeArtifacts:
        def __init__(self) -> None:
            self.result: dict[str, Any] = {"run_id": "r-san"}

        def explain_row(self, row_index: int, top_k: int = 5) -> dict[str, Any]:
            if row_index == 1:
                raise IndexError(r"internal numpy index failure at C:\secret\shap.py")
            raise AutopsyError(r"SHAP crash with SECRET_KEY=hidden123")

    app.state.run_store.put_artifacts("r-san", _FakeArtifacts())

    with TestClient(app) as client:
        r_idx = client.post("/api/runs/r-san/explain-row", json={"row_index": 1, "top_k": 5})
        assert r_idx.status_code == 400
        assert r_idx.json()["detail"] == (
            "Requested row_index is out of bounds for this evaluation dataset."
        )
        assert r"C:\secret" not in r_idx.text

        r_aut = client.post("/api/runs/r-san/explain-row", json={"row_index": 2, "top_k": 5})
        assert r_aut.status_code == 500
        assert r_aut.json() == {"detail": GENERIC_INTERNAL_ERROR}
        assert "SECRET_KEY" not in r_aut.text

    assert app.state.exec_controller.stats()["active"] == 0


def test_upload_cleanup_failure_does_not_mask_original_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100, demo_mode=False)
    upload_store: UploadStore = app.state.upload_store
    valid_csv = b"f1,f2,target\n1.0,2.0,0\n2.0,3.0,1\n"

    # Force upload_store.delete() to fail with a path-bearing PermissionError
    monkeypatch.setattr(
        upload_store,
        "delete",
        lambda _uid: (_ for _ in ()).throw(PermissionError(r"C:\secret\locked_temp.csv")),
    )
    monkeypatch.setattr(
        backend_main,
        "profile_csv",
        lambda *a, **kw: (_ for _ in ()).throw(
            SchemaValidationError("CSV must contain at least 20 rows.")
        ),
    )
    monkeypatch.setattr(
        backend_main,
        "load_model_securely",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(r"C:\secret\model_loader_crash")),
    )

    with TestClient(app) as client:
        # Original 400 SchemaValidationError is preserved, cleanup path is not leaked
        r_csv = client.post(
            "/api/uploads/csv",
            files={"file": ("small.csv", valid_csv, "text/csv")},
            data={"role": "dataset"},
        )
        assert r_csv.status_code == 400
        assert "at least 20 rows" in r_csv.json()["detail"]
        assert r"C:\secret" not in r_csv.text

        # Original 500 sanitized error is preserved, cleanup path is not leaked
        r_mod = client.post(
            "/api/uploads/model",
            files={"file": ("m.skops", b"dummy-skops", "application/octet-stream")},
        )
        assert r_mod.status_code == 500
        assert r_mod.json() == {"detail": GENERIC_INTERNAL_ERROR}
        assert r"C:\secret" not in r_mod.text


def test_custom_and_byom_workers_sanitize_unexpected_errors_and_release_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100, demo_mode=False, max_active_jobs=2, max_pending_jobs=4)
    upload_store: UploadStore = app.state.upload_store
    valid_csv = b"f1,f2,target\n1.0,2.0,0\n2.0,3.0,1\n"

    # Stage a CSV and a dummy model artifact directly in upload_store
    csv_rec = asyncio.run(
        upload_store.save_upload(
            UploadFile(file=BytesIO(valid_csv), filename="data.csv"),
            kind="csv",
            role="dataset",
            allowed_extensions=("csv",),
            max_bytes=1024 * 1024,
        )
    )
    model_rec = asyncio.run(
        upload_store.save_upload(
            UploadFile(file=BytesIO(b"stub-model"), filename="clf.skops"),
            kind="model",
            role="model",
            allowed_extensions=("skops",),
            max_bytes=1024 * 1024,
        )
    )
    upload_store.attach_artifact(
        model_rec.upload_id,
        LoadedModelArtifact(
            estimator=object(),
            format="skops",
            sha256="a" * 64,
            file_size_bytes=10,
            security_status="verified_skops_allowlist",
            trusted_types_checked=[],
            warnings=[],
            expected_features=["f1", "f2"],
            n_features_expected=2,
            classes=[0, 1],
            saved_sklearn_version=None,
            sklearn_version_match=True,
        ),
    )

    monkeypatch.setattr(
        backend_main,
        "load_custom_binary_dataset",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(r"C:\secret\custom_worker_crash")),
    )
    monkeypatch.setattr(
        backend_main,
        "validate_byom_compatibility",
        lambda *a, **kw: CompatibilityCheckResult(
            compatible=True,
            errors=[],
            warnings=[],
            resolved_feature_order=["f1", "f2"],
            auto_mapped_features={"f1": "f1", "f2": "f2"},
            positive_class_label="1",
            has_train_reference=False,
            unavailable_diagnostics=[],
        ),
    )
    monkeypatch.setattr(
        backend_main,
        "load_byom_evaluation_dataset",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(r"C:\secret\byom_worker_crash")),
    )

    with TestClient(app) as client:
        # 1. Custom CSV worker failure
        r_custom = client.post(
            "/api/runs/custom/async",
            json={
                "upload_id": csv_rec.upload_id,
                "target_col": "target",
                "model_type": "logistic_regression",
            },
        )
        assert r_custom.status_code == 202
        custom_id = r_custom.json()["run_id"]

        # 2. BYOM worker failure
        r_byom = client.post(
            "/api/runs/byom/async",
            json={
                "model_upload_id": model_rec.upload_id,
                "eval_upload_id": csv_rec.upload_id,
                "target_col": "target",
            },
        )
        assert r_byom.status_code == 202
        byom_id = r_byom.json()["run_id"]

        for jid in (custom_id, byom_id):
            deadline = time.monotonic() + 5.0
            st: dict[str, Any] = {}
            while time.monotonic() < deadline:
                st = client.get(f"/api/runs/{jid}/status").json()
                if st.get("status") in ("failed", "completed"):
                    break
                time.sleep(0.02)
            assert st["status"] == "failed"
            assert st["progress_pct"] == 100
            assert st["error"] == GENERIC_JOB_ERROR
            assert r"C:\secret" not in st["error"]

    ctrl = app.state.exec_controller
    deadline = time.monotonic() + 2.0
    while (ctrl.stats()["active"] > 0 or ctrl.stats()["pending"] > 0) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ctrl.stats()["active"] == 0
    assert ctrl.stats()["pending"] == 0
