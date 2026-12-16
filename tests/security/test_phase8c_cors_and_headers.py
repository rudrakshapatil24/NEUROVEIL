"""Phase 8C security tests: CORS hardening, security response headers, and offline HTML report CSP."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from autopsy_core.pipeline import run_autopsy_with_artifacts
from autopsy_core.schemas import RunConfig
from backend.main import create_app
from backend.security import (
    API_CONTENT_SECURITY_POLICY,
    REPORT_CONTENT_SECURITY_POLICY,
    parse_cors_origins,
)

# ---------------------------------------------------------------------------
# 1. CORS Policy Tests (Requirements 1–8)
# ---------------------------------------------------------------------------


def test_default_local_frontend_origins_are_permitted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEUROVEIL_CORS_ORIGINS", raising=False)
    app = create_app()
    assert app.state.cors_origins == ["http://localhost:5173", "http://127.0.0.1:5173"]

    with TestClient(app) as client:
        for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
            resp = client.get("/api/health", headers={"Origin": origin})
            assert resp.status_code == 200
            assert resp.headers.get("access-control-allow-origin") == origin
            # Credentials must remain disabled
            assert "access-control-allow-credentials" not in resp.headers


def test_explicit_cors_origins_env_permitted_and_unconfigured_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "NEUROVEIL_CORS_ORIGINS",
        "https://app.example.org, http://localhost:4173",
    )
    app = create_app()
    assert app.state.cors_origins == ["https://app.example.org", "http://localhost:4173"]

    with TestClient(app) as client:
        ok_resp = client.get("/api/health", headers={"Origin": "https://app.example.org"})
        assert ok_resp.status_code == 200
        assert ok_resp.headers.get("access-control-allow-origin") == "https://app.example.org"

        # Unconfigured origins must NOT be reflected or permitted
        bad_resp = client.get("/api/health", headers={"Origin": "https://evil.example.net"})
        assert bad_resp.status_code == 200
        assert "access-control-allow-origin" not in bad_resp.headers


def test_wildcard_and_malformed_cors_origins_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Wildcard-only env fails closed to empty list
    monkeypatch.setenv("NEUROVEIL_CORS_ORIGINS", "*")
    app_star = create_app()
    assert app_star.state.cors_origins == []
    with TestClient(app_star) as client:
        resp = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert "access-control-allow-origin" not in resp.headers

    # Malformed / unsafe entries fail closed to empty list
    bad_raw = "*, https://*.example.com, javascript:alert(1), ftp://files.local, http://example.com/path, http://user:pass@example.com, not-a-url"
    assert parse_cors_origins(bad_raw) == []

    # Mixed valid + invalid keeps only valid explicit origins
    mixed = "*, http://localhost:5173/, https://bad.example/path, https://good.example:8443"
    assert parse_cors_origins(mixed) == ["http://localhost:5173", "https://good.example:8443"]

    # Credentials + wildcard cannot be combined even via default parameter
    with pytest.raises(ValueError, match="Wildcard CORS origin"):
        parse_cors_origins(None, default=("*",), allow_credentials=True)


def test_cors_preflight_restricts_methods_and_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEUROVEIL_CORS_ORIGINS", raising=False)
    app = create_app()

    with TestClient(app) as client:
        # Allowed method + allowed header succeeds
        ok_pre = client.options(
            "/api/runs/async",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        assert ok_pre.status_code == 200
        assert ok_pre.headers.get("access-control-allow-origin") == "http://localhost:5173"
        allowed_methods = {
            m.strip().upper()
            for m in ok_pre.headers.get("access-control-allow-methods", "").split(",")
            if m.strip()
        }
        assert allowed_methods == {"GET", "POST", "DELETE", "OPTIONS"}
        assert "PUT" not in allowed_methods
        assert "PATCH" not in allowed_methods

        # Unsupported method (PUT) is rejected by CORS preflight
        bad_method = client.options(
            "/api/runs/async",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "PUT",
            },
        )
        assert bad_method.status_code == 400

        # Unnecessary / disallowed request header is rejected by CORS preflight
        bad_header = client.options(
            "/api/runs/async",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-Custom-Disallowed-Header",
            },
        )
        assert bad_header.status_code == 400


# ---------------------------------------------------------------------------
# 2. Security Response Headers Tests (Requirements 9–13)
# ---------------------------------------------------------------------------


def test_security_headers_applied_consistently_to_api_responses() -> None:
    app = create_app()
    with TestClient(app) as client:
        for path, expected_status in (
            ("/api/health", 200),
            ("/api/datasets", 200),
            ("/api/models", 200),
            ("/api/runs/nonexistent-id/status", 404),
        ):
            resp = client.get(path)
            assert resp.status_code == expected_status
            assert resp.headers.get("x-content-type-options") == "nosniff"
            assert resp.headers.get("x-frame-options") == "DENY"
            assert resp.headers.get("referrer-policy") == "no-referrer"
            assert resp.headers.get("permissions-policy") == (
                "camera=(), microphone=(), geolocation=()"
            )
            assert resp.headers.get("content-security-policy") == API_CONTENT_SECURITY_POLICY
            # Ensure no duplicate header entries
            assert len(resp.headers.get_list("x-content-type-options")) == 1
            assert len(resp.headers.get_list("content-security-policy")) == 1


# ---------------------------------------------------------------------------
# 3. Offline HTML Report Security & Regression Tests (Requirements 14–18)
# ---------------------------------------------------------------------------


def test_html_report_security_headers_and_offline_integrity() -> None:
    app = create_app()
    cfg = RunConfig(
        dataset_id="breast_cancer",
        model_type="logistic_regression",
        random_state=42,
        n_bootstrap=50,
        shap_max_background=25,
        shap_max_eval_rows=50,
        lime_num_samples=200,
        lime_n_seeds=3,
    )
    artifacts = run_autopsy_with_artifacts(config=cfg, run_id="rep8c001")
    app.state.run_store.put_artifacts("rep8c001", artifacts)

    with TestClient(app) as client:
        resp = client.get("/api/runs/rep8c001/report.html")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

        # Required security headers on HTML report
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("referrer-policy") == "no-referrer"
        csp = resp.headers.get("content-security-policy", "")
        assert csp == REPORT_CONTENT_SECURITY_POLICY
        assert "script-src 'none'" in csp
        assert "img-src data:" in csp
        assert "connect-src 'none'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "unsafe-eval" not in csp
        assert len(resp.headers.get_list("content-security-policy")) == 1

        body = resp.text
        # Report HTML remains functional with branding, logo, styling, and inline SVG charts
        assert "<!DOCTYPE html>" in body
        assert "NEUROVEIL" in body
        assert "See beyond the predictions." in body
        assert "data:image/png;base64," in body
        assert "<style>" in body
        assert "<svg " in body
        assert "Top Feature Importance" in body
        assert "Calibration Reliability Diagram" in body
        assert "Reproducibility Footer" in body

        # Zero scripts and zero external network resource references (100% offline-safe)
        assert "<script" not in body.lower()
        assert not re.search(r'(?:src|href)\s*=\s*["\']https?://', body, flags=re.IGNORECASE)
        assert not re.search(r'url\(\s*["\']?https?://', body, flags=re.IGNORECASE)
