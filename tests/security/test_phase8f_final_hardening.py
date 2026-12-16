"""Phase 8F security tests: cryptographic IDs, docs exposure, Windows-safe reports, trusted proxies."""

from __future__ import annotations

import asyncio
import re
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from autopsy_core.pipeline import run_autopsy_with_artifacts
from autopsy_core.report.generator import _sanitize_filename_component, save_report_bundle
from autopsy_core.schemas import RunConfig
from backend import main as backend_main
from backend.main import create_app
from backend.security import (
    generate_bench_id,
    generate_run_id,
    is_valid_identifier,
    parse_trusted_proxies,
    resolve_client_ip,
)
from backend.upload_store import UploadStore

# ---------------------------------------------------------------------------
# A. Secure Report / Run Identifiers
# ---------------------------------------------------------------------------


def test_secure_run_and_bench_identifiers_format_and_uniqueness() -> None:
    run_ids = [generate_run_id() for _ in range(200)]
    bench_ids = [generate_bench_id() for _ in range(200)]

    assert len(set(run_ids)) == 200
    assert len(set(bench_ids)) == 200
    for rid in run_ids:
        assert re.fullmatch(r"[0-9a-f]{32}", rid) is not None
        assert is_valid_identifier(rid) is True
    for bid in bench_ids:
        assert re.fullmatch(r"bench-[0-9a-f]{32}", bid) is not None
        assert is_valid_identifier(bid) is True


def test_api_rejects_malformed_ids_and_handles_unknown_and_valid_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100)

    # Generate a real RunArtifacts under a cryptographic 32-char run_id
    rid = generate_run_id()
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
    art = run_autopsy_with_artifacts(config=cfg, run_id=rid)
    app.state.run_store.put_artifacts(rid, art)

    with TestClient(app) as client:
        # Malformed IDs return 400 cleanly without echoing filesystem/internal details
        for bad_id in ("ab", "bad..id", "bad id", "bad$id!", "a" * 80):
            r_st = client.get(f"/api/runs/{bad_id}/status")
            assert r_st.status_code == 400
            assert r_st.json()["detail"] == "Invalid run identifier."

            r_rep = client.get(f"/api/runs/{bad_id}/report.html")
            assert r_rep.status_code == 400

            r_bst = client.get(f"/api/bench/{bad_id}/status")
            assert r_bst.status_code == 400
            assert r_bst.json()["detail"] == "Invalid benchmark identifier."

        # Unknown valid-format IDs return 404
        unknown_id = generate_run_id()
        assert client.get(f"/api/runs/{unknown_id}/status").status_code == 404
        assert client.get(f"/api/runs/{unknown_id}/report.html").status_code == 404
        assert client.get(f"/api/bench/{generate_bench_id()}/status").status_code == 404

        # Valid cryptographic ID retrieves HTML and JSON reports normally
        r_html = client.get(f"/api/runs/{rid}/report.html")
        assert r_html.status_code == 200
        assert "NEUROVEIL" in r_html.text

        r_json = client.get(f"/api/runs/{rid}/report.json")
        assert r_json.status_code == 200
        assert r_json.json()["metadata"]["run_id"] == rid


# ---------------------------------------------------------------------------
# B. Configurable API Documentation Exposure (NEUROVEIL_ENABLE_DOCS)
# ---------------------------------------------------------------------------


def test_api_docs_disabled_by_default_and_fail_closed_on_invalid_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NEUROVEIL_ENABLE_DOCS", raising=False)
    app_default = create_app()
    assert app_default.state.docs_enabled is False

    with TestClient(app_default) as client:
        for path in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
            assert client.get(path).status_code == 404
        # Normal API endpoints remain functional
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/datasets").status_code == 200

    # Invalid values fail closed
    for bad in ("maybe", "2", "on", "enabled"):
        monkeypatch.setenv("NEUROVEIL_ENABLE_DOCS", bad)
        app_bad = create_app()
        assert app_bad.state.docs_enabled is False
        with TestClient(app_bad) as client:
            assert client.get("/docs").status_code == 404
            assert client.get("/openapi.json").status_code == 404


def test_api_docs_enabled_when_explicitly_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROVEIL_ENABLE_DOCS", "true")
    app = create_app()
    assert app.state.docs_enabled is True

    with TestClient(app) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200
        r_schema = client.get("/openapi.json")
        assert r_schema.status_code == 200
        assert r_schema.json()["info"]["title"] == "NEUROVEIL API"


# ---------------------------------------------------------------------------
# C. Windows-Safe Report Filenames
# ---------------------------------------------------------------------------


def test_sanitize_filename_component_handles_windows_and_traversal_hazards() -> None:
    # Clean names preserved
    assert _sanitize_filename_component("breast_cancer") == "breast_cancer"

    # Path traversal and invalid Windows chars neutralized
    trav = _sanitize_filename_component("../../etc/passwd")
    assert "/" not in trav and "\\" not in trav and ".." not in trav

    bad_chars = _sanitize_filename_component('my:bad<file>|name?*\x00\n')
    assert not any(c in bad_chars for c in '<>:"/\\|?*\x00\n')

    # Trailing spaces and dots stripped
    assert _sanitize_filename_component("report_name. . ") == "report_name"

    # Reserved Windows device names prefixed safely
    for reserved in ("CON", "con", "PRN", "AUX", "NUL", "COM1", "com9", "LPT1", "lpt9", "CON.txt"):
        safe = _sanitize_filename_component(reserved)
        assert safe.split(".")[0].upper() not in {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "COM9",
            "LPT1",
            "LPT9",
        }
        assert safe.startswith("file_")

    # Empty/whitespace falls back safely
    assert _sanitize_filename_component("   ...   ", fallback="dataset") == "dataset"


def test_save_report_bundle_sanitizes_hazardous_ids_and_stays_in_out_dir(tmp_path: Path) -> None:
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
    art = run_autopsy_with_artifacts(config=cfg, run_id="rep8f_clean")
    # Mutate dataset_id & run_id to hazardous Windows/traversal strings
    hazardous = art.result.model_copy(
        update={
            "dataset": art.result.dataset.model_copy(update={"dataset_id": r"..\..\CON:bad?. "}),
            "metadata": art.result.metadata.model_copy(update={"run_id": "NUL<1>\x00.."}),
        }
    )

    out_dir = tmp_path / "reports_out"
    bundle = save_report_bundle(hazardous, out_dir=out_dir)

    assert bundle["html"].exists()
    assert bundle["json"].exists()
    assert bundle["html"].parent.resolve() == out_dir.resolve()
    assert bundle["json"].parent.resolve() == out_dir.resolve()
    assert ".." not in bundle["html"].name
    assert ":" not in bundle["html"].name


# ---------------------------------------------------------------------------
# D. Trusted Reverse-Proxy Handling
# ---------------------------------------------------------------------------


def _fake_request(peer_host: str | None, xff: str | None = None) -> Any:
    headers = {}
    if xff is not None:
        headers["x-forwarded-for"] = xff
    client = SimpleNamespace(host=peer_host) if peer_host is not None else None
    return SimpleNamespace(client=client, headers=headers)


def test_resolve_client_ip_direct_trusted_untrusted_spoofed_malformed_and_missing() -> None:
    trusted = parse_trusted_proxies("127.0.0.1, 10.0.0.0/8")
    assert len(trusted) == 2

    # 1. Direct connection (proxy trust disabled) ignores XFF
    req_direct = _fake_request("203.0.113.5", xff="198.51.100.99")
    assert resolve_client_ip(req_direct, trust_proxy_headers=False, trusted_proxies=trusted) == "203.0.113.5"

    # 2. Enabled with empty trusted_proxies fails closed to peer IP
    assert resolve_client_ip(req_direct, trust_proxy_headers=True, trusted_proxies=()) == "203.0.113.5"

    # 3. Untrusted peer cannot spoof XFF even when trust_proxy_headers=True
    req_untrusted = _fake_request("198.51.100.77", xff="203.0.113.42")
    assert resolve_client_ip(req_untrusted, trust_proxy_headers=True, trusted_proxies=trusted) == "198.51.100.77"

    # 4. Trusted proxy peer uses rightmost untrusted IP (blocks client-prepended spoofed IP!)
    req_spoofed = _fake_request("127.0.0.1", xff="1.1.1.1, 203.0.113.42, 10.0.0.5")
    assert resolve_client_ip(req_spoofed, trust_proxy_headers=True, trusted_proxies=trusted) == "203.0.113.42"

    # 5. Malformed XFF falls back safely to direct peer IP
    req_malformed = _fake_request("127.0.0.1", xff="203.0.113.42, not-an-ip")
    assert resolve_client_ip(req_malformed, trust_proxy_headers=True, trusted_proxies=trusted) == "127.0.0.1"

    # 6. Missing peer info returns "unknown" safely
    req_missing = _fake_request(None, xff="203.0.113.42")
    assert resolve_client_ip(req_missing, trust_proxy_headers=True, trusted_proxies=trusted) == "unknown"


def test_parse_trusted_proxies_rejects_wildcards_and_mixed_invalid_lists() -> None:
    # Wildcard IPv4 and IPv6 networks MUST be rejected completely
    assert parse_trusted_proxies("0.0.0.0/0") == ()
    assert parse_trusted_proxies("::/0") == ()
    assert parse_trusted_proxies("127.0.0.1, 0.0.0.0/0") == ()
    assert parse_trusted_proxies("::1, ::/0") == ()

    # Any invalid entry causes the entire list to fail closed to empty tuple
    assert parse_trusted_proxies("127.0.0.1, typo") == ()
    assert parse_trusted_proxies("10.0.0.0/8, invalid-cidr") == ()
    assert parse_trusted_proxies("2001:db8::zzzz") == ()

    # Valid specific IPv4 and IPv6 allowlists work
    valid = parse_trusted_proxies("127.0.0.1, 10.0.0.0/8, ::1, 2001:db8::/32")
    assert len(valid) == 4


def test_ipv6_trusted_proxy_and_xff_resolution() -> None:
    trusted_v6 = parse_trusted_proxies("::1, 2001:db8:1::/48")
    assert len(trusted_v6) == 2

    # Trusted IPv6 peer (::1) resolves valid IPv6 client from XFF
    req_v6 = _fake_request("::1", xff="2001:db8:99::10, 2001:db8:1::5")
    assert resolve_client_ip(req_v6, trust_proxy_headers=True, trusted_proxies=trusted_v6) == "2001:db8:99::10"

    # Trusted IPv6 CIDR peer resolves valid client
    req_cidr = _fake_request("2001:db8:1::42", xff="198.51.100.55")
    assert resolve_client_ip(req_cidr, trust_proxy_headers=True, trusted_proxies=trusted_v6) == "198.51.100.55"

    # Malformed IPv6 entry in XFF falls back safely to peer IP
    req_bad_v6 = _fake_request("::1", xff="2001:db8::zzzz")
    assert resolve_client_ip(req_bad_v6, trust_proxy_headers=True, trusted_proxies=trusted_v6) == "::1"


def test_api_rate_limiting_end_to_end_with_trusted_and_untrusted_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        backend_main,
        "run_autopsy_with_artifacts",
        lambda config, run_id=None, **kw: type(
            "_FakeArt", (), {"result": {"run_id": run_id or "stub"}}
        )(),
    )

    payload = {"dataset_id": "breast_cancer", "model_type": "logistic_regression"}

    # Part A: Trusted immediate peer (127.0.0.1) separates forwarded clients into independent buckets
    app_trusted = create_app(
        rate_limit_per_min=1,
        trust_proxy_headers=True,
        trusted_proxies=["127.0.0.1"],
    )
    with TestClient(app_trusted, client=("127.0.0.1", 50000)) as client:
        r_c1_first = client.post(
            "/api/runs/async", json=payload, headers={"X-Forwarded-For": "203.0.113.10"}
        )
        assert r_c1_first.status_code == 202

        # Second request from client 1 hits rate limit (429)
        r_c1_second = client.post(
            "/api/runs/async", json=payload, headers={"X-Forwarded-For": "203.0.113.10"}
        )
        assert r_c1_second.status_code == 429

        # Distinct forwarded client 2 is NOT blocked by client 1's bucket
        r_c2_first = client.post(
            "/api/runs/async", json=payload, headers={"X-Forwarded-For": "203.0.113.20"}
        )
        assert r_c2_first.status_code == 202

    # Part B: Untrusted immediate peer (198.51.100.5) cannot spoof XFF to bypass rate limit
    app_untrusted = create_app(
        rate_limit_per_min=1,
        trust_proxy_headers=True,
        trusted_proxies=["127.0.0.1"],
    )
    with TestClient(app_untrusted, client=("198.51.100.5", 50000)) as client:
        r1 = client.post(
            "/api/runs/async", json=payload, headers={"X-Forwarded-For": "203.0.113.10"}
        )
        r2 = client.post(
            "/api/runs/async", json=payload, headers={"X-Forwarded-For": "203.0.113.20"}
        )
        assert r1.status_code == 202
        assert r2.status_code == 429


def test_upload_ids_use_128_bit_cryptographic_hex_and_are_unique(tmp_path: Path) -> None:
    store = UploadStore(max_items=250, ttl_seconds=60, base_dir=tmp_path)
    try:
        ids: list[str] = []
        for i in range(50):
            rec = asyncio.run(
                store.save_upload(
                    UploadFile(file=BytesIO(b"a,b\n1,0\n"), filename=f"f{i}.csv"),
                    kind="csv",
                    role="dataset",
                    allowed_extensions=("csv",),
                    max_bytes=1024,
                )
            )
            assert re.fullmatch(r"[0-9a-f]{32}", rec.upload_id) is not None
            assert store.get(rec.upload_id) is not None
            ids.append(rec.upload_id)
        assert len(set(ids)) == 50
    finally:
        store.cleanup_all()


def test_unicode_and_long_report_filenames_are_safe_and_contained(tmp_path: Path) -> None:
    # Unicode characters preserved safely
    uni = _sanitize_filename_component("Modèle_Crédit_2026")
    assert "Modèle" in uni and "Crédit" in uni

    # Long input (>64 chars) truncated to <= max_len
    long_name = "dataset_" + ("x" * 120)
    sanitized_long = _sanitize_filename_component(long_name, max_len=64)
    assert len(sanitized_long) <= 64
    assert sanitized_long.startswith("dataset_")

    # End-to-end save_report_bundle with Unicode + very long IDs stays strictly in out_dir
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
    art = run_autopsy_with_artifacts(config=cfg, run_id="rep8f_uni")
    modified = art.result.model_copy(
        update={
            "dataset": art.result.dataset.model_copy(
                update={"dataset_id": "Café_データ_" + ("a" * 100)}
            ),
            "metadata": art.result.metadata.model_copy(
                update={"run_id": "r_" + ("b" * 100)}
            ),
        }
    )
    out_dir = tmp_path / "unicode_reports"
    bundle = save_report_bundle(modified, out_dir=out_dir)
    assert bundle["html"].exists() and bundle["json"].exists()
    assert bundle["html"].parent.resolve() == out_dir.resolve()
    assert bundle["json"].parent.resolve() == out_dir.resolve()
