"""Phase 8E security & storage tests: configurable NEUROVEIL_DATA_DIR management.

Covers:
1. Default behavior when NEUROVEIL_DATA_DIR is unset (backward-compatible paths).
2. Explicit absolute custom directory.
3. Relative directory resolution.
4. Paths with spaces and Unicode characters.
5. Deterministic required subdirectory creation & repeated/concurrent idempotency.
6. Invalid configuration handling (blank, NUL/control chars, existing file path) — fails fast.
7. Permission / directory-creation failure handling without silent fallback.
8. Upload storage using the configured root & preserving Phase 8D cleanup guarantees.
9. Dataset cache and report bundle storage using the configured root.
10. No unintended writes outside the configured root and no path leakage in API responses.
11. No automatic migration or deletion of existing default data.
"""

from __future__ import annotations

import asyncio
import tempfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from autopsy_core.datasets.loaders import CACHE_DIR, get_cache_dir
from autopsy_core.pipeline import run_autopsy_with_artifacts
from autopsy_core.report.generator import save_report_bundle
from autopsy_core.schemas import RunConfig
from autopsy_core.storage import (
    DATA_DIR_ENV_VAR,
    StorageConfigError,
    StoragePaths,
    ensure_storage_directories,
    get_storage_paths,
)
from backend import main as backend_main
from backend.main import create_app
from backend.upload_store import UploadStore

# ---------------------------------------------------------------------------
# 1. Default & Custom Path Resolution (Requirements 1–5, 11–13)
# ---------------------------------------------------------------------------


def test_default_storage_paths_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DATA_DIR_ENV_VAR, raising=False)
    paths = get_storage_paths()

    assert paths.is_custom is False
    # Exact backward compatibility with legacy CACHE_DIR and OS temp dir
    assert paths.cache_dir == CACHE_DIR.resolve(strict=False)
    assert paths.uploads_root == Path(tempfile.gettempdir()).resolve(strict=False)
    assert paths.reports_dir == paths.data_root / "reports"
    assert get_cache_dir() == paths.cache_dir


def test_explicit_absolute_custom_directory_creates_managed_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    custom_root = tmp_path / "custom_neuroveil_data"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(custom_root))

    paths = get_storage_paths(ensure_dirs=True)
    assert paths.is_custom is True
    assert paths.data_root == custom_root.resolve()
    assert paths.cache_dir == custom_root.resolve() / "cache"
    assert paths.uploads_root == custom_root.resolve() / "uploads"
    assert paths.reports_dir == custom_root.resolve() / "reports"

    for d in (paths.data_root, paths.cache_dir, paths.uploads_root, paths.reports_dir):
        assert d.exists() and d.is_dir()

    # Repeated and concurrent initialization is safe and idempotent
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: ensure_storage_directories(paths), range(12)))
    assert all(r == paths for r in results)


def test_relative_directory_and_spaces_unicode_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Relative path resolves deterministically against cwd
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(DATA_DIR_ENV_VAR, "rel_storage/sub_dir")
    rel_paths = get_storage_paths(ensure_dirs=True)
    assert rel_paths.data_root == (tmp_path / "rel_storage" / "sub_dir").resolve()
    assert rel_paths.cache_dir.is_dir()

    # Path containing spaces and Unicode characters (Windows-safe)
    fancy_root = tmp_path / "NEUROVEIL Data — Café 2026"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(fancy_root))
    fancy_paths = get_storage_paths(ensure_dirs=True)
    assert fancy_paths.data_root == fancy_root.resolve()
    assert fancy_paths.uploads_root.is_dir()
    assert fancy_paths.cache_dir.is_dir()
    assert fancy_paths.reports_dir.is_dir()


# ---------------------------------------------------------------------------
# 2. Invalid Configuration & Permission Failures (Requirements 6–7)
# ---------------------------------------------------------------------------


def test_invalid_data_dir_configuration_fails_fast_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Blank whitespace-only value fails fast
    monkeypatch.setenv(DATA_DIR_ENV_VAR, "   ")
    with pytest.raises(StorageConfigError):
        get_storage_paths(ensure_dirs=True)

    # Control characters fail fast
    monkeypatch.setenv(DATA_DIR_ENV_VAR, f"{tmp_path}\nmalicious")
    with pytest.raises(StorageConfigError):
        get_storage_paths(ensure_dirs=True)

    # Existing regular file instead of directory fails fast
    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("hello", encoding="utf-8")
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(regular_file))
    with pytest.raises(StorageConfigError, match="existing file"):
        get_storage_paths(ensure_dirs=True)

    # create_app() also fails fast on invalid NEUROVEIL_DATA_DIR
    with pytest.raises(StorageConfigError):
        create_app()


def test_directory_creation_or_write_permission_failure_raises_storage_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    custom_root = tmp_path / "unwritable_root"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(custom_root))

    # Case A: mkdir raises PermissionError
    def _fail_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "mkdir", _fail_mkdir)
    with pytest.raises(StorageConfigError, match="Unable to create"):
        get_storage_paths(ensure_dirs=True)

    # Case B: directory exists, but write probe fails with PermissionError
    monkeypatch.undo()
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(custom_root))

    def _fail_mkstemp(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(tempfile, "mkstemp", _fail_mkstemp)
    with pytest.raises(StorageConfigError, match="not writable"):
        get_storage_paths(ensure_dirs=True)


# ---------------------------------------------------------------------------
# 3. Upload, Cache, and Report Integration & No Leakage (Requirements 8–14)
# ---------------------------------------------------------------------------


def test_uploads_use_configured_root_and_preserve_phase8d_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    custom_root = tmp_path / "isolated_app_data"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(custom_root))

    app = create_app(rate_limit_per_min=100, demo_mode=False)
    upload_store: UploadStore = app.state.upload_store
    try:
        # Session upload directory lives strictly inside <NEUROVEIL_DATA_DIR>/uploads
        assert (custom_root.resolve() / "uploads") in upload_store._root.resolve().parents

        valid_csv = b"f1,f2,target\n1.0,2.0,0\n2.0,3.0,1\n3.0,4.0,0\n4.0,5.0,1\n"
        with TestClient(app) as client:
            # /api/health must NEVER leak absolute data_dir paths
            health_resp = client.get("/api/health")
            assert health_resp.status_code == 200
            assert str(custom_root) not in health_resp.text

            # Successful upload writes inside custom_root/uploads
            r_ok = client.post(
                "/api/uploads/csv",
                files={"file": ("ok.csv", valid_csv, "text/csv")},
                data={"role": "dataset"},
            )
            assert r_ok.status_code == 200
            uid = r_ok.json()["upload_id"]
            rec = upload_store.get(uid)
            assert rec is not None
            assert custom_root.resolve() in rec.file_path.resolve().parents
            assert str(custom_root) not in r_ok.text

            # Failed upload cleans up its temp file without touching ok.csv (Phase 8D preserved)
            monkeypatch.setattr(
                backend_main,
                "profile_csv",
                lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
            )
            r_fail = client.post(
                "/api/uploads/csv",
                files={"file": ("fail.csv", valid_csv, "text/csv")},
                data={"role": "dataset"},
            )
            assert r_fail.status_code == 500
            assert list(upload_store._items.keys()) == [uid]
            assert len(list(upload_store._root.iterdir())) == 1
    finally:
        upload_store.cleanup_all()
        # cleanup_all removes only the session temp dir, NOT custom_root/uploads itself
        assert (custom_root / "uploads").is_dir()


def test_cache_and_report_storage_use_configured_root_without_migrating_existing_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Create a sentinel file in a simulated pre-existing data dir to prove zero migration/deletion
    existing_dir = tmp_path / "existing_dir"
    existing_dir.mkdir()
    sentinel = existing_dir / "keep_me.txt"
    sentinel.write_text("existing user data", encoding="utf-8")

    custom_root = tmp_path / "new_neuroveil_root"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(custom_root))

    # Cache dir resolves under custom_root/cache
    assert get_cache_dir() == custom_root.resolve() / "cache"

    # Report bundle without explicit out_dir writes under custom_root/reports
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
    art = run_autopsy_with_artifacts(config=cfg, run_id="rep8e001")
    bundle = save_report_bundle(art.result)

    assert bundle["html"].exists()
    assert bundle["json"].exists()
    assert (custom_root.resolve() / "reports") in bundle["html"].resolve().parents
    assert (custom_root.resolve() / "reports") in bundle["json"].resolve().parents

    # Pre-existing directory and sentinel file are completely untouched (no migration/deletion)
    assert sentinel.exists()
    assert sentinel.read_text(encoding="utf-8") == "existing user data"

    # Direct UploadStore() without args also honors NEUROVEIL_DATA_DIR
    store = UploadStore()
    try:
        rec = asyncio.run(
            store.save_upload(
                UploadFile(file=BytesIO(b"a,b\n1,0\n"), filename="t.csv"),
                kind="csv",
                role="dataset",
                allowed_extensions=("csv",),
                max_bytes=1024,
            )
        )
        assert (custom_root.resolve() / "uploads") in rec.file_path.resolve().parents
    finally:
        store.cleanup_all()


# ---------------------------------------------------------------------------
# 4. Corrective-Pass Regression Tests (1–4)
# ---------------------------------------------------------------------------


def test_empty_env_matches_unset_while_whitespace_only_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DATA_DIR_ENV_VAR, raising=False)
    unset_paths = get_storage_paths()

    monkeypatch.setenv(DATA_DIR_ENV_VAR, "")
    empty_paths = get_storage_paths()
    assert empty_paths == unset_paths
    assert empty_paths.is_custom is False

    monkeypatch.setenv(DATA_DIR_ENV_VAR, "   ")
    with pytest.raises(StorageConfigError):
        get_storage_paths()


def test_multi_session_upload_store_isolation_under_shared_data_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    custom_root = tmp_path / "shared_data_dir"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(custom_root))

    store1 = UploadStore()
    store2 = UploadStore()
    try:
        assert store1._root != store2._root
        assert (custom_root.resolve() / "uploads") in store1._root.resolve().parents
        assert (custom_root.resolve() / "uploads") in store2._root.resolve().parents

        rec1 = asyncio.run(
            store1.save_upload(
                UploadFile(file=BytesIO(b"x,y\n1,0\n"), filename="s1.csv"),
                kind="csv",
                role="dataset",
                allowed_extensions=("csv",),
                max_bytes=1024,
            )
        )
        rec2 = asyncio.run(
            store2.save_upload(
                UploadFile(file=BytesIO(b"x,y\n2,1\n"), filename="s2.csv"),
                kind="csv",
                role="dataset",
                allowed_extensions=("csv",),
                max_bytes=1024,
            )
        )
        assert rec1.file_path.exists()
        assert rec2.file_path.exists()

        # Cleaning up session 1 MUST NOT affect session 2's staged files
        store1.cleanup_all()
        assert not rec1.file_path.exists()
        assert rec2.file_path.exists()
        assert store2.get(rec2.upload_id) is not None
    finally:
        store1.cleanup_all()
        store2.cleanup_all()


def test_save_report_bundle_respects_explicit_out_dir_even_with_custom_data_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    custom_root = tmp_path / "custom_root"
    explicit_dir = tmp_path / "caller_explicit_reports"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(custom_root))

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
    art = run_autopsy_with_artifacts(config=cfg, run_id="rep8e002")
    bundle = save_report_bundle(art.result, out_dir=explicit_dir)

    assert bundle["html"].parent == explicit_dir
    assert bundle["json"].parent == explicit_dir
    assert bundle["html"].exists() and bundle["json"].exists()
    # Custom reports dir was NOT used when explicit out_dir was provided
    assert not (custom_root / "reports" / bundle["html"].name).exists()


def test_managed_subdirectory_escape_outside_data_root_is_rejected(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root_dir"
    outside = tmp_path / "outside_dir"
    root.mkdir()
    outside.mkdir()

    # Crafted StoragePaths whose uploads_root points outside data_root
    escaped_paths = StoragePaths(
        data_root=root.resolve(),
        cache_dir=(root / "cache").resolve(),
        uploads_root=outside.resolve(),
        reports_dir=(root / "reports").resolve(),
        is_custom=True,
    )
    with pytest.raises(StorageConfigError, match="outside the configured data root"):
        ensure_storage_directories(escaped_paths)

    # Also test actual symlink escape when the OS permits symlink creation
    sym_root = tmp_path / "sym_root"
    sym_root.mkdir()
    sym_uploads = sym_root / "uploads"
    try:
        sym_uploads.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        return  # Windows without Developer Mode / SeCreateSymbolicLinkPrivilege

    sym_paths = StoragePaths(
        data_root=sym_root.resolve(),
        cache_dir=sym_root / "cache",
        uploads_root=sym_uploads,
        reports_dir=sym_root / "reports",
        is_custom=True,
    )
    with pytest.raises(StorageConfigError, match="outside the configured data root"):
        ensure_storage_directories(sym_paths)
