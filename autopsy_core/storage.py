"""Centralized, configurable storage-path management for NEUROVEIL.

Controls application-owned storage locations via the ``NEUROVEIL_DATA_DIR``
environment variable:

- When ``NEUROVEIL_DATA_DIR`` is unset or empty, preserves existing default
  storage behavior:
  - Dataset cache: ``<repo>/data/cache``
  - Report bundle default output: ``<repo>/data/reports``
  - Temporary uploads: OS temp directory (``tempfile.gettempdir()``)
- When ``NEUROVEIL_DATA_DIR`` is configured, all application-owned storage is
  placed deterministically under that directory:
  - ``<NEUROVEIL_DATA_DIR>/cache``
  - ``<NEUROVEIL_DATA_DIR>/uploads``
  - ``<NEUROVEIL_DATA_DIR>/reports``

Changing ``NEUROVEIL_DATA_DIR`` does NOT automatically migrate, move, or delete
existing data from previous locations. Invalid or unwritable custom paths fail
fast with ``StorageConfigError`` rather than silently falling back.
"""

from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from autopsy_core.exceptions import AutopsyError

DATA_DIR_ENV_VAR = "NEUROVEIL_DATA_DIR"
_DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
_INIT_LOCK = threading.Lock()


class StorageConfigError(AutopsyError):
    """Raised when NEUROVEIL_DATA_DIR is invalid, unsafe, or unusable."""


@dataclass(frozen=True)
class StoragePaths:
    """Resolved, application-owned storage locations."""

    data_root: Path
    cache_dir: Path
    uploads_root: Path
    reports_dir: Path
    is_custom: bool


def _validate_custom_root(raw: str | Path) -> Path:
    """Validate and deterministically resolve an explicit custom data directory."""
    raw_str = str(raw)
    if not raw_str.strip():
        raise StorageConfigError(
            f"{DATA_DIR_ENV_VAR} was set to a blank value. "
            "Provide a valid directory path or unset the variable to use defaults."
        )
    if "\x00" in raw_str or any(ord(ch) < 32 for ch in raw_str):
        raise StorageConfigError(
            f"{DATA_DIR_ENV_VAR} contains invalid control characters."
        )

    cleaned = raw_str.strip()
    try:
        candidate = Path(cleaned).expanduser()
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise StorageConfigError(
            f"{DATA_DIR_ENV_VAR} could not be resolved as a valid filesystem path."
        ) from exc

    if resolved.exists() and not resolved.is_dir():
        raise StorageConfigError(
            f"{DATA_DIR_ENV_VAR} points to an existing file rather than a directory."
        )

    return resolved


def _ensure_within_root(root: Path, child: Path) -> None:
    """Ensure a managed storage subdirectory stays inside the resolved storage root."""
    resolved_root = root.resolve(strict=False)
    resolved_child = child.resolve(strict=False)
    if resolved_child != resolved_root and resolved_root not in resolved_child.parents:
        raise StorageConfigError(
            "Configured storage subdirectory resolves outside the configured data root."
        )


def ensure_storage_directories(paths: StoragePaths) -> StoragePaths:
    """Safely and idempotently create required application storage directories.

    For custom ``NEUROVEIL_DATA_DIR`` configurations, creates ``data_root`` and
    all managed subdirectories (``cache``, ``uploads``, ``reports``) and
    verifies write access. For default (unset) configurations, ensures the
    default cache directory can be used without mutating unrelated locations.
    """
    with _INIT_LOCK:
        if paths.is_custom:
            targets = (
                paths.data_root,
                paths.cache_dir,
                paths.uploads_root,
                paths.reports_dir,
            )
            for target in targets:
                _ensure_within_root(paths.data_root, target)
                if target.exists() and not target.is_dir():
                    raise StorageConfigError(
                        "Configured storage path conflicts with an existing non-directory file."
                    )
                try:
                    target.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise StorageConfigError(
                        f"Unable to create configured {DATA_DIR_ENV_VAR} directory."
                    ) from exc

            # Verify writeability inside the custom root without leaving residue
            probe_path: Path | None = None
            try:
                fd, probe_name = tempfile.mkstemp(
                    prefix=".neuroveil_write_probe_",
                    dir=str(paths.data_root),
                )
                probe_path = Path(probe_name)
                os.close(fd)
            except OSError as exc:
                raise StorageConfigError(
                    f"Configured {DATA_DIR_ENV_VAR} directory is not writable."
                ) from exc
            finally:
                if probe_path is not None and probe_path.exists():
                    try:
                        probe_path.unlink()
                    except OSError:
                        pass
        else:
            try:
                paths.cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise StorageConfigError(
                    "Unable to initialize default NEUROVEIL cache directory."
                ) from exc

    return paths


def get_storage_paths(
    *,
    data_dir: str | Path | None = None,
    ensure_dirs: bool = False,
) -> StoragePaths:
    """Resolve application storage paths from ``data_dir`` or ``NEUROVEIL_DATA_DIR``.

    Parameters
    ----------
    data_dir:
        Optional explicit override (primarily for tests or programmatic startup).
        When omitted, reads ``os.getenv("NEUROVEIL_DATA_DIR")``.
    ensure_dirs:
        When True, creates required directories and validates writeability for
        custom configurations.
    """
    raw: str | Path | None = data_dir if data_dir is not None else os.getenv(DATA_DIR_ENV_VAR)

    if raw is None or (isinstance(raw, str) and raw == ""):
        default_root = _DEFAULT_DATA_ROOT.resolve(strict=False)
        paths = StoragePaths(
            data_root=default_root,
            cache_dir=default_root / "cache",
            uploads_root=Path(tempfile.gettempdir()).resolve(strict=False),
            reports_dir=default_root / "reports",
            is_custom=False,
        )
    else:
        custom_root = _validate_custom_root(raw)
        paths = StoragePaths(
            data_root=custom_root,
            cache_dir=custom_root / "cache",
            uploads_root=custom_root / "uploads",
            reports_dir=custom_root / "reports",
            is_custom=True,
        )

    if ensure_dirs:
        ensure_storage_directories(paths)
    return paths
