"""Isolated temporary upload store with TTL cleanup, size caps, and filename sanitization.

All uploaded CSV and model files live inside a per-process OS temp directory
under random UUID filenames so user-supplied filenames can never trigger path
traversal or expose server filesystem paths.
"""

from __future__ import annotations

import atexit
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from fastapi import UploadFile

DEFAULT_UPLOAD_TTL_SECONDS = 30 * 60  # 30 minutes
DEFAULT_MAX_UPLOADS = 12
_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks
_UUID_RE = re.compile(r"^[0-9a-f]{12,36}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


class UploadTooLargeError(Exception):
    """Raised when a streamed upload exceeds its configured byte limit."""


class UploadValidationError(Exception):
    """Raised when an upload has an invalid extension, filename, or missing ID."""


def sanitize_display_filename(raw: str | None, fallback: str = "upload") -> str:
    """Return a safe display-only filename stripped of directory components and control chars."""
    if not raw:
        return fallback
    # Strip both POSIX and Windows directory separators
    base = raw.replace("\x00", "").replace("\\", "/").split("/")[-1].strip()
    cleaned = _SAFE_NAME_RE.sub("_", base).strip(". ")
    return cleaned[:120] if cleaned else fallback


@dataclass
class StagedUpload:
    """Metadata and isolated disk handle for a staged upload."""

    upload_id: str
    kind: Literal["csv", "model"]
    role: str
    display_filename: str
    extension: str
    file_path: Path
    file_size_bytes: int
    created_monotonic: float
    expires_at_utc: str
    # Optional cached in-memory artifact (e.g., LoadedModelArtifact to avoid double deserialization)
    artifact: Any = field(default=None, repr=False)


class UploadStore:
    """Thread-safe bounded temporary file store with automatic TTL expiration and disk cleanup."""

    def __init__(
        self,
        max_items: int = DEFAULT_MAX_UPLOADS,
        ttl_seconds: int = DEFAULT_UPLOAD_TTL_SECONDS,
    ) -> None:
        self._lock = threading.Lock()
        self._max_items = max_items
        self._ttl_seconds = ttl_seconds
        self._root = Path(tempfile.mkdtemp(prefix="neuroveil_uploads_"))
        self._items: OrderedDict[str, StagedUpload] = OrderedDict()
        atexit.register(self.cleanup_all)

    def _unlink_quietly(self, path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass

    def _purge_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [
            uid
            for uid, item in self._items.items()
            if (now - item.created_monotonic) > self._ttl_seconds
        ]
        for uid in expired:
            item = self._items.pop(uid, None)
            if item is not None:
                self._unlink_quietly(item.file_path)

    async def save_upload(
        self,
        upload: UploadFile,
        *,
        kind: Literal["csv", "model"],
        role: str,
        allowed_extensions: tuple[str, ...],
        max_bytes: int,
    ) -> StagedUpload:
        """Stream an UploadFile to an isolated UUID temp file with hard byte cap."""
        display_name = sanitize_display_filename(upload.filename, fallback=f"upload.{allowed_extensions[0]}")
        ext = Path(display_name).suffix.lower().lstrip(".")
        if ext not in allowed_extensions:
            raise UploadValidationError(
                f"Unsupported file extension '.{ext or 'none'}'. Allowed: {', '.join('.' + e for e in allowed_extensions)}."
            )

        upload_id = uuid.uuid4().hex[:16]
        dest_path = self._root / f"{upload_id}.{ext}"
        total = 0
        try:
            with dest_path.open("wb") as out:
                while True:
                    chunk = await upload.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise UploadTooLargeError(
                            f"Uploaded file exceeds the {max_bytes // (1024 * 1024)} MB limit."
                        )
                    out.write(chunk)
        except Exception:
            self._unlink_quietly(dest_path)
            raise
        finally:
            await upload.close()

        if total == 0:
            self._unlink_quietly(dest_path)
            raise UploadValidationError("Uploaded file is empty (0 bytes).")

        expires_at = (datetime.now(UTC) + timedelta(seconds=self._ttl_seconds)).isoformat()
        record = StagedUpload(
            upload_id=upload_id,
            kind=kind,
            role=role,
            display_filename=display_name,
            extension=ext,
            file_path=dest_path,
            file_size_bytes=total,
            created_monotonic=time.monotonic(),
            expires_at_utc=expires_at,
        )

        with self._lock:
            self._purge_expired_locked()
            self._items[upload_id] = record
            self._items.move_to_end(upload_id)
            while len(self._items) > self._max_items:
                _, evicted = self._items.popitem(last=False)
                self._unlink_quietly(evicted.file_path)

        return record

    def get(self, upload_id: str, *, expected_kind: Literal["csv", "model"] | None = None) -> StagedUpload | None:
        if not _UUID_RE.match(upload_id):
            return None
        with self._lock:
            self._purge_expired_locked()
            item = self._items.get(upload_id)
            if item is None:
                return None
            if expected_kind is not None and item.kind != expected_kind:
                return None
            if not item.file_path.exists():
                self._items.pop(upload_id, None)
                return None
            self._items.move_to_end(upload_id)
            return item

    def attach_artifact(self, upload_id: str, artifact: Any) -> None:
        with self._lock:
            item = self._items.get(upload_id)
            if item is not None:
                item.artifact = artifact

    def delete(self, upload_id: str) -> bool:
        if not _UUID_RE.match(upload_id):
            return False
        with self._lock:
            item = self._items.pop(upload_id, None)
            if item is None:
                return False
            self._unlink_quietly(item.file_path)
            return True

    def cleanup_all(self) -> None:
        with self._lock:
            for item in list(self._items.values()):
                self._unlink_quietly(item.file_path)
            self._items.clear()
        shutil.rmtree(self._root, ignore_errors=True)
