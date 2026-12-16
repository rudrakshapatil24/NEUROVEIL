"""Lightweight, zero-dependency resource exhaustion protection for NEUROVEIL.

Provides:
1. Direct-socket client IP identification (ignores untrusted X-Forwarded-For /
   Forwarded / X-Real-IP headers by default so clients cannot spoof IPs).
2. Thread-safe per-IP sliding-window rate limiter with bounded memory cleanup.
   NOTE: In-memory rate limiting is per-process and is NOT a distributed rate
   limiter across multiple workers or replicas.
3. BoundedExecutionController enforcing strict global caps on both active
   CPU-heavy executions (default 2) and pending background jobs (default 4),
   backed by a fixed-size ThreadPoolExecutor so excess requests never spawn
   unbounded threads.
"""

from __future__ import annotations

import atexit
import ipaddress
import logging
import math
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from fastapi import Request

logger = logging.getLogger("neuroveil.security")

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")

DEFAULT_RATE_LIMIT_PER_MIN = 30
DEFAULT_RATE_LIMIT_WINDOW_SEC = 60.0
DEFAULT_MAX_TRACKED_IPS = 4096
DEFAULT_MAX_ACTIVE_JOBS = 2
DEFAULT_MAX_PENDING_JOBS = 4
MAX_ACTIVE_HARD_LIMIT = 2
MAX_PENDING_HARD_LIMIT = 4

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
ALLOWED_CORS_METHODS: tuple[str, ...] = ("GET", "POST", "DELETE", "OPTIONS")
ALLOWED_CORS_HEADERS: tuple[str, ...] = ("Content-Type", "Accept")
EXPOSED_CORS_HEADERS: tuple[str, ...] = ("Retry-After",)

API_CONTENT_SECURITY_POLICY = (
    "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
REPORT_CONTENT_SECURITY_POLICY = (
    "default-src 'none'; "
    "script-src 'none'; "
    "style-src 'unsafe-inline'; "
    "img-src data:; "
    "font-src 'none'; "
    "connect-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)


def validate_cors_origin(origin: str) -> str | None:
    """Validate a single explicit HTTP(S) origin; return normalized origin or None if invalid.

    Rejects wildcards ('*'), non-HTTP(S) schemes, paths, queries, fragments,
    and embedded credentials so arbitrary or malformed origins fail closed.
    """
    cleaned = origin.strip()
    if not cleaned or cleaned == "*" or "*" in cleaned:
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    if not parsed.hostname:
        return None
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    normalized = f"{parsed.scheme}://{host}"
    if port is not None:
        normalized = f"{normalized}:{port}"
    return normalized


def parse_cors_origins(
    raw: str | None,
    *,
    default: tuple[str, ...] = DEFAULT_CORS_ORIGINS,
    allow_credentials: bool = False,
) -> list[str]:
    """Parse and validate a comma-separated NEUROVEIL_CORS_ORIGINS value.

    - Unset/empty env falls back to ``default`` (local Vite origins).
    - Explicit non-empty env validates each origin strictly; wildcards ('*')
      and malformed origins are rejected with warnings.
    - If a non-empty env contains zero valid origins, fails closed to ``[]``.
    """
    if raw is None or not raw.strip():
        origins = list(default)
    else:
        origins = []
        seen: set[str] = set()
        for item in raw.split(","):
            candidate = item.strip()
            if not candidate:
                continue
            normalized = validate_cors_origin(candidate)
            if normalized is None:
                logger.warning("Ignoring invalid or unsafe CORS origin %r.", candidate)
                continue
            if normalized not in seen:
                seen.add(normalized)
                origins.append(normalized)
        if not origins:
            logger.warning(
                "NEUROVEIL_CORS_ORIGINS contained no valid origins; failing closed to empty list."
            )

    if allow_credentials and "*" in origins:
        raise ValueError("Wildcard CORS origin '*' cannot be combined with allow_credentials=True.")
    return origins


def generate_run_id() -> str:
    """Generate a cryptographically secure 128-bit hex run identifier."""
    return secrets.token_hex(16)


def generate_bench_id() -> str:
    """Generate a cryptographically secure 128-bit benchmark job identifier."""
    return f"bench-{secrets.token_hex(16)}"


def is_valid_identifier(value: str) -> bool:
    """Return True if value is a safe, well-formed run or benchmark identifier."""
    return bool(value and _SAFE_IDENTIFIER_RE.match(value))


def parse_trusted_proxies(raw: str | None) -> tuple[IPNetwork, ...]:
    """Parse a comma-separated list of trusted proxy IPs or CIDR ranges (fail closed).

    - Rejects wildcard networks (0.0.0.0/0 and ::/0, i.e., prefixlen == 0).
    - If any non-empty entry is invalid or a wildcard network, fails closed and
      returns an empty tuple rather than partially trusting a misconfigured list.
    - Preserves valid specific IPv4 and IPv6 addresses and CIDR ranges.
    """
    if raw is None or not raw.strip():
        return ()
    networks: list[IPNetwork] = []
    seen: set[str] = set()
    for item in raw.split(","):
        candidate = item.strip()
        if not candidate:
            continue
        try:
            net = ipaddress.ip_network(candidate, strict=False)
        except ValueError:
            logger.warning(
                "Invalid NEUROVEIL_TRUSTED_PROXIES entry detected; failing closed to empty allowlist."
            )
            return ()
        if net.prefixlen == 0:
            logger.warning(
                "Wildcard network (%s) is prohibited in NEUROVEIL_TRUSTED_PROXIES; "
                "failing closed to empty allowlist.",
                net,
            )
            return ()
        key = str(net)
        if key not in seen:
            seen.add(key)
            networks.append(net)
    return tuple(networks)


def get_direct_client_ip(request: Request) -> str:
    """Return the direct TCP socket peer IP, ignoring user-controlled forwarding headers."""
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


def resolve_client_ip(
    request: Request,
    *,
    trust_proxy_headers: bool = False,
    trusted_proxies: tuple[IPNetwork, ...] = (),
) -> str:
    """Resolve client IP safely for per-IP rate limiting.

    - By default (``trust_proxy_headers=False`` or empty ``trusted_proxies``),
      returns only the direct TCP socket peer IP.
    - When enabled AND the immediate socket peer belongs to ``trusted_proxies``,
      walks ``X-Forwarded-For`` right-to-left (skipping trusted proxies) and
      returns the first valid untrusted IP address. Malformed, empty, or
      ambiguous headers fall back safely to the direct peer IP.
    """
    peer_ip = get_direct_client_ip(request)
    if not trust_proxy_headers or not trusted_proxies or peer_ip == "unknown":
        return peer_ip

    try:
        peer_addr = ipaddress.ip_address(peer_ip)
    except ValueError:
        return peer_ip

    if not any(peer_addr in net for net in trusted_proxies):
        return peer_ip

    xff = request.headers.get("x-forwarded-for", "")
    if not xff.strip():
        return peer_ip

    hops = [part.strip() for part in xff.split(",") if part.strip()]
    if not hops:
        return peer_ip

    # Walk right-to-left so client-prepended spoofed entries cannot override
    # the real client IP appended by our trusted reverse proxy.
    for hop in reversed(hops):
        try:
            hop_addr = ipaddress.ip_address(hop)
        except ValueError:
            return peer_ip
        if any(hop_addr in net for net in trusted_proxies):
            continue
        return str(hop_addr)

    return peer_ip


class SlidingWindowRateLimiter:
    """Thread-safe, bounded-memory per-IP sliding-window rate limiter (per-process)."""

    def __init__(
        self,
        max_requests: int = DEFAULT_RATE_LIMIT_PER_MIN,
        window_seconds: float = DEFAULT_RATE_LIMIT_WINDOW_SEC,
        max_tracked_ips: int = DEFAULT_MAX_TRACKED_IPS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_requests = max(1, int(max_requests))
        self._window_seconds = max(1.0, float(window_seconds))
        self._max_tracked_ips = max(16, int(max_tracked_ips))
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    @property
    def max_requests(self) -> int:
        return self._max_requests

    @property
    def window_seconds(self) -> float:
        return self._window_seconds

    def _prune_expired_locked(self, now: float) -> None:
        cutoff = now - self._window_seconds
        stale_ips: list[str] = []
        for ip, ts_deque in self._buckets.items():
            while ts_deque and ts_deque[0] <= cutoff:
                ts_deque.popleft()
            if not ts_deque:
                stale_ips.append(ip)
        for ip in stale_ips:
            self._buckets.pop(ip, None)

    def check(self, client_ip: str) -> tuple[bool, int]:
        """Record a request if allowed; return (allowed, retry_after_seconds)."""
        now = self._clock()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._buckets.get(client_ip)
            if bucket is not None:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if not bucket:
                    self._buckets.pop(client_ip, None)
                    bucket = None

            if bucket is not None and len(bucket) >= self._max_requests:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self._window_seconds) - now))
                self._buckets.move_to_end(client_ip)
                return False, retry_after

            if bucket is None:
                # Periodically purge stale entries when table grows near capacity
                if len(self._buckets) >= self._max_tracked_ips:
                    self._prune_expired_locked(now)
                while len(self._buckets) >= self._max_tracked_ips:
                    self._buckets.popitem(last=False)
                bucket = deque()
                self._buckets[client_ip] = bucket

            bucket.append(now)
            self._buckets.move_to_end(client_ip)
            return True, 0

    def tracked_ip_count(self) -> int:
        """Return number of currently tracked IPs after pruning expired buckets."""
        with self._lock:
            self._prune_expired_locked(self._clock())
            return len(self._buckets)


class BoundedExecutionController:
    """Global CPU execution capacity controller shared by sync and async endpoints.

    Guarantees:
    - Active executions (sync + async combined) never exceed ``max_active``.
    - Queued pending async jobs never exceed ``max_pending``.
    - Backed by a fixed ``ThreadPoolExecutor(max_workers=max_active)`` so
      rejected submissions never create threads.
    - Capacity is always released on completion, exception, or submission error.
    """

    def __init__(
        self,
        max_active: int = DEFAULT_MAX_ACTIVE_JOBS,
        max_pending: int = DEFAULT_MAX_PENDING_JOBS,
    ) -> None:
        self._max_active = min(MAX_ACTIVE_HARD_LIMIT, max(1, int(max_active)))
        self._max_pending = min(MAX_PENDING_HARD_LIMIT, max(1, int(max_pending)))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active = 0
        self._pending = 0
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_active,
            thread_name_prefix="neuroveil-cpu",
        )
        atexit.register(self.shutdown)

    @property
    def max_active(self) -> int:
        return self._max_active

    @property
    def max_pending(self) -> int:
        return self._max_pending

    def stats(self) -> dict[str, int]:
        """Return a thread-safe snapshot of current execution capacity."""
        with self._cond:
            return {
                "active": self._active,
                "pending": self._pending,
                "max_active": self._max_active,
                "max_pending": self._max_pending,
            }

    def try_acquire_sync(self) -> bool:
        """Attempt non-blocking acquisition of an active CPU slot for sync endpoints."""
        with self._cond:
            if self._active >= self._max_active:
                return False
            self._active += 1
            return True

    def release_sync(self) -> None:
        """Release a previously acquired synchronous CPU slot."""
        with self._cond:
            if self._active > 0:
                self._active -= 1
                self._cond.notify()

    def submit_async(self, fn: Callable[[], None]) -> bool:
        """Submit a background job if pending capacity allows; return False if full.

        Rejects immediately without creating threads when pending >= max_pending
        or total in-flight (active + pending) >= max_active + max_pending.
        """
        with self._cond:
            if self._pending >= self._max_pending:
                return False
            if (self._active + self._pending) >= (self._max_active + self._max_pending):
                return False
            self._pending += 1

        def _wrapped() -> None:
            with self._cond:
                while self._active >= self._max_active:
                    self._cond.wait()
                self._pending -= 1
                self._active += 1
            try:
                fn()
            finally:
                with self._cond:
                    self._active -= 1
                    self._cond.notify()

        try:
            self._executor.submit(_wrapped)
        except Exception:
            # Release reserved pending slot if executor submission fails (e.g. shutdown)
            with self._cond:
                if self._pending > 0:
                    self._pending -= 1
                    self._cond.notify()
            raise
        return True

    def shutdown(self, wait: bool = False) -> None:
        """Shut down the underlying fixed thread pool cleanly."""
        self._executor.shutdown(wait=wait, cancel_futures=False)
