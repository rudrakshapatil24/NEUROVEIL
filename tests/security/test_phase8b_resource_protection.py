"""Phase 8B security tests: resource exhaustion protection.

Covers:
1. Per-IP sliding-window rate limiting (direct-socket IP only; ignores forged
   X-Forwarded-For / X-Real-IP / Forwarded headers; thread safety; bounded
   memory cleanup; health/metadata endpoints exempt).
2. Bounded background execution (max_active=2, max_pending=4, immediate HTTP 429
   rejection without spawning threads, clean capacity release on completion,
   exception, and executor submission failure).
3. Synchronous endpoint protection (POST /api/runs and POST /api/bench/run share
   the global active CPU capacity and fail fast with HTTP 503 + Retry-After).
4. Benchmark seed list validation (1..10 seeds enforced; empty/excessive/malformed
   lists rejected with HTTP 422).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend import main as backend_main
from backend.main import BenchRequest, create_app
from backend.security import (
    BoundedExecutionController,
    SlidingWindowRateLimiter,
)


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# 1. Per-IP Sliding-Window Rate Limiter (Unit + API)
# ---------------------------------------------------------------------------


def test_rate_limiter_allows_within_limit_and_blocks_beyond() -> None:
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60.0, clock=clock)

    for _ in range(3):
        allowed, retry_after = limiter.check("10.0.0.1")
        assert allowed is True
        assert retry_after == 0

    allowed, retry_after = limiter.check("10.0.0.1")
    assert allowed is False
    assert retry_after >= 1

    # Advancing past the window allows requests again
    clock.advance(61.0)
    allowed, retry_after = limiter.check("10.0.0.1")
    assert allowed is True
    assert retry_after == 0


def test_rate_limiter_isolates_distinct_ips() -> None:
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0, clock=clock)

    assert limiter.check("10.0.0.1")[0] is True
    assert limiter.check("10.0.0.1")[0] is True
    assert limiter.check("10.0.0.1")[0] is False

    # Different direct IP has its own bucket
    assert limiter.check("10.0.0.2")[0] is True
    assert limiter.check("10.0.0.2")[0] is True
    assert limiter.check("10.0.0.2")[0] is False


def test_rate_limiter_prunes_expired_and_bounds_memory() -> None:
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(
        max_requests=5,
        window_seconds=30.0,
        max_tracked_ips=16,
        clock=clock,
    )

    for i in range(25):
        allowed, _ = limiter.check(f"192.168.1.{i}")
        assert allowed is True
    assert limiter.tracked_ip_count() <= 16

    # After window elapses, all stale entries are pruned
    clock.advance(31.0)
    assert limiter.tracked_ip_count() == 0


def test_rate_limiter_is_thread_safe() -> None:
    limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60.0)
    results: list[bool] = []
    lock = threading.Lock()

    def _hit() -> None:
        ok, _ = limiter.check("127.0.0.1")
        with lock:
            results.append(ok)

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_hit) for _ in range(50)]
        for f in futs:
            f.result()

    assert sum(results) == 20
    assert results.count(False) == 30


def test_api_rate_limit_blocks_excess_and_ignores_spoofed_forwarding_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clients cannot bypass per-IP limits by rotating X-Forwarded-For / X-Real-IP."""
    app = create_app(rate_limit_per_min=2, max_active_jobs=2, max_pending_jobs=4)
    # Stub heavy sync runner so test is instant and deterministic
    monkeypatch.setattr(
        backend_main,
        "run_autopsy_with_artifacts",
        lambda config, run_id=None, **kw: type(
            "_FakeArt", (), {"result": {"run_id": run_id or "stub", "ok": True}}
        )(),
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/api/runs/async",
            json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            headers={"X-Forwarded-For": "1.1.1.1"},
        )
        r2 = client.post(
            "/api/runs/async",
            json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            headers={"X-Forwarded-For": "2.2.2.2", "X-Real-IP": "3.3.3.3"},
        )
        # 3rd request with brand-new spoofed forwarding headers MUST still be blocked
        r3 = client.post(
            "/api/runs/async",
            json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            headers={
                "X-Forwarded-For": "9.9.9.9",
                "X-Real-IP": "8.8.8.8",
                "Forwarded": "for=7.7.7.7",
            },
        )
        assert r1.status_code == 202
        assert r2.status_code == 202
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers
        assert int(r3.headers["Retry-After"]) >= 1

        # Health and read-only metadata endpoints MUST remain accessible (not rate-limited)
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/datasets").status_code == 200
        assert client.get("/api/models").status_code == 200
        assert client.get("/api/bench/injectors").status_code == 200
        # Status polling MUST remain accessible
        run_id = r1.json()["run_id"]
        assert client.get(f"/api/runs/{run_id}/status").status_code == 200


# ---------------------------------------------------------------------------
# 2. Bounded Background Execution Controller (Unit + API)
# ---------------------------------------------------------------------------


def test_bounded_controller_enforces_active_and_pending_caps_without_extra_threads() -> None:
    ctrl = BoundedExecutionController(max_active=2, max_pending=4)
    started = threading.Barrier(2)
    release = threading.Event()
    max_observed_active = 0
    active_now = 0
    obs_lock = threading.Lock()
    completed = threading.Event()
    done_count = 0

    def _job() -> None:
        nonlocal max_observed_active, active_now, done_count
        with obs_lock:
            active_now += 1
            max_observed_active = max(max_observed_active, active_now)
        try:
            if not release.is_set():
                try:
                    started.wait(timeout=2.0)
                except threading.BrokenBarrierError:
                    pass
                release.wait(timeout=5.0)
        finally:
            with obs_lock:
                active_now -= 1
                done_count += 1
                if done_count == 6:
                    completed.set()

    try:
        # Submit 2 active jobs and wait until both are running inside workers
        assert ctrl.submit_async(_job) is True
        assert ctrl.submit_async(_job) is True
        deadline = time.monotonic() + 2.0
        while ctrl.stats()["active"] < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ctrl.stats()["active"] == 2
        assert ctrl.stats()["pending"] == 0

        # Submit 4 pending jobs (fills pending queue to max_pending=4)
        for _ in range(4):
            assert ctrl.submit_async(_job) is True
        assert ctrl.stats()["active"] == 2
        assert ctrl.stats()["pending"] == 4

        threads_before = threading.active_count()
        # 7th submission MUST be rejected immediately without spawning threads
        for _ in range(10):
            assert ctrl.submit_async(_job) is False
        assert threading.active_count() <= threads_before
        assert ctrl.stats()["pending"] == 4

        # Release jobs and verify all capacity returns to zero
        release.set()
        assert completed.wait(timeout=5.0)
        deadline = time.monotonic() + 2.0
        while (ctrl.stats()["active"] > 0 or ctrl.stats()["pending"] > 0) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ctrl.stats()["active"] == 0
        assert ctrl.stats()["pending"] == 0
        assert max_observed_active == 2
    finally:
        release.set()
        ctrl.shutdown(wait=True)


def test_bounded_controller_releases_capacity_after_worker_exception() -> None:
    ctrl = BoundedExecutionController(max_active=2, max_pending=4)
    ran = threading.Event()

    def _boom() -> None:
        try:
            raise RuntimeError("simulated worker crash")
        finally:
            ran.set()

    try:
        assert ctrl.submit_async(_boom) is True
        assert ran.wait(timeout=3.0)
        deadline = time.monotonic() + 2.0
        while ctrl.stats()["active"] > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ctrl.stats()["active"] == 0
        assert ctrl.stats()["pending"] == 0

        # Subsequent jobs still execute cleanly
        ok_evt = threading.Event()
        assert ctrl.submit_async(ok_evt.set) is True
        assert ok_evt.wait(timeout=3.0)
    finally:
        ctrl.shutdown(wait=True)


def test_bounded_controller_releases_pending_on_executor_submit_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl = BoundedExecutionController(max_active=2, max_pending=4)

    def _fail_submit(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("executor unavailable")

    monkeypatch.setattr(ctrl._executor, "submit", _fail_submit)
    try:
        with pytest.raises(RuntimeError, match="executor unavailable"):
            ctrl.submit_async(lambda: None)
        assert ctrl.stats()["pending"] == 0
        assert ctrl.stats()["active"] == 0
    finally:
        ctrl.shutdown(wait=False)


def test_api_async_queue_exhaustion_returns_429_and_cleans_up_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100, max_active_jobs=1, max_pending_jobs=1)
    entered = threading.Event()
    release = threading.Event()

    def _slow_run(config: Any, run_id: str | None = None, **kw: Any) -> Any:
        entered.set()
        release.wait(timeout=5.0)
        return type("_FakeArt", (), {"result": {"run_id": run_id or "stub"}})()

    monkeypatch.setattr(backend_main, "run_autopsy_with_artifacts", _slow_run)

    try:
        with TestClient(app) as client:
            # 1st job occupies the single active slot
            r1 = client.post(
                "/api/runs/async",
                json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            )
            assert r1.status_code == 202
            assert entered.wait(timeout=3.0)

            # 2nd job occupies the single pending slot
            r2 = client.post(
                "/api/runs/async",
                json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            )
            assert r2.status_code == 202

            # 3rd job exceeds max_active(1) + max_pending(1) -> immediate HTTP 429
            r3 = client.post(
                "/api/runs/async",
                json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            )
            assert r3.status_code == 429
            assert "Retry-After" in r3.headers
            assert "queue is full" in r3.json()["detail"].lower()

            # Prove zero orphaned queued job records remain in the run store
            expected_ids = {r1.json()["run_id"], r2.json()["run_id"]}
            assert set(app.state.run_store._jobs.keys()) == expected_ids
    finally:
        release.set()


# ---------------------------------------------------------------------------
# 3. Synchronous Endpoint Protection (POST /api/runs & POST /api/bench/run)
# ---------------------------------------------------------------------------


def test_sync_endpoints_respect_global_active_limit_and_return_503_when_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100, max_active_jobs=1, max_pending_jobs=2)
    ctrl: BoundedExecutionController = app.state.exec_controller

    # Hold the only active CPU slot
    assert ctrl.try_acquire_sync() is True
    try:
        with TestClient(app) as client:
            r_run = client.post(
                "/api/runs",
                json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            )
            assert r_run.status_code == 503
            assert "Retry-After" in r_run.headers

            r_bench = client.post(
                "/api/bench/run",
                json={
                    "dataset_id": "breast_cancer",
                    "model_type": "logistic_regression",
                    "seeds": [42],
                },
            )
            assert r_bench.status_code == 503
            assert "Retry-After" in r_bench.headers
    finally:
        ctrl.release_sync()

    # Once released, sync endpoint acquires and releases slot even on error
    def _boom_bench(**kwargs: Any) -> Any:
        raise ValueError("simulated bad bench input")

    monkeypatch.setattr(backend_main, "run_autopsy_bench", _boom_bench)
    with TestClient(app) as client:
        r_err = client.post(
            "/api/bench/run",
            json={
                "dataset_id": "breast_cancer",
                "model_type": "logistic_regression",
                "seeds": [42],
            },
        )
        assert r_err.status_code == 400
    assert ctrl.stats()["active"] == 0


# ---------------------------------------------------------------------------
# 4. Benchmark Seed Limit Validation (1..10)
# ---------------------------------------------------------------------------


def test_bench_request_seed_validation() -> None:
    # 1 seed and 10 seeds are valid
    req_one = BenchRequest(seeds=[42])
    assert len(req_one.seeds) == 1
    req_ten = BenchRequest(seeds=list(range(10)))
    assert len(req_ten.seeds) == 10

    app = create_app(rate_limit_per_min=100)
    with TestClient(app) as client:
        # 11 seeds rejected on both sync and async bench endpoints
        payload_11 = {
            "dataset_id": "breast_cancer",
            "model_type": "logistic_regression",
            "seeds": list(range(11)),
        }
        assert client.post("/api/bench/run", json=payload_11).status_code == 422
        assert client.post("/api/bench/run/async", json=payload_11).status_code == 422

        # Empty seeds list rejected
        payload_empty = {
            "dataset_id": "breast_cancer",
            "model_type": "logistic_regression",
            "seeds": [],
        }
        assert client.post("/api/bench/run", json=payload_empty).status_code == 422
        assert client.post("/api/bench/run/async", json=payload_empty).status_code == 422

        # Malformed seeds list rejected
        payload_bad = {
            "dataset_id": "breast_cancer",
            "model_type": "logistic_regression",
            "seeds": ["not-an-int"],
        }
        assert client.post("/api/bench/run/async", json=payload_bad).status_code == 422


# ---------------------------------------------------------------------------
# 5. Hard Execution Ceilings, Live Contention & Additional Endpoint Coverage
# ---------------------------------------------------------------------------


def test_hard_execution_ceilings_cannot_be_exceeded_by_env_or_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Excessive env vars must be clamped to hard ceilings (2 active, 4 pending)
    monkeypatch.setenv("NEUROVEIL_MAX_ACTIVE_JOBS", "8")
    monkeypatch.setenv("NEUROVEIL_MAX_PENDING_JOBS", "32")
    app_high = create_app()
    assert app_high.state.exec_controller.max_active == 2
    assert app_high.state.exec_controller.max_pending == 4

    # Invalid / non-positive env vars must safely fall back to defaults (2, 4)
    for bad in ("not-a-number", "0", "-5"):
        monkeypatch.setenv("NEUROVEIL_MAX_ACTIVE_JOBS", bad)
        monkeypatch.setenv("NEUROVEIL_MAX_PENDING_JOBS", bad)
        app_bad = create_app()
        assert app_bad.state.exec_controller.max_active == 2
        assert app_bad.state.exec_controller.max_pending == 4

    # Lower valid values below hard ceilings remain configurable
    monkeypatch.setenv("NEUROVEIL_MAX_ACTIVE_JOBS", "1")
    monkeypatch.setenv("NEUROVEIL_MAX_PENDING_JOBS", "2")
    app_low = create_app()
    assert app_low.state.exec_controller.max_active == 1
    assert app_low.state.exec_controller.max_pending == 2

    # Controller itself enforces hard ceilings even if passed directly
    ctrl = BoundedExecutionController(max_active=99, max_pending=99)
    try:
        assert ctrl.max_active == 2
        assert ctrl.max_pending == 4
    finally:
        ctrl.shutdown(wait=False)

    # create_app keyword args also cannot bypass hard ceilings
    app_kw = create_app(max_active_jobs=10, max_pending_jobs=50)
    assert app_kw.state.exec_controller.max_active == 2
    assert app_kw.state.exec_controller.max_pending == 4


def test_live_sync_and_async_contention_shares_global_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Part A: Running async job blocks synchronous POST /api/runs with HTTP 503
    app = create_app(rate_limit_per_min=100, max_active_jobs=1, max_pending_jobs=2)
    async_entered = threading.Event()
    async_release = threading.Event()

    def _blocking_run(config: Any, run_id: str | None = None, **kw: Any) -> Any:
        async_entered.set()
        async_release.wait(timeout=5.0)
        return type("_FakeArt", (), {"result": {"run_id": run_id or "stub"}})()

    monkeypatch.setattr(backend_main, "run_autopsy_with_artifacts", _blocking_run)

    try:
        with TestClient(app) as client:
            r_async = client.post(
                "/api/runs/async",
                json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            )
            assert r_async.status_code == 202
            assert async_entered.wait(timeout=3.0)

            r_sync = client.post(
                "/api/runs",
                json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
            )
            assert r_sync.status_code == 503
            assert "Retry-After" in r_sync.headers
    finally:
        async_release.set()

    # Wait for async slot to drain cleanly
    ctrl: BoundedExecutionController = app.state.exec_controller
    deadline = time.monotonic() + 3.0
    while ctrl.stats()["active"] > 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ctrl.stats()["active"] == 0

    # Part B: Held sync slot prevents a submitted async worker from starting until released
    worker_started = threading.Event()
    worker_done = threading.Event()
    assert ctrl.try_acquire_sync() is True
    try:
        def _queued_fn() -> None:
            worker_started.set()
            worker_done.set()

        assert ctrl.submit_async(_queued_fn) is True
        # Give worker thread a moment to reach condition wait; it must NOT start yet
        assert worker_started.wait(timeout=0.15) is False
        assert ctrl.stats()["active"] == 1
        assert ctrl.stats()["pending"] == 1
    finally:
        ctrl.release_sync()

    assert worker_done.wait(timeout=3.0)
    deadline = time.monotonic() + 2.0
    while (ctrl.stats()["active"] > 0 or ctrl.stats()["pending"] > 0) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ctrl.stats()["active"] == 0
    assert ctrl.stats()["pending"] == 0


def test_api_executor_submission_failure_returns_503_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(rate_limit_per_min=100, max_active_jobs=2, max_pending_jobs=4)
    ctrl: BoundedExecutionController = app.state.exec_controller

    def _fail_submit(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated executor failure")

    monkeypatch.setattr(ctrl._executor, "submit", _fail_submit)

    with TestClient(app) as client:
        resp = client.post(
            "/api/runs/async",
            json={"dataset_id": "breast_cancer", "model_type": "logistic_regression"},
        )
        assert resp.status_code == 503
        assert "Retry-After" in resp.headers
        assert len(app.state.run_store._jobs) == 0
        assert ctrl.stats()["active"] == 0
        assert ctrl.stats()["pending"] == 0


def test_validate_compatibility_endpoint_is_rate_limited() -> None:
    app = create_app(rate_limit_per_min=2)
    payload = {
        "model_upload_id": "nonexistent-model",
        "eval_upload_id": "nonexistent-eval",
        "target_col": "target",
    }
    with TestClient(app) as client:
        r1 = client.post("/api/uploads/validate-compatibility", json=payload)
        r2 = client.post("/api/uploads/validate-compatibility", json=payload)
        r3 = client.post("/api/uploads/validate-compatibility", json=payload)
        # First two reach handler (404 because uploads do not exist); 3rd is rate-limited
        assert r1.status_code == 404
        assert r2.status_code == 404
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers


def test_explain_row_respects_global_cpu_capacity_and_releases_on_exit() -> None:
    app = create_app(rate_limit_per_min=100, max_active_jobs=1, max_pending_jobs=2)
    ctrl: BoundedExecutionController = app.state.exec_controller

    class _FakeArtifacts:
        def __init__(self) -> None:
            self.result: dict[str, Any] = {"run_id": "r-exp"}

        def explain_row(self, row_index: int, top_k: int = 5) -> dict[str, Any]:
            if row_index == 999:
                raise IndexError("row out of range")
            return {"row_index": row_index, "top_k": top_k, "ok": True}

    app.state.run_store.put_artifacts("r-exp", _FakeArtifacts())

    with TestClient(app) as client:
        # When active CPU slot is occupied, explain-row fails fast with 503
        assert ctrl.try_acquire_sync() is True
        try:
            r_busy = client.post(
                "/api/runs/r-exp/explain-row",
                json={"row_index": 0, "top_k": 5},
            )
            assert r_busy.status_code == 503
            assert "Retry-After" in r_busy.headers
        finally:
            ctrl.release_sync()

        # When capacity is free, explain-row succeeds and releases slot
        r_ok = client.post(
            "/api/runs/r-exp/explain-row",
            json={"row_index": 0, "top_k": 5},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["ok"] is True
        assert ctrl.stats()["active"] == 0

        # On handler exception (400 IndexError), slot is still released cleanly
        r_err = client.post(
            "/api/runs/r-exp/explain-row",
            json={"row_index": 999, "top_k": 5},
        )
        assert r_err.status_code == 400
        assert ctrl.stats()["active"] == 0
