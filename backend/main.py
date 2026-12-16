"""FastAPI API contract for MODEL AUTOPSY.

Thin HTTP wrapper over autopsy_core. Expensive diagnostic and explanation
computations are executed off the blocking event loop via threadpool or the
local background job runner so the API stays responsive on CPU.
"""

from __future__ import annotations

import os
import platform
import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict
from typing import Any

import sklearn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import autopsy_core
from autopsy_core.adapters import DEMO_MODELS
from autopsy_core.bench import FAULT_INJECTORS, run_autopsy_bench
from autopsy_core.datasets import list_builtin_datasets
from autopsy_core.exceptions import AutopsyError, SchemaValidationError, UnsupportedTaskError
from autopsy_core.pipeline import RunArtifacts, run_autopsy_with_artifacts
from autopsy_core.report import export_run_json, render_html_report
from autopsy_core.schemas import RunConfig, RunResult, TaskType

DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"
_MAX_STORED_RUNS = 20


class ExplainRowRequest(BaseModel):
    """Request body for on-demand M5 Local Investigator explanation."""

    row_index: int = Field(..., ge=0)
    top_k: int = Field(default=5, ge=1, le=20)


class BenchRequest(BaseModel):
    """Request body for executing Autopsy Bench."""

    dataset_id: str = "synthetic_clean"
    model_type: str = "random_forest"
    seeds: list[int] = Field(default_factory=lambda: [42, 43])
    severity: float = Field(default=0.85, gt=0.0, le=1.0)
    fault_ids: list[str] | None = None


class _RunStore:
    """Thread-safe bounded in-memory store for completed runs and async job statuses."""

    def __init__(self, max_runs: int = _MAX_STORED_RUNS) -> None:
        self._lock = threading.Lock()
        self._max_runs = max_runs
        self._artifacts: OrderedDict[str, RunArtifacts] = OrderedDict()
        self._jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def set_job(
        self,
        run_id: str,
        status: str,
        error: str | None = None,
        stage: str | None = None,
        progress_pct: int | None = None,
    ) -> None:
        with self._lock:
            self._jobs[run_id] = {
                "run_id": run_id,
                "status": status,
                "stage": stage,
                "progress_pct": progress_pct,
                "error": error,
            }
            self._jobs.move_to_end(run_id)
            while len(self._jobs) > self._max_runs * 4:
                self._jobs.popitem(last=False)

    def get_job(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(run_id)
            return dict(job) if job is not None else None

    def put_artifacts(self, run_id: str, artifacts: RunArtifacts) -> None:
        with self._lock:
            self._artifacts[run_id] = artifacts
            self._artifacts.move_to_end(run_id)
            while len(self._artifacts) > self._max_runs:
                evicted_id, _ = self._artifacts.popitem(last=False)
                self._jobs.pop(evicted_id, None)
            self._jobs[run_id] = {
                "run_id": run_id,
                "status": "completed",
                "stage": "Completed all M1–M7 diagnostics and Root-Cause Engine.",
                "progress_pct": 100,
                "error": None,
            }
            self._jobs.move_to_end(run_id)

    def get_artifacts(self, run_id: str) -> RunArtifacts | None:
        with self._lock:
            art = self._artifacts.get(run_id)
            if art is not None:
                self._artifacts.move_to_end(run_id)
            return art


class _BenchStore:
    """Thread-safe bounded store for async Autopsy Bench jobs and results."""

    def __init__(self, max_results: int = 8) -> None:
        self._lock = threading.Lock()
        self._max_results = max_results
        self._jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._results: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def set_job(
        self,
        bench_id: str,
        status: str,
        stage: str | None = None,
        progress_pct: int | None = None,
        completed_trials: int = 0,
        total_trials: int = 0,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._jobs[bench_id] = {
                "bench_id": bench_id,
                "status": status,
                "stage": stage,
                "progress_pct": progress_pct,
                "completed_trials": completed_trials,
                "total_trials": total_trials,
                "error": error,
            }
            self._jobs.move_to_end(bench_id)
            while len(self._jobs) > self._max_results * 4:
                self._jobs.popitem(last=False)

    def get_job(self, bench_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(bench_id)
            return dict(job) if job is not None else None

    def put_result(self, bench_id: str, summary_dict: dict[str, Any], total_trials: int) -> None:
        with self._lock:
            self._results[bench_id] = summary_dict
            self._results.move_to_end(bench_id)
            while len(self._results) > self._max_results:
                evicted_id, _ = self._results.popitem(last=False)
                self._jobs.pop(evicted_id, None)
            self._jobs[bench_id] = {
                "bench_id": bench_id,
                "status": "completed",
                "stage": "Autopsy Bench completed.",
                "progress_pct": 100,
                "completed_trials": total_trials,
                "total_trials": total_trials,
                "error": None,
            }
            self._jobs.move_to_end(bench_id)

    def get_result(self, bench_id: str) -> dict[str, Any] | None:
        with self._lock:
            res = self._results.get(bench_id)
            if res is not None:
                self._results.move_to_end(bench_id)
            return res


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="NEUROVEIL API",
        version=autopsy_core.__version__,
        description="NEUROVEIL — See beyond the predictions. Local-first ML model diagnostic and investigation API (Binary Classification v1).",
    )
    store = _RunStore()
    bench_store = _BenchStore()
    # Limit concurrent heavy CPU jobs so a normal Windows laptop never thrashes
    cpu_semaphore = threading.Semaphore(2)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _validate_task(config: RunConfig) -> None:
        if config.task_type != TaskType.BINARY_CLASSIFICATION:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Task type {config.task_type.value!r} is not supported in v1. "
                    "NEUROVEIL v1 supports binary_classification only."
                ),
            )

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": autopsy_core.__version__,
            "demo_mode": DEMO_MODE,
            "supported_tasks": [TaskType.BINARY_CLASSIFICATION.value],
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
        }

    @app.get("/api/datasets")
    def get_datasets() -> list[dict[str, object]]:
        return [asdict(info) for info in list_builtin_datasets()]

    @app.get("/api/models")
    def get_models() -> list[dict[str, str]]:
        return [{"model_type": k, **v} for k, v in DEMO_MODELS.items()]

    @app.post("/api/runs", response_model=RunResult)
    async def create_run(config: RunConfig) -> RunResult:
        """Execute a diagnostic run off the event loop and cache artifacts for row investigation."""
        _validate_task(config)
        run_id = str(uuid.uuid4())[:8]
        try:
            artifacts = await run_in_threadpool(
                run_autopsy_with_artifacts, config=config, run_id=run_id
            )
            store.put_artifacts(run_id, artifacts)
            return artifacts.result
        except (UnsupportedTaskError, SchemaValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except AutopsyError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/runs/async", status_code=202)
    async def create_run_async(config: RunConfig) -> dict[str, Any]:
        """Submit a non-blocking background diagnostic run and return its run_id for polling."""
        _validate_task(config)
        run_id = str(uuid.uuid4())[:8]
        store.set_job(
            run_id,
            status="queued",
            stage="Queued diagnostic job...",
            progress_pct=10,
        )

        def _worker() -> None:
            with cpu_semaphore:
                store.set_job(
                    run_id,
                    status="running",
                    stage="Loading dataset, training pipeline & running M1–M7 + Root-Cause Engine...",
                    progress_pct=45,
                )
                try:
                    artifacts = run_autopsy_with_artifacts(config=config, run_id=run_id)
                    store.put_artifacts(run_id, artifacts)
                except Exception as exc:  # noqa: BLE001
                    store.set_job(
                        run_id,
                        status="failed",
                        stage="Diagnostic run failed.",
                        progress_pct=100,
                        error=str(exc),
                    )

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return {"run_id": run_id, "status": "queued"}

    @app.get("/api/runs/{run_id}/status")
    def get_run_status(run_id: str) -> dict[str, Any]:
        job = store.get_job(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
        return job

    @app.get("/api/runs/{run_id}", response_model=RunResult)
    def get_run_result(run_id: str) -> RunResult:
        art = store.get_artifacts(run_id)
        if art is None:
            job = store.get_job(run_id)
            if job is not None and job["status"] in ("queued", "running"):
                raise HTTPException(status_code=202, detail=f"Run {run_id!r} is still {job['status']}.")
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
        return art.result

    @app.post("/api/runs/{run_id}/explain-row")
    async def explain_run_row(run_id: str, req: ExplainRowRequest) -> dict[str, Any]:
        """Run on-demand M5 Local Investigator (SHAP + 5-seed LIME + Trust Indicator) off-loop."""
        art = store.get_artifacts(run_id)
        if art is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
        try:
            return await run_in_threadpool(
                art.explain_row, row_index=req.row_index, top_k=req.top_k
            )
        except IndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except AutopsyError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/report.html", response_class=HTMLResponse)
    def get_run_report_html(run_id: str) -> HTMLResponse:
        art = store.get_artifacts(run_id)
        if art is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
        return HTMLResponse(content=render_html_report(art.result))

    @app.get("/api/runs/{run_id}/report.json")
    def get_run_report_json(run_id: str) -> Response:
        art = store.get_artifacts(run_id)
        if art is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
        return Response(content=export_run_json(art.result), media_type="application/json")

    @app.get("/api/bench/injectors")
    def list_bench_injectors() -> list[dict[str, Any]]:
        return [{"fault_id": k, **v} for k, v in FAULT_INJECTORS.items()]

    @app.post("/api/bench/run")
    async def execute_bench(req: BenchRequest) -> dict[str, Any]:
        try:
            summary = await run_in_threadpool(
                run_autopsy_bench,
                dataset_id=req.dataset_id,
                model_type=req.model_type,
                seeds=tuple(req.seeds),
                severity=req.severity,
                fault_ids=tuple(req.fault_ids) if req.fault_ids else None,
            )
            return summary.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bench/run/async", status_code=202)
    async def execute_bench_async(req: BenchRequest) -> dict[str, Any]:
        """Submit a non-blocking Autopsy Bench job with live per-trial progress tracking."""
        n_faults = len(req.fault_ids) if req.fault_ids else len(FAULT_INJECTORS)
        total_trials = len(req.seeds) * (1 + n_faults)
        bench_id = f"bench-{str(uuid.uuid4())[:8]}"
        bench_store.set_job(
            bench_id,
            status="queued",
            stage="Queued Autopsy Bench job...",
            progress_pct=2,
            completed_trials=0,
            total_trials=total_trials,
        )

        def _bench_worker() -> None:
            with cpu_semaphore:
                def _on_progress(done: int, total: int, stage: str) -> None:
                    pct = max(5, min(95, round((done / max(1, total)) * 100)))
                    bench_store.set_job(
                        bench_id,
                        status="running",
                        stage=f"Trial {done + 1}/{total}: {stage}",
                        progress_pct=pct,
                        completed_trials=done,
                        total_trials=total,
                    )

                try:
                    summary = run_autopsy_bench(
                        dataset_id=req.dataset_id,
                        model_type=req.model_type,
                        seeds=tuple(req.seeds),
                        severity=req.severity,
                        fault_ids=tuple(req.fault_ids) if req.fault_ids else None,
                        progress_callback=_on_progress,
                    )
                    bench_store.put_result(bench_id, summary.to_dict(), total_trials=total_trials)
                except Exception as exc:  # noqa: BLE001
                    bench_store.set_job(
                        bench_id,
                        status="failed",
                        stage="Autopsy Bench failed.",
                        progress_pct=100,
                        completed_trials=0,
                        total_trials=total_trials,
                        error=str(exc),
                    )

        threading.Thread(target=_bench_worker, daemon=True).start()
        return {"bench_id": bench_id, "status": "queued", "total_trials": total_trials}

    @app.get("/api/bench/{bench_id}/status")
    def get_bench_status(bench_id: str) -> dict[str, Any]:
        job = bench_store.get_job(bench_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Autopsy Bench job {bench_id!r} not found.")
        return job

    @app.get("/api/bench/{bench_id}")
    def get_bench_result(bench_id: str) -> dict[str, Any]:
        res = bench_store.get_result(bench_id)
        if res is None:
            job = bench_store.get_job(bench_id)
            if job is not None and job["status"] in ("queued", "running"):
                raise HTTPException(
                    status_code=202,
                    detail=f"Autopsy Bench job {bench_id!r} is still {job['status']}.",
                )
            raise HTTPException(status_code=404, detail=f"Autopsy Bench job {bench_id!r} not found.")
        return res

    return app


app = create_app()
