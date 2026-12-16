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
from pathlib import Path
from typing import Annotated, Any

import sklearn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import autopsy_core
from autopsy_core.adapters import (
    DEMO_MODELS,
    MAX_MODEL_FILE_BYTES,
    DemoTrainer,
    LoadedModelArtifact,
    ModelAdapter,
    load_model_securely,
    validate_byom_compatibility,
)
from autopsy_core.bench import FAULT_INJECTORS, run_autopsy_bench
from autopsy_core.datasets import (
    MAX_CSV_FILE_BYTES,
    list_builtin_datasets,
    load_byom_evaluation_dataset,
    load_custom_binary_dataset,
    profile_csv,
)
from autopsy_core.exceptions import (
    AutopsyError,
    ModelLoadSecurityError,
    SchemaValidationError,
    UnsupportedTaskError,
)
from autopsy_core.pipeline import RunArtifacts, run_autopsy_with_artifacts
from autopsy_core.report import export_run_json, render_html_report
from autopsy_core.schemas import (
    ByomRunRequest,
    CompatibilityCheckRequest,
    CompatibilityCheckResult,
    CustomTrainRunRequest,
    RunConfig,
    RunResult,
    TaskType,
    UploadedDatasetProfile,
    UploadedModelProfile,
)
from backend.upload_store import UploadStore, UploadTooLargeError, UploadValidationError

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


def create_app(demo_mode: bool | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    is_demo_mode = DEMO_MODE if demo_mode is None else bool(demo_mode)
    app = FastAPI(
        title="NEUROVEIL API",
        version=autopsy_core.__version__,
        description="NEUROVEIL — See beyond the predictions. Local-first ML model diagnostic and investigation API (Binary Classification v1).",
    )
    store = _RunStore()
    bench_store = _BenchStore()
    upload_store = UploadStore()
    # Limit concurrent heavy CPU jobs so a normal Windows laptop never thrashes
    cpu_semaphore = threading.Semaphore(2)

    def _require_uploads_allowed() -> None:
        if is_demo_mode:
            raise HTTPException(
                status_code=403,
                detail=(
                    "Custom dataset and model uploads are disabled in DEMO_MODE. "
                    "Run NEUROVEIL locally with DEMO_MODE=false to enable uploads."
                ),
            )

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
            "demo_mode": is_demo_mode,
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

    # --- Phase 6: Stage 2 Custom Dataset & Secure BYOM Endpoints ---

    @app.post("/api/uploads/csv", response_model=UploadedDatasetProfile)
    async def upload_csv(
        file: Annotated[UploadFile, File(...)],
        role: Annotated[str, Form()] = "dataset",
    ) -> UploadedDatasetProfile:
        """Upload and profile a custom CSV (dataset, BYOM eval, or optional BYOM train)."""
        _require_uploads_allowed()
        if role not in ("dataset", "eval", "train"):
            raise HTTPException(status_code=400, detail=f"Invalid CSV role {role!r}.")
        try:
            staged = await upload_store.save_upload(
                file,
                kind="csv",
                role=role,
                allowed_extensions=("csv",),
                max_bytes=MAX_CSV_FILE_BYTES,
            )
        except UploadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UploadValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            return await run_in_threadpool(
                profile_csv,
                staged.file_path,
                upload_id=staged.upload_id,
                display_filename=staged.display_filename,
                role=role,  # type: ignore[arg-type]
                expires_at_utc=staged.expires_at_utc,
            )
        except (SchemaValidationError, UnsupportedTaskError) as exc:
            upload_store.delete(staged.upload_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/uploads/model", response_model=UploadedModelProfile)
    async def upload_model(
        file: Annotated[UploadFile, File(...)],
        allow_unsafe_pickle: Annotated[bool, Form()] = False,
    ) -> UploadedModelProfile:
        """Upload, security-scan, and inspect a trained binary classification model."""
        _require_uploads_allowed()
        try:
            staged = await upload_store.save_upload(
                file,
                kind="model",
                role="model",
                allowed_extensions=("skops", "joblib", "pkl"),
                max_bytes=MAX_MODEL_FILE_BYTES,
            )
        except UploadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UploadValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            artifact = await run_in_threadpool(
                load_model_securely,
                staged.file_path,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
        except ModelLoadSecurityError as exc:
            upload_store.delete(staged.upload_id)
            status_code = 403 if "explicit unsafe-loading" in str(exc) else 422
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        except (SchemaValidationError, UnsupportedTaskError) as exc:
            upload_store.delete(staged.upload_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        upload_store.attach_artifact(staged.upload_id, artifact)
        temp_adapter = ModelAdapter(
            estimator=artifact.estimator,
            feature_names=artifact.expected_features or [f"f{i}" for i in range(artifact.n_features_expected or 1)],
            model_name=Path(staged.display_filename).stem,
            source=f"byom_{artifact.format}" if artifact.format != "pkl" else "byom_pickle",  # type: ignore[arg-type]
            model_sha256=artifact.sha256,
            saved_sklearn_version=artifact.saved_sklearn_version,
            security_warnings=artifact.warnings,
        )
        return UploadedModelProfile(
            model_upload_id=staged.upload_id,
            filename=staged.display_filename,
            format=artifact.format,
            sha256=artifact.sha256,
            file_size_bytes=artifact.file_size_bytes,
            security_status=artifact.security_status,
            trusted_types_checked=artifact.trusted_types_checked,
            warnings=artifact.warnings,
            model_metadata=temp_adapter.extract_metadata(),
            expected_features=artifact.expected_features,
            n_features_expected=artifact.n_features_expected,
            classes=[str(c) for c in artifact.classes],
            sklearn_version_match=artifact.sklearn_version_match,
            expires_at_utc=staged.expires_at_utc,
        )

    @app.post("/api/uploads/validate-compatibility", response_model=CompatibilityCheckResult)
    async def validate_compatibility(req: CompatibilityCheckRequest) -> CompatibilityCheckResult:
        """Validate uploaded model + labelled evaluation CSV (+ optional training CSV)."""
        _require_uploads_allowed()
        model_rec = upload_store.get(req.model_upload_id, expected_kind="model")
        if model_rec is None or not isinstance(model_rec.artifact, LoadedModelArtifact):
            raise HTTPException(
                status_code=404,
                detail="Staged model upload not found or expired. Please re-upload the model.",
            )
        eval_rec = upload_store.get(req.eval_upload_id, expected_kind="csv")
        if eval_rec is None:
            raise HTTPException(
                status_code=404,
                detail="Staged evaluation CSV not found or expired. Please re-upload the CSV.",
            )
        train_path = None
        if req.train_upload_id:
            train_rec = upload_store.get(req.train_upload_id, expected_kind="csv")
            if train_rec is None:
                raise HTTPException(
                    status_code=404,
                    detail="Staged reference training CSV not found or expired. Please re-upload it.",
                )
            train_path = train_rec.file_path

        return await run_in_threadpool(
            validate_byom_compatibility,
            model_rec.artifact,
            eval_rec.file_path,
            target_col=req.target_col,
            positive_label=req.positive_label,
            feature_mapping=req.feature_mapping,
            ordered_features=req.ordered_features,
            train_path=train_path,
        )

    @app.delete("/api/uploads/{upload_id}")
    def delete_upload(upload_id: str) -> dict[str, bool]:
        _require_uploads_allowed()
        deleted = upload_store.delete(upload_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Upload {upload_id!r} not found.")
        return {"deleted": True}

    @app.post("/api/runs/custom/async", status_code=202)
    async def create_custom_train_run_async(req: CustomTrainRunRequest) -> dict[str, Any]:
        """Workflow A: Split uploaded CSV leak-free, train classifier, and run M1–M8."""
        _require_uploads_allowed()
        if req.task_type != TaskType.BINARY_CLASSIFICATION:
            raise HTTPException(
                status_code=400,
                detail="NEUROVEIL v1 strictly supports binary_classification only.",
            )
        csv_rec = upload_store.get(req.upload_id, expected_kind="csv")
        if csv_rec is None:
            raise HTTPException(
                status_code=404,
                detail="Staged CSV upload not found or expired. Please re-upload your CSV.",
            )

        run_id = str(uuid.uuid4())[:8]
        store.set_job(
            run_id,
            status="queued",
            stage="Queued custom dataset training & diagnostic run...",
            progress_pct=10,
        )

        def _worker() -> None:
            with cpu_semaphore:
                store.set_job(
                    run_id,
                    status="running",
                    stage="Validating custom CSV, training leak-free pipeline & running M1–M7 + Root-Cause Engine...",
                    progress_pct=45,
                )
                try:
                    ds = load_custom_binary_dataset(
                        csv_rec.file_path,
                        target_col=req.target_col,
                        display_name=csv_rec.display_filename,
                        dataset_id=f"custom:{csv_rec.upload_id}",
                        positive_label=req.positive_label,
                        drop_columns=req.drop_columns,
                        sensitive_features=req.sensitive_features,
                        test_size=req.test_size,
                        random_state=req.random_state,
                    )
                    adapter = DemoTrainer.train(
                        dataset=ds,
                        model_type=req.model_type,
                        random_state=req.random_state,
                        max_categories=50,
                    )
                    cfg = RunConfig(
                        dataset_id=ds.metadata.dataset_id,
                        model_type=req.model_type,
                        workflow="custom_train",
                        task_type=req.task_type,
                        test_size=req.test_size,
                        random_state=req.random_state,
                        decision_threshold=req.decision_threshold,
                        sensitive_features=req.sensitive_features or None,
                        drop_columns=req.drop_columns,
                        shap_max_background=req.shap_max_background,
                        shap_max_eval_rows=req.shap_max_eval_rows,
                        lime_num_samples=req.lime_num_samples,
                        lime_n_seeds=req.lime_n_seeds,
                        n_bootstrap=req.n_bootstrap,
                        min_subgroup_size=req.min_subgroup_size,
                    )
                    artifacts = run_autopsy_with_artifacts(
                        config=cfg, dataset=ds, adapter=adapter, run_id=run_id
                    )
                    store.put_artifacts(run_id, artifacts)
                except Exception as exc:  # noqa: BLE001
                    store.set_job(
                        run_id,
                        status="failed",
                        stage="Custom diagnostic run failed.",
                        progress_pct=100,
                        error=str(exc),
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return {"run_id": run_id, "status": "queued"}

    @app.post("/api/runs/byom/async", status_code=202)
    async def create_byom_run_async(req: ByomRunRequest) -> dict[str, Any]:
        """Workflow B: Validate uploaded model + labelled eval CSV and run M1–M8."""
        _require_uploads_allowed()
        if req.task_type != TaskType.BINARY_CLASSIFICATION:
            raise HTTPException(
                status_code=400,
                detail="NEUROVEIL v1 strictly supports binary_classification only.",
            )
        model_rec = upload_store.get(req.model_upload_id, expected_kind="model")
        if model_rec is None or not isinstance(model_rec.artifact, LoadedModelArtifact):
            raise HTTPException(
                status_code=404,
                detail="Staged model upload not found or expired. Please re-upload your model.",
            )
        eval_rec = upload_store.get(req.eval_upload_id, expected_kind="csv")
        if eval_rec is None:
            raise HTTPException(
                status_code=404,
                detail="Staged evaluation CSV not found or expired. Please re-upload your CSV.",
            )
        train_path = None
        if req.train_upload_id:
            train_rec = upload_store.get(req.train_upload_id, expected_kind="csv")
            if train_rec is None:
                raise HTTPException(
                    status_code=404,
                    detail="Staged reference training CSV not found or expired. Please re-upload it.",
                )
            train_path = train_rec.file_path

        # Pre-flight compatibility check synchronously (fast 5-row dry-run)
        compat = await run_in_threadpool(
            validate_byom_compatibility,
            model_rec.artifact,
            eval_rec.file_path,
            target_col=req.target_col,
            positive_label=req.positive_label,
            feature_mapping=req.feature_mapping,
            ordered_features=req.ordered_features,
            train_path=train_path,
        )
        if not compat.compatible:
            raise HTTPException(status_code=400, detail=" ".join(compat.errors))

        run_id = str(uuid.uuid4())[:8]
        store.set_job(
            run_id,
            status="queued",
            stage="Queued BYOM diagnostic run...",
            progress_pct=10,
        )

        model_art = model_rec.artifact
        model_display = Path(model_rec.display_filename).stem
        eval_display = eval_rec.display_filename
        eval_path = eval_rec.file_path

        def _worker() -> None:
            with cpu_semaphore:
                store.set_job(
                    run_id,
                    status="running",
                    stage="Running M1–M7 diagnostics & Root-Cause Engine on uploaded model...",
                    progress_pct=45,
                )
                try:
                    reverse_rename = {
                        csv_col: model_feat for model_feat, csv_col in compat.auto_mapped_features.items()
                    }
                    ds = load_byom_evaluation_dataset(
                        eval_path,
                        train_path=train_path,
                        target_col=req.target_col,
                        feature_columns=compat.resolved_feature_order,
                        feature_rename_map=reverse_rename,
                        display_name=eval_display,
                        dataset_id=f"byom:{eval_rec.upload_id}",
                        positive_label=req.positive_label,
                        sensitive_features=req.sensitive_features,
                    )
                    source_tag = (
                        f"byom_{model_art.format}" if model_art.format != "pkl" else "byom_pickle"
                    )
                    adapter = ModelAdapter(
                        estimator=model_art.estimator,
                        feature_names=compat.resolved_feature_order,
                        model_name=model_display,
                        positive_class_label=compat.positive_class_label,
                        source=source_tag,  # type: ignore[arg-type]
                        model_sha256=model_art.sha256,
                        saved_sklearn_version=model_art.saved_sklearn_version,
                        security_warnings=compat.warnings,
                    )
                    cfg = RunConfig(
                        dataset_id=ds.metadata.dataset_id,
                        model_type=source_tag,
                        workflow="byom",
                        task_type=req.task_type,
                        random_state=req.random_state,
                        decision_threshold=req.decision_threshold,
                        sensitive_features=req.sensitive_features or None,
                        shap_max_background=req.shap_max_background,
                        shap_max_eval_rows=req.shap_max_eval_rows,
                        lime_num_samples=req.lime_num_samples,
                        lime_n_seeds=req.lime_n_seeds,
                        n_bootstrap=req.n_bootstrap,
                        min_subgroup_size=req.min_subgroup_size,
                    )
                    artifacts = run_autopsy_with_artifacts(
                        config=cfg, dataset=ds, adapter=adapter, run_id=run_id
                    )
                    store.put_artifacts(run_id, artifacts)
                except Exception as exc:  # noqa: BLE001
                    store.set_job(
                        run_id,
                        status="failed",
                        stage="BYOM diagnostic run failed.",
                        progress_pct=100,
                        error=str(exc),
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return {"run_id": run_id, "status": "queued"}

    return app


app = create_app()
