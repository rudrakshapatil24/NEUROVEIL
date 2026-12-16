"""Core Pydantic v2 data contracts for MODEL AUTOPSY.

Locking these schemas in Phase 1 ensures that autopsy_core, FastAPI, React,
the Root-Cause Engine, and the Report Generator all speak the exact same
typed language without mid-project rewrites.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """Supported and planned ML task types.

    Only BINARY_CLASSIFICATION is enabled in v1. The other values are declared
    here so v2 modules can extend the engine without breaking the schema.
    """

    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"


class Severity(str, Enum):
    """Diagnostic severity level for a Finding."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class TrustLevel(str, Enum):
    """Consistency/stability signal for an individual prediction explanation.

    IMPORTANT: Measures explanation consistency, stability, and OOD proximity —
    never proof that an explanation is causally or factually correct.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ViewMode(str, Enum):
    """Progressive disclosure level in the UI and reports."""

    SIMPLE = "simple"
    ADVANCED = "advanced"


class ModelFamily(str, Enum):
    """Coarse model family used to pick the right SHAP explainer automatically."""

    TREE = "tree"
    LINEAR = "linear"
    NEURAL = "neural"
    OTHER = "other"


class Finding(BaseModel):
    """Unified diagnostic output emitted by every analyzer module.

    Every finding carries both a beginner-friendly summary (for Simple View)
    and technical statistical detail (for Advanced View), plus sample size and
    evidence so the Root-Cause Engine can reason over findings deterministically.
    """

    id: str = Field(..., description="Unique finding code, e.g. 'PERF-001' or 'DATA-004'.")
    module: str = Field(..., description="Originating module name, e.g. 'performance'.")
    severity: Severity
    title: str = Field(..., description="Short headline for cards and reports.")
    simple_summary: str = Field(..., description="Plain-language explanation for beginners.")
    technical_detail: str = Field(..., description="Statistical/engineering detail for ML engineers.")
    evidence: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured quantitative evidence (metrics, CIs, p-values, thresholds).",
    )
    affected_slice: str | None = Field(
        default=None,
        description="Optional human-readable subgroup/slice rule, e.g. 'age > 60 AND sex == Female'.",
    )
    sample_size: int | None = Field(
        default=None,
        ge=0,
        description="Number of rows supporting this finding.",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Statistical confidence/strength score of the finding itself (0 to 1).",
    )
    suggested_actions: list[str] = Field(
        default_factory=list,
        description="Concrete, actionable next steps for the user.",
    )


class DatasetMetadata(BaseModel):
    """Reproducible metadata and schema summary for a loaded binary dataset."""

    dataset_id: str
    display_name: str
    task_type: TaskType = TaskType.BINARY_CLASSIFICATION
    n_train: int = Field(..., ge=0)
    n_test: int = Field(..., gt=0)
    n_features: int = Field(..., gt=0)
    feature_names: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    target_col: str
    positive_label: str
    negative_label: str
    train_positive_rate: float = Field(..., ge=0.0, le=1.0)
    test_positive_rate: float = Field(..., ge=0.0, le=1.0)
    sensitive_features: list[str] = Field(default_factory=list)
    train_sha256: str
    test_sha256: str
    source: Literal["builtin", "custom_csv", "byom_eval"] = "builtin"
    has_train_split: bool = True
    has_labels: bool = True
    caveats: list[str] = Field(
        default_factory=list,
        description="Known dataset limitations (e.g., Ding et al. 2021 caveats for UCI Adult).",
    )


class ModelMetadata(BaseModel):
    """Model card metadata extracted by ModelAdapter."""

    model_name: str
    estimator_class: str
    model_family: ModelFamily
    is_pipeline: bool
    pipeline_steps: list[str] = Field(default_factory=list)
    supports_predict_proba: bool
    n_features_expected: int | None = None
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    training_time_sec: float | None = None
    sklearn_version: str
    source: Literal["demo_trainer", "byom_skops", "byom_joblib", "byom_pickle"] = "demo_trainer"
    model_sha256: str | None = None
    saved_sklearn_version: str | None = None
    positive_class_label: str | None = None
    security_warnings: list[str] = Field(default_factory=list)


class RunConfig(BaseModel):
    """Configuration for a single MODEL AUTOPSY diagnostic run.

    Includes mandatory SHAP/LIME sampling safeguards so runs stay fast on CPU.
    """

    dataset_id: str = "breast_cancer"
    model_type: str = "random_forest"
    workflow: Literal["builtin", "custom_train", "byom"] = "builtin"
    task_type: TaskType = TaskType.BINARY_CLASSIFICATION
    test_size: float = Field(default=0.25, gt=0.05, lt=0.5)
    random_state: int = 42
    decision_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    sensitive_features: list[str] | None = None
    drop_columns: list[str] = Field(default_factory=list)

    # Performance safeguards for XAI computations (Refinement #2)
    shap_max_background: int = Field(default=100, ge=20, le=500)
    shap_max_eval_rows: int = Field(default=300, ge=50, le=2000)
    lime_num_samples: int = Field(default=1000, ge=200, le=5000)
    lime_n_seeds: int = Field(default=5, ge=3, le=10)
    n_bootstrap: int = Field(default=300, ge=50, le=2000)
    min_subgroup_size: int = Field(default=30, ge=10, le=200)


class RunMetadata(BaseModel):
    """Reproducibility footer recorded in every diagnostic run and report."""

    run_id: str
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    random_state: int
    python_version: str
    library_versions: dict[str, str] = Field(default_factory=dict)
    train_sha256: str
    test_sha256: str


class RunResult(BaseModel):
    """Complete diagnostic result contract served by FastAPI and Report Generator."""

    metadata: RunMetadata
    config: RunConfig
    dataset: DatasetMetadata
    model: ModelMetadata
    findings: list[Finding] = Field(default_factory=list)
    sections: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured per-module payloads (performance, xai, fairness, reliability, root_causes).",
    )
