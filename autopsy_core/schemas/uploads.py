"""Pydantic v2 contracts for Phase 6 custom dataset and secure BYOM workflows."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from autopsy_core.schemas.contracts import ModelMetadata, TaskType


class ColumnProfile(BaseModel):
    """Summary profile for a single column in an uploaded CSV."""

    name: str
    inferred_kind: Literal["numeric", "categorical", "boolean", "constant"]
    dtype: str
    n_missing: int = Field(..., ge=0)
    missing_rate: float = Field(..., ge=0.0, le=1.0)
    n_unique: int = Field(..., ge=0)
    sample_values: list[str] = Field(default_factory=list)
    is_binary_candidate: bool = False
    binary_values: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class UploadedDatasetProfile(BaseModel):
    """Profile returned after uploading and scanning a custom CSV."""

    upload_id: str
    filename: str
    role: Literal["dataset", "eval", "train"] = "dataset"
    sha256: str
    file_size_bytes: int = Field(..., ge=0)
    n_rows: int = Field(..., ge=0)
    n_cols: int = Field(..., ge=0)
    n_missing_cells: int = Field(..., ge=0)
    n_duplicate_rows: int = Field(..., ge=0)
    columns: list[ColumnProfile] = Field(default_factory=list)
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    candidate_binary_targets: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    expires_at_utc: str


class UploadedModelProfile(BaseModel):
    """Profile returned after securely inspecting an uploaded model file."""

    model_upload_id: str
    filename: str
    format: Literal["skops", "joblib", "pkl"]
    sha256: str
    file_size_bytes: int = Field(..., ge=0)
    security_status: Literal["verified_skops_allowlist", "unsafe_pickle_opt_in"]
    trusted_types_checked: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    model_metadata: ModelMetadata
    expected_features: list[str] | None = None
    n_features_expected: int | None = None
    classes: list[str] = Field(default_factory=list)
    sklearn_version_match: bool = True
    expires_at_utc: str


class DiagnosticCapabilityItem(BaseModel):
    """Availability status of a diagnostic module or sub-check."""

    module: str
    name: str
    status: Literal["available", "approximate", "unavailable"]
    requires_labels: bool
    requires_train_split: bool
    reason: str | None = None


class CompatibilityCheckRequest(BaseModel):
    """Request to validate model + evaluation CSV (+ optional training CSV) compatibility."""

    model_upload_id: str
    eval_upload_id: str
    train_upload_id: str | None = None
    target_col: str
    positive_label: str | None = None
    feature_mapping: dict[str, str] = Field(
        default_factory=dict,
        description="Optional mapping {expected_model_feature: csv_column_name}.",
    )
    ordered_features: list[str] | None = Field(
        default=None,
        description="Explicit CSV feature order when the model has no feature_names_in_.",
    )
    sensitive_features: list[str] = Field(default_factory=list)


class CompatibilityCheckResult(BaseModel):
    """Detailed pre-flight compatibility check result for Workflow B (BYOM)."""

    compatible: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    resolved_feature_order: list[str] = Field(default_factory=list)
    auto_mapped_features: dict[str, str] = Field(default_factory=dict)
    supports_predict_proba: bool = False
    positive_class_label: str | None = None
    has_train_split: bool = False
    has_labels: bool = True
    capabilities: list[DiagnosticCapabilityItem] = Field(default_factory=list)


class CustomTrainRunRequest(BaseModel):
    """Request to launch Workflow A (Custom CSV -> leak-free train -> M1-M8)."""

    upload_id: str
    target_col: str
    positive_label: str | None = None
    drop_columns: list[str] = Field(default_factory=list)
    sensitive_features: list[str] = Field(default_factory=list)
    model_type: str = "random_forest"
    task_type: TaskType = TaskType.BINARY_CLASSIFICATION
    test_size: float = Field(default=0.25, gt=0.05, lt=0.5)
    random_state: int = 42
    decision_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    shap_max_background: int = Field(default=100, ge=20, le=500)
    shap_max_eval_rows: int = Field(default=200, ge=50, le=2000)
    lime_num_samples: int = Field(default=1000, ge=200, le=5000)
    lime_n_seeds: int = Field(default=5, ge=3, le=10)
    n_bootstrap: int = Field(default=200, ge=50, le=2000)
    min_subgroup_size: int = Field(default=30, ge=10, le=200)


class ByomRunRequest(BaseModel):
    """Request to launch Workflow B (Uploaded model + labelled eval CSV -> M1-M8)."""

    model_upload_id: str
    eval_upload_id: str
    train_upload_id: str | None = None
    target_col: str
    positive_label: str | None = None
    feature_mapping: dict[str, str] = Field(default_factory=dict)
    ordered_features: list[str] | None = None
    sensitive_features: list[str] = Field(default_factory=list)
    task_type: TaskType = TaskType.BINARY_CLASSIFICATION
    random_state: int = 42
    decision_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    shap_max_background: int = Field(default=100, ge=20, le=500)
    shap_max_eval_rows: int = Field(default=200, ge=50, le=2000)
    lime_num_samples: int = Field(default=1000, ge=200, le=5000)
    lime_n_seeds: int = Field(default=5, ge=3, le=10)
    n_bootstrap: int = Field(default=200, ge=50, le=2000)
    min_subgroup_size: int = Field(default=30, ge=10, le=200)
