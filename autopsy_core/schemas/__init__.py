"""Typed Pydantic schemas locking the internal and REST API contracts."""

from autopsy_core.schemas.contracts import (
    DatasetMetadata,
    Finding,
    ModelFamily,
    ModelMetadata,
    RunConfig,
    RunMetadata,
    RunResult,
    Severity,
    TaskType,
    TrustLevel,
    ViewMode,
)
from autopsy_core.schemas.uploads import (
    ByomRunRequest,
    ColumnProfile,
    CompatibilityCheckRequest,
    CompatibilityCheckResult,
    CustomTrainRunRequest,
    DiagnosticCapabilityItem,
    UploadedDatasetProfile,
    UploadedModelProfile,
)

__all__ = [
    "ByomRunRequest",
    "ColumnProfile",
    "CompatibilityCheckRequest",
    "CompatibilityCheckResult",
    "CustomTrainRunRequest",
    "DatasetMetadata",
    "DiagnosticCapabilityItem",
    "Finding",
    "ModelFamily",
    "ModelMetadata",
    "RunConfig",
    "RunMetadata",
    "RunResult",
    "Severity",
    "TaskType",
    "TrustLevel",
    "UploadedDatasetProfile",
    "UploadedModelProfile",
    "ViewMode",
]
