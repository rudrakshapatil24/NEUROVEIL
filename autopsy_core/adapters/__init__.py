"""Unified ModelAdapter, Stage 1 Demo Trainer, and Stage 2 Secure BYOM Loader."""

from autopsy_core.adapters.demo_trainer import DEMO_MODELS, DemoTrainer
from autopsy_core.adapters.model_adapter import ModelAdapter
from autopsy_core.adapters.model_loader import (
    MAX_MODEL_FILE_BYTES,
    TRUSTED_SKOPS_TYPES,
    UNSAFE_PICKLE_DISCLOSURE,
    LoadedModelArtifact,
    build_diagnostic_capabilities,
    load_model_securely,
    validate_byom_compatibility,
)

__all__ = [
    "DEMO_MODELS",
    "MAX_MODEL_FILE_BYTES",
    "TRUSTED_SKOPS_TYPES",
    "UNSAFE_PICKLE_DISCLOSURE",
    "DemoTrainer",
    "LoadedModelArtifact",
    "ModelAdapter",
    "build_diagnostic_capabilities",
    "load_model_securely",
    "validate_byom_compatibility",
]
