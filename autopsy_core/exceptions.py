"""Domain-specific exceptions for MODEL AUTOPSY.

Clear, typed exceptions allow both the Python API and FastAPI layer to return
beginner-friendly, actionable error messages instead of raw stack traces.
"""


class AutopsyError(Exception):
    """Base exception for all MODEL AUTOPSY errors."""


class UnsupportedTaskError(AutopsyError):
    """Raised when a dataset or model uses a task type not supported in v1.

    Version 1 strictly supports binary classification. Multiclass classification
    and regression are reserved for v2.
    """


class SchemaValidationError(AutopsyError):
    """Raised when input data fails schema, target, or column alignment checks."""


class ModelLoadSecurityError(AutopsyError):
    """Raised when attempting to load an untrusted or disallowed model format."""
