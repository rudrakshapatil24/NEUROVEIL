"""Secure Stage 2 Bring-Your-Own-Model (BYOM) loader and compatibility validator.

Security policy (Binding Corrections #1 and #2):
1. ``.skops`` is the strongly preferred format. We NEVER trust broad module
   prefixes (such as ``sklearn.*`` or ``numpy.*``). Every untrusted type
   reported by ``skops.io.get_untrusted_types`` must appear in the explicitly
   reviewed exact-type allowlist ``TRUSTED_SKOPS_TYPES``. Unknown or unreviewed
   types are rejected by default with ``ModelLoadSecurityError``.
2. ``.joblib`` and ``.pkl`` rely on Python pickle and can execute arbitrary code
   during deserialization. They are blocked by default unless the caller passes
   ``allow_unsafe_pickle=True``. Even when enabled, we run an isolated subprocess
   pre-check with enforceable termination (``proc.kill()`` on timeout) so hanging
   files cannot wedge the server, AND we explicitly disclose that standard
   Windows Python execution is NOT an OS-level security sandbox — unsafe pickle
   loading is a trusted-local-file workflow only.
"""

from __future__ import annotations

import json
import logging
import pickle
import subprocess
import sys
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import skops.io as skops_io
from sklearn.base import BaseEstimator
from sklearn.exceptions import InconsistentVersionWarning, NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from autopsy_core.adapters.model_adapter import ModelAdapter, _unwrap_final_estimator
from autopsy_core.datasets.csv_loader import file_sha256, read_csv_safely
from autopsy_core.exceptions import (
    ModelLoadSecurityError,
    SchemaValidationError,
    UnsupportedTaskError,
)
from autopsy_core.schemas import (
    CompatibilityCheckResult,
    DiagnosticCapabilityItem,
)

MAX_MODEL_FILE_BYTES = 50 * 1024 * 1024  # 50 MB
logger = logging.getLogger(__name__)
MAX_SKOPS_UNCOMPRESSED_BYTES = 250 * 1024 * 1024  # 250 MB zip-bomb guard
MAX_SKOPS_ZIP_ENTRIES = 5_000
SUBPROCESS_PROBE_TIMEOUT_SEC = 15

UNSAFE_PICKLE_DISCLOSURE = (
    "SECURITY NOTICE: Loaded via Python pickle/joblib (.joblib/.pkl), which can execute "
    "arbitrary code during deserialization. Standard Windows Python execution is NOT an "
    "OS-level security sandbox; use this option ONLY for trusted local files you created "
    "yourself. Prefer exporting models to .skops format whenever possible."
)

# Explicitly reviewed exact-type allowlist for skops.io.load().
# NO broad module prefixes (e.g., never "sklearn.*" or "numpy.*").
# Every type here was audited against skops 0.16 + scikit-learn 1.10 standard
# classifiers and preprocessors.
TRUSTED_SKOPS_TYPES: frozenset[str] = frozenset(
    {
        # NumPy core data-type / array descriptors required by skops
        "numpy.dtype",
        "numpy.ndarray",
        "numpy.int64",
        "numpy.int32",
        "numpy.float64",
        "numpy.float32",
        "numpy.bool_",
        # SciPy sparse matrix containers used by OneHotEncoder / linear models
        "scipy.sparse._csr.csr_matrix",
        "scipy.sparse._csc.csc_matrix",
        # Scikit-learn Cython/internal fitted state structures (audited)
        "sklearn.tree._tree.Tree",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        "sklearn.neural_network._stochastic_optimizers.AdamOptimizer",
        "sklearn.neural_network._stochastic_optimizers.SGDOptimizer",
        "sklearn.metrics._dist_metrics.EuclideanDistance64",
        "sklearn.metrics._dist_metrics.EuclideanDistance32",
        "sklearn.neighbors._kd_tree.KDTree",
        "sklearn.neighbors._ball_tree.BallTree",
    }
)


@dataclass
class LoadedModelArtifact:
    """Verified loaded model plus security and schema inspection metadata."""

    estimator: BaseEstimator
    format: Literal["skops", "joblib", "pkl"]
    sha256: str
    file_size_bytes: int
    security_status: Literal["verified_skops_allowlist", "unsafe_pickle_opt_in"]
    trusted_types_checked: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    expected_features: list[str] | None = None
    n_features_expected: int | None = None
    classes: list[Any] = field(default_factory=list)
    saved_sklearn_version: str | None = None
    sklearn_version_match: bool = True


def _validate_skops_zip_safety(file_path: Path) -> None:
    """Guard against malformed archives and ZIP bombs before invoking skops.io."""
    if not zipfile.is_zipfile(file_path):
        raise ModelLoadSecurityError("File with .skops extension is not a valid ZIP/skops archive.")
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_SKOPS_ZIP_ENTRIES:
                raise ModelLoadSecurityError(
                    f".skops archive contains {len(infos)} entries, exceeding the {MAX_SKOPS_ZIP_ENTRIES} entry safety limit."
                )
            total_uncompressed = sum(info.file_size for info in infos)
            if total_uncompressed > MAX_SKOPS_UNCOMPRESSED_BYTES:
                raise ModelLoadSecurityError(
                    f".skops uncompressed size ({total_uncompressed / (1024 * 1024):.1f} MB) "
                    f"exceeds the {MAX_SKOPS_UNCOMPRESSED_BYTES // (1024 * 1024)} MB safety limit."
                )
    except zipfile.BadZipFile as exc:
        raise ModelLoadSecurityError(f"Corrupt .skops archive: {exc}") from exc


def _subprocess_pickle_precheck(
    file_path: Path,
    fmt: Literal["joblib", "pkl"],
    timeout_sec: int = SUBPROCESS_PROBE_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run an isolated subprocess pre-check with enforceable process termination.

    NOTE: This protects the FastAPI server against hangs/crashes during unsafe
    deserialization via ``proc.kill()`` on timeout, but is NOT an OS-level
    security sandbox against malicious pickle payloads.
    """
    probe_code = (
        "import json, pickle, sys, warnings\n"
        "from pathlib import Path\n"
        "import joblib\n"
        "from sklearn.exceptions import InconsistentVersionWarning\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.utils.validation import check_is_fitted\n"
        "p = Path(sys.argv[1])\n"
        "fmt = sys.argv[2]\n"
        "version_warns = []\n"
        "with warnings.catch_warnings(record=True) as wlist:\n"
        "    warnings.simplefilter('always')\n"
        "    if fmt == 'joblib':\n"
        "        obj = joblib.load(p)\n"
        "    else:\n"
        "        with p.open('rb') as fh:\n"
        "            obj = pickle.load(fh)\n"
        "    for w in wlist:\n"
        "        if issubclass(w.category, InconsistentVersionWarning):\n"
        "            version_warns.append(str(w.message))\n"
        "has_predict = hasattr(obj, 'predict')\n"
        "final = obj.steps[-1][1] if isinstance(obj, Pipeline) else obj\n"
        "fitted = True\n"
        "try:\n"
        "    check_is_fitted(final)\n"
        "except Exception:\n"
        "    fitted = False\n"
        "classes = getattr(obj, 'classes_', getattr(final, 'classes_', None))\n"
        "n_classes = len(classes) if classes is not None else None\n"
        "print(json.dumps({'has_predict': has_predict, 'fitted': fitted, 'n_classes': n_classes, 'version_warnings': version_warns}))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", probe_code, str(file_path), fmt],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.communicate()
        raise ModelLoadSecurityError(
            f"Model deserialization timed out after {timeout_sec}s and the worker process was terminated."
        ) from exc

    if proc.returncode != 0:
        err_tail = (stderr or "").strip().splitlines()[-1:] or ["Deserialization failed."]
        raise SchemaValidationError(f"Failed to load .{fmt} model: {err_tail[0]}")

    try:
        return dict(json.loads(stdout.strip().splitlines()[-1]))
    except (IndexError, json.JSONDecodeError) as exc:
        raise SchemaValidationError("Model pre-check returned invalid metadata.") from exc


def _validate_fitted_binary_estimator(obj: Any) -> tuple[BaseEstimator, list[Any], list[str] | None, int | None]:
    """Ensure loaded object is a fitted binary scikit-learn classifier/Pipeline."""
    if not hasattr(obj, "predict"):
        raise SchemaValidationError(
            f"Uploaded object of type {type(obj).__name__!r} does not implement .predict()."
        )

    final = _unwrap_final_estimator(obj)
    try:
        check_is_fitted(final)
    except NotFittedError as exc:
        raise SchemaValidationError(
            f"Uploaded model ({type(final).__name__}) is not fitted. Please save a fitted model."
        ) from exc
    except (TypeError, ValueError):
        # Some custom fitted wrappers may not expose standard trailing-underscore attributes
        logger.debug("check_is_fitted skipped for custom wrapper %s", type(final).__name__)

    classes = getattr(obj, "classes_", getattr(final, "classes_", None))
    if classes is None:
        raise UnsupportedTaskError(
            f"Uploaded model ({type(final).__name__}) has no `classes_` attribute (appears to be "
            "a regressor or unsupervised estimator). NEUROVEIL v1 strictly supports binary classification."
        )

    classes_list = list(classes)
    if len(classes_list) != 2:
        raise UnsupportedTaskError(
            f"Uploaded model outputs {len(classes_list)} classes ({classes_list}). "
            "NEUROVEIL v1 strictly supports binary classification (2 classes)."
        )

    feat_in = getattr(obj, "feature_names_in_", None)
    expected_features = [str(f) for f in feat_in] if feat_in is not None else None
    n_expected_raw = getattr(obj, "n_features_in_", None)
    n_expected = int(n_expected_raw) if n_expected_raw is not None else (
        len(expected_features) if expected_features is not None else None
    )
    return obj, classes_list, expected_features, n_expected


def load_model_securely(
    file_path: Path,
    *,
    allow_unsafe_pickle: bool = False,
    max_file_bytes: int = MAX_MODEL_FILE_BYTES,
    probe_timeout_sec: int = SUBPROCESS_PROBE_TIMEOUT_SEC,
) -> LoadedModelArtifact:
    """Securely inspect and load a user-uploaded binary classification model."""
    if not file_path.exists() or not file_path.is_file():
        raise SchemaValidationError("Uploaded model file could not be found.")

    size = file_path.stat().st_size
    if size == 0:
        raise SchemaValidationError("Uploaded model file is empty (0 bytes).")
    if size > max_file_bytes:
        raise SchemaValidationError(
            f"Model file size ({size / (1024 * 1024):.1f} MB) exceeds the "
            f"{max_file_bytes // (1024 * 1024)} MB limit."
        )

    ext = file_path.suffix.lower().lstrip(".")
    if ext not in ("skops", "joblib", "pkl"):
        raise ModelLoadSecurityError(
            f"Unsupported model extension '.{ext}'. Supported formats: .skops (recommended), "
            ".joblib (explicit unsafe opt-in), .pkl (explicit unsafe opt-in)."
        )

    sha = file_sha256(file_path)
    load_warnings: list[str] = []
    saved_sklearn_version: str | None = None
    sklearn_match = True

    if ext == "skops":
        _validate_skops_zip_safety(file_path)
        untrusted = skops_io.get_untrusted_types(file=file_path)
        rejected = sorted(set(untrusted) - TRUSTED_SKOPS_TYPES)
        if rejected:
            raise ModelLoadSecurityError(
                "Blocked .skops model because it references unreviewed or potentially unsafe "
                f"type(s) not in NEUROVEIL's strict allowlist: {rejected}. "
                "Export a standard scikit-learn Pipeline without custom callables or functions."
            )
        approved = sorted(set(untrusted))
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            try:
                obj = skops_io.load(file=file_path, trusted=approved)
            except Exception as exc:
                raise SchemaValidationError(f"Failed to load .skops model: {exc}") from exc
            for w in wlist:
                if issubclass(w.category, InconsistentVersionWarning):
                    load_warnings.append(str(w.message))
                    sklearn_match = False

        estimator, classes_list, expected_features, n_expected = _validate_fitted_binary_estimator(obj)
        return LoadedModelArtifact(
            estimator=estimator,
            format="skops",
            sha256=sha,
            file_size_bytes=size,
            security_status="verified_skops_allowlist",
            trusted_types_checked=approved,
            warnings=load_warnings,
            expected_features=expected_features,
            n_features_expected=n_expected,
            classes=classes_list,
            saved_sklearn_version=saved_sklearn_version,
            sklearn_version_match=sklearn_match,
        )

    # .joblib or .pkl — explicitly unsafe, requires opt-in acknowledgement
    if not allow_unsafe_pickle:
        raise ModelLoadSecurityError(
            f"Refused to deserialize .{ext} file without explicit unsafe-loading acknowledgement. "
            "Pickle/joblib files can execute arbitrary code. Convert to .skops (recommended) or "
            "explicitly acknowledge the trusted-local-file risk."
        )

    fmt: Literal["joblib", "pkl"] = "joblib" if ext == "joblib" else "pkl"
    precheck = _subprocess_pickle_precheck(file_path, fmt=fmt, timeout_sec=probe_timeout_sec)
    if not precheck.get("has_predict"):
        raise SchemaValidationError("Uploaded model object does not implement .predict().")
    if precheck.get("n_classes") is None:
        raise UnsupportedTaskError(
            "Uploaded model has no `classes_` attribute. NEUROVEIL v1 supports binary classification only."
        )
    if int(precheck["n_classes"]) != 2:
        raise UnsupportedTaskError(
            f"Uploaded model outputs {precheck['n_classes']} classes. "
            "NEUROVEIL v1 strictly supports binary classification (2 classes)."
        )

    load_warnings.append(UNSAFE_PICKLE_DISCLOSURE)
    for vw in precheck.get("version_warnings", []):
        load_warnings.append(vw)
        sklearn_match = False

    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        if fmt == "joblib":
            obj = joblib.load(file_path)
        else:
            with file_path.open("rb") as fh:
                obj = pickle.load(fh)
        for w in wlist:
            if issubclass(w.category, InconsistentVersionWarning) and str(w.message) not in load_warnings:
                load_warnings.append(str(w.message))
                sklearn_match = False

    estimator, classes_list, expected_features, n_expected = _validate_fitted_binary_estimator(obj)
    return LoadedModelArtifact(
        estimator=estimator,
        format=fmt,
        sha256=sha,
        file_size_bytes=size,
        security_status="unsafe_pickle_opt_in",
        trusted_types_checked=[],
        warnings=load_warnings,
        expected_features=expected_features,
        n_features_expected=n_expected,
        classes=classes_list,
        saved_sklearn_version=saved_sklearn_version,
        sklearn_version_match=sklearn_match,
    )


def build_diagnostic_capabilities(
    *,
    has_train_split: bool,
    has_labels: bool = True,
    supports_predict_proba: bool = True,
) -> list[DiagnosticCapabilityItem]:
    """Return an honest module-by-module capability matrix for the current workflow."""
    items = [
        DiagnosticCapabilityItem(
            module="M1",
            name="Dataset Quality, Missingness & Within-Split Duplicates",
            status="available",
            requires_labels=False,
            requires_train_split=False,
        ),
        DiagnosticCapabilityItem(
            module="M1",
            name="Train-vs-Test Drift (KS / Chi² / PSI) & Train-Test Overlap",
            status="available" if has_train_split else "unavailable",
            requires_labels=False,
            requires_train_split=True,
            reason=None if has_train_split else "No reference training CSV supplied; drift and overlap cannot be measured.",
        ),
        DiagnosticCapabilityItem(
            module="M2",
            name="Model Card & Pipeline Hygiene",
            status="available",
            requires_labels=False,
            requires_train_split=False,
        ),
        DiagnosticCapabilityItem(
            module="M2",
            name="Majority-Class & Logistic Regression Reference Baselines",
            status="available" if (has_train_split and has_labels) else "unavailable",
            requires_labels=True,
            requires_train_split=True,
            reason=None if (has_train_split and has_labels) else "Requires a labelled reference training CSV to fit baselines leak-free.",
        ),
        DiagnosticCapabilityItem(
            module="M3",
            name="Evaluation Metrics, Bootstrap CIs & Confusion Matrix",
            status="available" if has_labels else "unavailable",
            requires_labels=True,
            requires_train_split=False,
            reason=None if has_labels else "Requires ground-truth labels in the evaluation CSV.",
        ),
        DiagnosticCapabilityItem(
            module="M3",
            name="ROC/PR Curves & Threshold Sweep",
            status="available" if (has_labels and supports_predict_proba) else "unavailable",
            requires_labels=True,
            requires_train_split=False,
            reason=(
                None
                if (has_labels and supports_predict_proba)
                else ("Model does not expose predict_proba()." if not supports_predict_proba else "Requires ground-truth labels.")
            ),
        ),
        DiagnosticCapabilityItem(
            module="M3",
            name="Train-vs-Test Overfitting / Generalization Gap",
            status="available" if (has_train_split and has_labels) else "unavailable",
            requires_labels=True,
            requires_train_split=True,
            reason=None if (has_train_split and has_labels) else "No reference training CSV supplied; generalization gap is not fabricated.",
        ),
        DiagnosticCapabilityItem(
            module="M4",
            name="Permutation Feature Importance",
            status="available" if has_labels else "unavailable",
            requires_labels=True,
            requires_train_split=False,
            reason=None if has_labels else "Requires ground-truth labels.",
        ),
        DiagnosticCapabilityItem(
            module="M4",
            name="Global SHAP, PDP/ICE & Correlation Clusters",
            status="available" if has_train_split else "approximate",
            requires_labels=False,
            requires_train_split=False,
            reason=None if has_train_split else "Evaluation-only approximation: SHAP background and correlations use the evaluation CSV.",
        ),
        DiagnosticCapabilityItem(
            module="M5",
            name="Local SHAP, 5-Seed LIME & Explanation Trust Indicator",
            status="available" if has_train_split else "approximate",
            requires_labels=False,
            requires_train_split=False,
            reason=(
                None
                if has_train_split
                else "Training-distribution OOD distance is unavailable without a training CSV; Trust Indicator relies on SHAP/LIME agreement, stability, and collinearity only."
            ),
        ),
        DiagnosticCapabilityItem(
            module="M6",
            name="Fairness Profile (Demographic Parity, Disparate Impact, Equalized Odds)",
            status="available" if has_labels else "approximate",
            requires_labels=True,
            requires_train_split=False,
            reason=None if has_labels else "Without labels, only selection-rate Demographic Parity / Disparate Impact are available.",
        ),
        DiagnosticCapabilityItem(
            module="M7",
            name="Calibration (ECE/Brier), High-Confidence Errors & Error Tree",
            status="available" if has_labels else "unavailable",
            requires_labels=True,
            requires_train_split=False,
            reason=None if has_labels else "Requires ground-truth labels.",
        ),
        DiagnosticCapabilityItem(
            module="RCE",
            name="Cross-Module Root-Cause Synthesis",
            status="available" if (has_train_split and has_labels) else ("approximate" if has_labels else "unavailable"),
            requires_labels=True,
            requires_train_split=False,
            reason=(
                None
                if (has_train_split and has_labels)
                else ("Evaluation-only rules run; drift/overfitting root-cause rules require a training CSV." if has_labels else "Requires ground-truth labels.")
            ),
        ),
    ]
    return items


def validate_byom_compatibility(
    model_artifact: LoadedModelArtifact,
    eval_path: Path,
    *,
    target_col: str,
    positive_label: Any | None = None,
    feature_mapping: dict[str, str] | None = None,
    ordered_features: list[str] | None = None,
    train_path: Path | None = None,
) -> CompatibilityCheckResult:
    """Run 7-point compatibility check and 5-row dry-run probe for Workflow B."""
    errors: list[str] = []
    warnings_out: list[str] = list(model_artifact.warnings)
    supports_proba = hasattr(model_artifact.estimator, "predict_proba")

    try:
        df_eval = read_csv_safely(eval_path)
    except SchemaValidationError as exc:
        return CompatibilityCheckResult(
            compatible=False,
            errors=[str(exc)],
            warnings=warnings_out,
            supports_predict_proba=supports_proba,
            has_train_split=train_path is not None,
            has_labels=True,
            capabilities=build_diagnostic_capabilities(
                has_train_split=train_path is not None,
                has_labels=True,
                supports_predict_proba=supports_proba,
            ),
        )

    if target_col not in df_eval.columns:
        errors.append(f"Target column {target_col!r} was not found in the evaluation CSV.")
    else:
        y_non_null = df_eval[target_col].dropna()
        uniq = pd.unique(y_non_null)
        if len(uniq) != 2:
            errors.append(
                f"Target column {target_col!r} has {len(uniq)} unique value(s); "
                "NEUROVEIL v1 strictly requires 2 classes (binary classification)."
            )

    csv_feature_pool = [c for c in df_eval.columns if c != target_col]
    mapping = dict(feature_mapping or {})
    auto_mapped: dict[str, str] = {}
    resolved_order: list[str] = []

    if model_artifact.expected_features is not None:
        for expected in model_artifact.expected_features:
            if expected in mapping and mapping[expected] in csv_feature_pool:
                auto_mapped[expected] = mapping[expected]
                resolved_order.append(expected)
            elif expected in csv_feature_pool:
                auto_mapped[expected] = expected
                resolved_order.append(expected)
            else:
                errors.append(
                    f"Expected model feature {expected!r} is missing from the evaluation CSV (and unmapped)."
                )
    else:
        # Model trained on NumPy array without feature_names_in_
        selected = list(ordered_features) if ordered_features else list(csv_feature_pool)
        missing_sel = [c for c in selected if c not in csv_feature_pool]
        if missing_sel:
            errors.append(f"Selected feature(s) not found in evaluation CSV: {missing_sel}")
        if model_artifact.n_features_expected is not None and len(selected) != model_artifact.n_features_expected:
            errors.append(
                f"Model expects {model_artifact.n_features_expected} features, "
                f"but evaluation CSV provides {len(selected)} feature(s)."
            )
        for col in selected:
            auto_mapped[col] = col
        resolved_order = selected
        warnings_out.append(
            "Model does not store `feature_names_in_` (likely trained on a raw NumPy array). "
            "Verify that CSV feature column order matches training order exactly."
        )

    if not supports_proba:
        warnings_out.append(
            "Model does not expose `predict_proba()`. Probability-based metrics (ROC-AUC, PR-AUC, "
            "Log Loss, Brier, ECE, and threshold sweep) will be marked unavailable."
        )

    # Check if optional training CSV matches mapped schema
    if train_path is not None and not errors:
        try:
            df_train = read_csv_safely(train_path)
            if target_col not in df_train.columns:
                errors.append(f"Target column {target_col!r} not found in reference training CSV.")
            needed_csv_cols = list(auto_mapped.values())
            missing_tr = [c for c in needed_csv_cols if c not in df_train.columns]
            if missing_tr:
                errors.append(f"Reference training CSV is missing feature column(s): {missing_tr}")
        except SchemaValidationError as exc:
            errors.append(f"Reference training CSV error: {exc}")

    # Resolve positive class label against model classes_
    resolved_pos_label: str | None = None
    if model_artifact.classes:
        if positive_label is not None:
            matches = [
                c for c in model_artifact.classes if c == positive_label or str(c) == str(positive_label)
            ]
            if matches:
                resolved_pos_label = str(matches[0])
            else:
                # Allow mapping when CSV target is string/int {0, 1} and model classes_ are {0, 1}
                if set(model_artifact.classes) == {0, 1}:
                    resolved_pos_label = "1"
                    warnings_out.append(
                        f"Model classes_ are {model_artifact.classes}; positive_label={positive_label!r} "
                        "will map CSV positive rows to class 1."
                    )
                else:
                    errors.append(
                        f"Selected positive_label={positive_label!r} does not match model classes_={model_artifact.classes}."
                    )
        else:
            resolved_pos_label = "1" if set(model_artifact.classes) == {0, 1} else str(model_artifact.classes[1])

    # Dry-run 5-row inference probe if schema checks passed
    if not errors:
        reverse_rename = {csv_col: model_feat for model_feat, csv_col in auto_mapped.items()}
        X_probe = df_eval[list(auto_mapped.values())].head(5).rename(columns=reverse_rename).copy()

        # Check for non-numeric columns passed to non-Pipeline estimator
        if not isinstance(model_artifact.estimator, Pipeline):
            non_num = [c for c in X_probe.columns if not pd.api.types.is_numeric_dtype(X_probe[c])]
            if non_num:
                warnings_out.append(
                    f"Model is not wrapped in a scikit-learn Pipeline, but columns {non_num} are non-numeric."
                )

        try:
            adapter = ModelAdapter(
                estimator=model_artifact.estimator,
                feature_names=resolved_order,
                positive_class_label=resolved_pos_label,
                source=f"byom_{model_artifact.format}" if model_artifact.format != "pkl" else "byom_pickle",
                model_sha256=model_artifact.sha256,
                security_warnings=warnings_out,
            )
            preds = adapter.predict(X_probe)
            if preds.shape != (len(X_probe),) or not set(np.unique(preds)).issubset({0, 1}):
                errors.append(f"Dry-run predict() returned invalid binary outputs: shape={preds.shape}.")
            proba = adapter.predict_proba_pos(X_probe)
            if proba is not None and (proba.shape != (len(X_probe),) or not np.all(np.isfinite(proba))):
                errors.append("Dry-run predict_proba() returned non-finite or malformed probabilities.")
        except Exception as exc:  # noqa: BLE001
            errors.append(
                f"Dry-run inference failed on 5 sample rows: {exc}. "
                "Check feature dtypes, missing-value handling, and preprocessing pipeline compatibility."
            )

    return CompatibilityCheckResult(
        compatible=len(errors) == 0,
        errors=errors,
        warnings=warnings_out,
        resolved_feature_order=resolved_order,
        auto_mapped_features=auto_mapped,
        supports_predict_proba=supports_proba,
        positive_class_label=resolved_pos_label,
        has_train_split=train_path is not None,
        has_labels=True,
        capabilities=build_diagnostic_capabilities(
            has_train_split=train_path is not None,
            has_labels=True,
            supports_predict_proba=supports_proba,
        ),
    )
