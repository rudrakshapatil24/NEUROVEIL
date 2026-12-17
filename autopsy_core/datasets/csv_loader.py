"""Safe CSV profiling, leak-free custom dataset splitting, and BYOM eval dataset loading.

Enforces laptop-safe resource caps (25 MB, 100,000 rows, 500 columns) and strict
binary-classification validation (v1 scope).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from autopsy_core.datasets.loaders import (
    LoadedDataset,
    _detect_and_binarize_target,
    dataframe_sha256,
    validate_binary_dataset,
)
from autopsy_core.exceptions import SchemaValidationError, UnsupportedTaskError
from autopsy_core.schemas import (
    ColumnProfile,
    DatasetMetadata,
    TaskType,
    UploadedDatasetProfile,
)

MAX_CSV_FILE_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_CSV_ROWS = 100_000
MAX_CSV_COLS = 500
MIN_CUSTOM_TRAIN_ROWS = 40
HIGH_CARDINALITY_WARN_THRESHOLD = 50

_NA_VALUES = ["", "NA", "N/A", "n/a", "?", "null", "NULL", "None", "nan", "NaN"]
_ID_NAME_RE = re.compile(r"(^|_)(id|uuid|guid|row_id|record_id|index|key)$", re.IGNORECASE)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming 1 MB chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_csv_safely(
    file_path: Path,
    *,
    max_file_bytes: int = MAX_CSV_FILE_BYTES,
    max_rows: int = MAX_CSV_ROWS,
    max_cols: int = MAX_CSV_COLS,
) -> pd.DataFrame:
    """Read an untrusted CSV file with size, row, column, and encoding safeguards."""
    if not file_path.exists() or not file_path.is_file():
        raise SchemaValidationError("Uploaded CSV file could not be found.")

    size = file_path.stat().st_size
    if size == 0:
        raise SchemaValidationError("Uploaded CSV file is empty (0 bytes).")
    if size > max_file_bytes:
        limit_mb = max_file_bytes / (1024 * 1024)
        raise SchemaValidationError(
            f"CSV file size ({size / (1024 * 1024):.1f} MB) exceeds the {limit_mb:.0f} MB limit."
        )

    df: pd.DataFrame | None = None
    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                na_values=_NA_VALUES,
                keep_default_na=True,
                nrows=max_rows + 1,
                low_memory=False,
            )
            break
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
            raise SchemaValidationError(f"Could not parse CSV file: {exc}") from exc

    if df is None:
        raise SchemaValidationError(f"Could not decode CSV file: {last_exc}")

    if df.empty or df.shape[1] == 0:
        raise SchemaValidationError("CSV contains no data rows or columns.")

    if len(df) > max_rows:
        raise SchemaValidationError(
            f"CSV exceeds the maximum supported row count ({max_rows:,} rows) for local CPU analysis."
        )

    if df.shape[1] > max_cols:
        raise SchemaValidationError(
            f"CSV has {df.shape[1]} columns, exceeding the maximum supported {max_cols} columns."
        )

    # Reject unnamed duplicate header collisions that pandas mangles or empty headers
    cleaned_cols = [str(c).strip() for c in df.columns]
    if any(c == "" for c in cleaned_cols):
        raise SchemaValidationError("CSV contains one or more blank column headers.")
    if len(set(cleaned_cols)) != len(cleaned_cols):
        raise SchemaValidationError("CSV contains duplicate column names. Please make headers unique.")
    df.columns = cleaned_cols

    return df


def _json_safe_cell(val: Any) -> Any:
    if pd.isna(val):
        return None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if not np.isfinite(f) else round(f, 6)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val)


def profile_csv(
    file_path: Path,
    *,
    upload_id: str,
    display_filename: str,
    role: Literal["dataset", "eval", "train"] = "dataset",
    expires_at_utc: str = "",
) -> UploadedDatasetProfile:
    """Profile an uploaded CSV and identify valid binary target candidates."""
    df = read_csv_safely(file_path)
    sha = file_sha256(file_path)
    size = file_path.stat().st_size

    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    col_missing = df.isna().sum()
    n_missing_cells = int(col_missing.sum())
    n_duplicate_rows = int(df.duplicated().sum())

    columns: list[ColumnProfile] = []
    candidate_binary_targets: list[str] = []
    dataset_warnings: list[str] = []

    if n_rows < MIN_CUSTOM_TRAIN_ROWS and role == "dataset":
        dataset_warnings.append(
            f"Dataset has only {n_rows} rows (minimum {MIN_CUSTOM_TRAIN_ROWS} rows required for custom training)."
        )
    if n_duplicate_rows > 0:
        dataset_warnings.append(
            f"Detected {n_duplicate_rows} exact duplicate row(s) in the uploaded CSV."
        )

    for col in df.columns:
        s = df[col]
        n_miss = int(col_missing[col])
        miss_rate = float(n_miss / n_rows) if n_rows > 0 else 0.0
        non_null = s.dropna()
        unique_vals = pd.unique(non_null)
        n_unique = len(unique_vals)

        col_warnings: list[str] = []
        if n_unique <= 1:
            inferred_kind: Literal["numeric", "categorical", "boolean", "constant"] = "constant"
            col_warnings.append("Constant column (<= 1 unique value).")
        elif pd.api.types.is_bool_dtype(s):
            inferred_kind = "boolean"
        elif pd.api.types.is_numeric_dtype(s):
            inferred_kind = "numeric"
        else:
            inferred_kind = "categorical"

        if miss_rate >= 1.0:
            col_warnings.append(
                "100% missing values — will be excluded automatically before training."
            )
        elif miss_rate >= 0.30:
            col_warnings.append(f"High missingness ({miss_rate * 100:.1f}%).")
        if _ID_NAME_RE.search(col) or (n_rows >= 20 and n_unique == n_rows and inferred_kind != "numeric"):
            col_warnings.append("Looks like an identifier column — consider dropping before training.")
        if inferred_kind == "categorical" and n_unique > HIGH_CARDINALITY_WARN_THRESHOLD:
            col_warnings.append(
                f"High-cardinality categorical ({n_unique} unique values; one-hot encoding capped at {HIGH_CARDINALITY_WARN_THRESHOLD} categories)."
            )

        is_binary = n_unique == 2
        binary_values = sorted([str(v) for v in unique_vals]) if is_binary else []
        if is_binary:
            candidate_binary_targets.append(col)

        sample_vals = [str(v) for v in unique_vals[:5]]
        columns.append(
            ColumnProfile(
                name=col,
                inferred_kind=inferred_kind,
                dtype=str(s.dtype),
                n_missing=n_miss,
                missing_rate=round(miss_rate, 6),
                n_unique=n_unique,
                sample_values=sample_vals,
                is_binary_candidate=is_binary,
                binary_values=binary_values,
                warnings=col_warnings,
            )
        )

    if not candidate_binary_targets:
        dataset_warnings.append(
            "No strictly 2-class column detected. NEUROVEIL v1 supports binary classification only."
        )

    preview_rows = [
        {col: _json_safe_cell(row[col]) for col in df.columns}
        for _, row in df.head(5).iterrows()
    ]

    return UploadedDatasetProfile(
        upload_id=upload_id,
        filename=display_filename,
        role=role,
        sha256=sha,
        file_size_bytes=size,
        n_rows=n_rows,
        n_cols=n_cols,
        n_missing_cells=n_missing_cells,
        n_duplicate_rows=n_duplicate_rows,
        columns=columns,
        preview_rows=preview_rows,
        candidate_binary_targets=candidate_binary_targets,
        warnings=dataset_warnings,
        expires_at_utc=expires_at_utc,
    )


def load_custom_binary_dataset(
    file_path: Path,
    *,
    target_col: str,
    display_name: str = "Custom CSV Dataset",
    dataset_id: str = "custom_csv",
    positive_label: Any | None = None,
    drop_columns: list[str] | None = None,
    sensitive_features: list[str] | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> LoadedDataset:
    """Validate and leak-free split a custom binary CSV for Workflow A."""
    df = read_csv_safely(file_path)

    if target_col not in df.columns:
        raise SchemaValidationError(f"Target column {target_col!r} not found in CSV.")

    drops = [c for c in (drop_columns or []) if c in df.columns and c != target_col]
    if drops:
        df = df.drop(columns=drops)

    caveats: list[str] = []
    missing_target = int(df[target_col].isna().sum())
    if missing_target > 0:
        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        caveats.append(f"Dropped {missing_target} row(s) with missing target values prior to splitting.")

    if len(df) < MIN_CUSTOM_TRAIN_ROWS:
        raise SchemaValidationError(
            f"Dataset has {len(df)} usable rows after dropping missing targets; "
            f"at least {MIN_CUSTOM_TRAIN_ROWS} rows are required for reliable train/test diagnostics."
        )

    # Validate binary target BEFORE attempting stratified split
    unique_vals = pd.unique(df[target_col])
    if len(unique_vals) < 2:
        raise SchemaValidationError(
            f"Target column {target_col!r} has only {len(unique_vals)} unique value(s). Binary classification requires 2 classes."
        )
    if len(unique_vals) > 2:
        is_float_cont = pd.api.types.is_float_dtype(df[target_col]) and len(unique_vals) > 10
        detected = (
            "regression (continuous target)"
            if is_float_cont
            else f"multiclass classification ({len(unique_vals)} classes)"
        )
        raise UnsupportedTaskError(
            f"Detected {detected} in target column {target_col!r}. "
            "NEUROVEIL v1 strictly supports binary classification (2 classes)."
        )

    class_counts = df[target_col].value_counts()
    if int(class_counts.min()) < 4:
        raise SchemaValidationError(
            f"Minority class in {target_col!r} has only {int(class_counts.min())} rows; "
            "at least 4 rows per class are required for stratified splitting."
        )

    df_train, df_test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col],
    )

    feature_cols = [c for c in df_train.columns if c != target_col]
    all_nan_cols = [c for c in feature_cols if bool(df_train[c].isna().all())]
    if all_nan_cols:
        df_train = df_train.drop(columns=all_nan_cols)
        df_test = df_test.drop(columns=all_nan_cols)
        caveats.append(
            "Excluded 100%-missing feature column(s) with no observed training values: "
            + ", ".join(all_nan_cols)
            + "."
        )

    remaining_features = [c for c in df_train.columns if c != target_col]
    if not remaining_features:
        raise SchemaValidationError(
            "All feature columns contain 100% missing values (no usable features remain for training)."
        )

    excluded = set(drops) | set(all_nan_cols)
    sens = [s for s in (sensitive_features or []) if s not in excluded and s != target_col]
    return validate_binary_dataset(
        df_train=df_train,
        df_test=df_test,
        target_col=target_col,
        dataset_id=dataset_id,
        display_name=display_name,
        positive_label=positive_label,
        sensitive_features=sens,
        caveats=caveats,
        source="custom_csv",
        has_train_split=True,
    )


def load_byom_evaluation_dataset(
    eval_path: Path,
    *,
    target_col: str,
    feature_columns: list[str],
    feature_rename_map: dict[str, str] | None = None,
    train_path: Path | None = None,
    display_name: str = "BYOM Evaluation Dataset",
    dataset_id: str = "byom_eval",
    positive_label: Any | None = None,
    sensitive_features: list[str] | None = None,
) -> LoadedDataset:
    """Build a LoadedDataset for Workflow B (labelled eval CSV + optional reference train CSV).

    When ``train_path`` is None, ``has_train_split`` is set to False and ``X_train``/``y_train``
    are empty typed frames so downstream modules honestly skip train-dependent diagnostics
    rather than fabricating self-comparison drift or overfitting gaps.
    """
    df_eval = read_csv_safely(eval_path)
    if target_col not in df_eval.columns:
        raise SchemaValidationError(f"Target column {target_col!r} not found in evaluation CSV.")

    # feature_rename_map maps {csv_col_name: expected_model_feature_name}
    rename = dict(feature_rename_map or {})
    if rename:
        df_eval = df_eval.rename(columns=rename)

    missing_feats = [c for c in feature_columns if c not in df_eval.columns]
    if missing_feats:
        raise SchemaValidationError(
            f"Evaluation CSV is missing required model feature(s): {missing_feats}"
        )

    caveats: list[str] = []
    missing_eval_y = int(df_eval[target_col].isna().sum())
    if missing_eval_y > 0:
        df_eval = df_eval.dropna(subset=[target_col]).reset_index(drop=True)
        caveats.append(f"Dropped {missing_eval_y} evaluation row(s) with missing target values.")

    if df_eval.empty:
        raise SchemaValidationError("Evaluation CSV has no usable rows after dropping missing targets.")

    keep_cols = list(feature_columns) + [target_col]
    # Keep sensitive features if any are outside feature_columns? No, v1 requires sensitive in features
    sens = [s for s in (sensitive_features or []) if s in feature_columns]

    if train_path is not None:
        df_train = read_csv_safely(train_path)
        if target_col not in df_train.columns:
            raise SchemaValidationError(
                f"Target column {target_col!r} not found in reference training CSV."
            )
        if rename:
            df_train = df_train.rename(columns=rename)
        missing_tr = [c for c in feature_columns if c not in df_train.columns]
        if missing_tr:
            raise SchemaValidationError(
                f"Reference training CSV is missing required model feature(s): {missing_tr}"
            )
        missing_tr_y = int(df_train[target_col].isna().sum())
        if missing_tr_y > 0:
            df_train = df_train.dropna(subset=[target_col]).reset_index(drop=True)
            caveats.append(f"Dropped {missing_tr_y} training row(s) with missing target values.")

        return validate_binary_dataset(
            df_train=df_train[keep_cols],
            df_test=df_eval[keep_cols],
            target_col=target_col,
            dataset_id=dataset_id,
            display_name=display_name,
            positive_label=positive_label,
            sensitive_features=sens,
            caveats=caveats,
            source="byom_eval",
            has_train_split=True,
        )

    # Evaluation-only BYOM (no reference training CSV)
    X_test = df_eval[feature_columns].reset_index(drop=True).copy()
    y_raw = df_eval[target_col].reset_index(drop=True)

    # Reuse exact binary target validation (passing y_raw as both args for validation only)
    _, y_test_bin, pos_str, neg_str = _detect_and_binarize_target(
        y_raw, y_raw, positive_label=positive_label
    )

    numeric_features = [c for c in feature_columns if pd.api.types.is_numeric_dtype(X_test[c])]
    categorical_features = [c for c in feature_columns if c not in numeric_features]

    caveats.append(
        "Evaluation-only BYOM run (no reference training CSV supplied): train-vs-test drift, "
        "train-test overlap, baseline retraining, overfitting gap, and training-distribution OOD "
        "checks are marked unavailable rather than approximated."
    )

    X_train_empty = X_test.iloc[0:0].copy()
    y_train_empty = y_test_bin.iloc[0:0].copy()

    metadata = DatasetMetadata(
        dataset_id=dataset_id,
        display_name=display_name,
        task_type=TaskType.BINARY_CLASSIFICATION,
        n_train=0,
        n_test=len(X_test),
        n_features=len(feature_columns),
        feature_names=list(feature_columns),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        target_col=target_col,
        positive_label=pos_str,
        negative_label=neg_str,
        train_positive_rate=0.0,
        test_positive_rate=float(y_test_bin.mean()),
        sensitive_features=sens,
        train_sha256="unavailable_no_train_split",
        test_sha256=dataframe_sha256(pd.concat([X_test, y_test_bin.rename(target_col)], axis=1)),
        source="byom_eval",
        has_train_split=False,
        has_labels=True,
        caveats=caveats,
    )

    return LoadedDataset(
        X_train=X_train_empty,
        X_test=X_test,
        y_train=y_train_empty,
        y_test=y_test_bin,
        metadata=metadata,
    )
