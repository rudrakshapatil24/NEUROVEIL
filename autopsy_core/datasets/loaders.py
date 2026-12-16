"""Built-in dataset loaders and strict binary-classification validation.

Version 1 supports binary classification only. Any multiclass or continuous
regression target is rejected with an informative UnsupportedTaskError.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split

from autopsy_core.exceptions import SchemaValidationError, UnsupportedTaskError
from autopsy_core.schemas import DatasetMetadata, TaskType
from autopsy_core.storage import get_storage_paths

# Preserved for backward compatibility; always points to legacy <repo>/data/cache
# without evaluating NEUROVEIL_DATA_DIR at import time. Runtime loaders resolve
# dynamically via get_cache_dir().
CACHE_DIR = get_storage_paths(data_dir="").cache_dir


def get_cache_dir() -> Path:
    """Return the active dataset cache directory (respecting NEUROVEIL_DATA_DIR)."""
    return get_storage_paths(ensure_dirs=True).cache_dir
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuiltinDatasetInfo:
    """Catalogue entry describing a built-in benchmark dataset."""

    dataset_id: str
    display_name: str
    description: str
    default_sensitive_features: list[str]
    supports_fairness: bool
    requires_download: bool
    caveats: list[str]


@dataclass
class LoadedDataset:
    """Validated train/test split ready for MODEL AUTOPSY."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    metadata: DatasetMetadata


BUILTIN_REGISTRY: dict[str, BuiltinDatasetInfo] = {
    "breast_cancer": BuiltinDatasetInfo(
        dataset_id="breast_cancer",
        display_name="Breast Cancer Wisconsin (Diagnostic)",
        description="569 tumor biopsies with 30 numeric cell-nucleus features. Predicts malignant vs. benign.",
        default_sensitive_features=[],
        supports_fairness=False,
        requires_download=False,
        caveats=[
            "Small sample size (569 rows) with high separability; models easily achieve >95% accuracy.",
            "Contains strongly correlated feature groups (radius, perimeter, area) — great for testing XAI correlation warnings.",
            "No demographic/sensitive attributes; fairness analysis is not applicable.",
        ],
    ),
    "adult_income": BuiltinDatasetInfo(
        dataset_id="adult_income",
        display_name="UCI Adult Census Income",
        description="48,842 US Census records (1994) with 14 mixed features. Predicts income > $50K.",
        default_sensitive_features=["sex", "race"],
        supports_fairness=True,
        requires_download=True,
        caveats=[
            "Derived from 1994 US Census data with documented historical quirks; Ding et al. (2021) recommend Folktables for modern policy benchmarking.",
            "Contains missing categorical values ('?') and ~24% positive class imbalance.",
        ],
    ),
    "taiwan_credit": BuiltinDatasetInfo(
        dataset_id="taiwan_credit",
        display_name="Default of Credit Card Clients (Taiwan)",
        description="30,000 credit card clients in Taiwan (2005) with 23 features. Predicts payment default next month.",
        default_sensitive_features=["sex", "education"],
        supports_fairness=True,
        requires_download=True,
        caveats=[
            "Contains ~22% default class imbalance; strong benchmark for calibration and probability diagnostics.",
            "Some categorical codes (e.g., education=0,5,6 or marriage=0) are undocumented in the original UCI description.",
        ],
    ),
    "synthetic_clean": BuiltinDatasetInfo(
        dataset_id="synthetic_clean",
        display_name="Synthetic Clean Binary Benchmark",
        description="1,200 synthetic rows with 4 true signal features, 4 pure-noise features, and a balanced demographic group.",
        default_sensitive_features=["group"],
        supports_fairness=True,
        requires_download=False,
        caveats=[
            "Synthetic dataset designed for fast offline testing and known-ground-truth validation.",
        ],
    ),
}


def list_builtin_datasets() -> list[BuiltinDatasetInfo]:
    """Return all registered built-in datasets."""
    return list(BUILTIN_REGISTRY.values())


def dataframe_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint of a DataFrame's schema and values."""
    hasher = hashlib.sha256()
    hasher.update(",".join(map(str, df.columns)).encode("utf-8"))
    hasher.update(",".join(map(str, df.dtypes)).encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)
    hasher.update(row_hashes.tobytes())
    return hasher.hexdigest()


def _detect_and_binarize_target(
    y_train: pd.Series,
    y_test: pd.Series,
    positive_label: Any | None = None,
) -> tuple[pd.Series, pd.Series, str, str]:
    """Validate that the target is strictly binary and map it to {0, 1}."""
    if y_train.isna().any() or y_test.isna().any():
        raise SchemaValidationError(
            "Target column contains missing (NaN) values. Please remove or impute missing targets."
        )

    train_unique = pd.unique(y_train)
    all_unique = pd.unique(pd.concat([y_train, y_test], ignore_index=True))

    if len(all_unique) < 2:
        raise SchemaValidationError(
            f"Target column has only {len(all_unique)} unique value(s). Binary classification requires 2 classes."
        )

    if len(all_unique) > 2:
        is_float_continuous = pd.api.types.is_float_dtype(y_train) and len(all_unique) > 10
        detected = "regression (continuous target)" if is_float_continuous else f"multiclass classification ({len(all_unique)} classes)"
        raise UnsupportedTaskError(
            f"Detected {detected}. NEUROVEIL v1 strictly supports binary classification (2 classes). "
            "Multiclass and regression support are planned for v2."
        )

    if len(train_unique) < 2:
        raise SchemaValidationError(
            "Training target contains only 1 class; cannot train or diagnose a binary classifier."
        )

    # Determine positive vs negative label deterministically
    sorted_vals = sorted(all_unique, key=lambda v: str(v))
    if positive_label is not None:
        if positive_label not in all_unique:
            # Also try string comparison for convenience
            str_matches = [v for v in all_unique if str(v) == str(positive_label)]
            if not str_matches:
                raise SchemaValidationError(
                    f"Specified positive_label={positive_label!r} not found in target values {list(all_unique)}."
                )
            pos_val = str_matches[0]
        else:
            pos_val = positive_label
        neg_val = next(v for v in all_unique if v != pos_val)
    else:
        # Prefer numeric 1 if classes are {0, 1}, otherwise take the second sorted label
        if set(all_unique) == {0, 1}:
            neg_val, pos_val = 0, 1
        else:
            neg_val, pos_val = sorted_vals[0], sorted_vals[1]

    y_train_bin = (y_train == pos_val).astype(int).reset_index(drop=True)
    y_test_bin = (y_test == pos_val).astype(int).reset_index(drop=True)
    return y_train_bin, y_test_bin, str(pos_val), str(neg_val)


def validate_binary_dataset(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    target_col: str,
    dataset_id: str = "custom",
    display_name: str = "Custom Dataset",
    positive_label: Any | None = None,
    sensitive_features: list[str] | None = None,
    caveats: list[str] | None = None,
    source: Literal["builtin", "custom_csv", "byom_eval"] = "builtin",
    has_train_split: bool = True,
) -> LoadedDataset:
    """Validate train/test DataFrames and construct a standardized LoadedDataset."""
    if df_train.empty or df_test.empty:
        raise SchemaValidationError("Both training and test datasets must be non-empty.")

    if target_col not in df_train.columns or target_col not in df_test.columns:
        raise SchemaValidationError(
            f"Target column {target_col!r} must exist in both training and test DataFrames."
        )

    train_features = [c for c in df_train.columns if c != target_col]
    test_features = [c for c in df_test.columns if c != target_col]

    if not train_features:
        raise SchemaValidationError("Dataset must contain at least one feature column.")

    if set(train_features) != set(test_features):
        missing_in_test = sorted(set(train_features) - set(test_features))
        extra_in_test = sorted(set(test_features) - set(train_features))
        raise SchemaValidationError(
            f"Feature column mismatch between train and test. "
            f"Missing in test: {missing_in_test}; Extra in test: {extra_in_test}."
        )

    # Enforce consistent column order
    X_train = df_train[train_features].reset_index(drop=True).copy()
    X_test = df_test[train_features].reset_index(drop=True).copy()

    y_train_bin, y_test_bin, pos_label_str, neg_label_str = _detect_and_binarize_target(
        df_train[target_col].reset_index(drop=True),
        df_test[target_col].reset_index(drop=True),
        positive_label=positive_label,
    )

    numeric_features = [
        col for col in train_features if pd.api.types.is_numeric_dtype(X_train[col])
    ]
    categorical_features = [col for col in train_features if col not in numeric_features]

    sens = list(sensitive_features or [])
    unknown_sens = [s for s in sens if s not in train_features]
    if unknown_sens:
        raise SchemaValidationError(
            f"Sensitive feature(s) {unknown_sens} not found in feature columns."
        )

    metadata = DatasetMetadata(
        dataset_id=dataset_id,
        display_name=display_name,
        task_type=TaskType.BINARY_CLASSIFICATION,
        n_train=len(X_train),
        n_test=len(X_test),
        n_features=len(train_features),
        feature_names=train_features,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        target_col=target_col,
        positive_label=pos_label_str,
        negative_label=neg_label_str,
        train_positive_rate=float(y_train_bin.mean()),
        test_positive_rate=float(y_test_bin.mean()),
        sensitive_features=sens,
        train_sha256=dataframe_sha256(pd.concat([X_train, y_train_bin.rename(target_col)], axis=1)),
        test_sha256=dataframe_sha256(pd.concat([X_test, y_test_bin.rename(target_col)], axis=1)),
        source=source,
        has_train_split=has_train_split,
        has_labels=True,
        caveats=list(caveats or []),
    )

    return LoadedDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_bin,
        y_test=y_test_bin,
        metadata=metadata,
    )


def _load_breast_cancer_df() -> tuple[pd.DataFrame, str, Any]:
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    # In sklearn breast cancer, 0 = malignant, 1 = benign.
    # Map target explicitly to string labels so positive = 'malignant' is intuitive clinically.
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    df = df.drop(columns=["target"])
    return df, "diagnosis", "malignant"


def _load_synthetic_clean_df(random_state: int = 42) -> tuple[pd.DataFrame, str, Any]:
    X, y = make_classification(
        n_samples=1200,
        n_features=8,
        n_informative=4,
        n_redundant=0,
        n_repeated=0,
        class_sep=1.2,
        weights=[0.65, 0.35],
        flip_y=0.02,
        random_state=random_state,
    )
    cols = [
        "signal_0",
        "signal_1",
        "signal_2",
        "signal_3",
        "noise_0",
        "noise_1",
        "noise_2",
        "noise_3",
    ]
    df = pd.DataFrame(X, columns=cols)
    rng = np.random.default_rng(random_state)
    df["group"] = rng.choice(["Group_A", "Group_B"], size=len(df), p=[0.6, 0.4])
    df["target"] = y
    return df, "target", 1


def _load_adult_income_df() -> tuple[pd.DataFrame, str, Any]:
    cache_dir = get_cache_dir()
    cache_path = cache_dir / "adult_income.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
    else:
        bunch = fetch_openml("adult", version=2, as_frame=True, data_home=str(cache_dir))
        df = bunch.frame.copy()
        # Normalize categorical columns to object strings for clean pandas handling
        for col in df.select_dtypes(include=["category"]).columns:
            df[col] = df[col].astype("object")
        try:
            df.to_parquet(cache_path, index=False)
        except (ImportError, OSError) as exc:
            logger.debug("Skipping parquet cache write for %s: %s", cache_path.name, exc)
    target_col = "class" if "class" in df.columns else df.columns[-1]
    return df, target_col, ">50K"


def _load_taiwan_credit_df() -> tuple[pd.DataFrame, str, Any]:
    cache_dir = get_cache_dir()
    cache_path = cache_dir / "taiwan_credit.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
    else:
        bunch = fetch_openml(data_id=42477, as_frame=True, data_home=str(cache_dir))
        df = bunch.frame.copy()
        rename_map = {
            "x1": "limit_bal",
            "x2": "sex",
            "x3": "education",
            "x4": "marriage",
            "x5": "age",
            "y": "default",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        if "sex" in df.columns:
            df["sex"] = df["sex"].astype(str).map({"1": "Male", "2": "Female", "1.0": "Male", "2.0": "Female"}).fillna(df["sex"].astype(str))
        if "education" in df.columns:
            edu_map = {"1": "GradSchool", "2": "University", "3": "HighSchool", "4": "Other"}
            df["education"] = df["education"].astype(str).str.replace(".0", "", regex=False).map(edu_map).fillna("Other")
        try:
            df.to_parquet(cache_path, index=False)
        except (ImportError, OSError) as exc:
            logger.debug("Skipping parquet cache write for %s: %s", cache_path.name, exc)
    target_col = "default" if "default" in df.columns else df.columns[-1]
    pos_val = "1" if df[target_col].dtype == object or str(df[target_col].dtype) == "category" else 1
    return df, target_col, pos_val


def load_builtin_dataset(
    dataset_id: str,
    test_size: float = 0.25,
    random_state: int = 42,
    sensitive_features: list[str] | None = None,
) -> LoadedDataset:
    """Load, stratify-split, and validate one of the built-in benchmark datasets."""
    if dataset_id not in BUILTIN_REGISTRY:
        raise SchemaValidationError(
            f"Unknown built-in dataset {dataset_id!r}. Available: {sorted(BUILTIN_REGISTRY)}"
        )

    info = BUILTIN_REGISTRY[dataset_id]
    if dataset_id == "breast_cancer":
        df, target_col, pos_label = _load_breast_cancer_df()
    elif dataset_id == "synthetic_clean":
        df, target_col, pos_label = _load_synthetic_clean_df(random_state=random_state)
    elif dataset_id == "adult_income":
        df, target_col, pos_label = _load_adult_income_df()
    elif dataset_id == "taiwan_credit":
        df, target_col, pos_label = _load_taiwan_credit_df()
    else:  # pragma: no cover
        raise SchemaValidationError(f"Unhandled dataset_id: {dataset_id}")

    df_train, df_test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col],
    )

    sens = (
        sensitive_features
        if sensitive_features is not None
        else list(info.default_sensitive_features)
    )
    return validate_binary_dataset(
        df_train=df_train,
        df_test=df_test,
        target_col=target_col,
        dataset_id=info.dataset_id,
        display_name=info.display_name,
        positive_label=pos_label,
        sensitive_features=sens,
        caveats=info.caveats,
    )
