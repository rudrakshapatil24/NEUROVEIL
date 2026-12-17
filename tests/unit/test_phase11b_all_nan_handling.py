"""Phase 11B regression tests: all-NaN CSV column exclusion without SimpleImputer warning flood."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autopsy_core.adapters import DemoTrainer
from autopsy_core.datasets.csv_loader import load_custom_binary_dataset, profile_csv
from autopsy_core.exceptions import SchemaValidationError
from autopsy_core.pipeline import run_autopsy_with_artifacts
from autopsy_core.schemas import RunConfig


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    df.to_csv(path, index=False)
    return path


def test_single_all_nan_column_excluded_cleanly_with_partial_missing_preserved_and_no_imputer_warnings(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "feat_z": rng.normal(0, 1, n),
            "empty_col": [np.nan] * n,
            "feat_a": rng.normal(5, 2, n),
            "cat_partial": rng.choice(["X", "Y", None], size=n, p=[0.45, 0.45, 0.10]),
            "target": (rng.normal(0, 1, n) > 0).astype(int),
        }
    )
    # Partially missing numeric feature must be retained and imputed
    df.loc[0:11, "feat_z"] = np.nan
    csv_path = _write_csv(tmp_path / "single_all_nan.csv", df)

    profile = profile_csv(csv_path, upload_id="u1", display_filename="single_all_nan.csv")
    empty_prof = next(c for c in profile.columns if c.name == "empty_col")
    assert empty_prof.missing_rate == 1.0
    assert any("100% missing" in w for w in empty_prof.warnings)

    ds = load_custom_binary_dataset(csv_path, target_col="target", random_state=42)
    # Original feature order preserved for retained columns; all-NaN column excluded
    assert ds.metadata.feature_names == ["feat_z", "feat_a", "cat_partial"]
    assert list(ds.X_train.columns) == ["feat_z", "feat_a", "cat_partial"]
    assert list(ds.X_test.columns) == ["feat_z", "feat_a", "cat_partial"]
    assert "empty_col" not in ds.X_train.columns
    assert "empty_col" not in ds.X_test.columns
    assert any("empty_col" in c and "100%-missing" in c for c in ds.metadata.caveats)
    # Partially missing column retained with NaNs intact for leak-free imputation
    assert ds.X_train["feat_z"].isna().any() or ds.X_test["feat_z"].isna().any()

    # Full training + M1–M7 + RCE pipeline emits ZERO sklearn "Skipping features without any observed values" warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adapter = DemoTrainer.train(dataset=ds, model_type="logistic_regression", random_state=42)
        cfg = RunConfig(
            dataset_id="custom:single_all_nan",
            model_type="logistic_regression",
            workflow="custom_train",
            random_state=42,
            n_bootstrap=50,
            shap_max_background=25,
            shap_max_eval_rows=50,
            lime_num_samples=200,
            lime_n_seeds=3,
        )
        artifacts = run_autopsy_with_artifacts(config=cfg, dataset=ds, adapter=adapter)

    skip_warnings = [
        str(w.message)
        for w in caught
        if "Skipping features without any observed values" in str(w.message)
    ]
    assert skip_warnings == []
    assert artifacts.result.dataset.n_features == 3
    assert any("empty_col" in c for c in artifacts.result.dataset.caveats)


def test_multiple_all_nan_columns_excluded_with_single_clear_caveat(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame(
        {
            "nan_first": [np.nan] * n,
            "keep_b": rng.normal(0, 1, n),
            "nan_mid": [np.nan] * n,
            "keep_a": rng.normal(1, 1, n),
            "target": [0] * 40 + [1] * 40,
        }
    )
    csv_path = _write_csv(tmp_path / "multi_all_nan.csv", df)

    ds = load_custom_binary_dataset(csv_path, target_col="target", random_state=42)
    assert ds.metadata.feature_names == ["keep_b", "keep_a"]
    assert list(ds.X_train.columns) == ["keep_b", "keep_a"]
    assert list(ds.X_test.columns) == ["keep_b", "keep_a"]
    exclusion_caveats = [c for c in ds.metadata.caveats if "100%-missing" in c]
    assert len(exclusion_caveats) == 1
    assert "nan_first" in exclusion_caveats[0]
    assert "nan_mid" in exclusion_caveats[0]


def test_all_features_completely_missing_fails_safely(tmp_path: Path) -> None:
    n = 60
    df = pd.DataFrame(
        {
            "empty_1": [np.nan] * n,
            "empty_2": [np.nan] * n,
            "target": [0] * 30 + [1] * 30,
        }
    )
    csv_path = _write_csv(tmp_path / "all_empty_features.csv", df)

    with pytest.raises(SchemaValidationError, match="100% missing values"):
        load_custom_binary_dataset(csv_path, target_col="target", random_state=42)


def test_all_nan_sensitive_feature_removed_while_valid_and_partial_sensitive_preserved(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(123)
    n = 120
    df = pd.DataFrame(
        {
            "feat_num": rng.normal(0, 1, n),
            "empty_sens": [np.nan] * n,
            "valid_sens": rng.choice(["A", "B"], size=n),
            "partial_sens": rng.choice(["G1", "G2", None], size=n, p=[0.4, 0.4, 0.2]),
            "feat_extra": rng.normal(2, 1, n),
            "target": [0] * 60 + [1] * 60,
        }
    )
    df.loc[0:9, "feat_num"] = np.nan
    csv_path = _write_csv(tmp_path / "all_nan_sensitive.csv", df)

    ds = load_custom_binary_dataset(
        csv_path,
        target_col="target",
        sensitive_features=["empty_sens", "valid_sens", "partial_sens"],
        random_state=42,
    )

    # All-NaN feature is excluded from both feature columns and sensitive_features
    assert "empty_sens" not in ds.metadata.feature_names
    assert "empty_sens" not in ds.X_train.columns
    assert "empty_sens" not in ds.X_test.columns
    assert "empty_sens" not in ds.metadata.sensitive_features

    # Remaining valid and partially missing sensitive features are preserved in order
    assert ds.metadata.sensitive_features == ["valid_sens", "partial_sens"]

    # Retained feature order and partially missing preprocessing inputs remain intact
    assert ds.metadata.feature_names == ["feat_num", "valid_sens", "partial_sens", "feat_extra"]
    assert list(ds.X_train.columns) == ["feat_num", "valid_sens", "partial_sens", "feat_extra"]
    assert list(ds.X_test.columns) == ["feat_num", "valid_sens", "partial_sens", "feat_extra"]
    assert ds.X_train["partial_sens"].isna().any() or ds.X_test["partial_sens"].isna().any()
    assert ds.X_train["feat_num"].isna().any() or ds.X_test["feat_num"].isna().any()
    assert any("empty_sens" in c and "100%-missing" in c for c in ds.metadata.caveats)

    # Edge case: when the only requested sensitive feature is 100% missing, sensitive_features becomes empty cleanly
    ds_only_empty_sens = load_custom_binary_dataset(
        csv_path,
        target_col="target",
        sensitive_features=["empty_sens"],
        random_state=42,
    )
    assert ds_only_empty_sens.metadata.sensitive_features == []
    assert "empty_sens" not in ds_only_empty_sens.metadata.feature_names
