"""Sub-phase 6A unit tests for CSV profiling, leak-free custom training, ModelAdapter, and BYOM compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import skops.io as skops_io
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from autopsy_core.adapters import (
    DemoTrainer,
    ModelAdapter,
    load_model_securely,
    validate_byom_compatibility,
)
from autopsy_core.datasets import (
    load_byom_evaluation_dataset,
    load_custom_binary_dataset,
    profile_csv,
)
from autopsy_core.exceptions import SchemaValidationError, UnsupportedTaskError


def _write_sample_csv(path: Path, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(n)],
            "age": rng.integers(20, 70, size=n).astype(float),
            "income": rng.normal(50000, 12000, size=n),
            "segment": rng.choice(["Retail", "SMB", "Enterprise"], size=n),
            "const_col": ["same"] * n,
            "score_cont": rng.uniform(0, 100, size=n),
            "label": np.where(rng.random(n) > 0.45, "yes", "no"),
        }
    )
    df.loc[0, "age"] = np.nan
    df.loc[1, "segment"] = "?"
    df.to_csv(path, index=False)
    return df


def test_profile_csv_detects_candidates_missing_and_warnings(tmp_path: Path) -> None:
    csv_path = tmp_path / "customers.csv"
    _write_sample_csv(csv_path)

    prof = profile_csv(csv_path, upload_id="u1", display_filename="customers.csv")
    assert prof.n_rows == 120
    assert prof.n_cols == 7
    assert prof.n_missing_cells == 2  # NaN in age + '?' in segment
    assert "label" in prof.candidate_binary_targets
    assert "score_cont" not in prof.candidate_binary_targets
    assert len(prof.preview_rows) == 5

    by_name = {c.name: c for c in prof.columns}
    assert any("identifier" in w.lower() for w in by_name["customer_id"].warnings)
    assert by_name["const_col"].inferred_kind == "constant"


def test_custom_csv_rejects_multiclass_and_trains_leak_free(tmp_path: Path) -> None:
    csv_path = tmp_path / "customers.csv"
    df = _write_sample_csv(csv_path)

    # Multiclass rejected
    with pytest.raises(UnsupportedTaskError, match="multiclass"):
        load_custom_binary_dataset(csv_path, target_col="segment")

    # Continuous regression rejected
    with pytest.raises(UnsupportedTaskError, match="regression"):
        load_custom_binary_dataset(csv_path, target_col="score_cont")

    # Binary succeeds and preprocessing scaler fits strictly on X_train
    ds = load_custom_binary_dataset(
        csv_path,
        target_col="label",
        positive_label="yes",
        drop_columns=["customer_id", "const_col", "score_cont"],
        sensitive_features=["segment"],
        test_size=0.25,
        random_state=42,
    )
    assert ds.metadata.source == "custom_csv"
    assert ds.metadata.has_train_split is True
    assert ds.metadata.positive_label == "yes"
    assert "customer_id" not in ds.metadata.feature_names

    adapter = DemoTrainer.train(ds, model_type="logistic_regression", random_state=42, max_categories=50)
    scaler = adapter.estimator.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    expected_train_income_mean = float(ds.X_train["income"].mean())
    full_csv_income_mean = float(df["income"].mean())
    assert abs(scaler.mean_[1] - expected_train_income_mean) < 1e-10
    assert abs(scaler.mean_[1] - full_csv_income_mean) > 1e-6


def test_model_adapter_handles_string_labels_and_positive_class_selection() -> None:
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"x1": rng.normal(0, 1, 80), "x2": rng.normal(0, 1, 80)})
    y = np.where(X["x1"] > 0, "malignant", "benign")
    clf = LogisticRegression(random_state=42).fit(X, y)
    # clf.classes_ is ['benign', 'malignant'] (sorted alphabetically)

    ad_mal = ModelAdapter(clf, feature_names=["x1", "x2"], positive_class_label="malignant")
    ad_ben = ModelAdapter(clf, feature_names=["x1", "x2"], positive_class_label="benign")

    p_mal = ad_mal.predict_proba_pos(X)
    p_ben = ad_ben.predict_proba_pos(X)
    assert p_mal is not None and p_ben is not None
    assert np.allclose(p_mal + p_ben, 1.0, atol=1e-12)
    assert np.array_equal(ad_mal.predict(X), 1 - ad_ben.predict(X))
    assert ad_mal.extract_metadata().positive_class_label == "malignant"

    with pytest.raises(SchemaValidationError, match="not found"):
        ModelAdapter(clf, feature_names=["x1", "x2"], positive_class_label="unknown")


def test_byom_compatibility_and_eval_only_dataset(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    X = pd.DataFrame({"f1": rng.normal(0, 1, 60), "f2": rng.normal(0, 1, 60)})
    y = (X["f1"] - 0.5 * X["f2"] > 0).astype(int)

    pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(random_state=42))]).fit(X, y)
    model_path = tmp_path / "pipe.skops"
    skops_io.dump(pipe, model_path)

    # Save eval CSV with renamed feature column
    eval_df = X.rename(columns={"f1": "feat_one"}).copy()
    eval_df["target"] = y
    eval_path = tmp_path / "eval.csv"
    eval_df.to_csv(eval_path, index=False)

    art = load_model_securely(model_path)

    # Without mapping -> incompatible
    bad = validate_byom_compatibility(art, eval_path, target_col="target")
    assert bad.compatible is False
    assert any("f1" in e for e in bad.errors)

    # With mapping -> compatible + honest eval-only capabilities
    ok = validate_byom_compatibility(
        art, eval_path, target_col="target", feature_mapping={"f1": "feat_one"}
    )
    assert ok.compatible is True
    assert ok.resolved_feature_order == ["f1", "f2"]
    assert ok.has_train_split is False
    cap_map = {c.name: c.status for c in ok.capabilities}
    assert cap_map["Train-vs-Test Drift (KS / Chi² / PSI) & Train-Test Overlap"] == "unavailable"
    assert cap_map["Train-vs-Test Overfitting / Generalization Gap"] == "unavailable"

    # Build eval-only LoadedDataset
    ds = load_byom_evaluation_dataset(
        eval_path,
        target_col="target",
        feature_columns=["f1", "f2"],
        feature_rename_map={"feat_one": "f1"},
    )
    assert ds.metadata.has_train_split is False
    assert ds.metadata.n_train == 0
    assert ds.metadata.n_test == 60
    assert ds.metadata.train_sha256 == "unavailable_no_train_split"

    # Model without predict_proba (RidgeClassifier) also validates cleanly with warning
    rc = RidgeClassifier(random_state=42).fit(X, y)
    rc_path = tmp_path / "ridge.skops"
    skops_io.dump(rc, rc_path)
    rc_art = load_model_securely(rc_path)
    rc_check = validate_byom_compatibility(
        rc_art, eval_path, target_col="target", feature_mapping={"f1": "feat_one"}
    )
    assert rc_check.compatible is True
    assert rc_check.supports_predict_proba is False
    assert any("predict_proba" in w for w in rc_check.warnings)
