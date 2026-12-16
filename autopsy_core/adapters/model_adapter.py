"""Unified ModelAdapter interface for MODEL AUTOPSY.

Every diagnostic module interacts exclusively with ModelAdapter — never directly
with raw scikit-learn estimators. This ensures Stage 1 (Built-in Demo Trainer)
and Stage 2 (Bring-Your-Own Model) behave identically downstream.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from autopsy_core.exceptions import SchemaValidationError, UnsupportedTaskError
from autopsy_core.schemas import ModelFamily, ModelMetadata

TREE_CLASSES = (
    DecisionTreeClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
LINEAR_CLASSES = (LogisticRegression, RidgeClassifier, SGDClassifier)
NEURAL_CLASSES = (MLPClassifier,)


def _unwrap_final_estimator(estimator: BaseEstimator) -> BaseEstimator:
    """Return the final predictive estimator if wrapped in a sklearn Pipeline."""
    if isinstance(estimator, Pipeline):
        return estimator.steps[-1][1]
    return estimator


def _detect_model_family(estimator: BaseEstimator) -> ModelFamily:
    final = _unwrap_final_estimator(estimator)
    if isinstance(final, TREE_CLASSES):
        return ModelFamily.TREE
    if isinstance(final, LINEAR_CLASSES):
        return ModelFamily.LINEAR
    if isinstance(final, NEURAL_CLASSES):
        return ModelFamily.NEURAL
    # Fallback by class name for future tree libraries (XGBoost / LightGBM / CatBoost)
    cls_name = type(final).__name__.lower()
    if any(tok in cls_name for tok in ("xgb", "lgbm", "lightgbm", "catboost", "forest", "tree", "boost")):
        return ModelFamily.TREE
    return ModelFamily.OTHER


def _safe_hyperparameters(estimator: BaseEstimator) -> dict[str, Any]:
    """Extract JSON-serializable hyperparameters from the final estimator."""
    final = _unwrap_final_estimator(estimator)
    raw = final.get_params(deep=False)
    clean: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


class ModelAdapter:
    """Standardized wrapper around any fitted binary scikit-learn classifier/Pipeline."""

    def __init__(
        self,
        estimator: BaseEstimator,
        feature_names: list[str],
        model_name: str | None = None,
        training_time_sec: float | None = None,
        positive_class_label: Any | None = None,
        source: Literal["demo_trainer", "byom_skops", "byom_joblib", "byom_pickle"] = "demo_trainer",
        model_sha256: str | None = None,
        saved_sklearn_version: str | None = None,
        security_warnings: list[str] | None = None,
    ) -> None:
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self.training_time_sec = training_time_sec
        self.source = source
        self.model_sha256 = model_sha256
        self.saved_sklearn_version = saved_sklearn_version
        self.security_warnings = list(security_warnings or [])
        final = _unwrap_final_estimator(estimator)
        self.model_name = model_name or type(final).__name__

        # Verify binary classification classes_ if available
        classes = getattr(estimator, "classes_", getattr(final, "classes_", None))
        if classes is not None and len(classes) != 2:
            raise UnsupportedTaskError(
                f"Model outputs {len(classes)} classes ({list(classes)}). "
                "NEUROVEIL v1 supports binary classification models only."
            )

        self.classes_: list[Any] | None = list(classes) if classes is not None else None
        self.positive_class_index: int = 1
        self.positive_class_raw: Any = 1

        if self.classes_ is not None:
            if positive_class_label is not None:
                matched_idx: int | None = None
                for idx, cls_val in enumerate(self.classes_):
                    if cls_val == positive_class_label or str(cls_val) == str(positive_class_label):
                        matched_idx = idx
                        break
                if matched_idx is None:
                    raise SchemaValidationError(
                        f"positive_class_label={positive_class_label!r} not found in model "
                        f"classes_={self.classes_}."
                    )
                self.positive_class_index = matched_idx
                self.positive_class_raw = self.classes_[matched_idx]
            else:
                # Default: class value 1 if classes are {0, 1}, otherwise classes_[1]
                if set(self.classes_) == {0, 1}:
                    self.positive_class_index = self.classes_.index(1)
                    self.positive_class_raw = 1
                else:
                    self.positive_class_index = 1
                    self.positive_class_raw = self.classes_[1]

        self.supports_predict_proba = hasattr(estimator, "predict_proba")
        self.model_family = _detect_model_family(estimator)

    def _align_features(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise SchemaValidationError("ModelAdapter expects a pandas DataFrame.")
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise SchemaValidationError(
                f"Input DataFrame is missing expected model feature(s): {missing}"
            )
        return X[self.feature_names]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return hard binary predictions {0, 1} aligned to positive_class_raw."""
        X_aligned = self._align_features(X)
        preds = np.asarray(self.estimator.predict(X_aligned))
        if self.classes_ is not None:
            return (preds == self.positive_class_raw).astype(int)
        return preds.astype(int)

    def predict_proba_pos(self, X: pd.DataFrame) -> np.ndarray | None:
        """Return positive-class probabilities in [0, 1], or None if unsupported."""
        if not self.supports_predict_proba:
            return None
        X_aligned = self._align_features(X)
        proba = np.asarray(self.estimator.predict_proba(X_aligned), dtype=float)
        if proba.ndim != 2 or proba.shape[1] != 2:
            raise UnsupportedTaskError(
                f"Expected binary predict_proba shape (N, 2), got {proba.shape}."
            )
        return np.clip(proba[:, self.positive_class_index], 0.0, 1.0)

    def extract_metadata(self) -> ModelMetadata:
        """Build the Model Card metadata schema."""
        final = _unwrap_final_estimator(self.estimator)
        is_pipe = isinstance(self.estimator, Pipeline)
        steps = [name for name, _ in self.estimator.steps] if is_pipe else []
        n_expected = getattr(self.estimator, "n_features_in_", len(self.feature_names))
        return ModelMetadata(
            model_name=self.model_name,
            estimator_class=type(final).__name__,
            model_family=self.model_family,
            is_pipeline=is_pipe,
            pipeline_steps=steps,
            supports_predict_proba=self.supports_predict_proba,
            n_features_expected=int(n_expected) if n_expected is not None else None,
            hyperparameters=_safe_hyperparameters(self.estimator),
            training_time_sec=self.training_time_sec,
            sklearn_version=sklearn.__version__,
            source=self.source,
            model_sha256=self.model_sha256,
            saved_sklearn_version=self.saved_sklearn_version,
            positive_class_label=str(self.positive_class_raw) if self.classes_ is not None else None,
            security_warnings=list(self.security_warnings),
        )
