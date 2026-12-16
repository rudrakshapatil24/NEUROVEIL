"""PredictionCache: compute predictions once and share across all analyzers.

Avoids running expensive model.predict / predict_proba calls repeatedly in
Performance, Fairness, Reliability, and Root-Cause modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autopsy_core.adapters.model_adapter import ModelAdapter
from autopsy_core.datasets.loaders import LoadedDataset


@dataclass(frozen=True)
class PredictionCache:
    """Cached predictions and probabilities for train and test splits."""

    y_train_true: np.ndarray
    y_test_true: np.ndarray
    y_train_pred: np.ndarray
    y_test_pred: np.ndarray
    y_train_proba: np.ndarray | None
    y_test_proba: np.ndarray | None
    decision_threshold: float
    has_train_split: bool = True

    @classmethod
    def build(
        cls,
        adapter: ModelAdapter,
        dataset: LoadedDataset,
        decision_threshold: float = 0.5,
    ) -> PredictionCache:
        """Run inference once on train (when present) and test data and store all outputs."""
        has_train = bool(dataset.metadata.has_train_split and len(dataset.X_train) > 0)

        y_test_proba = adapter.predict_proba_pos(dataset.X_test)
        if y_test_proba is not None:
            y_test_pred = (y_test_proba >= decision_threshold).astype(int)
        else:
            y_test_pred = adapter.predict(dataset.X_test)

        if has_train:
            y_train_proba = adapter.predict_proba_pos(dataset.X_train)
            if y_train_proba is not None:
                y_train_pred = (y_train_proba >= decision_threshold).astype(int)
            else:
                y_train_pred = adapter.predict(dataset.X_train)
            y_train_true = dataset.y_train.to_numpy(dtype=int)
        else:
            y_train_proba = None
            y_train_pred = np.array([], dtype=int)
            y_train_true = np.array([], dtype=int)

        return cls(
            y_train_true=y_train_true,
            y_test_true=dataset.y_test.to_numpy(dtype=int),
            y_train_pred=y_train_pred,
            y_test_pred=y_test_pred,
            y_train_proba=y_train_proba,
            y_test_proba=y_test_proba,
            decision_threshold=decision_threshold,
            has_train_split=has_train,
        )

    @property
    def test_is_error(self) -> np.ndarray:
        """Boolean array: True where test prediction != ground truth."""
        return self.y_test_pred != self.y_test_true

    @property
    def test_fp_mask(self) -> np.ndarray:
        """Boolean array: True for False Positives on test set."""
        return (self.y_test_pred == 1) & (self.y_test_true == 0)

    @property
    def test_fn_mask(self) -> np.ndarray:
        """Boolean array: True for False Negatives on test set."""
        return (self.y_test_pred == 0) & (self.y_test_true == 1)
