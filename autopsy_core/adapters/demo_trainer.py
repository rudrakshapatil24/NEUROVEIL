"""Stage 1 Built-in Demo Trainer.

Trains leak-free scikit-learn Pipelines (preprocessing fit ONLY on training data)
and wraps them in ModelAdapter so the entire diagnostic engine treats built-in
models identically to Stage 2 user-supplied models.
"""

from __future__ import annotations

import time
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from autopsy_core.adapters.model_adapter import ModelAdapter
from autopsy_core.datasets import LoadedDataset
from autopsy_core.exceptions import SchemaValidationError

DEMO_MODELS: dict[str, dict[str, str]] = {
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "family": "linear",
        "description": "Fast, interpretable linear baseline with L2 regularization.",
    },
    "random_forest": {
        "display_name": "Random Forest",
        "family": "tree",
        "description": "Ensemble of decision trees; strong tabular default with fast TreeSHAP support.",
    },
    "hist_gradient_boosting": {
        "display_name": "Histogram Gradient Boosting",
        "family": "tree",
        "description": "Fast boosted trees (LightGBM-inspired) inside scikit-learn.",
    },
    "mlp_classifier": {
        "display_name": "Neural Network (MLP)",
        "family": "neural",
        "description": "Two-layer feedforward neural network; exercises model-agnostic KernelSHAP.",
    },
}


class DemoTrainer:
    """Builds and fits clean scikit-learn Pipelines for built-in or uploaded CSVs."""

    @staticmethod
    def build_preprocessor(
        numeric_features: list[str],
        categorical_features: list[str],
        scale_numeric: bool = True,
        dense_output: bool = False,
        max_categories: int | None = None,
    ) -> ColumnTransformer:
        """Create a ColumnTransformer fit strictly on training data."""
        transformers: list[tuple[str, Any, list[str]]] = []

        if numeric_features:
            num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
            if scale_numeric:
                num_steps.append(("scaler", StandardScaler()))
            transformers.append(("num", Pipeline(num_steps), numeric_features))

        if categorical_features:
            ohe_kwargs: dict[str, Any] = {
                "handle_unknown": "ignore",
                "sparse_output": not dense_output,
            }
            if max_categories is not None:
                ohe_kwargs["max_categories"] = max_categories
            cat_steps: list[tuple[str, Any]] = [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(**ohe_kwargs)),
            ]
            transformers.append(("cat", Pipeline(cat_steps), categorical_features))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    @classmethod
    def train(
        cls,
        dataset: LoadedDataset,
        model_type: str = "random_forest",
        random_state: int = 42,
        max_categories: int | None = None,
    ) -> ModelAdapter:
        """Train a model on dataset.X_train/y_train and return a wrapped ModelAdapter."""
        if model_type not in DEMO_MODELS:
            raise SchemaValidationError(
                f"Unknown model_type {model_type!r}. Available: {sorted(DEMO_MODELS)}"
            )

        meta = dataset.metadata
        dense_needed = model_type == "hist_gradient_boosting"
        scale_needed = model_type in ("logistic_regression", "mlp_classifier")

        preprocessor = cls.build_preprocessor(
            numeric_features=meta.numeric_features,
            categorical_features=meta.categorical_features,
            scale_numeric=scale_needed,
            dense_output=dense_needed,
            max_categories=max_categories,
        )

        if model_type == "logistic_regression":
            estimator = LogisticRegression(max_iter=1000, random_state=random_state)
        elif model_type == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=1,
            )
        elif model_type == "hist_gradient_boosting":
            estimator = HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=6,
                random_state=random_state,
            )
        elif model_type == "mlp_classifier":
            estimator = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=300,
                early_stopping=True,
                random_state=random_state,
            )
        else:  # pragma: no cover
            raise SchemaValidationError(f"Unhandled model_type: {model_type}")

        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])

        start = time.perf_counter()
        pipe.fit(dataset.X_train, dataset.y_train)
        elapsed = round(time.perf_counter() - start, 4)

        return ModelAdapter(
            estimator=pipe,
            feature_names=meta.feature_names,
            model_name=DEMO_MODELS[model_type]["display_name"],
            training_time_sec=elapsed,
        )
