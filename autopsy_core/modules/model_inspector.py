"""M2 — Model Inspector for binary classification models.

Produces:
1. Standardized Model Card summary from ModelAdapter.
2. Pipeline inspection (step breakdown + hygiene checks for scaling,
   imputation, and unseen category handling).
3. Automatic Majority-Class baseline (DummyClassifier(strategy='prior'), which
   predicts the majority class for hard labels and class priors for calibrated
   baseline probabilities).
4. Automatic Logistic Regression baseline trained leak-free on X_train.
5. Meaningful metric comparison (deltas) against the evaluated model using
   PredictionCache (no redundant inference on the evaluated model).

Statistical Assumptions & Limitations
-------------------------------------
1. The Logistic Regression baseline uses default L2 regularization (C=1.0) with
   median/most-frequent imputation, StandardScaler, and OneHotEncoder; tuned
   linear models or feature interactions could perform differently.
2. Baseline deltas are point-estimate comparisons on the test split; small
   differences (e.g., < 0.01 AUC) may fall within sampling noise on small datasets.
3. Majority-class baseline uses strategy='prior' so hard predictions equal the
   most frequent training class while predicted probabilities equal training
   class priors (yielding ROC-AUC = 0.50 and finite reference Log Loss / Brier).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from autopsy_core.adapters.demo_trainer import DemoTrainer
from autopsy_core.adapters.model_adapter import ModelAdapter, _unwrap_final_estimator
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets.loaders import LoadedDataset
from autopsy_core.modules.performance import compute_binary_metrics
from autopsy_core.schemas import Finding, ModelFamily, Severity

MODEL_INSPECTOR_LIMITATIONS: list[str] = [
    "The Logistic Regression reference baseline uses default L2 regularization (C=1.0) without hyperparameter tuning.",
    "Majority-class baseline uses DummyClassifier(strategy='prior') so hard predictions match the majority class while probabilities reflect training class priors (proper scoring baseline).",
    "Small performance deltas against baselines may be within sampling variance on small test sets; inspect M3 bootstrap CIs.",
]


@dataclass
class ModelInspectionResult:
    """Structured output of M2 Model Inspector."""

    section: dict[str, Any]
    findings: list[Finding]


def _inspect_pipeline(adapter: ModelAdapter, dataset: LoadedDataset) -> dict[str, Any]:
    """Inspect sklearn Pipeline structure and preprocessing hygiene."""
    est = adapter.estimator
    is_pipe = isinstance(est, Pipeline)
    final_est = _unwrap_final_estimator(est)

    steps_detail: list[dict[str, Any]] = []
    has_imputer = False
    has_scaler = False
    has_ohe = False
    ohe_handles_unknown = True

    def _scan_transformer(obj: Any) -> None:
        nonlocal has_imputer, has_scaler, has_ohe, ohe_handles_unknown
        if isinstance(obj, SimpleImputer) or "imputer" in type(obj).__name__.lower():
            has_imputer = True
        if isinstance(obj, (StandardScaler, RobustScaler)) or "scaler" in type(obj).__name__.lower():
            has_scaler = True
        if isinstance(obj, OneHotEncoder):
            has_ohe = True
            if getattr(obj, "handle_unknown", "error") != "ignore":
                ohe_handles_unknown = False
        if isinstance(obj, Pipeline):
            for _, sub in obj.steps:
                _scan_transformer(sub)
        elif isinstance(obj, ColumnTransformer):
            for _, sub, _ in obj.transformers:
                if sub not in ("drop", "passthrough"):
                    _scan_transformer(sub)

    if is_pipe:
        for name, step_obj in est.steps:
            steps_detail.append(
                {
                    "name": name,
                    "class_name": type(step_obj).__name__,
                }
            )
            _scan_transformer(step_obj)

    native_nan_support = isinstance(final_est, HistGradientBoostingClassifier)
    dataset_has_missing = bool(dataset.X_train.isna().any().any() or dataset.X_test.isna().any().any())
    needs_scaler = adapter.model_family in (ModelFamily.LINEAR, ModelFamily.NEURAL)

    return {
        "is_pipeline": is_pipe,
        "steps": steps_detail,
        "has_imputer": has_imputer,
        "native_nan_support": native_nan_support,
        "dataset_has_missing": dataset_has_missing,
        "has_scaler": has_scaler,
        "needs_scaler": needs_scaler,
        "has_one_hot_encoder": has_ohe,
        "ohe_handles_unknown": ohe_handles_unknown if has_ohe else None,
    }


def _compute_deltas(
    evaluated: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, float | None]:
    """Compute (evaluated - baseline) deltas for key binary metrics.

    Note: Higher is better for accuracy, precision, recall, f1, roc_auc, pr_auc;
    LOWER is better for log_loss and brier_score.
    """
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "log_loss", "brier_score"]
    deltas: dict[str, float | None] = {}
    for k in keys:
        ev_v = evaluated.get(k)
        bl_v = baseline.get(k)
        deltas[k] = float(ev_v - bl_v) if (ev_v is not None and bl_v is not None) else None
    return deltas


def inspect_model(
    adapter: ModelAdapter,
    dataset: LoadedDataset,
    cache: PredictionCache,
    random_state: int = 42,
) -> ModelInspectionResult:
    """Run M2 Model Inspector using ModelAdapter and PredictionCache."""
    model_meta = adapter.extract_metadata()
    pipeline_info = _inspect_pipeline(adapter, dataset)

    evaluated_metrics = compute_binary_metrics(
        cache.y_test_true, cache.y_test_pred, cache.y_test_proba
    )

    has_train = bool(dataset.metadata.has_train_split and len(dataset.X_train) > 0)
    y_train_arr = dataset.y_train.to_numpy(dtype=int)
    y_test_arr = dataset.y_test.to_numpy(dtype=int)

    majority_metrics: dict[str, Any] | None = None
    logistic_metrics: dict[str, Any] | None = None
    majority_note: str | None = None
    logistic_note: str | None = None

    if not has_train:
        majority_note = (
            "Unavailable (evaluation-only BYOM run): no reference training CSV was supplied to fit a leak-free baseline."
        )
        logistic_note = (
            "Unavailable (evaluation-only BYOM run): no reference training CSV was supplied to fit a leak-free baseline."
        )
    else:
        # 1. Majority-Class Baseline (strategy='prior' => majority hard prediction + prior probs)
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(dataset.X_train, y_train_arr)
        dummy_pred = dummy.predict(dataset.X_test).astype(int)
        dummy_proba_full = dummy.predict_proba(dataset.X_test)
        if dummy_proba_full.shape[1] == 2:
            pos_col = int(np.where(dummy.classes_ == 1)[0][0])
            dummy_proba: np.ndarray | None = dummy_proba_full[:, pos_col].astype(float)
        else:
            dummy_proba = None
        majority_metrics = compute_binary_metrics(y_test_arr, dummy_pred, dummy_proba)

        # 2. Logistic Regression Baseline (fit strictly on X_train)
        if len(np.unique(y_train_arr)) < 2:
            logistic_note = "Skipped Logistic Regression baseline: y_train has fewer than 2 classes."
        else:
            try:
                preprocessor = DemoTrainer.build_preprocessor(
                    numeric_features=dataset.metadata.numeric_features,
                    categorical_features=dataset.metadata.categorical_features,
                    scale_numeric=True,
                    dense_output=False,
                )
                lr_pipe = Pipeline(
                    [
                        ("preprocessor", preprocessor),
                        ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
                    ]
                )
                lr_pipe.fit(dataset.X_train, y_train_arr)
                lr_proba = np.clip(lr_pipe.predict_proba(dataset.X_test)[:, 1], 0.0, 1.0)
                lr_pred = (lr_proba >= cache.decision_threshold).astype(int)
                logistic_metrics = compute_binary_metrics(y_test_arr, lr_pred, lr_proba)
            except (ValueError, RuntimeError) as exc:  # pragma: no cover - defensive fallback
                logistic_note = f"Logistic Regression baseline failed to fit: {exc}"

    vs_majority = (
        _compute_deltas(evaluated_metrics, majority_metrics)
        if majority_metrics is not None
        else None
    )
    vs_logistic = (
        _compute_deltas(evaluated_metrics, logistic_metrics)
        if logistic_metrics is not None
        else None
    )

    # --- Diagnostic Findings ---
    findings: list[Finding] = []
    n_test = evaluated_metrics["n_samples"]

    # MODEL-001: Model fails to beat majority-class baseline (only when baseline exists)
    if majority_metrics is not None:
        ev_auc = evaluated_metrics["roc_auc"]
        ev_acc = evaluated_metrics["accuracy"]
        maj_acc = majority_metrics["accuracy"]
        ev_f1 = evaluated_metrics["f1"]
        maj_f1 = majority_metrics["f1"]

        fails_auc = ev_auc is not None and ev_auc <= 0.52
        fails_hard = (
            ev_acc is not None
            and maj_acc is not None
            and ev_f1 is not None
            and maj_f1 is not None
            and ev_acc <= maj_acc + 0.005
            and ev_f1 <= maj_f1 + 0.01
        )
        if fails_auc or fails_hard:
            findings.append(
                Finding(
                    id="MODEL-001",
                    module="model_inspector",
                    severity=Severity.CRITICAL,
                    title="Evaluated model does not meaningfully beat the Majority-Class baseline",
                    simple_summary=(
                        f"{model_meta.model_name} performs no better than always guessing the most "
                        "common class. The model has not learned useful predictive signal."
                    ),
                    technical_detail=(
                        f"Model accuracy={ev_acc}, F1={ev_f1}, ROC-AUC={ev_auc} vs. "
                        f"Majority baseline accuracy={maj_acc}, F1={maj_f1}, ROC-AUC={majority_metrics['roc_auc']}."
                    ),
                    evidence={
                        "evaluated": evaluated_metrics,
                        "majority_baseline": majority_metrics,
                        "deltas_vs_majority": vs_majority,
                    },
                    sample_size=n_test,
                    confidence=0.95,
                    suggested_actions=[
                        "Check target alignment, feature preprocessing, and class imbalance.",
                        "Inspect M1 Dataset Inspector for missingness, drift, or uninformative features.",
                    ],
                )
            )

    # MODEL-002: Complex model does not outperform Logistic Regression baseline
    if (
        vs_logistic is not None
        and adapter.model_family in (ModelFamily.TREE, ModelFamily.NEURAL, ModelFamily.OTHER)
        and model_meta.estimator_class != "LogisticRegression"
    ):
        d_auc = vs_logistic.get("roc_auc")
        d_f1 = vs_logistic.get("f1")
        if (d_auc is not None and d_auc <= 0.005) and (d_f1 is not None and d_f1 <= 0.005):
            findings.append(
                Finding(
                    id="MODEL-002",
                    module="model_inspector",
                    severity=Severity.INFO,
                    title=f"{model_meta.model_name} does not beat a simple Logistic Regression baseline",
                    simple_summary=(
                        f"A simple linear model matches or beats {model_meta.model_name} on the test set. "
                        "A simpler model may be easier to interpret and maintain."
                    ),
                    technical_detail=(
                        f"Delta vs. Logistic Regression: ROC-AUC={d_auc:+.4f}, F1={d_f1:+.4f}, "
                        f"Accuracy={vs_logistic.get('accuracy'):+.4f}."
                    ),
                    evidence={
                        "deltas_vs_logistic": vs_logistic,
                        "logistic_baseline": logistic_metrics,
                    },
                    sample_size=n_test,
                    confidence=0.8,
                    suggested_actions=[
                        "Consider using Logistic Regression for simpler interpretability, or tune the complex model.",
                    ],
                )
            )

    # MODEL-003: No predict_proba support
    if not model_meta.supports_predict_proba:
        findings.append(
            Finding(
                id="MODEL-003",
                module="model_inspector",
                severity=Severity.WARNING,
                title=f"{model_meta.estimator_class} does not expose predict_proba",
                simple_summary=(
                    "This model only outputs hard yes/no decisions without confidence scores, "
                    "so probability-based diagnostics (ROC-AUC, calibration, threshold tuning) are unavailable."
                ),
                technical_detail=(
                    f"ModelAdapter.supports_predict_proba=False for {model_meta.estimator_class}. "
                    "Wrap with CalibratedClassifierCV if calibrated probability estimates are needed."
                ),
                evidence={"estimator_class": model_meta.estimator_class},
                sample_size=n_test,
                confidence=1.0,
                suggested_actions=[
                    "Wrap the estimator with sklearn.calibration.CalibratedClassifierCV to obtain probabilities.",
                ],
            )
        )

    # MODEL-004: Pipeline hygiene observations
    hygiene_issues: list[str] = []
    if not pipeline_info["is_pipeline"]:
        hygiene_issues.append("Estimator is not wrapped in a scikit-learn Pipeline (higher train-serve skew risk).")
    if pipeline_info["needs_scaler"] and not pipeline_info["has_scaler"] and dataset.metadata.numeric_features:
        hygiene_issues.append(
            f"{model_meta.estimator_class} ({model_meta.model_family.value} family) has no feature scaler in its pipeline."
        )
    if pipeline_info["ohe_handles_unknown"] is False:
        hygiene_issues.append("OneHotEncoder does not set handle_unknown='ignore' (may crash on unseen test categories).")

    if hygiene_issues:
        findings.append(
            Finding(
                id="MODEL-004",
                module="model_inspector",
                severity=Severity.INFO,
                title="Pipeline hygiene observations",
                simple_summary=(
                    "Some preprocessing safeguards (such as bundling scaling/encoding inside a single Pipeline) "
                    "are missing, which can cause deployment bugs."
                ),
                technical_detail=" ".join(hygiene_issues),
                evidence={"hygiene_issues": hygiene_issues, "pipeline": pipeline_info},
                sample_size=n_test,
                confidence=0.9,
                suggested_actions=[
                    "Bundle imputation, scaling, and encoding inside a single scikit-learn Pipeline.",
                ],
            )
        )

    section: dict[str, Any] = {
        "model_card": model_meta.model_dump(),
        "pipeline_inspection": pipeline_info,
        "evaluated_model_metrics": evaluated_metrics,
        "baselines": {
            "available": has_train,
            "reason": None if has_train else majority_note,
            "majority_class": {
                "name": "Majority-Class Baseline (DummyClassifier prior)",
                "metrics": majority_metrics,
                "deltas_model_minus_baseline": vs_majority,
                "note": majority_note,
            },
            "logistic_regression": {
                "name": "Logistic Regression Baseline (L2, C=1.0)",
                "metrics": logistic_metrics,
                "deltas_model_minus_baseline": vs_logistic,
                "note": logistic_note,
            },
        },
        "limitations": MODEL_INSPECTOR_LIMITATIONS,
    }
    return ModelInspectionResult(section=section, findings=findings)
