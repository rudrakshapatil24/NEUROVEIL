"""M3 — Performance Analyzer for binary classification models.

Computes thresholded and probabilistic metrics on train and test splits from
PredictionCache, stratified bootstrap 95% confidence intervals (including
train-test generalization gap CIs), ROC/PR curve data, a decision-threshold
sweep, and overfitting/underfitting diagnostics.

Statistical Assumptions & Limitations
-------------------------------------
1. Bootstrap confidence intervals use stratified percentile resampling
   (resampling positives and negatives separately with replacement) assuming
   observations within each split are independent and identically distributed
   (i.i.d.). CIs can be anti-conservative on very small samples (n < 50) or
   extreme class imbalance (minority count < 15).
2. ROC-AUC and PR-AUC are undefined when y_true contains only a single class;
   they are reported as None rather than fabricated.
3. Log Loss clips probabilities identically to scikit-learn's log_loss to avoid
   infinite penalties on exact 0.0 / 1.0 predictions.
4. Threshold sweep evaluates performance on the same test split; selecting a
   threshold on test data introduces mild optimistic bias and should be
   validated on a separate calibration/validation split in production.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from autopsy_core.cache import PredictionCache
from autopsy_core.schemas import Finding, Severity

PERFORMANCE_LIMITATIONS: list[str] = [
    "Stratified percentile bootstrap CIs assume i.i.d. observations and may be noisy when n < 50 or minority class count < 15.",
    "ROC-AUC and PR-AUC are undefined for single-class evaluation splits and are reported as null.",
    "Optimal thresholds identified on the test split can be slightly optimistic; confirm threshold choices on a separate validation set before deployment.",
    "When a model does not expose predict_proba, probability-based metrics (ROC-AUC, PR-AUC, Log Loss, Brier) and threshold sweeps are unavailable.",
]


@dataclass
class PerformanceResult:
    """Structured output of M3 Performance Analyzer."""

    section: dict[str, Any]
    findings: list[Finding]


def _safe_float(val: float | np.floating[Any] | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not np.isfinite(f) else f


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact binary classification metrics with safe edge-case handling.

    Matches scikit-learn's metric definitions while safely handling single-class
    targets, constant predictors, and missing probabilities.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n_samples = len(y_t)

    if n_samples == 0:
        return {
            "n_samples": 0,
            "n_positive": 0,
            "n_negative": 0,
            "positive_rate": None,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "accuracy": None,
            "precision": None,
            "recall": None,
            "specificity": None,
            "balanced_accuracy": None,
            "f1": None,
            "fpr": None,
            "fnr": None,
            "roc_auc": None,
            "pr_auc": None,
            "log_loss": None,
            "brier_score": None,
        }

    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    n_pos = tp + fn
    n_neg = tn + fp

    accuracy = float(accuracy_score(y_t, y_p))
    precision = float(precision_score(y_t, y_p, zero_division=0.0))
    recall = float(recall_score(y_t, y_p, zero_division=0.0))
    f1 = float(f1_score(y_t, y_p, zero_division=0.0))
    specificity = float(tn / n_neg) if n_neg > 0 else None
    fpr = float(fp / n_neg) if n_neg > 0 else None
    fnr = float(fn / n_pos) if n_pos > 0 else None

    if n_pos > 0 and n_neg > 0 and specificity is not None:
        balanced_accuracy: float | None = float(0.5 * (recall + specificity))
    else:
        balanced_accuracy = None

    roc_auc: float | None = None
    pr_auc: float | None = None
    ll: float | None = None
    brier: float | None = None

    if y_proba is not None:
        probs = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
        ll = _safe_float(log_loss(y_t, probs, labels=[0, 1]))
        brier = _safe_float(brier_score_loss(y_t, probs))
        if n_pos > 0 and n_neg > 0:
            roc_auc = _safe_float(roc_auc_score(y_t, probs))
            pr_auc = _safe_float(average_precision_score(y_t, probs))

    return {
        "n_samples": n_samples,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "positive_rate": float(n_pos / n_samples),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "log_loss": ll,
        "brier_score": brier,
    }


def _fast_binary_roc_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Exact tie-aware binary ROC-AUC and Average Precision without sklearn validation overhead.

    Matches sklearn.metrics.roc_auc_score and average_precision_score to < 1e-12.
    """
    n_pos = int(np.sum(y_true))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0

    ranks = rankdata(y_score, method="average")
    roc_auc = float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))

    desc_idx = np.argsort(-y_score, kind="mergesort")
    sorted_scores = y_score[desc_idx]
    sorted_y = y_true[desc_idx]
    distinct_idx = np.where(np.diff(sorted_scores))[0]
    threshold_idx = np.r_[distinct_idx, len(sorted_y) - 1]
    tps = np.cumsum(sorted_y)[threshold_idx]
    total_preds = threshold_idx + 1
    precisions = tps / total_preds
    recalls = tps / n_pos
    recall_diffs = np.diff(np.r_[0.0, recalls])
    pr_auc = float(np.sum(recall_diffs * precisions))
    return roc_auc, pr_auc


def _fast_bootstrap_replicates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    n_bootstrap: int,
    random_state: int,
) -> tuple[dict[str, np.ndarray], str | None]:
    """Run deterministic stratified bootstrap resampling for binary metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    probs = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0) if y_proba is not None else None

    pos_idx = np.flatnonzero(y_t == 1)
    neg_idx = np.flatnonzero(y_t == 0)

    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {}, (
            f"Stratified bootstrap skipped: need at least 2 samples per class "
            f"(got {len(pos_idx)} positive, {len(neg_idx)} negative)."
        )

    rng = np.random.default_rng(random_state)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n_total = n_pos + n_neg

    acc_arr = np.empty(n_bootstrap, dtype=float)
    prec_arr = np.empty(n_bootstrap, dtype=float)
    rec_arr = np.empty(n_bootstrap, dtype=float)
    f1_arr = np.empty(n_bootstrap, dtype=float)
    roc_arr = np.empty(n_bootstrap, dtype=float) if probs is not None else None
    pr_arr = np.empty(n_bootstrap, dtype=float) if probs is not None else None
    ll_arr = np.empty(n_bootstrap, dtype=float) if probs is not None else None
    brier_arr = np.empty(n_bootstrap, dtype=float) if probs is not None else None

    eps = np.finfo(float).eps

    for b in range(n_bootstrap):
        idx_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        idx_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate((idx_pos, idx_neg))

        yt = y_t[idx]
        yp = y_p[idx]

        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = n_total - tp - fp - fn

        acc_arr[b] = (tp + tn) / n_total
        prec_arr[b] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_arr[b] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = 2 * tp + fp + fn
        f1_arr[b] = (2 * tp) / denom if denom > 0 else 0.0

        if probs is not None and roc_arr is not None and pr_arr is not None and ll_arr is not None and brier_arr is not None:
            pr_b = probs[idx]
            roc_v, pr_v = _fast_binary_roc_pr_auc(yt, pr_b)
            roc_arr[b] = roc_v
            pr_arr[b] = pr_v
            pr_clipped = np.clip(pr_b, eps, 1.0 - eps)
            ll_arr[b] = float(-np.mean(yt * np.log(pr_clipped) + (1 - yt) * np.log(1.0 - pr_clipped)))
            brier_arr[b] = float(np.mean((pr_b - yt) ** 2))

    reps: dict[str, np.ndarray] = {
        "accuracy": acc_arr,
        "precision": prec_arr,
        "recall": rec_arr,
        "f1": f1_arr,
    }
    if probs is not None and roc_arr is not None and pr_arr is not None and ll_arr is not None and brier_arr is not None:
        reps["roc_auc"] = roc_arr
        reps["pr_auc"] = pr_arr
        reps["log_loss"] = ll_arr
        reps["brier_score"] = brier_arr

    return reps, None


def _summarize_ci(point: float | None, samples: np.ndarray | None) -> dict[str, float | None]:
    if point is None or samples is None or len(samples) == 0:
        return {"point": point, "ci_low": None, "ci_high": None, "std": None}
    return {
        "point": float(point),
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
        "std": float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0,
    }


def _downsample_curve(
    x: np.ndarray,
    y: np.ndarray,
    thresholds: np.ndarray,
    max_points: int = 200,
) -> tuple[list[float], list[float], list[float | None]]:
    """Downsample dense ROC/PR curves cleanly for compact JSON serialization."""
    n = len(x)
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))

    x_out = [float(x[i]) for i in idx]
    y_out = [float(y[i]) for i in idx]
    t_out: list[float | None] = []
    for i in idx:
        if i < len(thresholds) and np.isfinite(thresholds[i]):
            t_out.append(float(thresholds[i]))
        else:
            t_out.append(None)
    return x_out, y_out, t_out


def _compute_threshold_sweep(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    active_threshold: float,
) -> dict[str, Any]:
    """Evaluate precision/recall/F1/accuracy/FPR across decision thresholds."""
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    if round(active_threshold, 4) not in {round(t, 4) for t in grid}:
        grid.append(round(float(active_threshold), 4))
    grid = sorted(set(grid))

    y_t = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    n_total = len(y_t)
    n_neg = int(np.sum(y_t == 0))
    n_pos = int(np.sum(y_t == 1))

    rows: list[dict[str, Any]] = []
    best_f1_row: dict[str, Any] | None = None
    best_youden_row: dict[str, Any] | None = None
    best_youden = -2.0

    for thr in grid:
        preds = (probs >= thr).astype(int)
        tp = int(np.sum((y_t == 1) & (preds == 1)))
        fp = int(np.sum((y_t == 0) & (preds == 1)))
        fn = int(np.sum((y_t == 1) & (preds == 0)))
        tn = n_total - tp - fp - fn

        acc = float((tp + tn) / n_total) if n_total > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / n_pos) if n_pos > 0 else 0.0
        f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        fpr = float(fp / n_neg) if n_neg > 0 else None
        pos_pred_rate = float((tp + fp) / n_total) if n_total > 0 else 0.0

        row = {
            "threshold": float(thr),
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "fpr": fpr,
            "positive_prediction_rate": pos_pred_rate,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }
        rows.append(row)

        if best_f1_row is None or row["f1"] > best_f1_row["f1"]:
            best_f1_row = row

        if fpr is not None and n_pos > 0:
            youden = rec - fpr
            if youden > best_youden:
                best_youden = youden
                best_youden_row = row

    return {
        "active_threshold": float(active_threshold),
        "points": rows,
        "best_f1_threshold": best_f1_row["threshold"] if best_f1_row is not None else None,
        "best_f1_score": best_f1_row["f1"] if best_f1_row is not None else None,
        "best_youden_threshold": best_youden_row["threshold"] if best_youden_row is not None else None,
        "best_youden_j": float(best_youden) if best_youden_row is not None else None,
    }


def analyze_performance(
    cache: PredictionCache,
    n_bootstrap: int = 300,
    random_state: int = 42,
) -> PerformanceResult:
    """Run M3 Performance Analysis strictly from PredictionCache."""
    has_train = bool(cache.has_train_split and len(cache.y_train_true) > 0)
    train_metrics = compute_binary_metrics(
        cache.y_train_true, cache.y_train_pred, cache.y_train_proba
    )
    test_metrics = compute_binary_metrics(
        cache.y_test_true, cache.y_test_pred, cache.y_test_proba
    )

    test_reps, test_boot_note = _fast_bootstrap_replicates(
        cache.y_test_true,
        cache.y_test_pred,
        cache.y_test_proba,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    if has_train:
        train_reps, train_boot_note = _fast_bootstrap_replicates(
            cache.y_train_true,
            cache.y_train_pred,
            cache.y_train_proba,
            n_bootstrap=n_bootstrap,
            random_state=random_state + 1,
        )
    else:
        train_reps = {}
        train_boot_note = (
            "Unavailable (evaluation-only BYOM run): no reference training CSV supplied; "
            "train metrics and generalization gaps are not fabricated."
        )

    tracked_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "brier_score",
    ]
    test_cis: dict[str, dict[str, float | None]] = {}
    generalization_gaps: dict[str, dict[str, float | None]] = {}

    for name in tracked_metrics:
        test_cis[name] = _summarize_ci(test_metrics.get(name), test_reps.get(name))

        tr_val = train_metrics.get(name)
        te_val = test_metrics.get(name)
        gap_point = (
            float(tr_val - te_val)
            if (tr_val is not None and te_val is not None)
            else None
        )
        if name in train_reps and name in test_reps:
            gap_samples = train_reps[name] - test_reps[name]
        else:
            gap_samples = None
        generalization_gaps[name] = _summarize_ci(gap_point, gap_samples)

    # Curves & threshold sweep (when probabilities are available)
    roc_curve_data: dict[str, Any] | None = None
    pr_curve_data: dict[str, Any] | None = None
    threshold_sweep: dict[str, Any] | None = None

    if cache.y_test_proba is not None:
        threshold_sweep = _compute_threshold_sweep(
            cache.y_test_true,
            cache.y_test_proba,
            active_threshold=cache.decision_threshold,
        )
        if test_metrics["n_positive"] > 0 and test_metrics["n_negative"] > 0:
            fpr_arr, tpr_arr, roc_thr = roc_curve(cache.y_test_true, cache.y_test_proba)
            fpr_ds, tpr_ds, roc_thr_ds = _downsample_curve(fpr_arr, tpr_arr, roc_thr)
            roc_curve_data = {
                "fpr": fpr_ds,
                "tpr": tpr_ds,
                "thresholds": roc_thr_ds,
                "auc": test_metrics["roc_auc"],
            }

            prec_arr, rec_arr, pr_thr = precision_recall_curve(
                cache.y_test_true, cache.y_test_proba
            )
            rec_ds, prec_ds, pr_thr_ds = _downsample_curve(rec_arr, prec_arr, pr_thr)
            pr_curve_data = {
                "recall": rec_ds,
                "precision": prec_ds,
                "thresholds": pr_thr_ds,
                "average_precision": test_metrics["pr_auc"],
            }

    # --- Diagnostic Findings ---
    findings: list[Finding] = []
    n_test = test_metrics["n_samples"]
    n_test_pos = test_metrics["n_positive"]
    n_test_neg = test_metrics["n_negative"]

    # 1. Single-class or small test set warning
    if n_test_pos == 0 or n_test_neg == 0:
        findings.append(
            Finding(
                id="PERF-001",
                module="performance",
                severity=Severity.CRITICAL,
                title="Single-class test split limits performance evaluation",
                simple_summary=(
                    "The test dataset contains only one class, so discrimination metrics like "
                    "ROC-AUC and PR-AUC cannot be computed."
                ),
                technical_detail=(
                    f"Test split has n_positive={n_test_pos}, n_negative={n_test_neg} "
                    f"(n_test={n_test}). ROC-AUC, PR-AUC, and stratified bootstrap CIs are skipped."
                ),
                evidence={
                    "n_test": n_test,
                    "n_test_positive": n_test_pos,
                    "n_test_negative": n_test_neg,
                },
                sample_size=n_test,
                confidence=1.0,
                suggested_actions=[
                    "Use stratified splitting so both classes appear in train and test sets.",
                    "Collect more examples of the missing class before trusting test metrics.",
                ],
            )
        )
    elif n_test < 50 or min(n_test_pos, n_test_neg) < 15:
        findings.append(
            Finding(
                id="PERF-002",
                module="performance",
                severity=Severity.WARNING,
                title="Small test sample size produces wide metric uncertainty",
                simple_summary=(
                    f"Only {n_test} test rows ({min(n_test_pos, n_test_neg)} in the rarer class) "
                    "are available, so accuracy and AUC estimates have wide margins of error."
                ),
                technical_detail=(
                    f"n_test={n_test}, n_positive={n_test_pos}, n_negative={n_test_neg}. "
                    "Bootstrap 95% confidence intervals should be inspected carefully."
                ),
                evidence={
                    "n_test": n_test,
                    "n_test_positive": n_test_pos,
                    "n_test_negative": n_test_neg,
                },
                sample_size=n_test,
                confidence=0.9,
                suggested_actions=[
                    "Use repeated stratified cross-validation to tighten metric estimates.",
                    "Avoid over-interpreting small metric differences between models.",
                ],
            )
        )

    # 2. Overfitting diagnostic (backed by generalization gap CI)
    primary_metric = "roc_auc" if test_metrics["roc_auc"] is not None else "f1"
    gap_info = generalization_gaps[primary_metric]
    gap_val = gap_info["point"]
    gap_ci_low = gap_info["ci_low"]

    overfit_status = "healthy"
    if gap_val is not None:
        ci_supports_gap = gap_ci_low is None or gap_ci_low > 0.02
        if gap_val >= 0.15 and ci_supports_gap:
            overfit_status = "severe_overfitting"
            findings.append(
                Finding(
                    id="PERF-003",
                    module="performance",
                    severity=Severity.CRITICAL,
                    title=f"Severe overfitting detected ({primary_metric} gap = {gap_val:.3f})",
                    simple_summary=(
                        f"The model scores much higher on training data than on unseen test data "
                        f"({primary_metric} drops by {gap_val:.1%}), indicating memorization."
                    ),
                    technical_detail=(
                        f"Train {primary_metric}={train_metrics[primary_metric]:.4f} vs. "
                        f"Test {primary_metric}={test_metrics[primary_metric]:.4f}; "
                        f"gap={gap_val:.4f} (95% bootstrap CI: [{gap_ci_low}, {gap_info['ci_high']}])."
                    ),
                    evidence={
                        "metric": primary_metric,
                        "train_value": train_metrics[primary_metric],
                        "test_value": test_metrics[primary_metric],
                        "gap": gap_val,
                        "gap_ci_low": gap_ci_low,
                        "gap_ci_high": gap_info["ci_high"],
                    },
                    sample_size=n_test,
                    confidence=0.95 if gap_ci_low is not None else 0.75,
                    suggested_actions=[
                        "Increase regularization (e.g., lower max_depth, increase min_samples_leaf, or raise L2 penalty).",
                        "Check M1 Dataset Inspector for noisy/ID-like features or train-test drift.",
                        "Gather additional training data if available.",
                    ],
                )
            )
        elif gap_val >= 0.08 and ci_supports_gap:
            overfit_status = "moderate_overfitting"
            findings.append(
                Finding(
                    id="PERF-003",
                    module="performance",
                    severity=Severity.WARNING,
                    title=f"Moderate overfitting detected ({primary_metric} gap = {gap_val:.3f})",
                    simple_summary=(
                        f"The model performs noticeably better on training data than on test data "
                        f"({primary_metric} drops by {gap_val:.1%})."
                    ),
                    technical_detail=(
                        f"Train {primary_metric}={train_metrics[primary_metric]:.4f} vs. "
                        f"Test {primary_metric}={test_metrics[primary_metric]:.4f}; "
                        f"gap={gap_val:.4f} (95% bootstrap CI: [{gap_ci_low}, {gap_info['ci_high']}])."
                    ),
                    evidence={
                        "metric": primary_metric,
                        "train_value": train_metrics[primary_metric],
                        "test_value": test_metrics[primary_metric],
                        "gap": gap_val,
                        "gap_ci_low": gap_ci_low,
                        "gap_ci_high": gap_info["ci_high"],
                    },
                    sample_size=n_test,
                    confidence=0.85 if gap_ci_low is not None else 0.7,
                    suggested_actions=[
                        "Tune regularization hyperparameters via cross-validation.",
                        "Inspect feature importance to remove high-variance noise features.",
                    ],
                )
            )

    # 3. Underfitting diagnostic
    tr_primary = train_metrics[primary_metric]
    te_primary = test_metrics[primary_metric]
    underfit_threshold = 0.70 if primary_metric == "roc_auc" else 0.55
    severe_underfit_threshold = 0.60 if primary_metric == "roc_auc" else 0.40

    if tr_primary is not None and te_primary is not None:
        if tr_primary < severe_underfit_threshold and te_primary < severe_underfit_threshold:
            overfit_status = "severe_underfitting"
            findings.append(
                Finding(
                    id="PERF-004",
                    module="performance",
                    severity=Severity.CRITICAL,
                    title=f"Severe underfitting detected (train {primary_metric} = {tr_primary:.3f})",
                    simple_summary=(
                        "The model struggles even on the training data it learned from, "
                        "suggesting weak predictive signal or an overly constrained model."
                    ),
                    technical_detail=(
                        f"Both train {primary_metric} ({tr_primary:.4f}) and test {primary_metric} "
                        f"({te_primary:.4f}) fall below {severe_underfit_threshold:.2f}."
                    ),
                    evidence={
                        "metric": primary_metric,
                        "train_value": tr_primary,
                        "test_value": te_primary,
                    },
                    sample_size=n_test,
                    confidence=0.9,
                    suggested_actions=[
                        "Try a more expressive model family (e.g., Random Forest or Gradient Boosting).",
                        "Engineer more informative features or verify target label quality.",
                    ],
                )
            )
        elif tr_primary < underfit_threshold and te_primary < underfit_threshold:
            overfit_status = "moderate_underfitting"
            findings.append(
                Finding(
                    id="PERF-004",
                    module="performance",
                    severity=Severity.WARNING,
                    title=f"Possible underfitting (train {primary_metric} = {tr_primary:.3f})",
                    simple_summary=(
                        "Model performance is modest on both training and test splits; "
                        "additional features or a richer model may help."
                    ),
                    technical_detail=(
                        f"Train {primary_metric}={tr_primary:.4f}, test {primary_metric}={te_primary:.4f} "
                        f"(both below {underfit_threshold:.2f})."
                    ),
                    evidence={
                        "metric": primary_metric,
                        "train_value": tr_primary,
                        "test_value": te_primary,
                    },
                    sample_size=n_test,
                    confidence=0.8,
                    suggested_actions=[
                        "Compare against nonlinear models and check if key interaction features are missing.",
                    ],
                )
            )

    # 4. Constant predictor check
    unique_preds = np.unique(cache.y_test_pred)
    if len(unique_preds) == 1 and n_test_pos > 0 and n_test_neg > 0:
        pred_cls = int(unique_preds[0])
        findings.append(
            Finding(
                id="PERF-005",
                module="performance",
                severity=Severity.CRITICAL,
                title=f"Constant predictor on test set (always predicts class {pred_cls})",
                simple_summary=(
                    f"At threshold {cache.decision_threshold:.2f}, the model predicts the exact "
                    f"same outcome ({pred_cls}) for every single test row."
                ),
                technical_detail=(
                    f"All {n_test} test predictions equal {pred_cls} despite both classes being "
                    f"present in y_test (pos={n_test_pos}, neg={n_test_neg})."
                ),
                evidence={
                    "predicted_class": pred_cls,
                    "decision_threshold": cache.decision_threshold,
                    "test_f1": test_metrics["f1"],
                },
                sample_size=n_test,
                confidence=1.0,
                suggested_actions=[
                    "Inspect predicted probability distribution and adjust the decision threshold.",
                    "Check for severe class imbalance or feature scaling issues.",
                ],
            )
        )

    # 5. Suboptimal decision threshold check
    if (
        threshold_sweep is not None
        and threshold_sweep["best_f1_score"] is not None
        and test_metrics["f1"] is not None
    ):
        best_f1 = float(threshold_sweep["best_f1_score"])
        best_thr = float(threshold_sweep["best_f1_threshold"])
        curr_f1 = float(test_metrics["f1"])
        if best_f1 - curr_f1 >= 0.05 and abs(best_thr - cache.decision_threshold) >= 0.05:
            findings.append(
                Finding(
                    id="PERF-006",
                    module="performance",
                    severity=Severity.INFO,
                    title=f"Decision threshold {best_thr:.2f} improves F1 by +{best_f1 - curr_f1:.3f}",
                    simple_summary=(
                        f"Moving the cutoff from {cache.decision_threshold:.2f} to {best_thr:.2f} "
                        f"raises F1 score from {curr_f1:.3f} to {best_f1:.3f} on the test split."
                    ),
                    technical_detail=(
                        f"Threshold sweep (0.05..0.95) found max F1={best_f1:.4f} at t={best_thr:.2f} "
                        f"vs. active t={cache.decision_threshold:.2f} (F1={curr_f1:.4f}). "
                        "Validate any threshold change on a separate holdout split."
                    ),
                    evidence={
                        "active_threshold": cache.decision_threshold,
                        "active_f1": curr_f1,
                        "best_f1_threshold": best_thr,
                        "best_f1_score": best_f1,
                        "f1_gain": best_f1 - curr_f1,
                    },
                    sample_size=n_test,
                    confidence=0.8,
                    suggested_actions=[
                        f"Evaluate threshold {best_thr:.2f} on a validation split aligned with your FP/FN business costs.",
                    ],
                )
            )

    section: dict[str, Any] = {
        "decision_threshold": float(cache.decision_threshold),
        "n_bootstrap": int(n_bootstrap),
        "random_state": int(random_state),
        "bootstrap_note": test_boot_note or train_boot_note,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "test_confidence_intervals": test_cis,
        "generalization_gaps": generalization_gaps,
        "fit_diagnosis": overfit_status,
        "roc_curve": roc_curve_data,
        "pr_curve": pr_curve_data,
        "threshold_sweep": threshold_sweep,
        "limitations": PERFORMANCE_LIMITATIONS,
    }
    return PerformanceResult(section=section, findings=findings)
