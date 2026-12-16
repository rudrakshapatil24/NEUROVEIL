"""M7 — Reliability Analyzer.

Evaluates whether the model's predicted probabilities and decisions can be
trusted across the test distribution:
1. Probability calibration: Expected Calibration Error (ECE), Maximum
   Calibration Error (MCE), Brier Score, and uniform-bin Reliability Diagram
   matching scikit-learn's `calibration_curve`.
2. Confidence buckets (`[0.5, 0.6)` .. `[0.9, 1.0]`) comparing stated
   confidence against observed accuracy.
3. High-confidence error detection (mistakes made with confidence >= 0.85).
4. Interactive-ready Error Tree data (shallow decision tree trained on test
   errors to surface interpretable failing cohorts for both UI drill-down and
   the Phase 4 Cross-Module Root-Cause Engine).
5. Noise-flip robustness analysis measuring prediction flip rates and
   probability shifts under controlled Gaussian/categorical perturbations.

Statistical Assumptions & Limitations
-------------------------------------
1. ECE is sensitive to the number of bins (`n_bins`) and binning strategy
   (uniform vs. quantile) and can be noisy on small test sets.
2. The Error Tree is a descriptive, post-hoc summary of where test errors
   cluster; it does not prove that the split features cause the errors.
3. Noise-flip robustness adds independent feature-wise perturbations scaled by
   training standard deviation; real-world sensor or entry noise may be
   correlated across features or non-Gaussian.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.tree import DecisionTreeClassifier

from autopsy_core.adapters.model_adapter import ModelAdapter
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets.loaders import LoadedDataset
from autopsy_core.modules.feature_importance import _deterministic_sample_indices
from autopsy_core.schemas import Finding, Severity

RELIABILITY_LIMITATIONS: list[str] = [
    "Expected Calibration Error (ECE) depends on bin count (default 10 uniform bins) and can have noticeable variance on small test sets.",
    "High-confidence errors indicate overconfidence on specific rows but do not distinguish mislabeled test rows from model defects without manual review.",
    "The Error Tree summarizes where errors concentrate in feature space; its rules are descriptive cohorts, not causal proof.",
    "Noise-flip robustness uses independent feature-wise perturbations scaled by training standard deviation; real-world noise can be correlated or structured.",
]


@dataclass
class ReliabilityResult:
    """Structured output of M7 Reliability Analyzer."""

    section: dict[str, Any]
    findings: list[Finding]


def _safe_float(val: float | np.floating[Any] | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not np.isfinite(f) else f


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE, MCE, Brier score, and uniform-bin reliability diagram.

    Binning uses the exact same `np.searchsorted(bins[1:-1], y_proba)` rule as
    `sklearn.calibration.calibration_curve(..., strategy='uniform')`.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    n = len(yt)
    if n == 0:
        return {
            "available": False,
            "n_bins": int(n_bins),
            "strategy": "uniform",
            "ece": None,
            "mce": None,
            "brier_score": None,
            "bins": [],
            "binning_caveat": "No samples available for calibration analysis.",
        }

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.searchsorted(bins[1:-1], yp)

    bin_records: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0

    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        lower = float(bins[b])
        upper = float(bins[b + 1])
        center = float(0.5 * (lower + upper))
        if cnt > 0:
            frac_pos = float(np.mean(yt[mask]))
            mean_pred = float(np.mean(yp[mask]))
            gap = float(abs(frac_pos - mean_pred))
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            frac_pos = None
            mean_pred = None
            gap = None

        bin_records.append(
            {
                "bin_index": b,
                "bin_lower": lower,
                "bin_upper": upper,
                "bin_center": center,
                "count": cnt,
                "fraction_of_positives": frac_pos,
                "mean_predicted_value": mean_pred,
                "calibration_gap": gap,
            }
        )

    brier = float(brier_score_loss(yt, yp))
    return {
        "available": True,
        "n_bins": int(n_bins),
        "strategy": "uniform",
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": brier,
        "bins": bin_records,
        "binning_caveat": (
            f"ECE is computed with {n_bins} uniform probability bins; "
            "changing bin count or using quantile bins can shift the exact ECE value."
        ),
    }


def compute_confidence_buckets(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> list[dict[str, Any]]:
    """Group test predictions into confidence intervals [0.5, 0.6) .. [0.9, 1.0]."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    prob = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    conf = np.maximum(prob, 1.0 - prob)
    correct = (yt == yp).astype(float)

    edges = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    buckets: list[dict[str, Any]] = []
    for idx, (lo, hi) in enumerate(edges):
        if idx < len(edges) - 1:
            mask = (conf >= lo) & (conf < hi)
            label = f"[{lo:.1f}, {hi:.1f})"
        else:
            mask = (conf >= lo) & (conf <= hi)
            label = f"[{lo:.1f}, {hi:.1f}]"

        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(correct[mask]))
            mean_c = float(np.mean(conf[mask]))
            err_rate = float(1.0 - acc)
            overconf = float(mean_c - acc)
        else:
            acc = None
            mean_c = None
            err_rate = None
            overconf = None

        buckets.append(
            {
                "label": label,
                "lower": lo,
                "upper": hi,
                "count": cnt,
                "accuracy": acc,
                "error_rate": err_rate,
                "mean_confidence": mean_c,
                "overconfidence_gap": overconf,
            }
        )
    return buckets


def detect_high_confidence_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.85,
    max_examples: int = 25,
) -> dict[str, Any]:
    """Identify test rows where the model was wrong despite high stated confidence."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    prob = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    conf = np.maximum(prob, 1.0 - prob)

    is_error = yt != yp
    hc_mask = is_error & (conf >= threshold)
    hc_indices = np.flatnonzero(hc_mask)

    # Sort worst errors by confidence descending, then row index ascending for determinism
    order = sorted(hc_indices.tolist(), key=lambda i: (-float(conf[i]), int(i)))
    fp_cnt = int(np.sum(hc_mask & (yp == 1) & (yt == 0)))
    fn_cnt = int(np.sum(hc_mask & (yp == 0) & (yt == 1)))
    total_errors = int(np.sum(is_error))
    n_test = len(yt)

    top_errors = [
        {
            "row_index": int(i),
            "true_label": int(yt[i]),
            "predicted_label": int(yp[i]),
            "predicted_proba": float(prob[i]),
            "confidence": float(conf[i]),
            "error_type": "FP" if (yp[i] == 1 and yt[i] == 0) else "FN",
        }
        for i in order[:max_examples]
    ]

    return {
        "available": True,
        "confidence_threshold": float(threshold),
        "count": len(hc_indices),
        "rate_of_test": float(len(hc_indices) / n_test) if n_test > 0 else 0.0,
        "rate_of_errors": float(len(hc_indices) / total_errors) if total_errors > 0 else 0.0,
        "fp_count": fp_cnt,
        "fn_count": fn_cnt,
        "top_errors": top_errors,
    }


def _encode_for_error_tree(
    X_test: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Encode X_test into a clean numeric matrix with interpretable column names for Error Tree."""
    cols: list[np.ndarray] = []
    names: list[str] = []

    for col in numeric_features:
        if col not in X_test.columns:
            continue
        vals = pd.to_numeric(X_test[col], errors="coerce").to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        med = float(np.median(finite)) if len(finite) > 0 else 0.0
        cols.append(np.where(np.isfinite(vals), vals, med))
        names.append(col)

    for col in categorical_features:
        if col not in X_test.columns:
            continue
        s = X_test[col].astype("object").where(X_test[col].notna(), "(Missing)").astype(str)
        # Keep top 8 most frequent categories so Error Tree stays interpretable
        top_cats = s.value_counts().index[:8].tolist()
        for cat in sorted(top_cats):
            cols.append((s == cat).to_numpy(dtype=float))
            names.append(f"{col} == {cat}")

    if not cols:
        return np.empty((len(X_test), 0), dtype=float), []
    return np.column_stack(cols), names


def build_error_tree(
    X_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    numeric_features: list[str],
    categorical_features: list[str],
    max_depth: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit a shallow DecisionTreeClassifier on test errors and export interactive tree data."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    is_error = (yt != yp).astype(int)
    n_test = len(yt)
    n_errors = int(np.sum(is_error))
    overall_error_rate = float(n_errors / n_test) if n_test > 0 else 0.0

    if n_test < 10 or n_errors == 0 or n_errors == n_test:
        reason = (
            "No test errors to partition."
            if n_errors == 0
            else "All test rows are errors."
            if n_errors == n_test
            else f"Test split too small (n={n_test}) for Error Tree."
        )
        return {
            "available": False,
            "reason": reason,
            "overall_error_rate": overall_error_rate,
            "n_test": n_test,
            "n_errors": n_errors,
            "nodes": [],
            "failing_cohorts": [],
        }

    X_enc, feat_names = _encode_for_error_tree(X_test, numeric_features, categorical_features)
    if X_enc.shape[1] == 0:
        return {
            "available": False,
            "reason": "No usable features available for Error Tree.",
            "overall_error_rate": overall_error_rate,
            "n_test": n_test,
            "n_errors": n_errors,
            "nodes": [],
            "failing_cohorts": [],
        }

    min_leaf = max(5, min(25, round(0.05 * n_test)))
    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_leaf,
        random_state=random_state,
    )
    tree.fit(X_enc, is_error)

    t = tree.tree_
    # Track which rows reach each node using decision_path
    node_indicator = tree.decision_path(X_enc).tocsc()

    nodes: list[dict[str, Any]] = []
    failing_cohorts: list[dict[str, Any]] = []

    # DFS traversal to construct readable rules and parent links
    stack: list[tuple[int, int | None, int, str, list[str]]] = [
        (0, None, 0, "All test rows", [])
    ]
    while stack:
        node_id, parent_id, depth, rule, path_rules = stack.pop()
        left_id = int(t.children_left[node_id])
        right_id = int(t.children_right[node_id])
        is_leaf = left_id == right_id

        row_idx = node_indicator.indices[
            node_indicator.indptr[node_id] : node_indicator.indptr[node_id + 1]
        ]
        n_node = len(row_idx)
        err_node = int(np.sum(is_error[row_idx]))
        fp_node = int(np.sum((yp[row_idx] == 1) & (yt[row_idx] == 0)))
        fn_node = int(np.sum((yp[row_idx] == 0) & (yt[row_idx] == 1)))
        err_rate = float(err_node / n_node) if n_node > 0 else 0.0
        lift = float(err_rate / overall_error_rate) if overall_error_rate > 0 else 1.0

        split_feat: str | None = None
        split_thresh: float | None = None
        if not is_leaf:
            f_idx = int(t.feature[node_id])
            split_feat = feat_names[f_idx]
            split_thresh = float(t.threshold[node_id])

        node_rec = {
            "node_id": int(node_id),
            "parent_id": parent_id,
            "depth": int(depth),
            "is_leaf": bool(is_leaf),
            "rule": rule,
            "path_rules": list(path_rules),
            "split_feature": split_feat,
            "split_threshold": split_thresh,
            "n_samples": n_node,
            "n_errors": err_node,
            "error_rate": err_rate,
            "error_lift": lift,
            "fp_count": fp_node,
            "fn_count": fn_node,
            "sample_row_indices": [int(i) for i in row_idx[:50]],
        }
        nodes.append(node_rec)

        if is_leaf and err_node > 0 and err_rate > overall_error_rate:
            failing_cohorts.append(
                {
                    "node_id": int(node_id),
                    "rule_summary": " AND ".join(path_rules) if path_rules else "All test rows",
                    "path_rules": list(path_rules),
                    "n_samples": n_node,
                    "n_errors": err_node,
                    "error_rate": err_rate,
                    "error_lift": lift,
                    "fp_count": fp_node,
                    "fn_count": fn_node,
                    "sample_row_indices": [int(i) for i in row_idx[:50]],
                }
            )

        if not is_leaf and split_feat is not None and split_thresh is not None:
            if " == " in split_feat and np.isclose(split_thresh, 0.5):
                left_rule = f"NOT ({split_feat})"
                right_rule = split_feat
            else:
                left_rule = f"{split_feat} <= {split_thresh:.4g}"
                right_rule = f"{split_feat} > {split_thresh:.4g}"
            # Push right first so left is popped first (deterministic pre-order)
            stack.append((right_id, node_id, depth + 1, right_rule, [*path_rules, right_rule]))
            stack.append((left_id, node_id, depth + 1, left_rule, [*path_rules, left_rule]))

    nodes.sort(key=lambda nd: nd["node_id"])
    failing_cohorts.sort(key=lambda c: (-c["error_lift"], -c["n_errors"], c["node_id"]))

    return {
        "available": True,
        "reason": None,
        "overall_error_rate": overall_error_rate,
        "n_test": n_test,
        "n_errors": n_errors,
        "max_depth": int(max_depth),
        "min_samples_leaf": int(min_leaf),
        "nodes": nodes,
        "failing_cohorts": failing_cohorts,
    }


def compute_noise_flip_robustness(
    adapter: ModelAdapter,
    dataset: LoadedDataset,
    cache: PredictionCache,
    noise_levels: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20),
    max_eval_rows: int = 500,
    random_state: int = 42,
) -> dict[str, Any]:
    """Measure prediction flip rate and probability shift under controlled input noise."""
    n_test = len(dataset.X_test)
    if n_test == 0:
        return {"n_eval_rows": 0, "levels": []}

    eval_idx = _deterministic_sample_indices(
        n_test, max_eval_rows, random_state=random_state, stratify=cache.y_test_true
    )
    X_base = dataset.X_test.iloc[eval_idx].reset_index(drop=True)
    base_pred = cache.y_test_pred[eval_idx]
    base_proba = cache.y_test_proba[eval_idx] if cache.y_test_proba is not None else None

    # Precompute training std for numeric features and observed vocab for categoricals
    # (Fall back to evaluation split with explicit disclosure when no training split exists)
    has_train = bool(dataset.metadata.has_train_split and len(dataset.X_train) > 0)
    scale_df = dataset.X_train if has_train else dataset.X_test
    num_stds: dict[str, float] = {}
    for col in dataset.metadata.numeric_features:
        if col in scale_df.columns:
            vals = pd.to_numeric(scale_df[col], errors="coerce").to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            std = float(np.std(finite)) if len(finite) > 1 else 0.0
            if std > 0.0:
                num_stds[col] = std

    cat_vocabs: dict[str, list[Any]] = {}
    for col in dataset.metadata.categorical_features:
        if col in scale_df.columns:
            vals = scale_df[col].dropna().unique().tolist()
            if len(vals) >= 2:
                cat_vocabs[col] = sorted(vals, key=str)

    rng = np.random.default_rng(random_state)
    levels_out: list[dict[str, Any]] = []

    for lvl in noise_levels:
        X_noisy = X_base.copy()
        for col, std in num_stds.items():
            col_arr = pd.to_numeric(X_noisy[col], errors="coerce").to_numpy(dtype=float)
            finite_mask = np.isfinite(col_arr)
            noise = rng.normal(loc=0.0, scale=lvl * std, size=len(col_arr))
            col_arr = np.where(finite_mask, col_arr + noise, col_arr)
            X_noisy[col] = col_arr

        for col, vocab in cat_vocabs.items():
            col_vals = X_noisy[col].astype("object").to_numpy(copy=True)
            flip_draws = rng.random(len(col_vals)) < lvl
            for i in np.flatnonzero(flip_draws):
                if pd.isna(col_vals[i]):
                    continue
                alternatives = [v for v in vocab if v != col_vals[i]]
                if alternatives:
                    col_vals[i] = alternatives[int(rng.integers(0, len(alternatives)))]
            X_noisy[col] = col_vals

        noisy_proba = adapter.predict_proba_pos(X_noisy)
        if noisy_proba is not None:
            noisy_pred = (noisy_proba >= cache.decision_threshold).astype(int)
        else:
            noisy_pred = adapter.predict(X_noisy)

        flip_rate = float(np.mean(noisy_pred != base_pred))
        if base_proba is not None and noisy_proba is not None:
            shifts = np.abs(noisy_proba - base_proba)
            mean_shift: float | None = float(np.mean(shifts))
            max_shift: float | None = float(np.max(shifts))
        else:
            mean_shift = None
            max_shift = None

        levels_out.append(
            {
                "noise_level": float(lvl),
                "flip_rate": flip_rate,
                "n_flipped": int(np.sum(noisy_pred != base_pred)),
                "mean_proba_shift": mean_shift,
                "max_proba_shift": max_shift,
            }
        )

    return {
        "n_eval_rows": len(X_base),
        "levels": levels_out,
    }


def analyze_reliability(
    adapter: ModelAdapter,
    dataset: LoadedDataset,
    cache: PredictionCache,
    n_bins: int = 10,
    high_conf_threshold: float = 0.85,
    random_state: int = 42,
) -> ReliabilityResult:
    """Run M7 — Reliability Analyzer."""
    findings: list[Finding] = []
    y_true = cache.y_test_true
    y_pred = cache.y_test_pred
    y_proba = cache.y_test_proba

    # 1 & 2 & 3. Calibration, confidence buckets, high-confidence errors
    if y_proba is not None:
        calibration = compute_calibration_metrics(y_true, y_proba, n_bins=n_bins)
        conf_buckets = compute_confidence_buckets(y_true, y_pred, y_proba)
        hc_errors = detect_high_confidence_errors(
            y_true, y_pred, y_proba, threshold=high_conf_threshold
        )

        ece = calibration["ece"]
        if ece is not None and ece >= 0.08:
            sev = Severity.CRITICAL if ece >= 0.15 else Severity.WARNING
            findings.append(
                Finding(
                    id="REL-001",
                    module="reliability",
                    severity=sev,
                    title="Model probabilities are poorly calibrated",
                    simple_summary=(
                        f"The model's confidence scores do not closely match how often it is actually "
                        f"right (ECE = {ece:.3f}, Brier = {calibration['brier_score']:.3f})."
                    ),
                    technical_detail=(
                        f"Expected Calibration Error (ECE, {n_bins} uniform bins) = {ece:.4f}, "
                        f"MCE = {calibration['mce']:.4f}, Brier Score = {calibration['brier_score']:.4f}. "
                        "Consider post-hoc calibration (Platt scaling or isotonic regression) on a held-out validation set."
                    ),
                    evidence={
                        "ece": ece,
                        "mce": calibration["mce"],
                        "brier_score": calibration["brier_score"],
                        "n_bins": n_bins,
                    },
                    sample_size=len(y_true),
                    confidence=0.85,
                    suggested_actions=[
                        "Inspect the reliability diagram to see whether the model is overconfident or underconfident.",
                        "Fit post-hoc calibration (Platt/isotonic) on a separate calibration split before thresholding probabilities.",
                    ],
                )
            )

        if hc_errors["count"] > 0 and hc_errors["rate_of_test"] >= 0.03:
            sev = Severity.CRITICAL if hc_errors["rate_of_test"] >= 0.08 else Severity.WARNING
            findings.append(
                Finding(
                    id="REL-002",
                    module="reliability",
                    severity=sev,
                    title="Elevated high-confidence mistakes detected",
                    simple_summary=(
                        f"The model made {hc_errors['count']} mistakes ({hc_errors['rate_of_test']:.1%} "
                        f"of test rows) while claiming >= {high_conf_threshold:.0%} confidence."
                    ),
                    technical_detail=(
                        f"Detected {hc_errors['count']} errors with confidence >= {high_conf_threshold:.2f} "
                        f"({hc_errors['fp_count']} FP, {hc_errors['fn_count']} FN; "
                        f"{hc_errors['rate_of_errors']:.1%} of all test errors)."
                    ),
                    evidence={
                        "confidence_threshold": high_conf_threshold,
                        "high_conf_error_count": hc_errors["count"],
                        "rate_of_test": hc_errors["rate_of_test"],
                        "fp_count": hc_errors["fp_count"],
                        "fn_count": hc_errors["fn_count"],
                    },
                    sample_size=len(y_true),
                    confidence=0.9,
                    suggested_actions=[
                        "Inspect the top high-confidence mistakes in the Row Investigator for possible label noise or OOD inputs.",
                    ],
                )
            )
    else:
        calibration = {
            "available": False,
            "n_bins": int(n_bins),
            "strategy": "uniform",
            "ece": None,
            "mce": None,
            "brier_score": None,
            "bins": [],
            "binning_caveat": "Model does not expose predict_proba; calibration analysis is unavailable.",
        }
        conf_buckets = []
        hc_errors = {
            "available": False,
            "confidence_threshold": float(high_conf_threshold),
            "count": 0,
            "rate_of_test": None,
            "rate_of_errors": None,
            "fp_count": 0,
            "fn_count": 0,
            "top_errors": [],
        }

    # 4. Interactive-ready Error Tree
    error_tree = build_error_tree(
        X_test=dataset.X_test,
        y_true=y_true,
        y_pred=y_pred,
        numeric_features=dataset.metadata.numeric_features,
        categorical_features=dataset.metadata.categorical_features,
        random_state=random_state,
    )
    if error_tree["available"] and error_tree["failing_cohorts"]:
        top_cohort = error_tree["failing_cohorts"][0]
        if top_cohort["error_lift"] >= 1.5 and top_cohort["n_errors"] >= 5:
            findings.append(
                Finding(
                    id="REL-003",
                    module="reliability",
                    severity=Severity.WARNING,
                    title="Concentrated error cohort discovered by Error Tree",
                    simple_summary=(
                        f"Errors are {top_cohort['error_lift']:.1f}x more frequent than average in "
                        f"the slice [{top_cohort['rule_summary']}] "
                        f"({top_cohort['n_errors']}/{top_cohort['n_samples']} wrong)."
                    ),
                    technical_detail=(
                        f"Error Tree leaf #{top_cohort['node_id']} ({top_cohort['rule_summary']}) has "
                        f"error rate {top_cohort['error_rate']:.3f} vs. overall {error_tree['overall_error_rate']:.3f} "
                        f"(lift = {top_cohort['error_lift']:.2f}x, n = {top_cohort['n_samples']}, "
                        f"FP = {top_cohort['fp_count']}, FN = {top_cohort['fn_count']})."
                    ),
                    evidence={
                        "node_id": top_cohort["node_id"],
                        "rule_summary": top_cohort["rule_summary"],
                        "error_rate": top_cohort["error_rate"],
                        "overall_error_rate": error_tree["overall_error_rate"],
                        "error_lift": top_cohort["error_lift"],
                    },
                    affected_slice=top_cohort["rule_summary"],
                    sample_size=top_cohort["n_samples"],
                    confidence=0.8,
                    suggested_actions=[
                        "Check data quality, drift, and subgroup representation inside this failing cohort.",
                    ],
                )
            )

    # 5. Noise-flip robustness
    noise_robustness = compute_noise_flip_robustness(
        adapter=adapter,
        dataset=dataset,
        cache=cache,
        random_state=random_state,
    )
    level_05 = next(
        (lv for lv in noise_robustness["levels"] if np.isclose(lv["noise_level"], 0.05)),
        None,
    )
    if level_05 is not None and level_05["flip_rate"] >= 0.10:
        sev = Severity.CRITICAL if level_05["flip_rate"] >= 0.20 else Severity.WARNING
        findings.append(
            Finding(
                id="REL-004",
                module="reliability",
                severity=sev,
                title="Model predictions are sensitive to small input noise",
                simple_summary=(
                    f"Adding 5% random input noise flipped {level_05['flip_rate']:.1%} of test predictions "
                    f"({level_05['n_flipped']}/{noise_robustness['n_eval_rows']} rows)."
                ),
                technical_detail=(
                    f"At noise_level=0.05 (5% of training std for numeric / 5% category flip), "
                    f"prediction flip rate = {level_05['flip_rate']:.4f}, "
                    f"mean probability shift = {level_05['mean_proba_shift']}."
                ),
                evidence={
                    "noise_level": 0.05,
                    "flip_rate": level_05["flip_rate"],
                    "mean_proba_shift": level_05["mean_proba_shift"],
                },
                sample_size=noise_robustness["n_eval_rows"],
                confidence=0.85,
                suggested_actions=[
                    "Check for overfitted decision boundaries or sharp tree splits on noisy measurements.",
                    "Consider stronger regularization or ensembling if inputs are noisy in production.",
                ],
            )
        )

    section: dict[str, Any] = {
        "calibration": calibration,
        "confidence_buckets": conf_buckets,
        "high_confidence_errors": hc_errors,
        "error_tree": error_tree,
        "noise_robustness": noise_robustness,
        "limitations": RELIABILITY_LIMITATIONS,
    }
    return ReliabilityResult(section=section, findings=findings)
