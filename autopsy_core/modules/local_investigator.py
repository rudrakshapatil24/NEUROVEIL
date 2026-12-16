"""M5 — Local Investigator & Explanation Trust Indicator.

Provides on-demand, per-row diagnostic explanations:
1. Local SHAP waterfall attribution (auto TreeSHAP / KernelSHAP with caching,
   sampling caps, timeouts, and graceful fallback).
2. LIME tabular local surrogate explanation with deterministic seeding,
   categorical handling, NaN safety, and timeout fallback.
3. Explanation Trust Indicator (`High` / `Medium` / `Low`) combining:
   - SHAP vs. LIME top-k Feature Agreement & Sign Agreement (Krishna et al. 2022)
   - Multi-seed LIME stability (default 5 seeds)
   - k-NN out-of-distribution (OOD) distance percentile vs. training data
   - Correlated-feature flag (whether top-k features lie in a |r| >= 0.80 cluster)

CRITICAL EPISTEMIC BOUNDARY
---------------------------
The Explanation Trust Indicator measures *consistency, stability, and OOD
proximity signals only*. It MUST NEVER be presented as proof that an explanation
is causally or factually correct. Two methods can agree on a misleading feature,
and a low-trust signal means "investigate carefully", not necessarily that the
model's prediction itself is wrong.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.neighbors import NearestNeighbors

from autopsy_core.adapters.model_adapter import ModelAdapter
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets.loaders import LoadedDataset
from autopsy_core.modules.feature_importance import (
    _deterministic_sample_indices,
    _safe_float,
    _to_json_scalar,
    compute_correlation_clusters,
    compute_shap_for_rows,
)
from autopsy_core.schemas import Finding, Severity, TrustLevel

TRUST_INDICATOR_DISCLAIMER = (
    "The Explanation Trust Indicator measures consistency between SHAP and LIME, "
    "multi-seed LIME stability, out-of-distribution (OOD) proximity, and feature "
    "collinearity signals only. It is NOT proof that an explanation is causally "
    "or factually correct."
)

LOCAL_INVESTIGATOR_LIMITATIONS: list[str] = [
    TRUST_INDICATOR_DISCLAIMER,
    "LIME fits a local linear approximation around perturbed samples; perturbations can create unrealistic feature combinations when features are correlated or categorical.",
    "k-NN OOD distance is computed in standardized numeric + encoded categorical space and may be less sensitive in very high dimensions.",
    "On-demand per-row explanations are kept outside the main batch pipeline so interactive requests stay responsive.",
]


@dataclass
class LocalExplanationResult:
    """Structured output of M5 Local Investigator for a single row."""

    section: dict[str, Any]
    findings: list[Finding]


def _encode_tabular_space(
    X_train: pd.DataFrame,
    X_row: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[int],
    dict[int, list[str]],
    dict[str, list[Any]],
]:
    """Encode mixed numeric/categorical DataFrames into LIME's numeric array format."""
    feature_names = list(X_train.columns)
    cat_set = set(categorical_features)
    cat_indices: list[int] = []
    cat_names: dict[int, list[str]] = {}
    cat_vocab: dict[str, list[Any]] = {}

    train_cols: list[np.ndarray] = []
    row_cols: list[np.ndarray] = []

    for j, col in enumerate(feature_names):
        if col in cat_set or not pd.api.types.is_numeric_dtype(X_train[col]):
            tr_s = X_train[col].astype("object").where(X_train[col].notna(), "__MISSING__")
            rw_s = X_row[col].astype("object").where(X_row[col].notna(), "__MISSING__")
            vocab = sorted(set(tr_s.tolist()) | set(rw_s.tolist()), key=str)
            lookup = {v: i for i, v in enumerate(vocab)}
            cat_indices.append(j)
            cat_names[j] = [str(v) for v in vocab]
            cat_vocab[col] = vocab
            train_cols.append(np.array([lookup[v] for v in tr_s], dtype=float))
            row_cols.append(np.array([lookup[v] for v in rw_s], dtype=float))
        else:
            tr_num = pd.to_numeric(X_train[col], errors="coerce").to_numpy(dtype=float)
            rw_num = pd.to_numeric(X_row[col], errors="coerce").to_numpy(dtype=float)
            finite = tr_num[np.isfinite(tr_num)]
            med = float(np.median(finite)) if len(finite) > 0 else 0.0
            train_cols.append(np.where(np.isfinite(tr_num), tr_num, med))
            row_cols.append(np.where(np.isfinite(rw_num), rw_num, med))

    train_arr = np.column_stack(train_cols) if train_cols else np.empty((len(X_train), 0))
    row_arr = np.column_stack(row_cols) if row_cols else np.empty((len(X_row), 0))
    return train_arr, row_arr, cat_indices, cat_names, cat_vocab


def _decode_to_df(
    arr: np.ndarray,
    feature_names: list[str],
    cat_vocab: dict[str, list[Any]],
) -> pd.DataFrame:
    arr2d = np.atleast_2d(arr)
    data: dict[str, Any] = {}
    for j, col in enumerate(feature_names):
        if col in cat_vocab:
            vocab = cat_vocab[col]
            idx = np.clip(np.rint(arr2d[:, j]).astype(int), 0, len(vocab) - 1)
            data[col] = [np.nan if vocab[i] == "__MISSING__" else vocab[i] for i in idx]
        else:
            data[col] = arr2d[:, j].astype(float)
    return pd.DataFrame(data, columns=feature_names)


def _predict_proba_2col(adapter: ModelAdapter, df: pd.DataFrame) -> np.ndarray:
    proba = adapter.predict_proba_pos(df)
    if proba is not None:
        p1 = np.clip(proba, 0.0, 1.0)
    else:
        p1 = adapter.predict(df).astype(float)
    return np.column_stack([1.0 - p1, p1])


def compute_agreement_metrics(
    shap_weights: dict[str, float],
    lime_weights: dict[str, float],
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute Krishna et al. (2022) top-k Feature Agreement & Sign Agreement."""
    all_features = sorted(set(shap_weights) & set(lime_weights))
    k = min(top_k, len(all_features))
    if k == 0:
        return {
            "top_k": 0,
            "feature_agreement": 0.0,
            "sign_agreement": 0.0,
            "shap_top_k": [],
            "lime_top_k": [],
            "shared_top_k": [],
            "sign_agreed_features": [],
        }

    shap_ranked = sorted(all_features, key=lambda f: (-abs(shap_weights[f]), f))[:k]
    lime_ranked = sorted(all_features, key=lambda f: (-abs(lime_weights[f]), f))[:k]

    shared = [f for f in shap_ranked if f in set(lime_ranked)]
    sign_agreed = [
        f
        for f in shared
        if (shap_weights[f] > 0 and lime_weights[f] > 0)
        or (shap_weights[f] < 0 and lime_weights[f] < 0)
        or (shap_weights[f] == 0 and lime_weights[f] == 0)
    ]

    return {
        "top_k": int(k),
        "feature_agreement": float(len(shared) / k),
        "sign_agreement": float(len(sign_agreed) / k),
        "shap_top_k": shap_ranked,
        "lime_top_k": lime_ranked,
        "shared_top_k": shared,
        "sign_agreed_features": sign_agreed,
    }


def compute_lime_stability(
    seed_weight_dicts: list[dict[str, float]],
    top_k: int = 5,
) -> dict[str, Any]:
    """Measure multi-seed LIME stability (top-k Jaccard, sign consistency, weight CV)."""
    n_seeds = len(seed_weight_dicts)
    if n_seeds == 0:
        return {
            "n_seeds_completed": 0,
            "topk_jaccard_mean": 0.0,
            "sign_consistency": 0.0,
            "mean_weight_std": None,
            "stability_score": 0.0,
        }
    if n_seeds == 1:
        return {
            "n_seeds_completed": 1,
            "topk_jaccard_mean": 1.0,
            "sign_consistency": 1.0,
            "mean_weight_std": 0.0,
            "stability_score": 1.0,
        }

    all_feats = sorted(seed_weight_dicts[0].keys())
    k = min(top_k, len(all_feats))
    topk_sets: list[set[str]] = []
    for d in seed_weight_dicts:
        ranked = sorted(all_feats, key=lambda f: (-abs(d.get(f, 0.0)), f))[:k]
        topk_sets.append(set(ranked))

    jaccards: list[float] = []
    for i in range(n_seeds):
        for j in range(i + 1, n_seeds):
            union = topk_sets[i] | topk_sets[j]
            inter = topk_sets[i] & topk_sets[j]
            jaccards.append(len(inter) / len(union) if union else 1.0)
    jaccard_mean = float(np.mean(jaccards)) if jaccards else 1.0

    # Sign consistency & weight std across top features from seed 0
    ref_top = sorted(all_feats, key=lambda f: (-abs(seed_weight_dicts[0].get(f, 0.0)), f))[:k]
    sign_scores: list[float] = []
    stds: list[float] = []
    for f in ref_top:
        vals = np.array([d.get(f, 0.0) for d in seed_weight_dicts], dtype=float)
        stds.append(float(np.std(vals, ddof=0)))
        n_pos = int(np.sum(vals > 0))
        n_neg = int(np.sum(vals < 0))
        n_zero = int(np.sum(vals == 0))
        sign_scores.append(max(n_pos, n_neg, n_zero) / n_seeds)

    sign_consistency = float(np.mean(sign_scores)) if sign_scores else 1.0
    mean_std = float(np.mean(stds)) if stds else 0.0
    stability_score = float(np.clip(0.6 * jaccard_mean + 0.4 * sign_consistency, 0.0, 1.0))

    return {
        "n_seeds_completed": int(n_seeds),
        "topk_jaccard_mean": jaccard_mean,
        "sign_consistency": sign_consistency,
        "mean_weight_std": mean_std,
        "stability_score": stability_score,
    }


def compute_knn_ood_percentile(
    X_train: pd.DataFrame,
    X_row: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    n_neighbors: int = 10,
    max_reference_rows: int = 2000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute k-NN OOD distance of a row relative to the training distribution."""
    n_train = len(X_train)
    if n_train < 3:
        return {
            "k_neighbors": 0,
            "row_mean_distance": 0.0,
            "train_median_distance": 0.0,
            "train_p95_distance": 0.0,
            "ood_percentile": 50.0,
            "is_ood": False,
        }

    ref_idx = _deterministic_sample_indices(n_train, max_reference_rows, random_state=random_state)
    X_ref = X_train.iloc[ref_idx].reset_index(drop=True)

    # Build scale-invariant, category-order-invariant feature matrix for k-NN:
    # - Numeric columns are z-standardized using training mean/std
    # - Categorical columns are one-hot encoded scaled by 1/sqrt(2) so any
    #   category mismatch contributes Euclidean distance 1.0 regardless of
    #   alphabetical label ordering
    feature_names = list(X_ref.columns)
    cat_set = set(categorical_features)
    inv_sqrt2 = float(1.0 / np.sqrt(2.0))
    ref_blocks: list[np.ndarray] = []
    row_blocks: list[np.ndarray] = []

    for col in feature_names:
        if col in cat_set or not pd.api.types.is_numeric_dtype(X_ref[col]):
            tr_s = X_ref[col].astype("object").where(X_ref[col].notna(), "__MISSING__").astype(str)
            rw_s = X_row[col].astype("object").where(X_row[col].notna(), "__MISSING__").astype(str)
            vocab = sorted(set(tr_s.tolist()) | set(rw_s.tolist()))
            tr_vals = tr_s.to_numpy()
            rw_vals = rw_s.to_numpy()
            tr_oh = np.column_stack([(tr_vals == v).astype(float) for v in vocab]) * inv_sqrt2
            rw_oh = np.column_stack([(rw_vals == v).astype(float) for v in vocab]) * inv_sqrt2
            ref_blocks.append(tr_oh)
            row_blocks.append(rw_oh)
        else:
            tr_num = pd.to_numeric(X_ref[col], errors="coerce").to_numpy(dtype=float)
            rw_num = pd.to_numeric(X_row[col], errors="coerce").to_numpy(dtype=float)
            finite = tr_num[np.isfinite(tr_num)]
            med = float(np.median(finite)) if len(finite) > 0 else 0.0
            tr_clean = np.where(np.isfinite(tr_num), tr_num, med)
            rw_clean = np.where(np.isfinite(rw_num), rw_num, med)
            mean_j = float(np.mean(tr_clean))
            std_j = float(np.std(tr_clean))
            if std_j > 1e-12:
                tr_scaled = (tr_clean - mean_j) / std_j
                rw_scaled = (rw_clean - mean_j) / std_j
            else:
                tr_scaled = np.zeros_like(tr_clean)
                rw_scaled = np.zeros_like(rw_clean)
            ref_blocks.append(tr_scaled.reshape(-1, 1))
            row_blocks.append(rw_scaled.reshape(-1, 1))

    train_arr = np.hstack(ref_blocks) if ref_blocks else np.empty((len(X_ref), 0), dtype=float)
    row_arr = np.hstack(row_blocks) if row_blocks else np.empty((len(X_row), 0), dtype=float)

    k = max(1, min(n_neighbors, len(train_arr) - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(train_arr)

    # For training rows, exclude self (distance index 0)
    ref_dists, _ = nn.kneighbors(train_arr, n_neighbors=k + 1)
    train_mean_dists = np.mean(ref_dists[:, 1:], axis=1)

    row_dists, _ = nn.kneighbors(row_arr, n_neighbors=k)
    row_mean_dist = float(np.mean(row_dists[0]))

    # Empirical percentile of row_mean_dist in training distribution
    ood_percentile = float(np.mean(train_mean_dists <= row_mean_dist) * 100.0)
    return {
        "k_neighbors": int(k),
        "row_mean_distance": row_mean_dist,
        "train_median_distance": float(np.median(train_mean_dists)),
        "train_p95_distance": float(np.percentile(train_mean_dists, 95)),
        "ood_percentile": ood_percentile,
        "is_ood": bool(ood_percentile >= 95.0),
    }


def _compute_trust_indicator(
    agreement: dict[str, Any],
    stability: dict[str, Any],
    ood_info: dict[str, Any],
    correlated_top_features: list[str],
    shap_available: bool,
    lime_available: bool,
) -> dict[str, Any]:
    """Combine consistency, stability, OOD, and collinearity signals into a Trust Indicator."""
    reasons: list[str] = []

    if not shap_available or not lime_available:
        reasons.append(
            "One or both local explainers (SHAP/LIME) fell back or timed out; cross-method agreement is unavailable."
        )
        return {
            "trust_level": TrustLevel.LOW.value,
            "consistency_score": 0.0,
            "agreement": agreement,
            "lime_stability": stability,
            "ood": ood_info,
            "correlated_top_features": correlated_top_features,
            "has_correlated_top_feature": bool(correlated_top_features),
            "reasons": reasons,
            "disclaimer": TRUST_INDICATOR_DISCLAIMER,
        }

    ood_available = bool(ood_info.get("available", True))
    feat_ag = float(agreement["feature_agreement"])
    sign_ag = float(agreement["sign_agreement"])
    stab = float(stability["stability_score"])
    ood_pct = float(ood_info["ood_percentile"]) if ood_available and ood_info.get("ood_percentile") is not None else None
    has_corr = bool(correlated_top_features)

    agreement_component = 0.5 * feat_ag + 0.5 * sign_ag
    collinearity_penalty = 0.12 if has_corr else 0.0

    if ood_available and ood_pct is not None:
        # 1.0 when ood_pct <= 80, ramps smoothly down to 0.0 at ood_pct == 100
        in_dist_component = float(np.clip(1.0 - max(0.0, (ood_pct - 80.0) / 20.0), 0.0, 1.0))
        score = float(
            np.clip(
                0.40 * agreement_component
                + 0.35 * stab
                + 0.25 * in_dist_component
                - collinearity_penalty,
                0.0,
                1.0,
            )
        )
    else:
        # Honest evaluation-only mode: do NOT fabricate training-distribution OOD.
        # Compute consistency from agreement + LIME stability only, and cap trust at MEDIUM.
        score = float(
            np.clip(
                0.53 * agreement_component + 0.47 * stab - collinearity_penalty,
                0.0,
                1.0,
            )
        )

    if feat_ag < 0.4 or sign_ag < 0.4:
        reasons.append(
            f"SHAP and LIME disagree on top-{agreement['top_k']} drivers "
            f"(feature agreement {feat_ag:.0%}, sign agreement {sign_ag:.0%})."
        )
    else:
        reasons.append(
            f"SHAP and LIME share {feat_ag:.0%} of top-{agreement['top_k']} features "
            f"with {sign_ag:.0%} sign agreement."
        )

    if stab < 0.65:
        reasons.append(
            f"LIME explanations vary noticeably across {stability['n_seeds_completed']} random seeds "
            f"(stability {stab:.0%})."
        )
    else:
        reasons.append(
            f"LIME explanations are consistent across {stability['n_seeds_completed']} seeds "
            f"(stability {stab:.0%})."
        )

    if not ood_available or ood_pct is None:
        reasons.append(
            "Training-distribution OOD distance is unavailable because no reference training CSV "
            "was supplied; Trust Indicator is capped at MEDIUM to avoid overstating confidence."
        )
    elif ood_pct >= 95.0:
        reasons.append(
            f"This row lies far from the training distribution (k-NN OOD distance at {ood_pct:.1f}th percentile)."
        )
    elif ood_pct >= 85.0:
        reasons.append(
            f"This row is moderately unusual relative to training data (k-NN OOD {ood_pct:.1f}th percentile)."
        )

    if has_corr:
        reasons.append(
            f"Top attributed feature(s) {correlated_top_features} belong to a strongly correlated cluster (|r| >= 0.80); attribution may be split."
        )

    if (ood_pct is not None and ood_pct >= 95.0) or score < 0.45:
        level = TrustLevel.LOW
    elif (
        ood_available
        and ood_pct is not None
        and score >= 0.72
        and feat_ag >= 0.6
        and stab >= 0.7
        and ood_pct < 90.0
        and not has_corr
    ):
        level = TrustLevel.HIGH
    else:
        level = TrustLevel.MEDIUM

    return {
        "trust_level": level.value,
        "consistency_score": score,
        "agreement": agreement,
        "lime_stability": stability,
        "ood": ood_info,
        "training_ood_available": ood_available,
        "correlated_top_features": correlated_top_features,
        "has_correlated_top_feature": has_corr,
        "reasons": reasons,
        "disclaimer": TRUST_INDICATOR_DISCLAIMER,
    }


def explain_row(
    adapter: ModelAdapter,
    dataset: LoadedDataset,
    row_index: int,
    cache: PredictionCache | None = None,
    correlation_clusters: dict[str, Any] | None = None,
    shap_max_background: int = 100,
    lime_num_samples: int = 1000,
    lime_n_seeds: int = 5,
    top_k: int = 5,
    random_state: int = 42,
    shap_timeout_sec: float = 10.0,
    lime_timeout_sec: float = 10.0,
) -> LocalExplanationResult:
    """Explain a single test row using Local SHAP, multi-seed LIME, and Trust Indicator."""
    n_test = len(dataset.X_test)
    if row_index < 0 or row_index >= n_test:
        raise IndexError(f"row_index={row_index} out of bounds for X_test of length {n_test}.")

    X_row = dataset.X_test.iloc[[row_index]].reset_index(drop=True)
    y_true = int(dataset.y_test.iloc[row_index])

    if cache is not None:
        pred_class = int(cache.y_test_pred[row_index])
        pred_proba = (
            float(cache.y_test_proba[row_index]) if cache.y_test_proba is not None else None
        )
    else:
        proba_arr = adapter.predict_proba_pos(X_row)
        pred_proba = float(proba_arr[0]) if proba_arr is not None else None
        pred_class = int(adapter.predict(X_row)[0])

    # 1. Local SHAP waterfall
    shap_res = compute_shap_for_rows(
        adapter=adapter,
        dataset=dataset,
        eval_indices=np.array([row_index], dtype=int),
        max_background=shap_max_background,
        random_state=random_state,
        timeout_sec=shap_timeout_sec,
        mode="local",
    )

    shap_available = shap_res.n_eval_rows == 1 and shap_res.shap_values.shape[0] == 1
    shap_weights: dict[str, float] = {}
    shap_contributions: list[dict[str, Any]] = []
    if shap_available:
        sv_row = shap_res.shap_values[0]
        for j, feat in enumerate(adapter.feature_names):
            w = float(sv_row[j])
            shap_weights[feat] = w
            raw_v = X_row[feat].iloc[0]
            clean_v = _to_json_scalar(raw_v)
            shap_contributions.append(
                {
                    "feature": feat,
                    "value": clean_v,
                    "shap_value": w,
                    "abs_shap": abs(w),
                }
            )
        shap_contributions.sort(key=lambda c: (-c["abs_shap"], c["feature"]))

    # 2. LIME explanation + multi-seed stability
    has_train = bool(dataset.metadata.has_train_split and len(dataset.X_train) > 0)
    bg_df = dataset.X_train if has_train else dataset.X_test
    bg_y = dataset.y_train.to_numpy(dtype=int) if has_train else dataset.y_test.to_numpy(dtype=int)
    lime_bg_cap = min(len(bg_df), 1000)
    bg_idx = _deterministic_sample_indices(
        len(bg_df),
        lime_bg_cap,
        random_state=random_state,
        stratify=bg_y,
    )
    X_bg = bg_df.iloc[bg_idx].reset_index(drop=True)

    lime_available = False
    lime_timed_out = False
    lime_fallback_reason: str | None = None
    lime_contributions: list[dict[str, Any]] = []
    lime_rules: list[dict[str, Any]] = []
    seed_weight_dicts: list[dict[str, float]] = []
    lime_intercept: float | None = None

    try:
        train_arr, row_arr, cat_indices, cat_names, cat_vocab = _encode_tabular_space(
            X_bg[adapter.feature_names],
            X_row[adapter.feature_names],
            dataset.metadata.numeric_features,
            dataset.metadata.categorical_features,
        )

        def lime_predict_fn(arr: np.ndarray) -> np.ndarray:
            df = _decode_to_df(arr, adapter.feature_names, cat_vocab)
            return _predict_proba_2col(adapter, df)

        deadline = time.perf_counter() + max(0.5, float(lime_timeout_sec))
        n_feats = len(adapter.feature_names)

        for s in range(lime_n_seeds):
            if s > 0 and time.perf_counter() > deadline:
                lime_timed_out = True
                break
            explainer = LimeTabularExplainer(
                training_data=train_arr,
                feature_names=adapter.feature_names,
                class_names=[dataset.metadata.negative_label, dataset.metadata.positive_label],
                categorical_features=cat_indices if cat_indices else None,
                categorical_names=cat_names if cat_names else None,
                discretize_continuous=True,
                random_state=random_state + s,
            )
            exp = explainer.explain_instance(
                data_row=row_arr[0],
                predict_fn=lime_predict_fn,
                num_features=n_feats,
                num_samples=lime_num_samples,
                labels=(1,),
            )
            weight_map = dict(exp.as_map().get(1, []))
            w_dict = {
                adapter.feature_names[j]: float(weight_map.get(j, 0.0))
                for j in range(n_feats)
            }
            seed_weight_dicts.append(w_dict)

            if s == 0:
                lime_intercept = float(exp.intercept.get(1, 0.0))
                lime_rules = [
                    {"rule": str(rule), "weight": float(wt)}
                    for rule, wt in exp.as_list(label=1)
                ]

        if seed_weight_dicts:
            lime_available = True
            primary_weights = seed_weight_dicts[0]
            for feat in adapter.feature_names:
                w = primary_weights[feat]
                raw_v = X_row[feat].iloc[0]
                clean_v = _to_json_scalar(raw_v)
                lime_contributions.append(
                    {
                        "feature": feat,
                        "value": clean_v,
                        "lime_weight": w,
                        "abs_weight": abs(w),
                    }
                )
            lime_contributions.sort(key=lambda c: (-c["abs_weight"], c["feature"]))
    except Exception as exc:  # noqa: BLE001
        lime_fallback_reason = f"LIME failed ({type(exc).__name__}: {exc}); graceful fallback active."

    # 3. Explanation Trust Indicator components
    primary_lime = seed_weight_dicts[0] if seed_weight_dicts else {}
    agreement = compute_agreement_metrics(shap_weights, primary_lime, top_k=top_k)
    stability = compute_lime_stability(seed_weight_dicts, top_k=top_k)
    if has_train:
        ood_info = compute_knn_ood_percentile(
            X_train=dataset.X_train,
            X_row=X_row,
            numeric_features=dataset.metadata.numeric_features,
            categorical_features=dataset.metadata.categorical_features,
            random_state=random_state,
        )
        ood_info["available"] = True
    else:
        ood_info = {
            "available": False,
            "ood_percentile": None,
            "row_knn_distance": None,
            "train_median_distance": None,
            "k": None,
            "reason": (
                "No reference training CSV supplied; training-distribution OOD distance "
                "cannot be measured and is not fabricated."
            ),
        }

    corr_source_df = dataset.X_train if has_train else dataset.X_test
    corr_info = correlation_clusters or compute_correlation_clusters(
        corr_source_df, dataset.metadata.numeric_features
    )
    feat_to_cluster = corr_info.get("feature_to_cluster", {})
    top_k_feats = (
        agreement["shap_top_k"]
        if agreement["shap_top_k"]
        else [c["feature"] for c in shap_contributions[:top_k]]
    )
    correlated_top = [f for f in top_k_feats if f in feat_to_cluster]

    trust = _compute_trust_indicator(
        agreement=agreement,
        stability=stability,
        ood_info=ood_info,
        correlated_top_features=correlated_top,
        shap_available=shap_available,
        lime_available=lime_available,
    )

    findings: list[Finding] = []
    if trust["trust_level"] == TrustLevel.LOW.value:
        findings.append(
            Finding(
                id="LOCAL-001",
                module="local_investigator",
                severity=Severity.WARNING,
                title=f"Low explanation consistency signal for Row #{row_index}",
                simple_summary=(
                    f"The local explanation for Row #{row_index} has a LOW consistency/stability "
                    "signal. Treat individual feature attributions for this row with extra caution."
                ),
                technical_detail=(
                    f"Trust consistency score={trust['consistency_score']:.2f}, "
                    f"SHAP/LIME feature agreement={agreement['feature_agreement']:.2f}, "
                    f"sign agreement={agreement['sign_agreement']:.2f}, "
                    f"LIME stability={stability['stability_score']:.2f}, "
                    f"k-NN OOD percentile={ood_info['ood_percentile']:.1f}. "
                    + TRUST_INDICATOR_DISCLAIMER
                ),
                evidence={
                    "row_index": int(row_index),
                    "trust_level": trust["trust_level"],
                    "consistency_score": trust["consistency_score"],
                    "ood_percentile": ood_info["ood_percentile"],
                    "feature_agreement": agreement["feature_agreement"],
                    "sign_agreement": agreement["sign_agreement"],
                    "lime_stability": stability["stability_score"],
                },
                affected_slice=f"test_row == {row_index}",
                sample_size=1,
                confidence=0.85,
                suggested_actions=[
                    "Compare SHAP and LIME contributions side by side before relying on a single feature.",
                    "Check if this row is out-of-distribution relative to training examples.",
                ],
            )
        )

    section: dict[str, Any] = {
        "row_index": int(row_index),
        "true_label": y_true,
        "predicted_class": pred_class,
        "predicted_proba": pred_proba,
        "is_error": bool(pred_class != y_true),
        "shap_waterfall": {
            "available": shap_available,
            "explainer_type": shap_res.explainer_type,
            "output_space": shap_res.output_space,
            "base_value": _safe_float(shap_res.base_value) if shap_available else None,
            "predicted_value": (
                _safe_float(shap_res.base_value + sum(shap_weights.values()))
                if shap_available
                else None
            ),
            "additivity_error": _safe_float(shap_res.additivity_max_error),
            "fallback_used": shap_res.fallback_used,
            "fallback_reason": shap_res.fallback_reason,
            "contributions": shap_contributions,
        },
        "lime_explanation": {
            "available": lime_available,
            "intercept": _safe_float(lime_intercept),
            "num_samples": int(lime_num_samples),
            "n_seeds_requested": int(lime_n_seeds),
            "n_seeds_completed": len(seed_weight_dicts),
            "timed_out": lime_timed_out,
            "fallback_reason": lime_fallback_reason,
            "contributions": lime_contributions,
            "rules": lime_rules,
        },
        "trust_indicator": trust,
        "limitations": LOCAL_INVESTIGATOR_LIMITATIONS,
    }

    return LocalExplanationResult(section=section, findings=findings)
