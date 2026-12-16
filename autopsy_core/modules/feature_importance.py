"""M4 — Feature Importance Engine (Global Explainability).

Computes:
1. Permutation importance with repeat variability (mean & std across repeats).
2. Automatic TreeSHAP / KernelSHAP selection with mandatory background/row caps,
   deterministic caching, timeout guards, and graceful fallback.
3. Partial Dependence (PDP) and Individual Conditional Expectation (ICE) curves
   for top numeric features.
4. Pairwise feature correlation clusters and warnings when top features are
   strongly collinear (|r| >= 0.80).

Statistical Assumptions & Limitations
-------------------------------------
1. Permutation importance measures the drop in test score when a feature is
   randomly shuffled; under strong collinearity, importance is split or
   suppressed because correlated features can compensate for the shuffled column.
2. TreeSHAP on tree ensembles explains the model's exact internal output space
   (probability for RandomForest, raw log-odds margin for HistGradientBoosting).
   One-hot encoded categorical columns are summed back to their source feature,
   which preserves SHAP's exact local-accuracy (additivity) property.
3. KernelSHAP uses a capped background sample and capped evaluation subset for
   CPU responsiveness; sampling introduces minor Monte Carlo variance.
4. PDP assumes feature independence when sweeping values across the grid; when
   features are strongly correlated, grid combinations may lie off the data
   manifold. Inspect ICE curves and correlation clusters alongside PDP.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline

from autopsy_core.adapters.model_adapter import ModelAdapter
from autopsy_core.datasets.loaders import LoadedDataset
from autopsy_core.schemas import Finding, ModelFamily, Severity

XAI_LIMITATIONS: list[str] = [
    "Permutation importance and SHAP explain how the fitted model uses features, not real-world causal effects.",
    "When features are strongly correlated (|r| >= 0.80), permutation importance can understate individual features and SHAP attributions can split arbitrarily across the correlated cluster.",
    "SHAP background and evaluation sets are capped for CPU responsiveness; KernelSHAP uses Monte Carlo sampling with fixed seeds.",
    "PDP averages predictions over synthetic grid values that may be unrealistic when features are strongly correlated; inspect ICE curves and correlation clusters together.",
]

# Deterministic bounded in-memory cache for SHAP computations (shared by M4 & M5)
_SHAP_CACHE_MAX_ENTRIES = 64
_SHAP_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_SHAP_CACHE_LOCK = threading.Lock()


def clear_shap_cache() -> None:
    """Clear the deterministic SHAP computation cache (useful in tests)."""
    with _SHAP_CACHE_LOCK:
        _SHAP_CACHE.clear()


@dataclass
class FeatureImportanceResult:
    """Structured output of M4 Feature Importance Engine."""

    section: dict[str, Any]
    findings: list[Finding]


@dataclass
class ShapComputation:
    """Internal result of TreeSHAP / KernelSHAP computation."""

    explainer_type: str
    output_space: str
    base_value: float
    shap_values: np.ndarray  # shape (n_eval, n_original_features)
    eval_indices: np.ndarray
    n_background: int
    n_eval_rows: int
    additivity_max_error: float | None
    timed_out: bool
    fallback_used: bool
    fallback_reason: str | None


def _safe_float(val: float | np.floating[Any] | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not np.isfinite(f) else f


def _to_json_scalar(val: Any) -> Any:
    """Convert numpy/pandas scalars to strict JSON-serializable Python primitives."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if not np.isfinite(f) else f
    if isinstance(val, str):
        return val
    return str(val)


def _predict_score(adapter: ModelAdapter, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities if available, else float binary predictions."""
    proba = adapter.predict_proba_pos(X)
    if proba is not None:
        return proba
    return adapter.predict(X).astype(float)


def _deterministic_sample_indices(
    n_total: int,
    max_rows: int,
    random_state: int,
    stratify: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministically sample up to max_rows indices from [0, n_total)."""
    if n_total <= max_rows:
        return np.arange(n_total, dtype=int)

    rng = np.random.default_rng(random_state)
    if stratify is not None:
        y = np.asarray(stratify)
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) == 2 and np.all(counts >= 2):
            pos_idx = np.flatnonzero(y == classes[1])
            neg_idx = np.flatnonzero(y == classes[0])
            n_pos = max(1, min(len(pos_idx), round(max_rows * len(pos_idx) / n_total)))
            n_neg = max(1, min(len(neg_idx), max_rows - n_pos))
            chosen = np.concatenate(
                [
                    rng.choice(pos_idx, size=n_pos, replace=False),
                    rng.choice(neg_idx, size=n_neg, replace=False),
                ]
            )
            chosen.sort()
            return chosen.astype(int)

    chosen = rng.choice(n_total, size=max_rows, replace=False)
    chosen.sort()
    return chosen.astype(int)


def _make_shap_cache_key(
    adapter: ModelAdapter,
    dataset: LoadedDataset,
    X_probe: pd.DataFrame,
    max_background: int,
    eval_indices: np.ndarray,
    random_state: int,
    mode: str,
) -> str:
    meta = adapter.extract_metadata()
    # Fingerprint the fitted model's actual behavior on a small deterministic probe slice
    # so distinct fitted models sharing the same class & hyperparameters never collide.
    probe_scores = np.round(_predict_score(adapter, X_probe), 10)
    model_behavior_sha = hashlib.sha256(probe_scores.tobytes()).hexdigest()
    payload = {
        "mode": mode,
        "train_sha256": dataset.metadata.train_sha256,
        "test_sha256": dataset.metadata.test_sha256,
        "model_name": meta.model_name,
        "estimator_class": meta.estimator_class,
        "model_family": meta.model_family.value,
        "hyperparameters": meta.hyperparameters,
        "model_behavior_sha": model_behavior_sha,
        "features": adapter.feature_names,
        "max_background": int(max_background),
        "eval_indices": [int(i) for i in eval_indices],
        "random_state": int(random_state),
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cache_get(key: str) -> dict[str, Any] | None:
    with _SHAP_CACHE_LOCK:
        if key in _SHAP_CACHE:
            _SHAP_CACHE.move_to_end(key)
            return _SHAP_CACHE[key]
        return None


def _cache_put(key: str, value: dict[str, Any]) -> None:
    with _SHAP_CACHE_LOCK:
        _SHAP_CACHE[key] = value
        _SHAP_CACHE.move_to_end(key)
        while len(_SHAP_CACHE) > _SHAP_CACHE_MAX_ENTRIES:
            _SHAP_CACHE.popitem(last=False)


def _map_column_transformer_to_raw_features(
    ct: ColumnTransformer,
    raw_feature_names: list[str],
    n_transformed_cols: int,
) -> list[str] | None:
    """Map each transformed column index from a fitted ColumnTransformer to its raw feature."""
    mapping: list[str] = []
    raw_set = set(raw_feature_names)

    for name, transformer, cols in getattr(ct, "transformers_", []):
        if name == "remainder" and transformer == "drop":
            continue
        if transformer == "drop":
            continue

        col_list = [cols] if isinstance(cols, str) else list(cols)
        if transformer == "passthrough":
            for c in col_list:
                mapping.append(str(c))
            continue

        # Try get_feature_names_out on the sub-transformer
        out_names: list[str] | None = None
        if hasattr(transformer, "get_feature_names_out"):
            try:
                out_names = [str(x) for x in transformer.get_feature_names_out(col_list)]
            except (TypeError, ValueError, AttributeError):
                try:
                    out_names = [str(x) for x in transformer.get_feature_names_out()]
                except (TypeError, ValueError, AttributeError):
                    out_names = None

        if out_names is None:
            # Cannot reliably infer output width
            return None

        # Match each output feature back to its source column in col_list
        # Sort col_list longest-first so prefix matching (e.g. 'cat_1' vs 'cat') is exact
        sorted_cols = sorted([str(c) for c in col_list], key=len, reverse=True)
        for out_name in out_names:
            matched: str | None = None
            if out_name in raw_set:
                matched = out_name
            else:
                for c in sorted_cols:
                    if out_name == c or out_name.startswith(f"{c}_"):
                        matched = c
                        break
            if matched is None:
                if len(col_list) == 1:
                    matched = str(col_list[0])
                else:
                    return None
            mapping.append(matched)

    if len(mapping) != n_transformed_cols:
        return None
    return mapping


def _extract_tree_components(
    adapter: ModelAdapter,
) -> tuple[Any, Any | None, bool]:
    """Return (final_tree_estimator, preprocessor_pipeline_or_None, is_pipeline)."""
    est = adapter.estimator
    if isinstance(est, Pipeline):
        if len(est.steps) == 1:
            return est.steps[0][1], None, True
        preprocessor = Pipeline(est.steps[:-1]) if len(est.steps) > 2 else est.steps[0][1]
        return est.steps[-1][1], preprocessor, True
    return est, None, False


def _to_dense_float_array(matrix: Any) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray(), dtype=float)
    return np.asarray(matrix, dtype=float)


def _extract_positive_shap_and_base(
    raw_shap: Any,
    expected_value: Any,
    n_rows: int,
    n_cols: int,
) -> tuple[np.ndarray, float]:
    """Normalize shap_values & expected_value across shap versions and tree classes."""
    if isinstance(raw_shap, list):
        sv = np.asarray(raw_shap[1] if len(raw_shap) >= 2 else raw_shap[0], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3 and arr.shape[2] >= 2:
            sv = arr[:, :, 1]
        elif arr.ndim == 2:
            sv = arr
        elif arr.ndim == 1 and n_rows == 1 and len(arr) == n_cols:
            sv = arr.reshape(1, n_cols)
        else:
            raise ValueError(f"Unexpected SHAP values shape {arr.shape} for ({n_rows}, {n_cols}).")

    ev_arr = np.asarray(expected_value, dtype=float).ravel()
    if len(ev_arr) >= 2:
        base = float(ev_arr[1])
    elif len(ev_arr) == 1:
        base = float(ev_arr[0])
    else:
        raise ValueError(f"Unexpected SHAP expected_value: {expected_value!r}")

    return sv, base


def _compute_treeshap(
    adapter: ModelAdapter,
    X_eval: pd.DataFrame,
    X_bg: pd.DataFrame,
    deadline: float,
) -> tuple[np.ndarray, float, str, float | None]:
    """Compute exact TreeSHAP and aggregate one-hot features back to raw features."""
    final_est, preprocessor, is_pipe = _extract_tree_components(adapter)
    raw_features = adapter.feature_names

    X_eval_aligned = X_eval[raw_features]
    X_bg_aligned = X_bg[raw_features]

    if preprocessor is not None:
        X_eval_t = _to_dense_float_array(preprocessor.transform(X_eval_aligned))
        X_bg_t = _to_dense_float_array(preprocessor.transform(X_bg_aligned))
        if isinstance(preprocessor, ColumnTransformer):
            col_map = _map_column_transformer_to_raw_features(
                preprocessor, raw_features, X_eval_t.shape[1]
            )
        elif X_eval_t.shape[1] == len(raw_features):
            col_map = list(raw_features)
        else:
            col_map = None
        if col_map is None:
            raise ValueError("Cannot map transformed pipeline columns back to raw features.")
    else:
        X_eval_t = _to_dense_float_array(X_eval_aligned)
        X_bg_t = _to_dense_float_array(X_bg_aligned)
        col_map = list(raw_features)

    if time.perf_counter() > deadline:
        raise TimeoutError("TreeSHAP exceeded time budget before explainer initialization.")

    # Use tree_path_dependent (fast & exact without background perturbation mismatch)
    explainer = shap.TreeExplainer(final_est)
    raw_sv = explainer.shap_values(X_eval_t)
    sv_t, base_value = _extract_positive_shap_and_base(
        raw_sv, explainer.expected_value, len(X_eval_t), X_eval_t.shape[1]
    )

    if time.perf_counter() > deadline:
        raise TimeoutError("TreeSHAP exceeded time budget during value computation.")

    # Aggregate transformed columns to raw features by summation (preserves exact additivity)
    feat_to_idx = {f: i for i, f in enumerate(raw_features)}
    sv_raw = np.zeros((len(X_eval_t), len(raw_features)), dtype=float)
    for j, raw_name in enumerate(col_map):
        sv_raw[:, feat_to_idx[raw_name]] += sv_t[:, j]

    # Verify additivity in probability space or log-odds space
    recon = base_value + sv_raw.sum(axis=1)
    proba_pos = adapter.predict_proba_pos(X_eval_aligned)
    output_space = "model_output"
    additivity_err: float | None = None

    if proba_pos is not None:
        prob_err = float(np.max(np.abs(recon - proba_pos)))
        if prob_err <= 1e-2:
            output_space = "probability"
            additivity_err = prob_err
        else:
            # Check raw margin / log-odds (e.g. HistGradientBoostingClassifier)
            raw_margin: np.ndarray | None = None
            if hasattr(final_est, "decision_function"):
                try:
                    raw_margin = np.asarray(final_est.decision_function(X_eval_t), dtype=float).ravel()
                except (TypeError, ValueError, AttributeError):
                    raw_margin = None
            if raw_margin is None:
                p_clip = np.clip(proba_pos, 1e-12, 1.0 - 1e-12)
                raw_margin = np.log(p_clip / (1.0 - p_clip))
            margin_err = float(np.max(np.abs(recon - raw_margin)))
            if margin_err < prob_err:
                output_space = "log_odds"
                additivity_err = margin_err
            else:
                output_space = "probability"
                additivity_err = prob_err
    else:
        preds = adapter.predict(X_eval_aligned).astype(float)
        additivity_err = float(np.max(np.abs(recon - preds)))

    _ = X_bg_t, is_pipe
    return sv_raw, base_value, output_space, additivity_err


def _encode_df_for_kernel_shap(
    X_bg: pd.DataFrame,
    X_eval: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, list[Any]], dict[str, float]]:
    """Encode a mixed numeric/categorical DataFrame into a clean numeric matrix for KernelSHAP."""
    feature_names = list(X_bg.columns)
    cat_set = set(categorical_features)
    cat_vocab: dict[str, list[Any]] = {}
    num_medians: dict[str, float] = {}

    bg_cols: list[np.ndarray] = []
    ev_cols: list[np.ndarray] = []

    for col in feature_names:
        if col in cat_set or not pd.api.types.is_numeric_dtype(X_bg[col]):
            bg_s = X_bg[col].astype("object").where(X_bg[col].notna(), "__MISSING__")
            ev_s = X_eval[col].astype("object").where(X_eval[col].notna(), "__MISSING__")
            vocab = sorted(set(bg_s.tolist()) | set(ev_s.tolist()), key=str)
            cat_vocab[col] = vocab
            lookup = {val: i for i, val in enumerate(vocab)}
            bg_cols.append(np.array([lookup[v] for v in bg_s], dtype=float))
            ev_cols.append(np.array([lookup[v] for v in ev_s], dtype=float))
        else:
            bg_num = pd.to_numeric(X_bg[col], errors="coerce").to_numpy(dtype=float)
            ev_num = pd.to_numeric(X_eval[col], errors="coerce").to_numpy(dtype=float)
            finite = bg_num[np.isfinite(bg_num)]
            med = float(np.median(finite)) if len(finite) > 0 else 0.0
            num_medians[col] = med
            bg_cols.append(np.where(np.isfinite(bg_num), bg_num, med))
            ev_cols.append(np.where(np.isfinite(ev_num), ev_num, med))

    bg_arr = np.column_stack(bg_cols) if bg_cols else np.empty((len(X_bg), 0), dtype=float)
    ev_arr = np.column_stack(ev_cols) if ev_cols else np.empty((len(X_eval), 0), dtype=float)
    return bg_arr, ev_arr, feature_names, cat_vocab, num_medians


def _decode_array_to_df(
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
            vals = [np.nan if vocab[i] == "__MISSING__" else vocab[i] for i in idx]
            data[col] = vals
        else:
            data[col] = arr2d[:, j].astype(float)
    return pd.DataFrame(data, columns=feature_names)


def _compute_kernelshap(
    adapter: ModelAdapter,
    X_eval: pd.DataFrame,
    X_bg: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int,
    deadline: float,
) -> tuple[np.ndarray, float, str, float | None, bool]:
    """Compute KernelSHAP row-by-row with deterministic seed and hard timeout guard."""
    bg_arr, ev_arr, feature_names, cat_vocab, _ = _encode_df_for_kernel_shap(
        X_bg[adapter.feature_names],
        X_eval[adapter.feature_names],
        numeric_features,
        categorical_features,
    )

    def predict_fn(arr: np.ndarray) -> np.ndarray:
        df = _decode_array_to_df(arr, feature_names, cat_vocab)
        return _predict_score(adapter, df)

    explainer = shap.KernelExplainer(predict_fn, bg_arr)
    base_value = float(np.asarray(explainer.expected_value, dtype=float).ravel()[0])

    n_rows, n_feats = ev_arr.shape
    nsamples = min(120, max(50, 2 * n_feats + 40))
    rows_sv: list[np.ndarray] = []
    timed_out = False

    # Seed numpy legacy RNG deterministically for KernelSHAP's internal sampling
    rng_state = np.random.get_state()
    try:
        for i in range(n_rows):
            if time.perf_counter() > deadline:
                timed_out = True
                break
            np.random.seed(random_state + i)
            sv_i = explainer.shap_values(ev_arr[i : i + 1], nsamples=nsamples, silent=True)
            rows_sv.append(np.asarray(sv_i, dtype=float).reshape(n_feats))
    finally:
        np.random.set_state(rng_state)

    if not rows_sv:
        raise TimeoutError("KernelSHAP exceeded time budget before explaining any rows.")

    sv_matrix = np.vstack(rows_sv)
    actual_eval = ev_arr[: len(rows_sv)]
    model_out = predict_fn(actual_eval)
    recon = base_value + sv_matrix.sum(axis=1)
    additivity_err = float(np.max(np.abs(recon - model_out)))
    output_space = "probability" if adapter.supports_predict_proba else "prediction"
    return sv_matrix, base_value, output_space, additivity_err, timed_out


def compute_shap_for_rows(
    adapter: ModelAdapter,
    dataset: LoadedDataset,
    eval_indices: np.ndarray,
    max_background: int = 100,
    random_state: int = 42,
    timeout_sec: float = 15.0,
    mode: str = "global",
) -> ShapComputation:
    """Compute SHAP values for selected test rows with auto TreeSHAP/KernelSHAP + caching.

    Shared by M4 (global SHAP) and M5 (local SHAP waterfall) so explainers and
    evaluations are deterministically cached and safely capped.
    """
    eval_indices = np.asarray(eval_indices, dtype=int)
    has_train = bool(dataset.metadata.has_train_split and len(dataset.X_train) > 0)
    bg_df = dataset.X_train if has_train else dataset.X_test
    bg_y = dataset.y_train.to_numpy(dtype=int) if has_train else dataset.y_test.to_numpy(dtype=int)
    bg_cap = max(10, min(max_background, len(bg_df)))
    bg_idx = _deterministic_sample_indices(
        len(bg_df),
        bg_cap,
        random_state=random_state,
        stratify=bg_y,
    )
    X_bg = bg_df.iloc[bg_idx].reset_index(drop=True)
    X_eval = dataset.X_test.iloc[eval_indices].reset_index(drop=True)
    X_probe = X_bg.iloc[: min(16, len(X_bg))]

    cache_key = _make_shap_cache_key(
        adapter=adapter,
        dataset=dataset,
        X_probe=X_probe,
        max_background=max_background,
        eval_indices=eval_indices,
        random_state=random_state,
        mode=mode,
    )
    cached = _cache_get(cache_key)
    if cached is not None:
        return ShapComputation(
            explainer_type=cached["explainer_type"],
            output_space=cached["output_space"],
            base_value=cached["base_value"],
            shap_values=cached["shap_values"].copy(),
            eval_indices=cached["eval_indices"].copy(),
            n_background=cached["n_background"],
            n_eval_rows=cached["n_eval_rows"],
            additivity_max_error=cached["additivity_max_error"],
            timed_out=cached["timed_out"],
            fallback_used=cached["fallback_used"],
            fallback_reason=cached["fallback_reason"],
        )

    deadline = time.perf_counter() + max(0.5, float(timeout_sec))
    fallback_reason: str | None = None

    # 1. Try TreeSHAP automatically for tree-family models
    if adapter.model_family == ModelFamily.TREE:
        try:
            sv, base, space, add_err = _compute_treeshap(
                adapter=adapter,
                X_eval=X_eval,
                X_bg=X_bg,
                deadline=deadline,
            )
            result = ShapComputation(
                explainer_type="TreeSHAP",
                output_space=space,
                base_value=base,
                shap_values=sv,
                eval_indices=eval_indices,
                n_background=len(X_bg),
                n_eval_rows=len(X_eval),
                additivity_max_error=add_err,
                timed_out=False,
                fallback_used=False,
                fallback_reason=None,
            )
            _cache_put(cache_key, result.__dict__.copy())
            return result
        except Exception as exc:  # noqa: BLE001
            fallback_reason = f"TreeSHAP unavailable ({type(exc).__name__}: {exc}); fell back to KernelSHAP."

    # 2. KernelSHAP (default for linear/neural/other, or fallback from TreeSHAP)
    # Apply stricter CPU caps for KernelSHAP
    kernel_bg_cap = min(len(X_bg), 40)
    kernel_eval_cap = len(X_eval) if mode == "local" else min(len(X_eval), 40)
    X_bg_k = X_bg.iloc[:kernel_bg_cap].reset_index(drop=True)
    X_eval_k = X_eval.iloc[:kernel_eval_cap].reset_index(drop=True)
    eval_idx_k = eval_indices[:kernel_eval_cap]

    try:
        sv, base, space, add_err, timed_out = _compute_kernelshap(
            adapter=adapter,
            X_eval=X_eval_k,
            X_bg=X_bg_k,
            numeric_features=dataset.metadata.numeric_features,
            categorical_features=dataset.metadata.categorical_features,
            random_state=random_state,
            deadline=deadline,
        )
        used_eval_idx = eval_idx_k[: len(sv)]
        result = ShapComputation(
            explainer_type="KernelSHAP",
            output_space=space,
            base_value=base,
            shap_values=sv,
            eval_indices=used_eval_idx,
            n_background=len(X_bg_k),
            n_eval_rows=len(sv),
            additivity_max_error=add_err,
            timed_out=timed_out,
            fallback_used=fallback_reason is not None or timed_out,
            fallback_reason=(
                "KernelSHAP reached time budget and returned partial rows."
                if timed_out
                else fallback_reason
            ),
        )
        if not timed_out:
            _cache_put(cache_key, result.__dict__.copy())
        return result
    except Exception as exc:  # noqa: BLE001
        reason = f"SHAP failed ({type(exc).__name__}: {exc}); graceful fallback active."
        if fallback_reason:
            reason = f"{fallback_reason} {reason}"
        return ShapComputation(
            explainer_type="unavailable",
            output_space="none",
            base_value=0.0,
            shap_values=np.zeros((0, len(adapter.feature_names)), dtype=float),
            eval_indices=np.array([], dtype=int),
            n_background=len(X_bg_k),
            n_eval_rows=0,
            additivity_max_error=None,
            timed_out=isinstance(exc, TimeoutError),
            fallback_used=True,
            fallback_reason=reason,
        )


def compute_permutation_importance(
    adapter: ModelAdapter,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 10,
    max_eval_rows: int = 500,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute deterministic permutation importance with repeat variability."""
    y_arr = np.asarray(y_test, dtype=int)
    n_total = len(X_test)
    if n_total < 2:
        return {
            "metric": "unavailable",
            "baseline_score": None,
            "n_repeats": n_repeats,
            "n_eval_rows": n_total,
            "features": [],
        }

    eval_idx = _deterministic_sample_indices(
        n_total, max_eval_rows, random_state=random_state, stratify=y_arr
    )
    X_eval = X_test.iloc[eval_idx].reset_index(drop=True)
    y_eval = y_arr[eval_idx]

    use_roc_auc = adapter.supports_predict_proba and len(np.unique(y_eval)) == 2
    metric_name = "roc_auc" if use_roc_auc else "accuracy"

    def _score(df: pd.DataFrame) -> float:
        if use_roc_auc:
            proba = adapter.predict_proba_pos(df)
            assert proba is not None
            return float(roc_auc_score(y_eval, proba))
        preds = adapter.predict(df)
        return float(accuracy_score(y_eval, preds))

    baseline = _score(X_eval)
    rng = np.random.default_rng(random_state)
    feature_rows: list[dict[str, Any]] = []
    n_eval = len(X_eval)

    # Pre-build a tiled base template once so each feature runs ONE batched
    # predict call across all n_repeats instead of n_repeats separate calls.
    tile_idx = np.tile(np.arange(n_eval), n_repeats)
    X_tiled_base = X_eval.iloc[tile_idx].reset_index(drop=True)

    for col in adapter.feature_names:
        deltas = np.empty(n_repeats, dtype=float)
        orig_values = X_eval[col].to_numpy(copy=True)
        # Preserve exact RNG permutation sequence
        permuted_blocks = [orig_values[rng.permutation(n_eval)] for _ in range(n_repeats)]
        X_batch = X_tiled_base.copy()
        X_batch[col] = np.concatenate(permuted_blocks)

        if use_roc_auc:
            batch_scores = adapter.predict_proba_pos(X_batch)
            assert batch_scores is not None
            for r in range(n_repeats):
                sl = slice(r * n_eval, (r + 1) * n_eval)
                deltas[r] = baseline - float(roc_auc_score(y_eval, batch_scores[sl]))
        else:
            batch_preds = adapter.predict(X_batch)
            for r in range(n_repeats):
                sl = slice(r * n_eval, (r + 1) * n_eval)
                deltas[r] = baseline - float(accuracy_score(y_eval, batch_preds[sl]))

        feature_rows.append(
            {
                "feature": col,
                "importance_mean": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas, ddof=0)),
                "importance_min": float(np.min(deltas)),
                "importance_max": float(np.max(deltas)),
            }
        )

    feature_rows.sort(key=lambda r: (-r["importance_mean"], r["feature"]))
    return {
        "metric": metric_name,
        "baseline_score": baseline,
        "n_repeats": int(n_repeats),
        "n_eval_rows": len(X_eval),
        "features": feature_rows,
    }


def compute_pdp_ice(
    adapter: ModelAdapter,
    X_test: pd.DataFrame,
    candidate_features: list[str],
    numeric_features: list[str],
    top_k: int = 5,
    n_grid: int = 20,
    n_ice_rows: int = 30,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Compute PDP and ICE curves for top numeric features."""
    num_set = set(numeric_features)
    selected = [f for f in candidate_features if f in num_set][:top_k]
    if not selected or len(X_test) == 0:
        return []

    ice_idx = _deterministic_sample_indices(len(X_test), n_ice_rows, random_state=random_state)
    X_ice = X_test.iloc[ice_idx].reset_index(drop=True)
    curves: list[dict[str, Any]] = []

    for feat in selected:
        col_vals = pd.to_numeric(X_test[feat], errors="coerce").to_numpy(dtype=float)
        finite = col_vals[np.isfinite(col_vals)]
        if len(finite) < 2:
            continue
        lo, hi = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
        if np.isclose(lo, hi):
            lo, hi = float(np.min(finite)), float(np.max(finite))
        if np.isclose(lo, hi):
            continue

        grid = np.unique(np.linspace(lo, hi, n_grid))
        if len(grid) < 2:
            continue

        n_ice = len(X_ice)
        n_g = len(grid)
        # Stack all grid evaluations into ONE batched predict call per feature
        X_batch = X_ice.iloc[np.tile(np.arange(n_ice), n_g)].reset_index(drop=True)
        X_batch[feat] = np.repeat(grid.astype(float), n_ice)
        batch_preds = _predict_score(adapter, X_batch)
        ice_matrix = batch_preds.reshape(n_g, n_ice).T

        pdp_vals = np.mean(ice_matrix, axis=0)
        ice_std = np.std(ice_matrix, axis=0)

        curves.append(
            {
                "feature": feat,
                "grid_values": [float(v) for v in grid],
                "pdp_values": [float(v) for v in pdp_vals],
                "ice_std": [float(v) for v in ice_std],
                "ice_curves": [
                    {
                        "row_index": int(ice_idx[r]),
                        "values": [float(v) for v in ice_matrix[r]],
                    }
                    for r in range(len(X_ice))
                ],
            }
        )

    return curves


def compute_correlation_clusters(
    X_train: pd.DataFrame,
    numeric_features: list[str],
    threshold: float = 0.80,
) -> dict[str, Any]:
    """Identify strongly correlated numeric feature pairs and connected-component clusters."""
    num_cols = [c for c in numeric_features if c in X_train.columns]
    if len(num_cols) < 2 or len(X_train) < 3:
        return {
            "threshold": threshold,
            "high_correlation_pairs": [],
            "clusters": [],
            "feature_to_cluster": {},
        }

    num_df = X_train[num_cols].apply(pd.to_numeric, errors="coerce")
    # Drop constant columns before correlation to avoid NaN warnings
    valid_cols = [c for c in num_cols if num_df[c].nunique(dropna=True) > 1]
    if len(valid_cols) < 2:
        return {
            "threshold": threshold,
            "high_correlation_pairs": [],
            "clusters": [],
            "feature_to_cluster": {},
        }

    corr = num_df[valid_cols].corr(method="pearson")
    pairs: list[dict[str, Any]] = []
    adj: dict[str, set[str]] = {c: set() for c in valid_cols}

    for i in range(len(valid_cols)):
        for j in range(i + 1, len(valid_cols)):
            c1, c2 = valid_cols[i], valid_cols[j]
            r = corr.iat[i, j]
            if np.isfinite(r) and abs(float(r)) >= threshold:
                pairs.append(
                    {
                        "feature_a": c1,
                        "feature_b": c2,
                        "pearson_r": float(r),
                        "abs_r": float(abs(r)),
                    }
                )
                adj[c1].add(c2)
                adj[c2].add(c1)

    pairs.sort(key=lambda p: (-p["abs_r"], p["feature_a"], p["feature_b"]))

    # Connected components for correlation clusters
    visited: set[str] = set()
    clusters: list[dict[str, Any]] = []
    feature_to_cluster: dict[str, int] = {}

    for col in sorted(valid_cols):
        if col in visited or not adj[col]:
            continue
        comp: list[str] = []
        queue: deque[str] = deque([col])
        visited.add(col)
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for nxt in sorted(adj[curr]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        comp.sort()
        cluster_id = len(clusters) + 1
        comp_set = set(comp)
        comp_pairs = [
            p for p in pairs if p["feature_a"] in comp_set and p["feature_b"] in comp_set
        ]
        max_abs_r = max((p["abs_r"] for p in comp_pairs), default=0.0)
        for f in comp:
            feature_to_cluster[f] = cluster_id
        clusters.append(
            {
                "cluster_id": cluster_id,
                "features": comp,
                "size": len(comp),
                "max_abs_r": float(max_abs_r),
                "pairs": comp_pairs,
            }
        )

    return {
        "threshold": float(threshold),
        "high_correlation_pairs": pairs,
        "clusters": clusters,
        "feature_to_cluster": feature_to_cluster,
    }


def analyze_feature_importance(
    adapter: ModelAdapter,
    dataset: LoadedDataset,
    shap_max_background: int = 100,
    shap_max_eval_rows: int = 300,
    n_permutation_repeats: int = 10,
    pdp_top_k: int = 5,
    corr_threshold: float = 0.80,
    random_state: int = 42,
    shap_timeout_sec: float = 15.0,
) -> FeatureImportanceResult:
    """Run M4 — Feature Importance Engine."""
    findings: list[Finding] = []
    y_test = dataset.y_test.to_numpy(dtype=int)

    # 1. Permutation importance
    perm = compute_permutation_importance(
        adapter=adapter,
        X_test=dataset.X_test,
        y_test=y_test,
        n_repeats=n_permutation_repeats,
        max_eval_rows=max(shap_max_eval_rows, 500),
        random_state=random_state,
    )

    # 2. Automatic TreeSHAP / KernelSHAP
    eval_indices = _deterministic_sample_indices(
        len(dataset.X_test),
        shap_max_eval_rows,
        random_state=random_state,
        stratify=y_test,
    )
    shap_res = compute_shap_for_rows(
        adapter=adapter,
        dataset=dataset,
        eval_indices=eval_indices,
        max_background=shap_max_background,
        random_state=random_state,
        timeout_sec=shap_timeout_sec,
        mode="global",
    )

    shap_features: list[dict[str, Any]] = []
    beeswarm_sample: list[dict[str, Any]] = []
    if shap_res.n_eval_rows > 0 and shap_res.shap_values.size > 0:
        mean_abs = np.mean(np.abs(shap_res.shap_values), axis=0)
        mean_signed = np.mean(shap_res.shap_values, axis=0)
        std_signed = np.std(shap_res.shap_values, axis=0)
        for j, feat in enumerate(adapter.feature_names):
            shap_features.append(
                {
                    "feature": feat,
                    "mean_abs_shap": float(mean_abs[j]),
                    "mean_shap": float(mean_signed[j]),
                    "std_shap": float(std_signed[j]),
                }
            )
        shap_features.sort(key=lambda r: (-r["mean_abs_shap"], r["feature"]))

        # Compact beeswarm payload for top 10 features (up to 60 rows) for Phase 5 Plotly
        top_beeswarm_feats = [r["feature"] for r in shap_features[:10]]
        feat_to_j = {f: i for i, f in enumerate(adapter.feature_names)}
        sample_n = min(shap_res.n_eval_rows, 60)
        X_sample = dataset.X_test.iloc[shap_res.eval_indices[:sample_n]]
        for feat in top_beeswarm_feats:
            j = feat_to_j[feat]
            raw_vals = X_sample[feat].tolist()
            clean_vals = [_to_json_scalar(v) for v in raw_vals]
            beeswarm_sample.append(
                {
                    "feature": feat,
                    "shap_values": [float(v) for v in shap_res.shap_values[:sample_n, j]],
                    "feature_values": clean_vals,
                }
            )

    # 3. PDP + ICE on top numeric features
    ranked_features = (
        [r["feature"] for r in shap_features]
        if shap_features
        else [r["feature"] for r in perm["features"]]
    )
    pdp_ice = compute_pdp_ice(
        adapter=adapter,
        X_test=dataset.X_test,
        candidate_features=ranked_features,
        numeric_features=dataset.metadata.numeric_features,
        top_k=pdp_top_k,
        random_state=random_state,
    )

    # 4. Correlation clusters & warnings (use X_train if present, else eval split approximation)
    has_train = bool(dataset.metadata.has_train_split and len(dataset.X_train) > 0)
    corr_source_df = dataset.X_train if has_train else dataset.X_test
    corr_info = compute_correlation_clusters(
        X_train=corr_source_df,
        numeric_features=dataset.metadata.numeric_features,
        threshold=corr_threshold,
    )
    corr_info["source"] = "train_split" if has_train else "eval_split_approximation"

    # Emit diagnostic Findings
    top5 = ranked_features[:5]
    top5_correlated = [f for f in top5 if f in corr_info["feature_to_cluster"]]
    if corr_info["clusters"]:
        if top5_correlated:
            findings.append(
                Finding(
                    id="XAI-001",
                    module="feature_importance",
                    severity=Severity.WARNING,
                    title="Top important features belong to strongly correlated clusters",
                    simple_summary=(
                        f"{len(top5_correlated)} of the top 5 most influential features "
                        f"({', '.join(top5_correlated)}) move closely together with other columns. "
                        "Importance scores may be split across correlated features."
                    ),
                    technical_detail=(
                        f"Detected {len(corr_info['clusters'])} numeric correlation cluster(s) "
                        f"with |Pearson r| >= {corr_threshold:.2f}. Top-5 overlap: {top5_correlated}. "
                        "Collinearity attenuates permutation importance and introduces attribution ambiguity in SHAP and PDP."
                    ),
                    evidence={
                        "corr_threshold": corr_threshold,
                        "n_clusters": len(corr_info["clusters"]),
                        "top5_correlated_features": top5_correlated,
                        "max_abs_r": corr_info["high_correlation_pairs"][0]["abs_r"],
                    },
                    sample_size=len(corr_source_df),
                    confidence=0.9,
                    suggested_actions=[
                        "Interpret correlated features as a group rather than attributing impact to a single column.",
                        "Inspect the correlation cluster table before dropping or engineering features.",
                    ],
                )
            )
        else:
            findings.append(
                Finding(
                    id="XAI-002",
                    module="feature_importance",
                    severity=Severity.INFO,
                    title="Strongly correlated feature clusters detected",
                    simple_summary=(
                        f"Found {len(corr_info['clusters'])} group(s) of numeric features that are "
                        f"strongly correlated (|r| >= {corr_threshold:.2f})."
                    ),
                    technical_detail=(
                        f"Detected {len(corr_info['clusters'])} correlation cluster(s) at |r| >= {corr_threshold:.2f}, "
                        "though none overlap the top-5 most important features."
                    ),
                    evidence={
                        "corr_threshold": corr_threshold,
                        "n_clusters": len(corr_info["clusters"]),
                    },
                    sample_size=len(corr_source_df),
                    confidence=0.85,
                    suggested_actions=[
                        "Monitor collinear features if you retrain or simplify the feature set."
                    ],
                )
            )

    if shap_res.fallback_used:
        findings.append(
            Finding(
                id="XAI-003",
                module="feature_importance",
                severity=Severity.INFO,
                title="SHAP safeguard or fallback triggered",
                simple_summary=(
                    "To keep analysis fast and reliable, NEUROVEIL used a fallback explainer "
                    "or capped SHAP evaluation."
                ),
                technical_detail=shap_res.fallback_reason or "SHAP fallback was activated.",
                evidence={
                    "explainer_type": shap_res.explainer_type,
                    "timed_out": shap_res.timed_out,
                    "n_eval_rows": shap_res.n_eval_rows,
                    "n_background": shap_res.n_background,
                },
                sample_size=shap_res.n_eval_rows,
                confidence=1.0,
                suggested_actions=[
                    "Use Permutation Importance alongside SHAP for global feature ranking.",
                ],
            )
        )

    section: dict[str, Any] = {
        "permutation_importance": perm,
        "shap_global": {
            "explainer_type": shap_res.explainer_type,
            "output_space": shap_res.output_space,
            "base_value": _safe_float(shap_res.base_value),
            "n_background": shap_res.n_background,
            "n_eval_rows": shap_res.n_eval_rows,
            "additivity_max_error": _safe_float(shap_res.additivity_max_error),
            "timed_out": shap_res.timed_out,
            "fallback_used": shap_res.fallback_used,
            "fallback_reason": shap_res.fallback_reason,
            "features": shap_features,
            "beeswarm_sample": beeswarm_sample,
        },
        "pdp_ice": pdp_ice,
        "correlation_clusters": corr_info,
        "limitations": XAI_LIMITATIONS,
    }

    return FeatureImportanceResult(section=section, findings=findings)
