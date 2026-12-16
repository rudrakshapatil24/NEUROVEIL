"""Phase 3 unit and edge-case tests for M4, M5, M6, and M7."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from autopsy_core.adapters import DemoTrainer, ModelAdapter
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets import LoadedDataset, load_builtin_dataset, validate_binary_dataset
from autopsy_core.modules.fairness import analyze_fairness
from autopsy_core.modules.feature_importance import (
    analyze_feature_importance,
    clear_shap_cache,
    compute_correlation_clusters,
    compute_shap_for_rows,
)
from autopsy_core.modules.local_investigator import (
    TRUST_INDICATOR_DISCLAIMER,
    compute_agreement_metrics,
    compute_knn_ood_percentile,
    compute_lime_stability,
    explain_row,
)
from autopsy_core.modules.reliability import (
    analyze_reliability,
    build_error_tree,
    compute_calibration_metrics,
    compute_confidence_buckets,
    detect_high_confidence_errors,
)


def _make_synthetic_dataset(
    n: int = 320,
    seed: int = 42,
    add_correlated: bool = True,
    add_sensitive: bool = True,
    add_nans: bool = False,
) -> LoadedDataset:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    x_noise = rng.normal(0.0, 1.0, size=n)
    data: dict[str, object] = {"x0": x0, "x1": x1, "x_noise": x_noise}
    if add_correlated:
        data["x0_clone"] = x0 * 0.99 + rng.normal(0.0, 0.02, size=n)
    if add_sensitive:
        groups = rng.choice(["GroupA", "GroupB", "TinyGroup"], size=n, p=[0.48, 0.48, 0.04])
        data["group"] = groups
    logits = 2.2 * x0 - 1.5 * x1 + rng.normal(0.0, 0.3, size=n)
    y = (logits > 0.0).astype(int)
    df = pd.DataFrame(data)
    if add_nans:
        df.loc[df.index[:10], "x1"] = np.nan
        if add_sensitive:
            df.loc[df.index[10:14], "group"] = np.nan
    df["target"] = y

    df_tr, df_te = train_test_split(df, test_size=0.25, random_state=seed, stratify=df["target"])
    return validate_binary_dataset(
        df_train=df_tr,
        df_test=df_te,
        target_col="target",
        dataset_id="syn_p3",
        display_name="Synthetic Phase 3",
        positive_label=1,
        sensitive_features=["group"] if add_sensitive else [],
    )


# ---------------------------------------------------------------------------
# M4 — Feature Importance Tests
# ---------------------------------------------------------------------------


def test_m4_auto_explainer_selection_permutation_pdp_and_correlation_clusters() -> None:
    clear_shap_cache()
    ds = _make_synthetic_dataset(n=260, add_correlated=True, add_sensitive=False)

    # Tree model -> automatic TreeSHAP
    rf_adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)
    res_rf = analyze_feature_importance(
        adapter=rf_adapter,
        dataset=ds,
        shap_max_background=50,
        shap_max_eval_rows=60,
        n_permutation_repeats=5,
        random_state=42,
    )
    sec = res_rf.section
    assert sec["shap_global"]["explainer_type"] == "TreeSHAP"
    assert sec["shap_global"]["fallback_used"] is False
    assert sec["shap_global"]["n_eval_rows"] == 60
    assert len(sec["permutation_importance"]["features"]) == 4
    assert len(sec["pdp_ice"]) >= 2

    # Correlation cluster must detect x0 <-> x0_clone (|r| > 0.99)
    clusters = sec["correlation_clusters"]["clusters"]
    assert len(clusters) == 1
    assert set(clusters[0]["features"]) == {"x0", "x0_clone"}
    assert any(f.id == "XAI-001" for f in res_rf.findings)

    # Linear model -> automatic KernelSHAP
    lr_adapter = DemoTrainer.train(ds, model_type="logistic_regression", random_state=42)
    res_lr = analyze_feature_importance(
        adapter=lr_adapter,
        dataset=ds,
        shap_max_background=30,
        shap_max_eval_rows=30,
        n_permutation_repeats=5,
        random_state=42,
    )
    assert res_lr.section["shap_global"]["explainer_type"] == "KernelSHAP"


def test_m4_deterministic_shap_cache_and_edge_cases_nans_and_no_proba() -> None:
    clear_shap_cache()
    ds = _make_synthetic_dataset(n=200, add_correlated=False, add_sensitive=True, add_nans=True)
    rf_adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)

    idx = np.array([0, 1, 2, 3, 4], dtype=int)
    s1 = compute_shap_for_rows(rf_adapter, ds, idx, max_background=40, random_state=42)
    s2 = compute_shap_for_rows(rf_adapter, ds, idx, max_background=40, random_state=42)
    assert np.array_equal(s1.shap_values, s2.shap_values)
    assert s1.base_value == s2.base_value

    # Model without predict_proba (RidgeClassifier on numeric dataset)
    ds_num = _make_synthetic_dataset(n=120, add_correlated=False, add_sensitive=False)
    ridge = RidgeClassifier(random_state=42).fit(ds_num.X_train, ds_num.y_train)
    ridge_adapter = ModelAdapter(ridge, feature_names=ds_num.metadata.feature_names)
    res = analyze_feature_importance(
        adapter=ridge_adapter,
        dataset=ds_num,
        shap_max_background=20,
        shap_max_eval_rows=20,
        n_permutation_repeats=4,
        random_state=42,
    )
    assert res.section["permutation_importance"]["metric"] == "accuracy"
    assert res.section["shap_global"]["explainer_type"] == "KernelSHAP"


def test_m4_correlation_clusters_handles_constant_and_small_data() -> None:
    df = pd.DataFrame({"a": [1.0, 1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0, 4.0]})
    out = compute_correlation_clusters(df, ["a", "b"], threshold=0.80)
    assert out["clusters"] == []


# ---------------------------------------------------------------------------
# M5 — Local Investigator & Explanation Trust Indicator Tests
# ---------------------------------------------------------------------------


def test_m5_hand_calculated_agreement_and_lime_stability() -> None:
    shap_w = {"f1": 0.5, "f2": -0.4, "f3": 0.3, "f4": 0.1, "f5": -0.05}
    lime_w = {"f1": 0.4, "f2": 0.35, "f3": 0.25, "f4": -0.01, "f5": 0.2}
    # top-3 SHAP: f1(+), f2(-), f3(+); top-3 LIME: f1(+), f2(+), f3(+)
    # shared: f1, f2, f3 (3/3 = 1.0); sign agreed: f1, f3 (2/3)
    ag = compute_agreement_metrics(shap_w, lime_w, top_k=3)
    assert ag["feature_agreement"] == pytest.approx(1.0)
    assert ag["sign_agreement"] == pytest.approx(2.0 / 3.0)

    # Identical 5 seeds -> stability == 1.0
    stab = compute_lime_stability([lime_w] * 5, top_k=3)
    assert stab["stability_score"] == pytest.approx(1.0)
    assert stab["topk_jaccard_mean"] == pytest.approx(1.0)
    assert stab["sign_consistency"] == pytest.approx(1.0)


def test_m5_local_explanation_trust_indicator_and_ood_detection() -> None:
    ds = _make_synthetic_dataset(n=240, add_correlated=True, add_sensitive=True, add_nans=True)
    adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)
    cache = PredictionCache.build(adapter, ds)

    res = explain_row(
        adapter=adapter,
        dataset=ds,
        row_index=0,
        cache=cache,
        shap_max_background=40,
        lime_num_samples=300,
        lime_n_seeds=5,
        random_state=42,
    )
    sec = res.section
    assert sec["shap_waterfall"]["available"] is True
    assert sec["lime_explanation"]["available"] is True
    assert sec["lime_explanation"]["n_seeds_completed"] == 5

    trust = sec["trust_indicator"]
    assert trust["trust_level"] in ("high", "medium", "low")
    assert 0.0 <= trust["consistency_score"] <= 1.0
    # Epistemic honesty disclaimer must always be present
    assert trust["disclaimer"] == TRUST_INDICATOR_DISCLAIMER
    assert "NOT proof" in trust["disclaimer"]

    # Extreme OOD row must get high OOD percentile (>= 95)
    extreme_row = ds.X_test.iloc[[0]].copy()
    extreme_row["x0"] = 50.0
    extreme_row["x1"] = -50.0
    ood = compute_knn_ood_percentile(
        ds.X_train,
        extreme_row,
        ds.metadata.numeric_features,
        ds.metadata.categorical_features,
    )
    assert ood["ood_percentile"] >= 95.0
    assert ood["is_ood"] is True

    # Out-of-bounds row_index raises IndexError cleanly
    with pytest.raises(IndexError):
        explain_row(adapter, ds, row_index=len(ds.X_test) + 5)


# ---------------------------------------------------------------------------
# M6 — Bias & Fairness Tests
# ---------------------------------------------------------------------------


def test_m6_hand_calculated_fairness_and_small_n_suppression() -> None:
    # Group A (n=40): 20 pos (16 TP, 4 FN -> TPR=0.80), 20 neg (4 FP, 16 TN -> FPR=0.20), sel_rate=20/40=0.50
    # Group B (n=40): 20 pos (10 TP, 10 FN -> TPR=0.50), 20 neg (2 FP, 18 TN -> FPR=0.10), sel_rate=12/40=0.30
    # Group C (n=5): suppressed (< min_subgroup_size=30)
    y_true = np.array([1] * 20 + [0] * 20 + [1] * 20 + [0] * 20 + [1, 1, 0, 0, 0])
    y_pred = np.array(
        [1] * 16 + [0] * 4 + [1] * 4 + [0] * 16
        + [1] * 10 + [0] * 10 + [1] * 2 + [0] * 18
        + [1, 0, 1, 0, 0]
    )
    groups = ["A"] * 40 + ["B"] * 40 + ["C"] * 5

    df_test = pd.DataFrame({"x": np.arange(len(y_true), dtype=float), "grp": groups})
    df_train = df_test.copy()
    ds = LoadedDataset(
        X_train=df_train,
        X_test=df_test,
        y_train=pd.Series(y_true, name="y"),
        y_test=pd.Series(y_true, name="y"),
        metadata=_make_synthetic_dataset(n=100, add_sensitive=False).metadata.model_copy(
            update={"sensitive_features": ["grp"], "n_train": len(y_true), "n_test": len(y_true)}
        ),
    )
    cache = PredictionCache(
        y_train_true=y_true,
        y_test_true=y_true,
        y_train_pred=y_pred,
        y_test_pred=y_pred,
        y_train_proba=None,
        y_test_proba=None,
        decision_threshold=0.5,
    )

    res = analyze_fairness(ds, cache, min_subgroup_size=30, n_bootstrap=60, random_state=42)
    attr = res.section["attributes"]["grp"]
    assert attr["n_groups_unsuppressed"] == 2
    assert attr["n_groups_suppressed"] == 1

    # Verify hand-calculated disparities (excluding suppressed Group C)
    disp = attr["disparities"]
    assert disp["demographic_parity_difference"] == pytest.approx(0.20, abs=1e-9)
    assert disp["disparate_impact_ratio"] == pytest.approx(0.30 / 0.50, abs=1e-9)
    assert disp["tpr_difference"] == pytest.approx(0.30, abs=1e-9)
    assert disp["fpr_difference"] == pytest.approx(0.10, abs=1e-9)
    assert disp["equalized_odds_difference"] == pytest.approx(0.30, abs=1e-9)

    # Small-n suppression verified
    grp_c = next(g for g in attr["groups"] if g["group"] == "C")
    assert grp_c["suppressed"] is True
    assert grp_c["metrics"] is None
    assert grp_c["sample_size"] == 5
    assert any(f.id == "FAIR-001" for f in res.findings)

    # Bootstrap CIs present and no universal fairness score exists
    assert attr["disparity_bootstrap_ci"]["demographic_parity_difference"] is not None
    assert "assistive" in res.section["context_guide"]
    assert "punitive" in res.section["context_guide"]
    assert "fairness_score" not in res.section
    assert "overall_fairness_score" not in res.section


def test_m6_no_sensitive_features_and_missing_group_values() -> None:
    ds_bc = load_builtin_dataset("breast_cancer")
    adapter = DemoTrainer.train(ds_bc, model_type="logistic_regression", random_state=42)
    cache = PredictionCache.build(adapter, ds_bc)
    res = analyze_fairness(ds_bc, cache, n_bootstrap=50)
    assert res.section["status"] == "no_sensitive_features"
    assert res.findings == []


# ---------------------------------------------------------------------------
# M7 — Reliability Tests
# ---------------------------------------------------------------------------


def test_m7_hand_calculated_ece_brier_confidence_buckets_and_hc_errors() -> None:
    # 4 samples:
    # p=[0.90, 0.90, 0.10, 0.10], y=[1, 0, 0, 0]
    # Bin [0.9, 1.0]: n=2, mean_pred=0.90, frac_pos=0.50 -> gap=0.40
    # Bin [0.0, 0.1]: n=2, mean_pred=0.10, frac_pos=0.00 -> gap=0.10
    # ECE = 0.5 * 0.40 + 0.5 * 0.10 = 0.25, MCE = 0.40
    # Brier = ((0.9-1)^2 + (0.9-0)^2 + (0.1-0)^2 + (0.1-0)^2) / 4 = (0.01 + 0.81 + 0.01 + 0.01)/4 = 0.21
    y_true = np.array([1, 0, 0, 0])
    y_proba = np.array([0.90, 0.90, 0.10, 0.10])
    y_pred = (y_proba >= 0.5).astype(int)

    cal = compute_calibration_metrics(y_true, y_proba, n_bins=10)
    assert cal["ece"] == pytest.approx(0.25, abs=1e-9)
    assert cal["mce"] == pytest.approx(0.40, abs=1e-9)
    assert cal["brier_score"] == pytest.approx(0.21, abs=1e-9)

    buckets = compute_confidence_buckets(y_true, y_pred, y_proba)
    assert sum(b["count"] for b in buckets) == 4
    top_bucket = buckets[-1]  # [0.9, 1.0]
    assert top_bucket["count"] == 4
    assert top_bucket["accuracy"] == pytest.approx(0.75)

    hc = detect_high_confidence_errors(y_true, y_pred, y_proba, threshold=0.85)
    assert hc["count"] == 1
    assert hc["fp_count"] == 1
    assert hc["fn_count"] == 0
    assert hc["top_errors"][0]["row_index"] == 1


def test_m7_error_tree_discovers_planted_failing_cohort_and_handles_no_proba() -> None:
    rng = np.random.default_rng(7)
    n = 160
    x0 = rng.uniform(0.0, 10.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    X_test = pd.DataFrame({"x0": x0, "x1": x1})
    y_true = np.zeros(n, dtype=int)
    # Plant deterministic errors when x0 > 7.5
    y_pred = (x0 > 7.5).astype(int)

    et = build_error_tree(X_test, y_true, y_pred, ["x0", "x1"], [], random_state=42)
    assert et["available"] is True
    assert len(et["failing_cohorts"]) >= 1
    top = et["failing_cohorts"][0]
    assert top["error_rate"] >= 0.80
    assert top["error_lift"] >= 2.0

    # Full M7 with RidgeClassifier (no predict_proba)
    ds = _make_synthetic_dataset(n=160, add_correlated=False, add_sensitive=False)
    ridge = RidgeClassifier(random_state=42).fit(ds.X_train, ds.y_train)
    adapter = ModelAdapter(ridge, feature_names=ds.metadata.feature_names)
    cache = PredictionCache.build(adapter, ds)
    rel = analyze_reliability(adapter, ds, cache, random_state=42)
    assert rel.section["calibration"]["available"] is False
    assert rel.section["high_confidence_errors"]["available"] is False
    assert len(rel.section["noise_robustness"]["levels"]) == 4


def test_m4_shap_timeout_fallback_and_m6_nan_group_and_m7_zero_errors() -> None:
    clear_shap_cache()
    # 1. Force KernelSHAP timeout/fallback on a slow custom wrapper
    ds = _make_synthetic_dataset(n=120, add_correlated=False, add_sensitive=True, add_nans=True)
    lr_adapter = DemoTrainer.train(ds, model_type="logistic_regression", random_state=42)

    orig_predict = lr_adapter.predict_proba_pos

    def _slow_predict(X: pd.DataFrame) -> np.ndarray | None:
        import time

        time.sleep(0.05)
        return orig_predict(X)

    lr_adapter.predict_proba_pos = _slow_predict  # type: ignore[method-assign]
    res = analyze_feature_importance(
        adapter=lr_adapter,
        dataset=ds,
        shap_max_background=20,
        shap_max_eval_rows=20,
        n_permutation_repeats=3,
        shap_timeout_sec=0.01,
        random_state=42,
    )
    assert res.section["shap_global"]["fallback_used"] is True
    assert any(f.id == "XAI-003" for f in res.findings)

    # 2. M6 maps NaN in sensitive attribute to explicit "(Missing)" group cleanly
    rf_adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)
    cache = PredictionCache.build(rf_adapter, ds)
    X_test_nan = ds.X_test.copy()
    X_test_nan.loc[X_test_nan.index[:3], "group"] = np.nan
    ds_nan = LoadedDataset(
        X_train=ds.X_train,
        X_test=X_test_nan,
        y_train=ds.y_train,
        y_test=ds.y_test,
        metadata=ds.metadata,
    )
    fair_res = analyze_fairness(ds_nan, cache, min_subgroup_size=5, n_bootstrap=30, random_state=42)
    group_names = [g["group"] for g in fair_res.section["attributes"]["group"]["groups"]]
    assert "(Missing)" in group_names

    # 3. M7 handles zero-error perfect predictions cleanly
    perfect_et = build_error_tree(
        ds.X_test,
        cache.y_test_true,
        cache.y_test_true,
        ds.metadata.numeric_features,
        ds.metadata.categorical_features,
    )
    assert perfect_et["available"] is False
    assert perfect_et["n_errors"] == 0


def test_m4_shap_cache_isolates_distinct_models_and_skips_timed_out_results() -> None:
    """Regression: distinct fitted models with identical class/params must not collide,
    and partial timed-out KernelSHAP runs must not poison subsequent full calls."""
    clear_shap_cache()
    ds = _make_synthetic_dataset(n=160, add_correlated=False, add_sensitive=False)

    m_pos = LogisticRegression(max_iter=500, random_state=42).fit(ds.X_train, ds.y_train)
    m_neg = LogisticRegression(max_iter=500, random_state=42).fit(ds.X_train, 1 - ds.y_train)
    a_pos = ModelAdapter(m_pos, feature_names=ds.metadata.feature_names)
    a_neg = ModelAdapter(m_neg, feature_names=ds.metadata.feature_names)

    idx = np.array([0, 1, 2], dtype=int)
    s_pos = compute_shap_for_rows(a_pos, ds, idx, max_background=20, random_state=42)
    s_neg = compute_shap_for_rows(a_neg, ds, idx, max_background=20, random_state=42)
    assert not np.allclose(s_pos.shap_values, s_neg.shap_values)
    assert s_pos.base_value + s_neg.base_value == pytest.approx(1.0, abs=1e-2)

    # Timed-out partial call must not poison a subsequent call with normal timeout
    clear_shap_cache()
    orig_fn = a_pos.predict_proba_pos

    def _slow_fn(X: pd.DataFrame) -> np.ndarray | None:
        import time

        time.sleep(0.03)
        return orig_fn(X)

    a_pos.predict_proba_pos = _slow_fn  # type: ignore[method-assign]
    s_partial = compute_shap_for_rows(
        a_pos, ds, np.arange(8, dtype=int), max_background=15, random_state=42, timeout_sec=0.5
    )
    assert s_partial.timed_out is True
    assert s_partial.n_eval_rows < 8

    a_pos.predict_proba_pos = orig_fn  # type: ignore[method-assign]
    s_full = compute_shap_for_rows(
        a_pos, ds, np.arange(8, dtype=int), max_background=15, random_state=42, timeout_sec=15.0
    )
    assert s_full.timed_out is False
    assert s_full.n_eval_rows == 8

    # Custom FunctionTransformer + RF pipeline safely falls back from TreeSHAP to KernelSHAP
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("add_sq", FunctionTransformer(lambda X: np.hstack([X, X[:, :1] ** 2]))),
            ("rf", RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=1)),
        ]
    )
    pipe.fit(ds.X_train, ds.y_train)
    pipe_adapter = ModelAdapter(pipe, feature_names=ds.metadata.feature_names)
    s_pipe = compute_shap_for_rows(pipe_adapter, ds, np.arange(4, dtype=int), max_background=20)
    assert s_pipe.explainer_type == "KernelSHAP"
    assert s_pipe.fallback_used is True
    assert s_pipe.additivity_max_error is not None
    assert s_pipe.additivity_max_error < 1e-4


def test_m5_strict_json_on_int_bool_and_categorical_ood_order_invariance() -> None:
    """Regression: explain_row must emit strict JSON (no np.int64/np.bool_/NaN/Inf),
    and k-NN OOD distance must be invariant to alphabetical category label ordering."""
    rng = np.random.default_rng(7)
    n = 140
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 70, size=n),
            "score": rng.normal(0.0, 1.0, size=n),
            "flag": rng.choice([True, False], size=n),
        }
    )
    df["target"] = ((df["age"] > 45).astype(int) ^ (df["score"] > 0.5).astype(int))
    df_tr, df_te = train_test_split(df, test_size=0.25, random_state=42, stratify=df["target"])
    ds_int = validate_binary_dataset(df_tr, df_te, "target", "int_ds", "Int DS", 1)
    rf = DemoTrainer.train(ds_int, model_type="random_forest", random_state=42)
    res = explain_row(rf, ds_int, row_index=0, lime_num_samples=200, lime_n_seeds=2)
    # Strict JSON serialization (allow_nan=False) must succeed without TypeError or ValueError
    encoded = json.dumps(res.section, allow_nan=False)
    assert '"age"' in encoded

    # Categorical k-NN OOD must treat equally rare categories identically regardless of alphabetical rank
    cats = ["cat_00"] * 250 + [f"cat_{i:02d}" for i in range(1, 26) for _ in range(2)]
    df_ood = pd.DataFrame({"num": rng.normal(0.0, 1.0, size=len(cats)), "cat": cats})
    row_a = pd.DataFrame({"num": [0.0], "cat": ["cat_01"]})
    row_z = pd.DataFrame({"num": [0.0], "cat": ["cat_25"]})
    ood_a = compute_knn_ood_percentile(df_ood, row_a, ["num"], ["cat"], random_state=42)
    ood_z = compute_knn_ood_percentile(df_ood, row_z, ["num"], ["cat"], random_state=42)
    assert ood_a["row_mean_distance"] == pytest.approx(ood_z["row_mean_distance"], abs=0.25)
    assert abs(ood_a["ood_percentile"] - ood_z["ood_percentile"]) < 5.0


def test_m6_single_class_subgroup_strict_json() -> None:
    """Regression: M6 handles an unsuppressed subgroup with only one target class cleanly in JSON."""
    y_t = np.array([0] * 35 + [1] * 20 + [0] * 20)
    y_p = np.array([0] * 30 + [1] * 5 + [1] * 15 + [0] * 5 + [1] * 3 + [0] * 17)
    grps = ["AllNeg"] * 35 + ["Mixed"] * 40
    df_sc = pd.DataFrame({"x": np.arange(len(y_t), dtype=float), "g": grps})
    ds_sc = LoadedDataset(
        X_train=df_sc,
        X_test=df_sc,
        y_train=pd.Series(y_t, name="y"),
        y_test=pd.Series(y_t, name="y"),
        metadata=_make_synthetic_dataset(n=100, add_sensitive=False).metadata.model_copy(
            update={"sensitive_features": ["g"], "n_train": len(y_t), "n_test": len(y_t)}
        ),
    )
    cache = PredictionCache(y_t, y_t, y_p, y_p, None, None, 0.5)
    res = analyze_fairness(ds_sc, cache, min_subgroup_size=30, n_bootstrap=40, random_state=42)
    json.dumps(res.section, allow_nan=False)
    attr = res.section["attributes"]["g"]
    all_neg = next(g for g in attr["groups"] if g["group"] == "AllNeg")
    assert all_neg["metrics"]["true_positive_rate"] is None
    assert attr["disparities"]["tpr_difference"] is None
    assert attr["disparities"]["fpr_difference"] is not None


