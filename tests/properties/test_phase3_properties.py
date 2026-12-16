"""Phase 3 mathematical property tests (SHAP additivity, noise ≈ 0, row-order invariance)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from autopsy_core.adapters import DemoTrainer
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets import load_builtin_dataset, validate_binary_dataset
from autopsy_core.modules.fairness import analyze_fairness
from autopsy_core.modules.feature_importance import (
    analyze_feature_importance,
    clear_shap_cache,
    compute_shap_for_rows,
)
from autopsy_core.modules.local_investigator import explain_row
from autopsy_core.modules.reliability import compute_calibration_metrics


@pytest.mark.parametrize(
    "model_type,expected_explainer",
    [
        ("random_forest", "TreeSHAP"),
        ("hist_gradient_boosting", "TreeSHAP"),
        ("logistic_regression", "KernelSHAP"),
        ("mlp_classifier", "KernelSHAP"),
    ],
)
def test_shap_additivity_property_across_model_families(
    model_type: str, expected_explainer: str
) -> None:
    """SHAP local-accuracy property: base_value + sum(shap_values) == model_output."""
    clear_shap_cache()
    ds = load_builtin_dataset("breast_cancer", random_state=42)
    adapter = DemoTrainer.train(ds, model_type=model_type, random_state=42)

    eval_idx = np.arange(12, dtype=int)
    res = compute_shap_for_rows(
        adapter=adapter,
        dataset=ds,
        eval_indices=eval_idx,
        max_background=40,
        random_state=42,
    )
    assert res.explainer_type == expected_explainer
    assert res.n_eval_rows == 12
    assert res.additivity_max_error is not None
    # Exact local accuracy within tight numerical tolerance
    assert res.additivity_max_error < 1e-4


def test_shap_additivity_preserved_with_onehot_categorical_aggregation() -> None:
    """Summing one-hot TreeSHAP columns back to raw features must preserve exact additivity."""
    clear_shap_cache()
    rng = np.random.default_rng(99)
    n = 240
    df = pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, size=n),
            "num_b": rng.normal(0.0, 1.0, size=n),
            "cat_color": rng.choice(["red", "green", "blue"], size=n),
        }
    )
    y = ((df["num_a"] + (df["cat_color"] == "red").astype(float) * 1.2) > 0.3).astype(int)
    df["target"] = y

    df_tr, df_te = train_test_split(df, test_size=0.25, random_state=42, stratify=df["target"])
    ds = validate_binary_dataset(
        df_train=df_tr,
        df_test=df_te,
        target_col="target",
        dataset_id="mixed_cat_shap",
        display_name="Mixed Cat SHAP",
        positive_label=1,
        sensitive_features=[],
    )
    adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)
    res = compute_shap_for_rows(
        adapter=adapter,
        dataset=ds,
        eval_indices=np.arange(15, dtype=int),
        max_background=50,
        random_state=42,
    )
    assert res.explainer_type == "TreeSHAP"
    assert res.shap_values.shape == (15, 3)  # Aggregated back to 3 original features
    assert res.additivity_max_error is not None
    assert res.additivity_max_error < 1e-4


def test_pure_noise_feature_importance_near_zero() -> None:
    """A pure random noise feature should have much lower importance than strong signal features."""
    rng = np.random.default_rng(42)
    n = 500
    sig1 = rng.normal(0.0, 1.0, size=n)
    sig2 = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    y = ((2.5 * sig1 - 2.0 * sig2) > 0.0).astype(int)
    df = pd.DataFrame({"sig1": sig1, "sig2": sig2, "pure_noise": noise, "target": y})

    df_tr, df_te = train_test_split(df, test_size=0.30, random_state=42, stratify=df["target"])
    ds = validate_binary_dataset(
        df_train=df_tr,
        df_test=df_te,
        target_col="target",
        dataset_id="noise_prop",
        display_name="Noise Property",
        positive_label=1,
        sensitive_features=[],
    )
    adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)
    res = analyze_feature_importance(
        adapter=adapter,
        dataset=ds,
        shap_max_background=60,
        shap_max_eval_rows=80,
        n_permutation_repeats=8,
        random_state=42,
    )
    perm_map = {r["feature"]: r["importance_mean"] for r in res.section["permutation_importance"]["features"]}
    shap_map = {r["feature"]: r["mean_abs_shap"] for r in res.section["shap_global"]["features"]}

    assert abs(perm_map["pure_noise"]) < 0.03
    assert perm_map["sig1"] > perm_map["pure_noise"] * 3.0 + 0.05
    assert shap_map["pure_noise"] < shap_map["sig1"] * 0.25


def test_fairness_and_calibration_row_order_invariance() -> None:
    """Permuting test row order must not change fairness disparities or calibration metrics."""
    rng = np.random.default_rng(55)
    n = 300
    df = pd.DataFrame(
        {
            "x0": rng.normal(0.0, 1.0, size=n),
            "x1": rng.normal(0.0, 1.0, size=n),
            "grp": rng.choice(["G1", "G2"], size=n),
        }
    )
    df["target"] = ((1.2 * df["x0"] - 0.7 * df["x1"]) > 0.0).astype(int)
    df_tr, df_te = train_test_split(df, test_size=0.35, random_state=42, stratify=df["target"])
    ds = validate_binary_dataset(
        df_train=df_tr,
        df_test=df_te,
        target_col="target",
        dataset_id="order_inv",
        display_name="Order Inv",
        positive_label=1,
        sensitive_features=["grp"],
    )
    adapter = DemoTrainer.train(ds, model_type="logistic_regression", random_state=42)
    cache1 = PredictionCache.build(adapter, ds)

    perm = rng.permutation(len(ds.X_test))
    ds_perm = ds.__class__(
        X_train=ds.X_train,
        X_test=ds.X_test.iloc[perm].reset_index(drop=True),
        y_train=ds.y_train,
        y_test=ds.y_test.iloc[perm].reset_index(drop=True),
        metadata=ds.metadata,
    )
    cache2 = PredictionCache.build(adapter, ds_perm)

    f1 = analyze_fairness(ds, cache1, min_subgroup_size=20, n_bootstrap=30, random_state=42)
    f2 = analyze_fairness(ds_perm, cache2, min_subgroup_size=20, n_bootstrap=30, random_state=42)
    for key in ("demographic_parity_difference", "disparate_impact_ratio", "equalized_odds_difference"):
        assert f1.section["attributes"]["grp"]["disparities"][key] == pytest.approx(
            f2.section["attributes"]["grp"]["disparities"][key], abs=1e-12
        )

    assert cache1.y_test_proba is not None and cache2.y_test_proba is not None
    c1 = compute_calibration_metrics(cache1.y_test_true, cache1.y_test_proba, n_bins=10)
    c2 = compute_calibration_metrics(cache2.y_test_true, cache2.y_test_proba, n_bins=10)
    assert c1["ece"] == pytest.approx(c2["ece"], abs=1e-12)
    assert c1["brier_score"] == pytest.approx(c2["brier_score"], abs=1e-12)


def test_trust_indicator_ood_row_scores_lower_than_in_distribution_row() -> None:
    """Synthetic ground-truth property: an extreme OOD row should score lower trust than a clean row."""
    rng = np.random.default_rng(11)
    n = 260
    x0 = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y = ((2.0 * x0 - 1.8 * x1 + 0.3 * x2) > 0.0).astype(int)
    df = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, "target": y})
    df_tr, df_te = train_test_split(df, test_size=0.25, random_state=42, stratify=df["target"])
    ds = validate_binary_dataset(
        df_train=df_tr,
        df_test=df_te,
        target_col="target",
        dataset_id="trust_ood",
        display_name="Trust OOD",
        positive_label=1,
        sensitive_features=[],
    )
    adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)

    # Inject a clean row at index 0 and an extreme OOD row at index 1
    X_test_mod = ds.X_test.copy()
    X_test_mod.iloc[0] = [0.2, -0.2, 0.1]
    X_test_mod.iloc[1] = [25.0, -25.0, 30.0]
    ds_mod = ds.__class__(
        X_train=ds.X_train,
        X_test=X_test_mod,
        y_train=ds.y_train,
        y_test=ds.y_test,
        metadata=ds.metadata,
    )
    cache = PredictionCache.build(adapter, ds_mod)

    clean_res = explain_row(adapter, ds_mod, row_index=0, cache=cache, lime_num_samples=300, lime_n_seeds=5)
    ood_res = explain_row(adapter, ds_mod, row_index=1, cache=cache, lime_num_samples=300, lime_n_seeds=5)

    assert ood_res.section["trust_indicator"]["ood"]["is_ood"] is True
    assert ood_res.section["trust_indicator"]["trust_level"] == "low"
    assert (
        ood_res.section["trust_indicator"]["consistency_score"]
        < clean_res.section["trust_indicator"]["consistency_score"]
    )
