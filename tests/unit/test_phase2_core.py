"""Phase 2 mathematical unit tests and edge-case tests for M1, M2, and M3."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.tree import DecisionTreeClassifier

from autopsy_core.adapters import DemoTrainer, ModelAdapter
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets import load_builtin_dataset, validate_binary_dataset
from autopsy_core.modules import (
    analyze_performance,
    benjamini_hochberg,
    compute_binary_metrics,
    compute_categorical_psi,
    compute_numeric_psi,
    inspect_dataset,
    inspect_model,
)
from autopsy_core.pipeline import run_autopsy
from autopsy_core.schemas import RunConfig

# ---------------------------------------------------------------------------
# M1: Dataset Inspector — Mathematical Unit Tests
# ---------------------------------------------------------------------------


def test_benjamini_hochberg_hand_calculated() -> None:
    # Hand-calculated example: p = [0.01, 0.04, 0.03, 0.20]
    # Sorted: p(1)=0.01 -> 0.01*4/1=0.04
    #         p(2)=0.03 -> 0.03*4/2=0.06
    #         p(3)=0.04 -> 0.04*4/3=0.053333... -> step-up min pulls p(2) down to 0.053333...
    #         p(4)=0.20 -> 0.20*4/4=0.20
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.20])
    assert q[0] == pytest.approx(0.04, abs=1e-12)
    assert q[1] == pytest.approx(0.04 * 4 / 3, abs=1e-12)
    assert q[2] == pytest.approx(0.04 * 4 / 3, abs=1e-12)
    assert q[3] == pytest.approx(0.20, abs=1e-12)


def test_benjamini_hochberg_handles_empty_and_none() -> None:
    assert benjamini_hochberg([]) == []
    q = benjamini_hochberg([None, 0.02, float("nan"), 0.04])
    assert q[0] is None
    assert q[2] is None
    assert q[1] == pytest.approx(0.04, abs=1e-12)
    assert q[3] == pytest.approx(0.04, abs=1e-12)


def test_psi_zero_on_identical_and_matches_hand_calculation() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=500)
    assert compute_numeric_psi(x, x) == 0.0

    cats = ["A"] * 50 + ["B"] * 30 + ["C"] * 20
    assert compute_categorical_psi(cats, cats) == 0.0

    # Hand-calculated 2-category PSI: p=[0.5, 0.5], q=[0.8, 0.2]
    # PSI = (0.8 - 0.5)*ln(0.8/0.5) + (0.2 - 0.5)*ln(0.2/0.5) = 0.3 * ln(4)
    expected = 0.3 * math.log(4.0)
    tr_cat = ["A"] * 50 + ["B"] * 50
    te_cat = ["A"] * 80 + ["B"] * 20
    assert compute_categorical_psi(tr_cat, te_cat) == pytest.approx(expected, abs=1e-12)


def test_m1_detects_missingness_target_association_duplicates_drift_and_leakage() -> None:
    rng = np.random.default_rng(42)
    n_train = 400
    n_test = 200

    y_train = rng.integers(0, 2, size=n_train)
    y_test = rng.integers(0, 2, size=n_test)

    # Feature with strong missingness-target association (missing mostly when y==1)
    miss_feat_tr = rng.normal(size=n_train)
    miss_mask = (y_train == 1) & (rng.random(n_train) < 0.7)
    miss_feat_tr[miss_mask] = np.nan
    miss_feat_te = rng.normal(size=n_test)

    # Shifted numeric feature (drift)
    drift_tr = rng.normal(loc=0.0, scale=1.0, size=n_train)
    drift_te = rng.normal(loc=2.5, scale=1.0, size=n_test)

    # Planted numeric target leak
    leak_num_tr = y_train + rng.normal(scale=0.05, size=n_train)
    leak_num_te = y_test + rng.normal(scale=0.05, size=n_test)

    # Planted categorical target leak
    leak_cat_tr = np.where(y_train == 1, "post_default_yes", "post_default_no")
    leak_cat_te = np.where(y_test == 1, "post_default_yes", "post_default_no")

    # High-cardinality random ID column (should be flagged as ID-like, NOT target leakage)
    id_tr = [f"user_{i:05d}" for i in range(n_train)]
    id_te = [f"user_{i:05d}" for i in range(n_train, n_train + n_test)]

    df_train = pd.DataFrame(
        {
            "miss_feat": miss_feat_tr,
            "drift_feat": drift_tr,
            "leak_num": leak_num_tr,
            "leak_cat": leak_cat_tr,
            "const_col": np.ones(n_train),
            "user_id": id_tr,
            "target": y_train,
        }
    )
    df_test = pd.DataFrame(
        {
            "miss_feat": miss_feat_te,
            "drift_feat": drift_te,
            "leak_num": leak_num_te,
            "leak_cat": leak_cat_te,
            "const_col": np.ones(n_test),
            "user_id": id_te,
            "target": y_test,
        }
    )

    # Inject 10 exact train->test overlapping rows (including rows that may have NaNs)
    df_test.iloc[:10] = df_train.iloc[:10].to_numpy()

    ds = validate_binary_dataset(df_train, df_test, target_col="target", dataset_id="planted_m1")
    res = inspect_dataset(ds, random_state=42)

    finding_ids = {f.id for f in res.findings}
    assert "DATA-001" in finding_ids  # high missingness
    assert "DATA-002" in finding_ids  # missingness-target association
    assert "DATA-003" in finding_ids  # train-test overlap
    assert "DATA-004" in finding_ids  # constant + ID-like columns
    assert "DATA-006" in finding_ids  # distribution drift
    assert "DATA-007" in finding_ids  # leakage suspicion

    assert res.section["duplicates"]["n_train_test_overlap"] == 10

    drift_map = {r["feature"]: r for r in res.section["drift"]}
    assert drift_map["drift_feat"]["drift_flag"] is True
    assert drift_map["drift_feat"]["psi"] > 0.25

    leak_map = {r["feature"]: r for r in res.section["leakage_scan"]}
    assert leak_map["leak_num"]["flagged"] is True
    assert leak_map["leak_cat"]["flagged"] is True
    # High-cardinality random ID column must NOT trigger false target leakage
    assert leak_map["user_id"]["flagged"] is False
    assert leak_map["user_id"]["univariate_auc"] < 0.70


# ---------------------------------------------------------------------------
# M2: Model Inspector — Unit Tests
# ---------------------------------------------------------------------------


def test_m2_baselines_and_trivial_model_detection() -> None:
    ds = load_builtin_dataset("synthetic_clean", test_size=0.25, random_state=42)
    dummy = DummyClassifier(strategy="most_frequent").fit(ds.X_train, ds.y_train)
    adapter = ModelAdapter(dummy, feature_names=ds.metadata.feature_names, model_name="TrivialDummy")
    cache = PredictionCache.build(adapter, ds, decision_threshold=0.5)

    res = inspect_model(adapter, ds, cache, random_state=42)
    finding_ids = {f.id for f in res.findings}

    assert "MODEL-001" in finding_ids  # does not beat majority baseline
    assert "MODEL-004" in finding_ids  # unwrapped estimator (not a Pipeline)
    assert res.section["pipeline_inspection"]["is_pipeline"] is False

    # Deltas vs majority should be ~0 for accuracy
    delta_acc = res.section["baselines"]["majority_class"]["deltas_model_minus_baseline"]["accuracy"]
    assert delta_acc == pytest.approx(0.0, abs=1e-12)
    # Logistic baseline should clearly beat trivial dummy
    delta_lr = res.section["baselines"]["logistic_regression"]["deltas_model_minus_baseline"]["roc_auc"]
    assert delta_lr is not None and delta_lr < -0.2


def test_m2_handles_model_without_predict_proba() -> None:
    ds = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)
    clf = RidgeClassifier(random_state=42).fit(ds.X_train, ds.y_train)
    adapter = ModelAdapter(clf, feature_names=ds.metadata.feature_names)
    cache = PredictionCache.build(adapter, ds)

    res = inspect_model(adapter, ds, cache, random_state=42)
    finding_ids = {f.id for f in res.findings}
    assert "MODEL-003" in finding_ids
    assert res.section["evaluated_model_metrics"]["roc_auc"] is None
    assert res.section["baselines"]["logistic_regression"]["metrics"]["roc_auc"] > 0.9


# ---------------------------------------------------------------------------
# M3: Performance Analyzer — Hand-Calculated & Edge-Case Tests
# ---------------------------------------------------------------------------


def test_m3_hand_calculated_metrics() -> None:
    # 10 rows: TP=4, FP=1, FN=2, TN=3
    y_true = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 1, 0, 0, 1, 0, 0, 0])
    y_proba = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.8, 0.2, 0.1, 0.1])

    m = compute_binary_metrics(y_true, y_pred, y_proba)
    assert m["confusion_matrix"] == {"tn": 3, "fp": 1, "fn": 2, "tp": 4}
    assert m["accuracy"] == pytest.approx(7 / 10, abs=1e-12)
    assert m["precision"] == pytest.approx(4 / 5, abs=1e-12)
    assert m["recall"] == pytest.approx(4 / 6, abs=1e-12)
    assert m["f1"] == pytest.approx(8 / 11, abs=1e-12)
    assert m["specificity"] == pytest.approx(3 / 4, abs=1e-12)
    assert m["fpr"] == pytest.approx(1 / 4, abs=1e-12)
    assert m["fnr"] == pytest.approx(2 / 6, abs=1e-12)
    expected_brier = float(np.mean((y_proba - y_true) ** 2))
    assert m["brier_score"] == pytest.approx(expected_brier, abs=1e-12)


def test_m3_bootstrap_determinism_and_threshold_sweep_monotonicity() -> None:
    ds = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)
    adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)
    cache = PredictionCache.build(adapter, ds, decision_threshold=0.5)

    r1 = analyze_performance(cache, n_bootstrap=100, random_state=42)
    r2 = analyze_performance(cache, n_bootstrap=100, random_state=42)

    assert r1.section["test_confidence_intervals"] == r2.section["test_confidence_intervals"]

    for metric_name, ci in r1.section["test_confidence_intervals"].items():
        assert ci["ci_low"] is not None and ci["ci_high"] is not None, metric_name
        assert ci["ci_low"] <= ci["ci_high"], metric_name

    sweep = r1.section["threshold_sweep"]
    assert sweep is not None
    recalls = [pt["recall"] for pt in sweep["points"]]
    pos_rates = [pt["positive_prediction_rate"] for pt in sweep["points"]]
    # As decision threshold increases, recall and positive prediction rate must be non-increasing
    assert all(recalls[i] >= recalls[i + 1] - 1e-12 for i in range(len(recalls) - 1))
    assert all(pos_rates[i] >= pos_rates[i + 1] - 1e-12 for i in range(len(pos_rates) - 1))


def test_m3_detects_overfitting() -> None:
    rng = np.random.default_rng(123)
    X_tr = pd.DataFrame(rng.normal(size=(300, 20)), columns=[f"f{i}" for i in range(20)])
    y_tr = pd.Series(rng.integers(0, 2, size=300), name="y")
    X_te = pd.DataFrame(rng.normal(size=(150, 20)), columns=[f"f{i}" for i in range(20)])
    y_te = pd.Series(rng.integers(0, 2, size=150), name="y")

    ds = validate_binary_dataset(
        pd.concat([X_tr, y_tr], axis=1),
        pd.concat([X_te, y_te], axis=1),
        target_col="y",
        dataset_id="pure_noise_overfit",
    )
    # Unregularized tree memorizes pure noise on train (AUC ~1.0) and gets ~0.5 on test
    tree = DecisionTreeClassifier(max_depth=None, random_state=42).fit(ds.X_train, ds.y_train)
    adapter = ModelAdapter(tree, feature_names=ds.metadata.feature_names)
    cache = PredictionCache.build(adapter, ds)

    res = analyze_performance(cache, n_bootstrap=100, random_state=42)
    finding_ids = {f.id for f in res.findings}
    assert "PERF-003" in finding_ids
    assert res.section["fit_diagnosis"] == "severe_overfitting"


def test_edge_cases_single_class_test_small_n_and_constant_predictor() -> None:
    rng = np.random.default_rng(99)
    df_tr = pd.DataFrame(
        {
            "x1": rng.normal(size=40),
            "const_f": np.full(40, 7.0),
            "y": [0] * 20 + [1] * 20,
        }
    )
    # Single-class test set (all 0s), small n=10, plus NaN in feature
    df_te = pd.DataFrame(
        {
            "x1": [np.nan, 0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9],
            "const_f": np.full(10, 7.0),
            "y": [0] * 10,
        }
    )
    ds = validate_binary_dataset(df_tr, df_te, target_col="y", dataset_id="single_class_test")
    # Use DemoTrainer so NaN in X_test is imputed cleanly
    adapter = DemoTrainer.train(ds, model_type="logistic_regression", random_state=42)

    res = run_autopsy(
        config=RunConfig(dataset_id="single_class_test", n_bootstrap=60, random_state=42),
        dataset=ds,
        adapter=adapter,
        run_id="edge01",
    )
    finding_ids = {f.id for f in res.findings}
    assert "PERF-001" in finding_ids
    assert res.sections["performance"]["test_metrics"]["roc_auc"] is None
    assert res.sections["performance"]["test_metrics"]["pr_auc"] is None
    assert res.sections["performance"]["bootstrap_note"] is not None


def test_m3_constant_predictor_underfitting_and_small_sample_findings() -> None:
    rng = np.random.default_rng(7)
    df_tr = pd.DataFrame({"x1": rng.normal(size=80), "y": [0] * 40 + [1] * 40})
    df_te = pd.DataFrame({"x1": rng.normal(size=20), "y": [0] * 10 + [1] * 10})
    ds = validate_binary_dataset(df_tr, df_te, target_col="y", dataset_id="small_const")

    dummy = DummyClassifier(strategy="most_frequent").fit(ds.X_train, ds.y_train)
    adapter = ModelAdapter(dummy, feature_names=["x1"], model_name="ConstantDummy")
    cache = PredictionCache.build(adapter, ds, decision_threshold=0.5)

    res = analyze_performance(cache, n_bootstrap=60, random_state=42)
    finding_ids = {f.id for f in res.findings}
    assert "PERF-002" in finding_ids  # small test sample size (n=20)
    assert "PERF-004" in finding_ids  # severe underfitting (AUC=0.5 on train & test)
    assert "PERF-005" in finding_ids  # constant predictor on 2-class test set


def test_m1_categorical_unseen_categories_and_drift() -> None:
    rng = np.random.default_rng(11)
    df_tr = pd.DataFrame(
        {
            "city": rng.choice(["NYC", "LA", "CHI"], size=200, p=[0.7, 0.2, 0.1]),
            "y": rng.integers(0, 2, size=200),
        }
    )
    df_te = pd.DataFrame(
        {
            "city": rng.choice(["NYC", "LA", "BRAND_NEW_CITY"], size=120, p=[0.1, 0.2, 0.7]),
            "y": rng.integers(0, 2, size=120),
        }
    )
    ds = validate_binary_dataset(df_tr, df_te, target_col="y", dataset_id="cat_drift")
    res = inspect_dataset(ds, random_state=42)

    col_profile = res.section["columns"][0]
    assert col_profile["unseen_test_categories"] == ["BRAND_NEW_CITY"]
    assert col_profile["n_unseen_test_categories"] == 1

    drift_row = res.section["drift"][0]
    assert drift_row["test"] == "chi2_contingency"
    assert drift_row["drift_flag"] is True
    assert drift_row["psi"] is not None and drift_row["psi"] > 0.25

