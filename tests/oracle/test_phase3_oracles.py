"""Phase 3 oracle tests: verify M4, M6, and M7 against trusted reference libraries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from autopsy_core.adapters import DemoTrainer
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets import LoadedDataset, load_builtin_dataset, validate_binary_dataset
from autopsy_core.modules.fairness import analyze_fairness
from autopsy_core.modules.reliability import compute_calibration_metrics


def test_m6_fairness_matches_fairlearn_oracle() -> None:
    rng = np.random.default_rng(123)
    n = 400
    groups = rng.choice(["North", "South", "East"], size=n, p=[0.4, 0.35, 0.25])
    x0 = rng.normal(0.0, 1.0, size=n) + np.where(groups == "North", 0.6, -0.3)
    x1 = rng.normal(0.0, 1.0, size=n)
    y = ((1.5 * x0 - 0.8 * x1 + rng.normal(0.0, 0.7, size=n)) > 0.0).astype(int)
    df = pd.DataFrame({"x0": x0, "x1": x1, "region": groups, "target": y})

    df_tr, df_te = train_test_split(df, test_size=0.35, random_state=42, stratify=df["target"])
    ds = validate_binary_dataset(
        df_train=df_tr,
        df_test=df_te,
        target_col="target",
        dataset_id="fair_oracle",
        display_name="Fairness Oracle",
        positive_label=1,
        sensitive_features=["region"],
    )
    adapter = DemoTrainer.train(ds, model_type="logistic_regression", random_state=42)
    cache = PredictionCache.build(adapter, ds)

    # Set min_subgroup_size=10 so all 3 groups are unsuppressed and directly comparable to Fairlearn
    res = analyze_fairness(ds, cache, min_subgroup_size=10, n_bootstrap=50, random_state=42)
    attr = res.section["attributes"]["region"]
    assert attr["n_groups_suppressed"] == 0

    sf = ds.X_test["region"].astype(str).to_numpy()
    yt = cache.y_test_true
    yp = cache.y_test_pred

    # Oracle Fairlearn calls
    oracle_dp = float(demographic_parity_difference(yt, yp, sensitive_features=sf))
    oracle_di = float(demographic_parity_ratio(yt, yp, sensitive_features=sf))
    oracle_eo = float(equalized_odds_difference(yt, yp, sensitive_features=sf))
    oracle_mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
        },
        y_true=yt,
        y_pred=yp,
        sensitive_features=sf,
    )

    disp = attr["disparities"]
    assert disp["demographic_parity_difference"] == pytest.approx(oracle_dp, abs=1e-6)
    assert disp["disparate_impact_ratio"] == pytest.approx(oracle_di, abs=1e-6)
    assert disp["equalized_odds_difference"] == pytest.approx(oracle_eo, abs=1e-6)

    for grp_rec in attr["groups"]:
        g = grp_rec["group"]
        assert grp_rec["metrics"]["selection_rate"] == pytest.approx(
            float(oracle_mf.by_group.loc[g, "selection_rate"]), abs=1e-6
        )
        assert grp_rec["metrics"]["true_positive_rate"] == pytest.approx(
            float(oracle_mf.by_group.loc[g, "tpr"]), abs=1e-6
        )
        assert grp_rec["metrics"]["false_positive_rate"] == pytest.approx(
            float(oracle_mf.by_group.loc[g, "fpr"]), abs=1e-6
        )


def test_m7_calibration_matches_sklearn_oracle() -> None:
    ds: LoadedDataset = load_builtin_dataset("breast_cancer", random_state=42)
    adapter = DemoTrainer.train(ds, model_type="random_forest", random_state=42)
    cache = PredictionCache.build(adapter, ds)
    assert cache.y_test_proba is not None

    n_bins = 10
    cal = compute_calibration_metrics(cache.y_test_true, cache.y_test_proba, n_bins=n_bins)

    oracle_frac_pos, oracle_mean_pred = calibration_curve(
        cache.y_test_true, cache.y_test_proba, n_bins=n_bins, strategy="uniform"
    )
    oracle_brier = float(brier_score_loss(cache.y_test_true, cache.y_test_proba))

    non_empty = [b for b in cal["bins"] if b["count"] > 0]
    assert len(non_empty) == len(oracle_frac_pos)
    for b, exp_fp, exp_mp in zip(non_empty, oracle_frac_pos, oracle_mean_pred, strict=True):
        assert b["fraction_of_positives"] == pytest.approx(float(exp_fp), abs=1e-6)
        assert b["mean_predicted_value"] == pytest.approx(float(exp_mp), abs=1e-6)

    assert cal["brier_score"] == pytest.approx(oracle_brier, abs=1e-6)
