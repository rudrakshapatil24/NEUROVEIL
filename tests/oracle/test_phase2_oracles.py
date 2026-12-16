"""Oracle tests cross-checking M1 and M3 against scikit-learn and SciPy within 1e-6."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from sklearn import metrics as sk_metrics

from autopsy_core.adapters import DemoTrainer
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets import load_builtin_dataset
from autopsy_core.modules import (
    analyze_performance,
    benjamini_hochberg,
    inspect_dataset,
)

TOL = 1e-6


def test_m3_metrics_match_sklearn_oracle() -> None:
    ds = load_builtin_dataset("breast_cancer", test_size=0.25, random_state=42)
    adapter = DemoTrainer.train(ds, model_type="logistic_regression", random_state=42)
    cache = PredictionCache.build(adapter, ds, decision_threshold=0.5)

    res = analyze_performance(cache, n_bootstrap=60, random_state=42)
    tm = res.section["test_metrics"]

    y_t = cache.y_test_true
    y_p = cache.y_test_pred
    y_pr = cache.y_test_proba
    assert y_pr is not None

    assert tm["accuracy"] == pytest.approx(sk_metrics.accuracy_score(y_t, y_p), abs=TOL)
    assert tm["precision"] == pytest.approx(sk_metrics.precision_score(y_t, y_p, zero_division=0.0), abs=TOL)
    assert tm["recall"] == pytest.approx(sk_metrics.recall_score(y_t, y_p, zero_division=0.0), abs=TOL)
    assert tm["f1"] == pytest.approx(sk_metrics.f1_score(y_t, y_p, zero_division=0.0), abs=TOL)
    assert tm["roc_auc"] == pytest.approx(sk_metrics.roc_auc_score(y_t, y_pr), abs=TOL)
    assert tm["pr_auc"] == pytest.approx(sk_metrics.average_precision_score(y_t, y_pr), abs=TOL)
    assert tm["log_loss"] == pytest.approx(sk_metrics.log_loss(y_t, y_pr, labels=[0, 1]), abs=TOL)
    assert tm["brier_score"] == pytest.approx(sk_metrics.brier_score_loss(y_t, y_pr), abs=TOL)

    cm_sk = sk_metrics.confusion_matrix(y_t, y_p, labels=[0, 1])
    assert tm["confusion_matrix"] == {
        "tn": int(cm_sk[0, 0]),
        "fp": int(cm_sk[0, 1]),
        "fn": int(cm_sk[1, 0]),
        "tp": int(cm_sk[1, 1]),
    }


def test_m1_drift_and_bh_match_scipy_oracle() -> None:
    ds = load_builtin_dataset("synthetic_clean", test_size=0.25, random_state=42)
    res = inspect_dataset(ds, random_state=42)

    drift_rows = res.section["drift"]
    raw_pvals: list[float] = []

    for row in drift_rows:
        col = row["feature"]
        if row["kind"] == "numeric":
            tr = ds.X_train[col].dropna().to_numpy(dtype=float)
            te = ds.X_test[col].dropna().to_numpy(dtype=float)
            ks_ref = stats.ks_2samp(tr, te)
            assert row["statistic"] == pytest.approx(float(ks_ref.statistic), abs=TOL)
            assert row["p_value"] == pytest.approx(float(ks_ref.pvalue), abs=TOL)
            raw_pvals.append(float(ks_ref.pvalue))
        else:
            tr_vc = ds.X_train[col].dropna().astype(str).value_counts()
            te_vc = ds.X_test[col].dropna().astype(str).value_counts()
            cats = sorted(set(tr_vc.index) | set(te_vc.index))
            table = np.array(
                [[int(tr_vc.get(c, 0)) for c in cats], [int(te_vc.get(c, 0)) for c in cats]]
            )
            c2_ref, p_ref, _, _ = stats.chi2_contingency(table)
            assert row["statistic"] == pytest.approx(float(c2_ref), abs=TOL)
            assert row["p_value"] == pytest.approx(float(p_ref), abs=TOL)
            raw_pvals.append(float(p_ref))

    # Cross-check BH q-values against scipy.stats.false_discovery_control
    bh_ref = stats.false_discovery_control(np.asarray(raw_pvals, dtype=float), method="bh")
    bh_ours = benjamini_hochberg(raw_pvals)
    for ours, ref, row in zip(bh_ours, bh_ref, drift_rows, strict=True):
        assert ours == pytest.approx(float(ref), abs=TOL)
        assert row["p_value_bh"] == pytest.approx(float(ref), abs=TOL)
