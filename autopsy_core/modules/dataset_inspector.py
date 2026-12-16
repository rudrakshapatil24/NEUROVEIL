"""M1 — Dataset Inspector for tabular binary classification datasets.

Performs:
1. Per-column quality profiling (types, missingness, cardinality, constant/
   near-constant, ID-like columns, numeric IQR & robust z-score outliers).
2. Missingness-vs-target association testing (Fisher's exact / Chi-square)
   with Benjamini-Hochberg multiple-testing correction.
3. Exact within-split duplicate detection and train<->test row overlap detection.
4. Class imbalance analysis.
5. Train-vs-test distribution drift via KS test (numeric), Chi-square test
   (categorical), and Population Stability Index (PSI) with Benjamini-Hochberg
   multiple-testing correction.
6. Heuristic single-feature target-leakage scan (univariate ROC-AUC for numeric,
   out-of-fold smoothed target-encoded ROC-AUC for categorical).

Statistical Assumptions & Limitations
-------------------------------------
1. Benjamini-Hochberg (BH) controls the False Discovery Rate (FDR) under
   independence or positive regression dependence (PRDS) across features; strongly
   anti-correlated features can violate PRDS.
2. KS and Chi-square p-values become tiny on very large datasets (n > 10,000)
   even for practically negligible shifts. Always interpret p-values jointly
   with effect sizes (PSI >= 0.10 or KS >= 0.10).
3. Missingness-target association detects statistical dependence between
   missingness and the target (suggesting MAR/MNAR), NOT proof of causation.
4. Single-feature leakage scans flag unusually high univariate predictive power
   as a *suspicion* only; legitimate strong domain predictors (e.g., tumor size
   in cancer diagnosis) can also score high AUC.
5. PSI depends on quantile bin edges fit on train; small samples or highly
   discrete numeric columns can produce fewer than 10 bins.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from autopsy_core.datasets.loaders import LoadedDataset
from autopsy_core.schemas import Finding, Severity

_PSI_EPS = 1e-6
_NAN_SENTINEL = object()
_ID_NAME_RE = re.compile(r"(^|_)(id|uuid|guid|row_id|record_id|index|key)$", re.IGNORECASE)

DATASET_INSPECTOR_LIMITATIONS: list[str] = [
    "KS and Chi-square tests can yield p < 0.05 on very large datasets even for negligible shifts; interpret jointly with PSI and KS effect sizes.",
    "Benjamini-Hochberg controls False Discovery Rate under independence or positive dependence across features.",
    "Missingness-target tests show statistical association only and do not prove a causal MNAR mechanism.",
    "Single-feature leakage scans are heuristic suspicions; genuine strong domain predictors can also achieve high univariate AUC.",
    "Exact duplicate detection identifies verbatim feature matches only and does not detect near-duplicates with tiny floating-point noise.",
]


@dataclass
class DatasetInspectionResult:
    """Structured output of M1 Dataset Inspector."""

    section: dict[str, Any]
    findings: list[Finding]


def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float | None]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values (q-values).

    Preserves None / non-finite entries in place and excludes them from the
    hypothesis count m. Matches scipy.stats.false_discovery_control(..., method='bh').
    """
    n = len(p_values)
    result: list[float | None] = [None] * n
    valid_indices: list[int] = []
    valid_p: list[float] = []

    for i, p in enumerate(p_values):
        if p is not None and np.isfinite(p):
            valid_indices.append(i)
            valid_p.append(float(np.clip(p, 0.0, 1.0)))

    m = len(valid_p)
    if m == 0:
        return result

    p_arr = np.asarray(valid_p, dtype=float)
    order = np.argsort(p_arr, kind="mergesort")
    sorted_p = p_arr[order]
    ranks = np.arange(1, m + 1, dtype=float)

    adjusted_sorted = sorted_p * (m / ranks)
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)

    for pos, orig_idx in enumerate(order):
        result[valid_indices[int(orig_idx)]] = float(adjusted_sorted[pos])

    return result


def _psi_from_proportions(p_expected: np.ndarray, q_actual: np.ndarray) -> float:
    """Symmetric, zero-safe PSI that equals exactly 0.0 for identical distributions."""
    total = 0.0
    for p, q in zip(p_expected, q_actual, strict=True):
        if p == q:
            continue
        p_safe = max(float(p), _PSI_EPS)
        q_safe = max(float(q), _PSI_EPS)
        total += (q_safe - p_safe) * float(np.log(q_safe / p_safe))
    return float(max(0.0, total))


def compute_numeric_psi(
    train_values: np.ndarray | pd.Series,
    test_values: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> float | None:
    """Compute Population Stability Index (PSI) for a numeric feature.

    Bin edges are derived from training quantiles (up to n_bins bins).
    Returns exact 0.0 when train and test distributions are identical.
    """
    tr = np.asarray(train_values, dtype=float)
    te = np.asarray(test_values, dtype=float)
    tr = tr[np.isfinite(tr)]
    te = te[np.isfinite(te)]

    if len(tr) == 0 or len(te) == 0:
        return None

    unique_tr = np.unique(tr)
    if len(unique_tr) == 1:
        const_val = unique_tr[0]
        te_same = float(np.mean(te == const_val))
        return _psi_from_proportions(
            np.array([1.0, 0.0]),
            np.array([te_same, 1.0 - te_same]),
        )

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(tr, quantiles)
    interior = np.unique(edges[1:-1])

    if len(interior) == 0:
        # Highly discrete / bimodal distribution where interior quantiles collapse
        split_val = float(np.median(unique_tr))
        bin_edges = np.array([-np.inf, split_val, np.inf], dtype=float)
    else:
        bin_edges = np.concatenate(([-np.inf], interior, [np.inf]))

    tr_counts, _ = np.histogram(tr, bins=bin_edges)
    te_counts, _ = np.histogram(te, bins=bin_edges)
    p_exp = tr_counts / len(tr)
    q_act = te_counts / len(te)
    return _psi_from_proportions(p_exp, q_act)


def compute_categorical_psi(
    train_values: Sequence[Any] | pd.Series,
    test_values: Sequence[Any] | pd.Series,
) -> float | None:
    """Compute Population Stability Index (PSI) for a categorical feature."""
    tr_s = pd.Series(train_values).dropna().astype(str)
    te_s = pd.Series(test_values).dropna().astype(str)

    if len(tr_s) == 0 or len(te_s) == 0:
        return None

    tr_counts = tr_s.value_counts()
    te_counts = te_s.value_counts()
    categories = sorted(set(tr_counts.index) | set(te_counts.index))

    p_exp = np.array([tr_counts.get(c, 0) / len(tr_s) for c in categories], dtype=float)
    q_act = np.array([te_counts.get(c, 0) / len(te_s) for c in categories], dtype=float)
    return _psi_from_proportions(p_exp, q_act)


def _row_to_canonical_tuple(row: tuple[Any, ...]) -> tuple[Any, ...]:
    out: list[Any] = []
    for val in row:
        if pd.isna(val):
            out.append(_NAN_SENTINEL)
        else:
            out.append(val)
    return tuple(out)


def _detect_duplicates_and_overlap(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any]:
    """Detect exact duplicates within train/test and exact train<->test row overlap."""
    n_train = len(X_train)
    n_test = len(X_test)

    train_feature_dups = int(X_train.duplicated().sum())
    train_full = X_train.copy()
    train_full["__target__"] = y_train.to_numpy()
    train_full_dups = int(train_full.duplicated().sum())
    test_feature_dups = int(X_test.duplicated().sum())

    # Fast O(N) hash pre-filter followed by exact tuple verification
    train_hashes = pd.util.hash_pandas_object(X_train, index=False).to_numpy(dtype=np.uint64)
    test_hashes = pd.util.hash_pandas_object(X_test, index=False).to_numpy(dtype=np.uint64)

    train_hash_set = set(train_hashes.tolist())
    cand_test_mask = np.isin(test_hashes, list(train_hash_set))

    n_overlap_test_rows = 0
    if np.any(cand_test_mask):
        cand_hashes = set(test_hashes[cand_test_mask].tolist())
        cand_train_mask = np.isin(train_hashes, list(cand_hashes))

        train_tuples = {
            _row_to_canonical_tuple(r)
            for r in X_train.loc[cand_train_mask].itertuples(index=False, name=None)
        }
        for r in X_test.loc[cand_test_mask].itertuples(index=False, name=None):
            if _row_to_canonical_tuple(r) in train_tuples:
                n_overlap_test_rows += 1

    return {
        "n_train_feature_duplicates": train_feature_dups,
        "train_feature_duplicate_rate": float(train_feature_dups / n_train) if n_train > 0 else 0.0,
        "n_train_full_duplicates": train_full_dups,
        "n_test_feature_duplicates": test_feature_dups,
        "test_feature_duplicate_rate": float(test_feature_dups / n_test) if n_test > 0 else 0.0,
        "n_train_test_overlap": n_overlap_test_rows,
        "train_test_overlap_rate": float(n_overlap_test_rows / n_test) if n_test > 0 else 0.0,
    }


def _numeric_outlier_counts(values: np.ndarray) -> tuple[int, int]:
    """Return (iqr_outlier_count, robust_z_outlier_count) on finite values."""
    clean = values[np.isfinite(values)]
    if len(clean) < 4:
        return 0, 0

    q1, q3 = np.percentile(clean, [25.0, 75.0])
    iqr = float(q3 - q1)
    if iqr > 0.0:
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_count = int(np.sum((clean < low) | (clean > high)))
    else:
        iqr_count = 0

    med = float(np.median(clean))
    mad = float(np.median(np.abs(clean - med)))
    if mad > 0.0:
        robust_z = 0.6745 * np.abs(clean - med) / mad
        rz_count = int(np.sum(robust_z > 3.5))
    else:
        rz_count = 0

    return iqr_count, rz_count


def _is_id_like_column(col: str, series: pd.Series, is_numeric: bool) -> bool:
    """Heuristic check for identifier-like columns that should not be used as features."""
    non_null = series.dropna()
    n = len(non_null)
    if n < 20:
        return False
    unique_ratio = float(non_null.nunique() / n)
    name_looks_id = bool(_ID_NAME_RE.search(col))

    if name_looks_id and unique_ratio >= 0.90:
        return True
    if not is_numeric and unique_ratio >= 0.95:
        return True
    return bool(
        is_numeric and pd.api.types.is_integer_dtype(series.dtype) and unique_ratio >= 0.98
    )


def _categorical_oof_auc(
    series: pd.Series,
    y_train: np.ndarray,
    random_state: int,
) -> float | None:
    """Out-of-fold smoothed target-encoded ROC-AUC for categorical leakage scanning."""
    pos_count = int(np.sum(y_train == 1))
    neg_count = int(np.sum(y_train == 0))
    min_cls = min(pos_count, neg_count)
    if min_cls < 2:
        return None

    n_splits = min(5, min_cls)
    vals = series.fillna("__MISSING__").astype(str).to_numpy()
    if len(np.unique(vals)) < 2:
        return None

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.empty(len(y_train), dtype=float)
    smoothing = 10.0

    for tr_idx, va_idx in skf.split(np.zeros(len(y_train)), y_train):
        y_tr = y_train[tr_idx]
        prior = float(np.mean(y_tr))
        df_fold = pd.DataFrame({"cat": vals[tr_idx], "y": y_tr})
        agg = df_fold.groupby("cat")["y"].agg(["sum", "count"])
        enc = (agg["sum"] + prior * smoothing) / (agg["count"] + smoothing)
        oof[va_idx] = pd.Series(vals[va_idx]).map(enc).fillna(prior).to_numpy(dtype=float)

    raw_auc = float(roc_auc_score(y_train, oof))
    return float(max(raw_auc, 1.0 - raw_auc))


def inspect_dataset(
    dataset: LoadedDataset,
    random_state: int = 42,
) -> DatasetInspectionResult:
    """Run M1 Dataset Inspector on a validated LoadedDataset."""
    X_train = dataset.X_train
    X_test = dataset.X_test
    y_train = dataset.y_train.to_numpy(dtype=int)
    y_test = dataset.y_test.to_numpy(dtype=int)
    meta = dataset.metadata

    n_train = len(X_train)
    n_test = len(X_test)
    has_train = bool(meta.has_train_split and n_train > 0)
    numeric_set = set(meta.numeric_features)

    # 1. Per-column quality, missingness-target, drift, and leakage
    column_profiles: list[dict[str, Any]] = []
    missingness_tests: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []

    ref_y = y_train if has_train else y_test
    ref_n = n_train if has_train else n_test
    ref_has_both_classes = len(np.unique(ref_y)) == 2

    for col in meta.feature_names:
        is_num = col in numeric_set
        tr_col = X_train[col]
        te_col = X_test[col]
        ref_col = tr_col if has_train else te_col

        n_tr_miss = int(tr_col.isna().sum()) if has_train else 0
        n_te_miss = int(te_col.isna().sum())
        tr_miss_rate = float(n_tr_miss / n_train) if has_train else 0.0
        te_miss_rate = float(n_te_miss / n_test) if n_test > 0 else 0.0

        tr_non_null = tr_col.dropna()
        te_non_null = te_col.dropna()
        ref_non_null = tr_non_null if has_train else te_non_null
        n_tr_unique = int(tr_non_null.nunique()) if has_train else 0
        n_te_unique = int(te_non_null.nunique())

        n_ref_unique = n_tr_unique if has_train else n_te_unique
        is_constant = n_ref_unique <= 1
        top_freq = (
            float(ref_non_null.value_counts(normalize=True).iloc[0])
            if len(ref_non_null) > 0
            else 1.0
        )
        is_near_constant = (not is_constant) and len(ref_non_null) >= 20 and top_freq >= 0.99
        is_id_like = _is_id_like_column(col, ref_col, is_numeric=is_num)

        tr_iqr_out: int | None = None
        tr_rz_out: int | None = None
        te_iqr_out: int | None = None
        n_tr_inf = 0
        n_te_inf = 0

        if is_num:
            tr_arr = pd.to_numeric(tr_col, errors="coerce").to_numpy(dtype=float)
            te_arr = pd.to_numeric(te_col, errors="coerce").to_numpy(dtype=float)
            n_tr_inf = int(np.sum(np.isinf(tr_arr)))
            n_te_inf = int(np.sum(np.isinf(te_arr)))
            tr_iqr_out, tr_rz_out = _numeric_outlier_counts(tr_arr)
            te_iqr_out, _ = _numeric_outlier_counts(te_arr)

        unseen_cats: list[str] = []
        if not is_num and has_train:
            tr_cats = set(tr_non_null.astype(str).unique())
            te_cats = set(te_non_null.astype(str).unique())
            unseen_cats = sorted(te_cats - tr_cats)

        column_profiles.append(
            {
                "feature": col,
                "kind": "numeric" if is_num else "categorical",
                "dtype": str(tr_col.dtype),
                "n_train_missing": n_tr_miss,
                "train_missing_rate": tr_miss_rate,
                "n_test_missing": n_te_miss,
                "test_missing_rate": te_miss_rate,
                "n_train_unique": n_tr_unique,
                "n_test_unique": n_te_unique,
                "is_constant": is_constant,
                "is_near_constant": is_near_constant,
                "is_id_like": is_id_like,
                "n_train_inf": n_tr_inf,
                "n_test_inf": n_te_inf,
                "train_iqr_outliers": tr_iqr_out,
                "train_iqr_outlier_rate": (
                    float(tr_iqr_out / len(tr_non_null))
                    if (tr_iqr_out is not None and len(tr_non_null) > 0)
                    else None
                ),
                "train_robust_z_outliers": tr_rz_out,
                "test_iqr_outliers": te_iqr_out,
                "unseen_test_categories": unseen_cats[:20],
                "n_unseen_test_categories": len(unseen_cats),
            }
        )

        # Missingness-vs-target association test (on train if present, else eval split)
        n_ref_miss = n_tr_miss if has_train else n_te_miss
        ref_miss_rate = tr_miss_rate if has_train else te_miss_rate
        if 0 < n_ref_miss < ref_n:
            miss_mask = ref_col.isna().to_numpy()
            pos_miss = float(np.mean(ref_y[miss_mask]))
            pos_pres = float(np.mean(ref_y[~miss_mask]))
            rate_diff = pos_miss - pos_pres

            p_val_miss: float | None = None
            test_used = "skipped"
            if ref_has_both_classes:
                n_m1 = int(np.sum(ref_y[miss_mask] == 1))
                n_m0 = int(np.sum(ref_y[miss_mask] == 0))
                n_p1 = int(np.sum(ref_y[~miss_mask] == 1))
                n_p0 = int(np.sum(ref_y[~miss_mask] == 0))
                table = np.array([[n_m0, n_m1], [n_p0, n_p1]], dtype=int)
                row_sums = table.sum(axis=1, keepdims=True)
                col_sums = table.sum(axis=0, keepdims=True)
                expected = (row_sums @ col_sums) / max(1, int(table.sum()))
                if float(np.min(expected)) < 5.0 or ref_n < 40:
                    _, p_val_raw = stats.fisher_exact(table)
                    p_val_miss = float(p_val_raw)
                    test_used = "fisher_exact"
                else:
                    _, p_val_raw, _, _ = stats.chi2_contingency(table, correction=True)
                    p_val_miss = float(p_val_raw)
                    test_used = "chi2_contingency"

            missingness_tests.append(
                {
                    "feature": col,
                    "n_missing": n_ref_miss,
                    "missing_rate": ref_miss_rate,
                    "positive_rate_when_missing": pos_miss,
                    "positive_rate_when_present": pos_pres,
                    "rate_difference": float(rate_diff),
                    "test": test_used,
                    "p_value": p_val_miss,
                    "p_value_bh": None,
                }
            )

        # Distribution drift (train vs test) — ONLY when reference training split exists
        if has_train:
            if is_num:
                tr_clean = pd.to_numeric(tr_col, errors="coerce").to_numpy(dtype=float)
                te_clean = pd.to_numeric(te_col, errors="coerce").to_numpy(dtype=float)
                tr_clean = tr_clean[np.isfinite(tr_clean)]
                te_clean = te_clean[np.isfinite(te_clean)]

                ks_stat: float | None = None
                p_val_drift: float | None = None
                if len(tr_clean) > 0 and len(te_clean) > 0:
                    ks_res = stats.ks_2samp(tr_clean, te_clean)
                    ks_stat = float(ks_res.statistic)
                    p_val_drift = float(ks_res.pvalue)
                psi_val = compute_numeric_psi(tr_clean, te_clean)
                drift_rows.append(
                    {
                        "feature": col,
                        "kind": "numeric",
                        "test": "ks_2samp",
                        "statistic": ks_stat,
                        "p_value": p_val_drift,
                        "p_value_bh": None,
                        "psi": psi_val,
                        "drift_flag": False,
                    }
                )
            else:
                tr_cat = tr_non_null.astype(str)
                te_cat = te_non_null.astype(str)
                chi2_stat: float | None = None
                p_val_cat: float | None = None
                if len(tr_cat) > 0 and len(te_cat) > 0:
                    tr_vc = tr_cat.value_counts()
                    te_vc = te_cat.value_counts()
                    cats = sorted(set(tr_vc.index) | set(te_vc.index))
                    if len(cats) >= 2:
                        contingency = np.array(
                            [
                                [int(tr_vc.get(c, 0)) for c in cats],
                                [int(te_vc.get(c, 0)) for c in cats],
                            ],
                            dtype=int,
                        )
                        valid_cols = contingency.sum(axis=0) > 0
                        contingency = contingency[:, valid_cols]
                        if contingency.shape[1] >= 2:
                            c2, pv, _, _ = stats.chi2_contingency(contingency)
                            chi2_stat = float(c2)
                            p_val_cat = float(pv)
                        else:
                            chi2_stat = 0.0
                            p_val_cat = 1.0
                    else:
                        chi2_stat = 0.0
                        p_val_cat = 1.0

                psi_val = compute_categorical_psi(tr_cat, te_cat)
                drift_rows.append(
                    {
                        "feature": col,
                        "kind": "categorical",
                        "test": "chi2_contingency",
                        "statistic": chi2_stat,
                        "p_value": p_val_cat,
                        "p_value_bh": None,
                        "psi": psi_val,
                        "drift_flag": False,
                    }
                )

        # Single-feature target leakage scan (on train if available, else eval split)
        if ref_has_both_classes:
            if is_num:
                ref_num = pd.to_numeric(ref_col, errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(ref_num)
                if np.sum(valid) >= 4 and len(np.unique(ref_y[valid])) == 2 and len(np.unique(ref_num[valid])) >= 2:
                    raw_auc = float(roc_auc_score(ref_y[valid], ref_num[valid]))
                    eff_auc = float(max(raw_auc, 1.0 - raw_auc))
                    sp_res = stats.spearmanr(ref_num[valid], ref_y[valid])
                    sp_r = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else None
                    leakage_rows.append(
                        {
                            "feature": col,
                            "kind": "numeric",
                            "method": "univariate_roc_auc",
                            "univariate_auc": eff_auc,
                            "abs_spearman_r": abs(sp_r) if sp_r is not None else None,
                            "flagged": eff_auc >= 0.92,
                        }
                    )
            else:
                oof_auc = _categorical_oof_auc(ref_col, ref_y, random_state=random_state)
                if oof_auc is not None:
                    leakage_rows.append(
                        {
                            "feature": col,
                            "kind": "categorical",
                            "method": "oof_target_encoded_roc_auc",
                            "univariate_auc": oof_auc,
                            "abs_spearman_r": None,
                            "flagged": oof_auc >= 0.92,
                        }
                    )

    # Apply Benjamini-Hochberg correction to missingness-target p-values
    miss_bh = benjamini_hochberg([row["p_value"] for row in missingness_tests])
    for row, q in zip(missingness_tests, miss_bh, strict=True):
        row["p_value_bh"] = q

    # Apply Benjamini-Hochberg correction to drift p-values
    drift_bh = benjamini_hochberg([row["p_value"] for row in drift_rows])
    for row, q in zip(drift_rows, drift_bh, strict=True):
        row["p_value_bh"] = q
        psi_v = row["psi"]
        stat_v = row["statistic"]
        effect_large = (psi_v is not None and psi_v >= 0.10) or (
            row["kind"] == "numeric" and stat_v is not None and stat_v >= 0.10
        )
        row["drift_flag"] = bool(q is not None and q < 0.05 and effect_large)

    leakage_rows.sort(key=lambda r: r["univariate_auc"], reverse=True)

    # 2. Duplicates & train-test overlap
    if has_train:
        duplicates = _detect_duplicates_and_overlap(X_train, X_test, dataset.y_train)
        duplicates["train_test_overlap_available"] = True
    else:
        test_feature_dups = int(X_test.duplicated().sum()) if n_test > 0 else 0
        duplicates = {
            "train_feature_duplicates": 0,
            "train_exact_duplicates": 0,
            "train_duplicate_rate": 0.0,
            "test_feature_duplicates": test_feature_dups,
            "test_duplicate_rate": float(test_feature_dups / n_test) if n_test > 0 else 0.0,
            "n_train_test_overlap": 0,
            "train_test_overlap_rate": 0.0,
            "train_test_overlap_available": False,
            "overlap_unavailable_reason": "No reference training CSV supplied; train-test overlap cannot be measured.",
        }

    # 3. Class imbalance (use train if available, else eval split)
    tr_pos_rate = float(np.mean(y_train)) if has_train else None
    te_pos_rate = float(np.mean(y_test)) if n_test > 0 else 0.0
    ref_pos_rate = tr_pos_rate if tr_pos_rate is not None else te_pos_rate
    min_rate = min(ref_pos_rate, 1.0 - ref_pos_rate)
    imbalance_ratio = float((1.0 - min_rate) / min_rate) if min_rate > 0.0 else None
    class_imbalance = {
        "train_positive_rate": tr_pos_rate,
        "test_positive_rate": te_pos_rate,
        "train_n_positive": int(np.sum(y_train == 1)) if has_train else 0,
        "train_n_negative": int(np.sum(y_train == 0)) if has_train else 0,
        "test_n_positive": int(np.sum(y_test == 1)),
        "test_n_negative": int(np.sum(y_test == 0)),
        "minority_class_rate": min_rate,
        "imbalance_ratio": imbalance_ratio,
    }

    # --- Diagnostic Findings ---
    findings: list[Finding] = []

    # DATA-001: High missingness columns
    high_miss_cols = [c for c in column_profiles if max(c["train_missing_rate"], c["test_missing_rate"]) >= 0.10]
    if high_miss_cols:
        worst = max(high_miss_cols, key=lambda c: max(c["train_missing_rate"], c["test_missing_rate"]))
        worst_rate = max(worst["train_missing_rate"], worst["test_missing_rate"])
        findings.append(
            Finding(
                id="DATA-001",
                module="dataset_inspector",
                severity=Severity.CRITICAL if worst_rate >= 0.40 else Severity.WARNING,
                title=f"{len(high_miss_cols)} feature(s) have substantial missing values (up to {worst_rate:.1%})",
                simple_summary=(
                    f"Feature '{worst['feature']}' is missing in {worst_rate:.1%} of rows. "
                    "High missingness can hide signal or bias predictions if values are not missing at random."
                ),
                technical_detail=(
                    f"Features with >=10% missingness: "
                    f"{[c['feature'] for c in high_miss_cols[:10]]}."
                ),
                evidence={
                    "features": [
                        {
                            "feature": c["feature"],
                            "train_missing_rate": c["train_missing_rate"],
                            "test_missing_rate": c["test_missing_rate"],
                        }
                        for c in high_miss_cols
                    ]
                },
                sample_size=n_train,
                confidence=1.0,
                suggested_actions=[
                    "Audit upstream data pipelines to understand why values are missing.",
                    "Consider adding explicit missingness indicator flags alongside imputation.",
                ],
            )
        )

    # DATA-002: Missingness-target statistical association
    sig_miss_target = [
        m
        for m in missingness_tests
        if m["p_value_bh"] is not None
        and m["p_value_bh"] < 0.05
        and abs(m["rate_difference"]) >= 0.05
    ]
    if sig_miss_target:
        top_m = min(sig_miss_target, key=lambda m: float(m["p_value_bh"]))
        findings.append(
            Finding(
                id="DATA-002",
                module="dataset_inspector",
                severity=Severity.WARNING,
                title=f"Missingness in {len(sig_miss_target)} feature(s) is associated with the target",
                simple_summary=(
                    f"Rows where '{top_m['feature']}' is missing have a {top_m['positive_rate_when_missing']:.1%} "
                    f"positive rate vs. {top_m['positive_rate_when_present']:.1%} when present. "
                    "Missingness itself carries predictive signal (statistical association, not causal proof)."
                ),
                technical_detail=(
                    f"BH-adjusted p={top_m['p_value_bh']:.4g} ({top_m['test']}, raw p={top_m['p_value']:.4g}, "
                    f"n_missing={top_m['n_missing']}). Simple median/mode imputation may erase this signal."
                ),
                evidence={"associated_features": sig_miss_target},
                sample_size=n_train,
                confidence=float(1.0 - min(0.5, float(top_m["p_value_bh"]))),
                suggested_actions=[
                    "Add a binary missingness indicator feature before imputation.",
                    "Investigate whether missingness reflects a downstream process (potential leakage).",
                ],
            )
        )

    # DATA-003: Train-test row overlap
    if duplicates["n_train_test_overlap"] > 0:
        ov_n = duplicates["n_train_test_overlap"]
        ov_rate = duplicates["train_test_overlap_rate"]
        findings.append(
            Finding(
                id="DATA-003",
                module="dataset_inspector",
                severity=Severity.CRITICAL if (ov_rate >= 0.01 or ov_n >= 5) else Severity.WARNING,
                title=f"Train-test row overlap detected ({ov_n} test rows, {ov_rate:.1%})",
                simple_summary=(
                    f"{ov_n} rows in the test set appear identically in the training set. "
                    "This leaks training examples into evaluation and artificially inflates test scores."
                ),
                technical_detail=(
                    f"Exact feature-vector match count={ov_n} / {n_test} ({ov_rate:.4%}). "
                    f"Within-train duplicates={duplicates['n_train_feature_duplicates']}."
                ),
                evidence=duplicates,
                sample_size=n_test,
                confidence=1.0,
                suggested_actions=[
                    "Deduplicate the dataset before splitting into train and test.",
                    "Use group-aware splitting if repeated entities/users exist.",
                ],
            )
        )

    # DATA-004: Constant / near-constant / ID-like columns
    constant_cols = [c["feature"] for c in column_profiles if c["is_constant"]]
    id_like_cols = [c["feature"] for c in column_profiles if c["is_id_like"]]
    if constant_cols or id_like_cols:
        findings.append(
            Finding(
                id="DATA-004",
                module="dataset_inspector",
                severity=Severity.WARNING,
                title="Uninformative or identifier-like columns detected",
                simple_summary=(
                    f"Found {len(constant_cols)} constant column(s) and {len(id_like_cols)} "
                    "ID-like column(s) that add noise or risk memorization."
                ),
                technical_detail=(
                    f"Constant columns: {constant_cols}; ID-like columns: {id_like_cols}."
                ),
                evidence={"constant_columns": constant_cols, "id_like_columns": id_like_cols},
                sample_size=n_train,
                confidence=0.95,
                suggested_actions=[
                    "Drop constant columns and unique identifier columns before model training.",
                ],
            )
        )

    # DATA-005: Class imbalance
    if min_rate < 0.15:
        findings.append(
            Finding(
                id="DATA-005",
                module="dataset_inspector",
                severity=Severity.CRITICAL if min_rate < 0.05 else Severity.WARNING,
                title=f"Class imbalance detected (minority class = {min_rate:.1%})",
                simple_summary=(
                    f"The rarer outcome accounts for only {min_rate:.1%} of training rows. "
                    "Plain accuracy can be misleading; focus on PR-AUC, F1, and recall."
                ),
                technical_detail=(
                    f"train_positive_rate={tr_pos_rate:.4f}, test_positive_rate={te_pos_rate:.4f}, "
                    f"imbalance_ratio={imbalance_ratio}."
                ),
                evidence=class_imbalance,
                sample_size=n_train,
                confidence=1.0,
                suggested_actions=[
                    "Evaluate models using PR-AUC, F1, and calibrated probabilities rather than accuracy alone.",
                    "Tune the decision threshold or consider class weighting.",
                ],
            )
        )

    # DATA-006: Feature distribution drift (BH-corrected)
    drifted = [d for d in drift_rows if d["drift_flag"]]
    if drifted:
        max_psi = max((d["psi"] or 0.0) for d in drifted)
        top_drift = max(drifted, key=lambda d: d["psi"] or 0.0)
        findings.append(
            Finding(
                id="DATA-006",
                module="dataset_inspector",
                severity=Severity.CRITICAL if max_psi >= 0.25 else Severity.WARNING,
                title=f"Train-vs-test distribution drift detected in {len(drifted)} feature(s)",
                simple_summary=(
                    f"Feature '{top_drift['feature']}' shifted significantly between training and "
                    f"test data (PSI = {top_drift['psi']:.3f}). Distribution drift can degrade real-world accuracy."
                ),
                technical_detail=(
                    f"{len(drifted)} feature(s) passed BH-adjusted p < 0.05 with meaningful effect size "
                    f"(PSI >= 0.10 or KS >= 0.10). Highest PSI: '{top_drift['feature']}' "
                    f"(PSI={top_drift['psi']:.4f}, BH p={top_drift['p_value_bh']:.4g})."
                ),
                evidence={"drifted_features": drifted, "max_psi": max_psi},
                sample_size=n_test,
                confidence=0.9,
                suggested_actions=[
                    "Verify whether the train/test split was random, temporal, or from different data sources.",
                    "Inspect model error rates specifically on drifted feature ranges.",
                ],
            )
        )

    # DATA-007: Target leakage suspicion (honestly framed as suspicion, never proof)
    flagged_leaks = [r for r in leakage_rows if r["flagged"]]
    if flagged_leaks:
        top_leak = flagged_leaks[0]
        findings.append(
            Finding(
                id="DATA-007",
                module="dataset_inspector",
                severity=Severity.CRITICAL if top_leak["univariate_auc"] >= 0.98 else Severity.WARNING,
                title=f"Leakage suspicion: {len(flagged_leaks)} feature(s) show very high single-feature AUC",
                simple_summary=(
                    f"Feature '{top_leak['feature']}' alone achieves a {top_leak['univariate_auc']:.3f} ROC-AUC "
                    "on training data. This can indicate target leakage — OR a genuinely dominant domain signal."
                ),
                technical_detail=(
                    f"Heuristic single-feature scan flagged {[r['feature'] for r in flagged_leaks[:10]]} "
                    f"(threshold AUC >= 0.92; top='{top_leak['feature']}', AUC={top_leak['univariate_auc']:.4f}, "
                    f"method={top_leak['method']}). Verify feature availability at prediction time."
                ),
                evidence={"suspicious_features": flagged_leaks},
                sample_size=n_train,
                confidence=0.85,
                suggested_actions=[
                    "Confirm every flagged feature is genuinely available BEFORE the outcome is known in production.",
                    "If a feature encodes post-outcome information, remove it and retrain.",
                ],
            )
        )

    section: dict[str, Any] = {
        "summary": {
            "n_train": n_train,
            "n_test": n_test,
            "n_features": meta.n_features,
            "n_numeric": len(meta.numeric_features),
            "n_categorical": len(meta.categorical_features),
            "n_features_with_missing_train": sum(1 for c in column_profiles if c["n_train_missing"] > 0),
            "n_features_with_missing_test": sum(1 for c in column_profiles if c["n_test_missing"] > 0),
            "n_constant_features": len(constant_cols),
            "n_id_like_features": len(id_like_cols),
            "n_drifted_features": len(drifted),
            "n_leakage_suspicions": len(flagged_leaks),
        },
        "class_imbalance": class_imbalance,
        "duplicates": duplicates,
        "columns": column_profiles,
        "missingness_target_associations": missingness_tests,
        "drift_available": has_train,
        "drift_unavailable_reason": (
            None
            if has_train
            else "No reference training CSV supplied; train-vs-test drift cannot be measured."
        ),
        "drift": drift_rows,
        "leakage_scan": leakage_rows,
        "limitations": DATASET_INSPECTOR_LIMITATIONS,
    }
    return DatasetInspectionResult(section=section, findings=findings)
