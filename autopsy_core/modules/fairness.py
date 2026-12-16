"""M6 — Bias & Fairness Analyzer.

Evaluates group-level model behavior across configured sensitive attributes using
Fairlearn's MetricFrame, paired with:
1. Demographic Parity Difference, Disparate Impact Ratio, and Equalized Odds
   Difference (plus TPR/FPR disparity breakdown).
2. Bootstrap 95% confidence intervals on per-group metrics and group disparities.
3. Explicit group sample sizes and small-n suppression (default n < 30).
4. Assistive vs. Punitive metric interpretation guidance.

CRITICAL FAIRNESS INTEGRITY GUARDRAILS
--------------------------------------
- NEVER collapse fairness into a single universal "fairness score".
- Always report group sample sizes, bootstrap CIs, small-n suppression, and
  contextual limitations.
- Note that fairness metrics can mathematically conflict (e.g., demographic
  parity vs. equalized odds vs. predictive parity when base rates differ).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    selection_rate,
)
from sklearn.metrics import accuracy_score, precision_score

from autopsy_core.cache import PredictionCache
from autopsy_core.datasets.loaders import LoadedDataset
from autopsy_core.schemas import Finding, Severity

FAIRNESS_LIMITATIONS: list[str] = [
    "No single universal fairness score exists: demographic parity, equalized odds, and predictive parity are mathematically incompatible whenever true base rates differ across groups.",
    "Fairness metrics depend on deployment context: assistive decisions (where positive predictions help) prioritize recall/TPR parity, whereas punitive decisions (where positive predictions harm) prioritize FPR parity and precision.",
    "Subgroups smaller than min_subgroup_size are suppressed from headline disparity calculations because small-n rates have wide uncertainty; inspect sample sizes and bootstrap 95% CIs before drawing conclusions.",
    "Observed disparities reflect the combined effect of historical data, label quality, sampling, proxy variables, and model behavior — they do not by themselves prove intentional discrimination or causal bias.",
    "Evaluating single sensitive attributes one at a time can miss intersectional disparities (e.g., sex x race combinations).",
]

ASSISTIVE_VS_PUNITIVE_GUIDE: dict[str, dict[str, Any]] = {
    "assistive": {
        "label": "Assistive Decision Context (Positive Prediction = Benefit)",
        "examples": [
            "Medical screening / preventive care outreach",
            "Scholarship or financial aid eligibility",
            "Job interview shortlisting or loan approval",
        ],
        "primary_metrics": ["true_positive_rate", "false_negative_rate", "selection_rate"],
        "key_question": "Are qualified individuals in every group equally likely to receive the benefit?",
        "interpretation": (
            "Prioritize Equal Opportunity (low TPR difference / low FNR disparity) and monitor "
            "Disparate Impact Ratio so no group is systematically under-served."
        ),
    },
    "punitive": {
        "label": "Punitive Decision Context (Positive Prediction = Burden / Risk Flag)",
        "examples": [
            "Fraud investigation or account freeze",
            "Loan default rejection or higher interest tier",
            "Recidivism / pretrial detention risk scoring",
        ],
        "primary_metrics": ["false_positive_rate", "precision", "equalized_odds_difference"],
        "key_question": "Are innocent/negative individuals in one group disproportionately flagged?",
        "interpretation": (
            "Prioritize False Positive Rate parity (FPR difference) and Precision (PPV) parity "
            "so no group bears an unfair burden of false alarms."
        ),
    },
}


@dataclass
class FairnessResult:
    """Structured output of M6 Bias & Fairness Analyzer."""

    section: dict[str, Any]
    findings: list[Finding]


def _safe_float(val: float | np.floating[Any] | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not np.isfinite(f) else f


def _safe_tpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    pos = int(np.sum(yt == 1))
    if pos == 0:
        return float("nan")
    return float(np.sum((yt == 1) & (yp == 1)) / pos)


def _safe_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    neg = int(np.sum(yt == 0))
    if neg == 0:
        return float("nan")
    return float(np.sum((yt == 0) & (yp == 1)) / neg)


def _safe_fnr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tpr = _safe_tpr(y_true, y_pred)
    return float("nan") if np.isnan(tpr) else float(1.0 - tpr)


def _safe_precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yp = np.asarray(y_pred, dtype=int)
    if int(np.sum(yp == 1)) == 0:
        return float("nan")
    return float(precision_score(y_true, yp, zero_division=0.0))


def _bootstrap_ci(values: list[float]) -> dict[str, float] | None:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(arr) < 10:
        return None
    return {
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
    }


def _compute_disparities_from_rates(
    sel_rates: list[float],
    tprs: list[float],
    fprs: list[float],
) -> dict[str, float | None]:
    """Compute DP diff, DI ratio, TPR diff, FPR diff, and EO diff from unsuppressed groups."""
    valid_sel = [v for v in sel_rates if np.isfinite(v)]
    if len(valid_sel) >= 2:
        max_sel = max(valid_sel)
        min_sel = min(valid_sel)
        dp_diff: float | None = float(max_sel - min_sel)
        di_ratio: float | None = float(min_sel / max_sel) if max_sel > 0.0 else None
    else:
        dp_diff = None
        di_ratio = None

    valid_tpr = [v for v in tprs if np.isfinite(v)]
    valid_fpr = [v for v in fprs if np.isfinite(v)]
    tpr_diff: float | None = float(max(valid_tpr) - min(valid_tpr)) if len(valid_tpr) >= 2 else None
    fpr_diff: float | None = float(max(valid_fpr) - min(valid_fpr)) if len(valid_fpr) >= 2 else None

    eo_parts = [v for v in (tpr_diff, fpr_diff) if v is not None]
    eo_diff: float | None = float(max(eo_parts)) if eo_parts else None

    return {
        "demographic_parity_difference": dp_diff,
        "disparate_impact_ratio": di_ratio,
        "tpr_difference": tpr_diff,
        "fpr_difference": fpr_diff,
        "equalized_odds_difference": eo_diff,
    }


def _evaluate_sensitive_attribute(
    attr_name: str,
    sensitive_series: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_subgroup_size: int,
    n_bootstrap: int,
    random_state: int,
) -> tuple[dict[str, Any], list[Finding]]:
    """Run Fairlearn MetricFrame + bootstrap CIs + small-n suppression for one attribute."""
    findings: list[Finding] = []

    # Map missing values cleanly to explicit "(Missing)" group so rows are never dropped silently
    groups = sensitive_series.astype("object").where(sensitive_series.notna(), "(Missing)").astype(str)
    group_arr = groups.to_numpy()

    metrics_dict = {
        "count": count,
        "selection_rate": selection_rate,
        "true_positive_rate": _safe_tpr,
        "false_positive_rate": _safe_fpr,
        "false_negative_rate": _safe_fnr,
        "accuracy": accuracy_score,
        "precision": _safe_precision,
    }

    mf = MetricFrame(
        metrics=metrics_dict,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=group_arr,
    )

    by_group_df = mf.by_group
    sorted_groups = sorted(by_group_df.index.tolist(), key=str)

    # Identify unsuppressed vs suppressed groups
    unsuppressed_names: list[str] = []
    suppressed_names: list[str] = []
    group_masks: dict[str, np.ndarray] = {}

    for g in sorted_groups:
        mask = group_arr == g
        group_masks[g] = mask
        n_g = int(np.sum(mask))
        if n_g < min_subgroup_size:
            suppressed_names.append(g)
        else:
            unsuppressed_names.append(g)

    # Bootstrap 95% CIs (resampling within each unsuppressed group to preserve group sizes)
    rng = np.random.default_rng(random_state)
    group_boot: dict[str, dict[str, list[float]]] = {
        g: {
            "selection_rate": [],
            "true_positive_rate": [],
            "false_positive_rate": [],
            "accuracy": [],
        }
        for g in unsuppressed_names
    }
    disp_boot: dict[str, list[float]] = {
        "demographic_parity_difference": [],
        "disparate_impact_ratio": [],
        "tpr_difference": [],
        "fpr_difference": [],
        "equalized_odds_difference": [],
    }

    if len(unsuppressed_names) >= 1 and n_bootstrap >= 20:
        group_indices = {g: np.flatnonzero(group_masks[g]) for g in unsuppressed_names}
        for _ in range(n_bootstrap):
            b_sel: list[float] = []
            b_tpr: list[float] = []
            b_fpr: list[float] = []
            for g in unsuppressed_names:
                idx = group_indices[g]
                draw = rng.choice(idx, size=len(idx), replace=True)
                yt_b = y_true[draw]
                yp_b = y_pred[draw]
                sr_b = float(np.mean(yp_b == 1))
                tpr_b = _safe_tpr(yt_b, yp_b)
                fpr_b = _safe_fpr(yt_b, yp_b)
                acc_b = float(np.mean(yt_b == yp_b))

                group_boot[g]["selection_rate"].append(sr_b)
                group_boot[g]["true_positive_rate"].append(tpr_b)
                group_boot[g]["false_positive_rate"].append(fpr_b)
                group_boot[g]["accuracy"].append(acc_b)

                b_sel.append(sr_b)
                b_tpr.append(tpr_b)
                b_fpr.append(fpr_b)

            if len(unsuppressed_names) >= 2:
                d_b = _compute_disparities_from_rates(b_sel, b_tpr, b_fpr)
                for k, v in d_b.items():
                    if v is not None and np.isfinite(v):
                        disp_boot[k].append(v)

    # Assemble per-group records
    group_records: list[dict[str, Any]] = []
    unsup_sel: list[float] = []
    unsup_tpr: list[float] = []
    unsup_fpr: list[float] = []

    for g in sorted_groups:
        row = by_group_df.loc[g]
        mask = group_masks[g]
        n_g = int(np.sum(mask))
        n_pos = int(np.sum(y_true[mask] == 1))
        n_neg = int(np.sum(y_true[mask] == 0))
        is_suppressed = n_g < min_subgroup_size

        if is_suppressed:
            group_records.append(
                {
                    "group": g,
                    "sample_size": n_g,
                    "n_positive": n_pos,
                    "n_negative": n_neg,
                    "base_rate": _safe_float(n_pos / n_g) if n_g > 0 else None,
                    "suppressed": True,
                    "suppression_reason": (
                        f"Subgroup size n={n_g} is below min_subgroup_size={min_subgroup_size}; "
                        "metrics suppressed to avoid unreliable small-sample estimates."
                    ),
                    "metrics": None,
                    "bootstrap_ci": None,
                }
            )
        else:
            sr_val = float(row["selection_rate"])
            tpr_val = _safe_float(row["true_positive_rate"])
            fpr_val = _safe_float(row["false_positive_rate"])
            fnr_val = _safe_float(row["false_negative_rate"])
            acc_val = _safe_float(row["accuracy"])
            prec_val = _safe_float(row["precision"])

            unsup_sel.append(sr_val)
            if tpr_val is not None:
                unsup_tpr.append(tpr_val)
            if fpr_val is not None:
                unsup_fpr.append(fpr_val)

            group_records.append(
                {
                    "group": g,
                    "sample_size": n_g,
                    "n_positive": n_pos,
                    "n_negative": n_neg,
                    "base_rate": _safe_float(n_pos / n_g) if n_g > 0 else None,
                    "suppressed": False,
                    "suppression_reason": None,
                    "metrics": {
                        "selection_rate": sr_val,
                        "true_positive_rate": tpr_val,
                        "false_positive_rate": fpr_val,
                        "false_negative_rate": fnr_val,
                        "accuracy": acc_val,
                        "precision": prec_val,
                    },
                    "bootstrap_ci": {
                        "selection_rate": _bootstrap_ci(group_boot[g]["selection_rate"]),
                        "true_positive_rate": _bootstrap_ci(group_boot[g]["true_positive_rate"]),
                        "false_positive_rate": _bootstrap_ci(group_boot[g]["false_positive_rate"]),
                        "accuracy": _bootstrap_ci(group_boot[g]["accuracy"]),
                    },
                }
            )

    disparities = _compute_disparities_from_rates(unsup_sel, unsup_tpr, unsup_fpr)
    disparity_cis = {k: _bootstrap_ci(v) for k, v in disp_boot.items()}

    overall = {
        "count": int(mf.overall["count"]),
        "selection_rate": _safe_float(mf.overall["selection_rate"]),
        "true_positive_rate": _safe_float(mf.overall["true_positive_rate"]),
        "false_positive_rate": _safe_float(mf.overall["false_positive_rate"]),
        "false_negative_rate": _safe_float(mf.overall["false_negative_rate"]),
        "accuracy": _safe_float(mf.overall["accuracy"]),
        "precision": _safe_float(mf.overall["precision"]),
    }

    # Emit diagnostic Findings
    if suppressed_names:
        findings.append(
            Finding(
                id="FAIR-001",
                module="fairness",
                severity=Severity.INFO,
                title=f"Small-n subgroups suppressed for '{attr_name}'",
                simple_summary=(
                    f"{len(suppressed_names)} group(s) in '{attr_name}' had fewer than "
                    f"{min_subgroup_size} test samples ({', '.join(suppressed_names)}) and were "
                    "excluded from headline disparity ratios to avoid noisy small-sample conclusions."
                ),
                technical_detail=(
                    f"Attribute '{attr_name}' has {len(suppressed_names)} subgroup(s) with n < {min_subgroup_size}: "
                    f"{suppressed_names}. Retained {len(unsuppressed_names)} unsuppressed subgroup(s) for disparity metrics."
                ),
                evidence={
                    "attribute": attr_name,
                    "min_subgroup_size": min_subgroup_size,
                    "suppressed_groups": suppressed_names,
                    "unsuppressed_groups": unsuppressed_names,
                },
                affected_slice=f"{attr_name} in {suppressed_names}",
                sample_size=int(sum(int(np.sum(group_masks[g])) for g in suppressed_names)),
                confidence=1.0,
                suggested_actions=[
                    "Collect more evaluation examples for under-represented subgroups before making deployment fairness claims.",
                ],
            )
        )

    dp_diff = disparities["demographic_parity_difference"]
    di_ratio = disparities["disparate_impact_ratio"]
    eo_diff = disparities["equalized_odds_difference"]

    if di_ratio is not None and dp_diff is not None and (di_ratio < 0.80 or dp_diff >= 0.15):
        sev = Severity.CRITICAL if (di_ratio < 0.60 or dp_diff >= 0.25) else Severity.WARNING
        findings.append(
            Finding(
                id="FAIR-002",
                module="fairness",
                severity=sev,
                title=f"Selection-rate disparity detected across '{attr_name}'",
                simple_summary=(
                    f"Positive prediction rates differ substantially across groups in '{attr_name}' "
                    f"(Disparate Impact Ratio = {di_ratio:.2f}, Demographic Parity Difference = {dp_diff:.2f})."
                ),
                technical_detail=(
                    f"Across {len(unsuppressed_names)} unsuppressed groups in '{attr_name}' "
                    f"(min_subgroup_size={min_subgroup_size}), Demographic Parity Difference = {dp_diff:.4f} "
                    f"and Disparate Impact Ratio = {di_ratio:.4f}. Inspect base rates, bootstrap 95% CIs, "
                    "and whether the deployment context is assistive or punitive."
                ),
                evidence={
                    "attribute": attr_name,
                    "demographic_parity_difference": dp_diff,
                    "disparate_impact_ratio": di_ratio,
                    "disparity_ci": disparity_cis,
                    "n_unsuppressed_groups": len(unsuppressed_names),
                },
                affected_slice=f"sensitive_feature == '{attr_name}'",
                sample_size=int(sum(int(np.sum(group_masks[g])) for g in unsuppressed_names)),
                confidence=0.85,
                suggested_actions=[
                    "Check whether true target base rates differ across groups or whether proxy features drive the gap.",
                    "Compare both assistive (TPR/FNR) and punitive (FPR/Precision) metrics alongside bootstrap 95% CIs.",
                ],
            )
        )

    if eo_diff is not None and eo_diff >= 0.12:
        sev = Severity.CRITICAL if eo_diff >= 0.25 else Severity.WARNING
        findings.append(
            Finding(
                id="FAIR-003",
                module="fairness",
                severity=sev,
                title=f"Equalized Odds error-rate gap across '{attr_name}'",
                simple_summary=(
                    f"Model error rates (missed positives or false alarms) vary noticeably across "
                    f"'{attr_name}' groups (Equalized Odds Difference = {eo_diff:.2f})."
                ),
                technical_detail=(
                    f"Across {len(unsuppressed_names)} unsuppressed groups in '{attr_name}', "
                    f"Equalized Odds Difference = {eo_diff:.4f} "
                    f"(TPR diff = {disparities['tpr_difference']}, FPR diff = {disparities['fpr_difference']})."
                ),
                evidence={
                    "attribute": attr_name,
                    "equalized_odds_difference": eo_diff,
                    "tpr_difference": disparities["tpr_difference"],
                    "fpr_difference": disparities["fpr_difference"],
                    "disparity_ci": disparity_cis,
                },
                affected_slice=f"sensitive_feature == '{attr_name}'",
                sample_size=int(sum(int(np.sum(group_masks[g])) for g in unsuppressed_names)),
                confidence=0.85,
                suggested_actions=[
                    "Audit training representation and label quality for the worst-performing subgroup.",
                    "In assistive contexts focus on closing the TPR gap; in punitive contexts focus on closing the FPR gap.",
                ],
            )
        )

    attr_payload = {
        "attribute": attr_name,
        "n_groups_total": len(sorted_groups),
        "n_groups_unsuppressed": len(unsuppressed_names),
        "n_groups_suppressed": len(suppressed_names),
        "min_subgroup_size": int(min_subgroup_size),
        "overall": overall,
        "groups": group_records,
        "disparities": disparities,
        "disparity_bootstrap_ci": disparity_cis,
        "disparities_available": len(unsuppressed_names) >= 2,
    }
    return attr_payload, findings


def analyze_fairness(
    dataset: LoadedDataset,
    cache: PredictionCache,
    sensitive_features: list[str] | None = None,
    min_subgroup_size: int = 30,
    n_bootstrap: int = 300,
    random_state: int = 42,
) -> FairnessResult:
    """Run M6 — Bias & Fairness Analyzer across all configured sensitive attributes."""
    attrs = (
        list(sensitive_features)
        if sensitive_features is not None
        else list(dataset.metadata.sensitive_features)
    )

    if not attrs:
        section = {
            "status": "no_sensitive_features",
            "message": (
                "No sensitive attributes were configured for this dataset. "
                "Specify sensitive_features in RunConfig to run group fairness diagnostics."
            ),
            "min_subgroup_size": int(min_subgroup_size),
            "n_bootstrap": int(n_bootstrap),
            "attributes": {},
            "context_guide": ASSISTIVE_VS_PUNITIVE_GUIDE,
            "limitations": FAIRNESS_LIMITATIONS,
        }
        return FairnessResult(section=section, findings=[])

    findings: list[Finding] = []
    attr_results: dict[str, Any] = {}
    missing_attrs: list[str] = []

    for idx, attr in enumerate(attrs):
        if attr not in dataset.X_test.columns:
            missing_attrs.append(attr)
            continue
        payload, attr_findings = _evaluate_sensitive_attribute(
            attr_name=attr,
            sensitive_series=dataset.X_test[attr],
            y_true=cache.y_test_true,
            y_pred=cache.y_test_pred,
            min_subgroup_size=min_subgroup_size,
            n_bootstrap=n_bootstrap,
            random_state=random_state + idx * 1009,
        )
        attr_results[attr] = payload
        findings.extend(attr_findings)

    status = "completed" if attr_results else "sensitive_features_not_found"
    section = {
        "status": status,
        "missing_attributes": missing_attrs,
        "min_subgroup_size": int(min_subgroup_size),
        "n_bootstrap": int(n_bootstrap),
        "attributes": attr_results,
        "context_guide": ASSISTIVE_VS_PUNITIVE_GUIDE,
        "limitations": FAIRNESS_LIMITATIONS,
    }
    return FairnessResult(section=section, findings=findings)
