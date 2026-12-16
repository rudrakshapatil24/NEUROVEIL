"""Cross-Module Root-Cause Engine (Original Contribution #2).

Synthesizes findings and structured evidence across M1 (Dataset Inspector),
M2 (Model Inspector), M3 (Performance), M4 (Feature Importance), M6 (Fairness),
and M7 (Reliability / Error Tree) into ranked, evidence-backed *candidate*
root-cause hypotheses.

CRITICAL EPISTEMIC BOUNDARY
---------------------------
This engine identifies *statistical associations* and *converging diagnostic
signals* across modules. It NEVER claims proven causation. Every hypothesis is
labelled as a candidate explanation requiring human/domain verification, and a
minimum evidence threshold is enforced so clean models do not trigger false
root-cause alarms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from autopsy_core.cache import PredictionCache
from autopsy_core.datasets.loaders import LoadedDataset
from autopsy_core.modules.dataset_inspector import benjamini_hochberg
from autopsy_core.schemas import Finding, Severity

ROOT_CAUSE_DISCLAIMER = (
    "Root-cause hypotheses represent evidence-backed statistical associations across "
    "diagnostic modules, NOT proof of causation. Always verify candidate causes "
    "with domain knowledge and controlled follow-up experiments."
)

ROOT_CAUSE_LIMITATIONS: list[str] = [
    ROOT_CAUSE_DISCLAIMER,
    (
        "Rule-based synthesis can only evaluate the six modelled failure mechanisms "
        "(leakage, covariate shift, data scarcity/under-representation, missingness bias, "
        "miscalibration/overconfidence, and underfitting/capacity limits); unmeasured "
        "confounders or label-definition errors outside these signals will not be identified."
    ),
    (
        "Slice-overlap (Jaccard) and Fisher exact tests are evaluated on the held-out test "
        "split and have lower statistical power when test sample sizes are small."
    ),
]

_MIN_EVIDENCE_SCORE = 0.45
_MIN_EVIDENCE_STEPS = 2


@dataclass
class RootCauseResult:
    """Structured output of the Cross-Module Root-Cause Engine."""

    section: dict[str, Any]
    findings: list[Finding]


def _jaccard(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Jaccard similarity |A ∩ B| / |A ∪ B| between two boolean masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    union = int(np.sum(a | b))
    if union == 0:
        return 0.0
    return float(np.sum(a & b) / union)


def _find_by_id(findings: list[Finding], prefix: str) -> list[Finding]:
    return [f for f in findings if f.id == prefix or f.id.startswith(f"{prefix}-")]


def _cohort_row_mask(cohort: dict[str, Any], n_test: int) -> np.ndarray:
    mask = np.zeros(n_test, dtype=bool)
    for idx in cohort.get("sample_row_indices", []):
        if 0 <= int(idx) < n_test:
            mask[int(idx)] = True
    return mask


def _candidate_leakage(
    findings: list[Finding],
    sections: dict[str, Any],
    n_train: int,
) -> dict[str, Any] | None:
    """Evaluate candidate hypothesis: Target or Feature Leakage."""
    leak_findings = _find_by_id(findings, "DATA-007")
    dup_findings = _find_by_id(findings, "DATA-003")
    if not leak_findings and not dup_findings:
        return None

    chain: list[dict[str, Any]] = []
    supporting_ids: list[str] = []
    score = 0.0

    flagged_leaks = [
        r
        for r in sections.get("dataset_health", {}).get("leakage_scan", [])
        if r.get("flagged")
    ]
    if leak_findings and flagged_leaks:
        top = flagged_leaks[0]
        supporting_ids.append(leak_findings[0].id)
        auc_val = float(top.get("univariate_auc", 0.0))
        score += 0.50 if auc_val >= 0.95 else 0.38
        chain.append(
            {
                "module": "dataset_inspector",
                "finding_id": leak_findings[0].id,
                "summary": (
                    f"Feature '{top['feature']}' alone achieves univariate ROC-AUC = "
                    f"{auc_val:.3f} on training data."
                ),
                "metric": {"feature": top["feature"], "univariate_auc": round(auc_val, 4)},
            }
        )

        # Cross-check M4: does the model actually rely heavily on this suspicious feature?
        perm_block = sections.get("feature_importance", {}).get("permutation_importance", {})
        perm_rows = perm_block.get("features", []) if isinstance(perm_block, dict) else perm_block
        top_perm = [r["feature"] for r in perm_rows[:3]]
        if top["feature"] in top_perm:
            score += 0.25
            chain.append(
                {
                    "module": "feature_importance",
                    "finding_id": None,
                    "summary": (
                        f"Suspicious feature '{top['feature']}' ranks in the model's top-3 "
                        f"permutation importance features ({top_perm})."
                    ),
                    "metric": {"top_3_permutation_features": top_perm},
                }
            )

    dups = sections.get("dataset_health", {}).get("duplicates", {})
    overlap_n = int(dups.get("n_train_test_overlap", dups.get("train_test_overlap_rows", 0)))
    if dup_findings and overlap_n > 0:
        supporting_ids.append(dup_findings[0].id)
        overlap_rate = float(
            dups.get("train_test_overlap_rate", dups.get("train_test_overlap_rate_of_test", 0.0))
        )
        score += 0.45 if overlap_rate >= 0.05 else 0.30
        chain.append(
            {
                "module": "dataset_inspector",
                "finding_id": dup_findings[0].id,
                "summary": (
                    f"{overlap_n} exact test row(s) ({overlap_rate:.1%} of test) also appear "
                    "verbatim in the training split."
                ),
                "metric": {"overlap_rows": overlap_n, "overlap_rate": round(overlap_rate, 4)},
            }
        )
        # Corroborate with train-vs-test generalization or high test accuracy when overlap is heavy
        if overlap_rate >= 0.05:
            test_acc = sections.get("performance", {}).get("test_metrics", {}).get("accuracy")
            if test_acc is not None:
                score += 0.15
                chain.append(
                    {
                        "module": "performance",
                        "finding_id": None,
                        "summary": (
                            f"Test evaluation ({overlap_rate:.1%} duplicated rows, accuracy = "
                            f"{float(test_acc):.3f}) is contaminated by memorized training examples."
                        ),
                        "metric": {"test_accuracy": round(float(test_acc), 4), "overlap_rate": round(overlap_rate, 4)},
                    }
                )

    # Corroborate with unusually high test ROC-AUC in M3
    test_auc = sections.get("performance", {}).get("test_metrics", {}).get("roc_auc")
    if test_auc is not None and float(test_auc) >= 0.96:
        score += 0.15
        chain.append(
            {
                "module": "performance",
                "finding_id": None,
                "summary": f"Overall test ROC-AUC is very high ({float(test_auc):.3f}), consistent with possible leakage.",
                "metric": {"test_roc_auc": round(float(test_auc), 4)},
            }
        )

    score = min(1.0, round(score, 4))
    if score < _MIN_EVIDENCE_SCORE or len(chain) < _MIN_EVIDENCE_STEPS:
        return None

    return {
        "hypothesis_id": "HYP-LEAKAGE",
        "cause_type": "target_or_feature_leakage",
        "status": "candidate_association",
        "title": "Candidate Cause: Target Leakage or Train–Test Contamination",
        "evidence_score": score,
        "supporting_finding_ids": sorted(set(supporting_ids)),
        "evidence_chain": chain,
        "affected_slice": "Global dataset / split boundary",
        "jaccard_overlap": None,
        "p_value_raw": None,
        "p_value_bh": None,
        "sample_size": n_train,
        "simple_explanation": (
            "Multiple signals point toward possible data leakage: either a single feature predicts "
            "the answer almost by itself (and the model relies on it), or identical rows appear in "
            "both training and test sets. This is a strong warning signal, not proof — verify "
            "whether the feature would genuinely be known before prediction time."
        ),
        "technical_explanation": (
            f"Cross-module evidence score {score:.2f} combining {len(chain)} signals "
            f"(findings: {supporting_ids}). Association does not prove leakage; a legitimate "
            "dominant domain signal can also produce high univariate AUC."
        ),
        "recommended_verifications": [
            "Audit feature collection timestamps to confirm flagged columns are available strictly before the outcome.",
            "Deduplicate rows or split by entity/group ID before training and re-run NEUROVEIL.",
        ],
        "epistemic_note": ROOT_CAUSE_DISCLAIMER,
    }


def _candidate_covariate_shift(
    findings: list[Finding],
    sections: dict[str, Any],
    dataset: LoadedDataset,
    cache: PredictionCache,
) -> dict[str, Any] | None:
    """Evaluate candidate hypothesis: Train-vs-Test Covariate Shift."""
    drift_findings = _find_by_id(findings, "DATA-006")
    if not drift_findings:
        return None

    drifted = [
        d
        for d in sections.get("dataset_health", {}).get("drift", [])
        if d.get("drift_flag")
    ]
    if not drifted:
        return None

    chain: list[dict[str, Any]] = []
    supporting_ids = [drift_findings[0].id]
    top_drift = max(drifted, key=lambda d: float(d.get("psi") or 0.0))
    max_psi = float(top_drift.get("psi") or 0.0)
    score = 0.45 if max_psi >= 0.25 else 0.35

    chain.append(
        {
            "module": "dataset_inspector",
            "finding_id": drift_findings[0].id,
            "summary": (
                f"{len(drifted)} feature(s) drifted significantly between train and test "
                f"(top: '{top_drift['feature']}', PSI = {max_psi:.3f})."
            ),
            "metric": {
                "n_drifted": len(drifted),
                "top_feature": top_drift["feature"],
                "max_psi": round(max_psi, 4),
            },
        }
    )

    drifted_names = {d["feature"] for d in drifted}
    # Cross-check M4: are any drifted features important to the model?
    perm_block = sections.get("feature_importance", {}).get("permutation_importance", {})
    perm_rows = perm_block.get("features", []) if isinstance(perm_block, dict) else perm_block
    top_imp = [r["feature"] for r in perm_rows[:5]]
    important_drifted = [f for f in top_imp if f in drifted_names]
    if important_drifted:
        score += 0.25
        chain.append(
            {
                "module": "feature_importance",
                "finding_id": None,
                "summary": (
                    f"Drifted feature(s) {important_drifted} are among the model's top-5 "
                    "most important features, amplifying the risk of degraded test performance."
                ),
                "metric": {"important_drifted_features": important_drifted},
            }
        )

    # Cross-check M7 Error Tree & tail-shift Jaccard overlap with test errors
    jaccard_val: float | None = None
    p_raw: float | None = None
    if top_drift["feature"] in dataset.metadata.numeric_features:
        tr_vals = pd.to_numeric(dataset.X_train[top_drift["feature"]], errors="coerce").dropna()
        te_vals = pd.to_numeric(dataset.X_test[top_drift["feature"]], errors="coerce")
        if len(tr_vals) >= 10:
            q_lo, q_hi = float(np.quantile(tr_vals, 0.05)), float(np.quantile(tr_vals, 0.95))
            shifted_mask = ((te_vals < q_lo) | (te_vals > q_hi)).fillna(False).to_numpy(dtype=bool)
            err_mask = cache.test_is_error
            jaccard_val = round(_jaccard(shifted_mask, err_mask), 4)
            if shifted_mask.sum() >= 5 and err_mask.sum() >= 1:
                a = int(np.sum(shifted_mask & err_mask))
                b = int(np.sum(shifted_mask & ~err_mask))
                c = int(np.sum(~shifted_mask & err_mask))
                d_ct = int(np.sum(~shifted_mask & ~err_mask))
                _, p_val = fisher_exact([[a, b], [c, d_ct]], alternative="greater")
                p_raw = float(p_val)
                err_in_shift = a / max(1, a + b)
                err_outside = c / max(1, c + d_ct)
                if err_in_shift > err_outside and p_raw < 0.10:
                    score += 0.20
                    chain.append(
                        {
                            "module": "reliability",
                            "finding_id": None,
                            "summary": (
                                f"Test rows outside the 5th–95th training range of '{top_drift['feature']}' "
                                f"have a higher error rate ({err_in_shift:.1%} vs. {err_outside:.1%}, "
                                f"Jaccard = {jaccard_val:.3f})."
                            ),
                            "metric": {
                                "error_rate_shifted": round(err_in_shift, 4),
                                "error_rate_in_range": round(err_outside, 4),
                                "jaccard_overlap": jaccard_val,
                                "fisher_p": round(p_raw, 4),
                            },
                        }
                    )

    # Also check M3 generalization gap (PERF-003 = overfitting)
    overfit_findings = _find_by_id(findings, "PERF-003")
    if overfit_findings:
        supporting_ids.append(overfit_findings[0].id)
        score += 0.15
        chain.append(
            {
                "module": "performance",
                "finding_id": overfit_findings[0].id,
                "summary": "Performance Analyzer also detected a train–test generalization drop.",
                "metric": overfit_findings[0].evidence,
            }
        )

    score = min(1.0, round(score, 4))
    if score < _MIN_EVIDENCE_SCORE or len(chain) < _MIN_EVIDENCE_STEPS:
        return None

    return {
        "hypothesis_id": "HYP-SHIFT",
        "cause_type": "covariate_shift",
        "status": "candidate_association",
        "title": f"Candidate Cause: Covariate Shift in Key Feature(s) (e.g., '{top_drift['feature']}')",
        "evidence_score": score,
        "supporting_finding_ids": sorted(set(supporting_ids)),
        "evidence_chain": chain,
        "affected_slice": f"Shifted distribution of '{top_drift['feature']}'",
        "jaccard_overlap": jaccard_val,
        "p_value_raw": p_raw,
        "p_value_bh": None,
        "sample_size": len(dataset.X_test),
        "simple_explanation": (
            f"Important input features (especially '{top_drift['feature']}') look noticeably different "
            "in the test data compared with training data, and this shift coincides with model errors "
            "or a generalization drop. This is an observed association, not guaranteed causation."
        ),
        "technical_explanation": (
            f"Cross-module evidence score {score:.2f} linking BH-corrected drift (max PSI={max_psi:.3f}) "
            f"with model importance/error behavior across {len(chain)} signals."
        ),
        "recommended_verifications": [
            "Check how train and test splits were constructed (e.g., time split vs. random split).",
            "Collect recent labeled samples from the shifted regime and evaluate retraining or importance weighting.",
        ],
        "epistemic_note": ROOT_CAUSE_DISCLAIMER,
    }


def _candidate_data_scarcity(
    findings: list[Finding],
    sections: dict[str, Any],
    dataset: LoadedDataset,
) -> dict[str, Any] | None:
    """Evaluate candidate hypothesis: Subgroup Under-Representation / Data Scarcity."""
    fairness_sec = sections.get("fairness", {})
    err_tree = sections.get("reliability", {}).get("error_tree", {})
    chain: list[dict[str, Any]] = []
    supporting_ids: list[str] = []
    score = 0.0
    affected_slice = None
    sample_size = len(dataset.X_test)

    # Check sensitive attributes for severe train under-representation relative to test
    # ONLY when a reference training split exists (never fabricate under-representation on eval-only runs)
    if not dataset.metadata.has_train_split or len(dataset.X_train) == 0:
        return None

    raw_attrs = fairness_sec.get("attributes", {})
    attr_items = raw_attrs.items() if isinstance(raw_attrs, dict) else [(a.get("attribute"), a) for a in raw_attrs]
    for attr, _attr_block in attr_items:
        if not attr or attr not in dataset.X_train.columns:
            continue
        tr_counts = dataset.X_train[attr].astype(str).value_counts(normalize=True)
        te_counts = dataset.X_test[attr].astype(str).value_counts(normalize=True)
        for grp, te_share in te_counts.items():
            tr_share = float(tr_counts.get(grp, 0.0))
            tr_n = int((dataset.X_train[attr].astype(str) == grp).sum())
            if te_share >= 0.10 and (tr_share < te_share * 0.55 or tr_n < 40):
                score += 0.45
                affected_slice = f"{attr} == {grp}"
                sample_size = tr_n
                chain.append(
                    {
                        "module": "dataset_inspector",
                        "finding_id": None,
                        "summary": (
                            f"Subgroup '{attr} == {grp}' makes up {te_share:.1%} of test rows "
                            f"but only {tr_share:.1%} of training rows (n_train = {tr_n})."
                        ),
                        "metric": {
                            "attribute": attr,
                            "group": grp,
                            "train_share": round(tr_share, 4),
                            "test_share": round(float(te_share), 4),
                            "n_train": tr_n,
                        },
                    }
                )
                break
        if chain:
            break

    fair_findings = _find_by_id(findings, "FAIR-001") + _find_by_id(findings, "FAIR-002")
    if fair_findings:
        supporting_ids.append(fair_findings[0].id)
        score += 0.30
        chain.append(
            {
                "module": "fairness",
                "finding_id": fair_findings[0].id,
                "summary": fair_findings[0].simple_summary,
                "metric": fair_findings[0].evidence,
            }
        )

    cohorts = err_tree.get("failing_cohorts", [])
    rel3 = _find_by_id(findings, "REL-003")
    if cohorts and rel3:
        top_c = cohorts[0]
        supporting_ids.append(rel3[0].id)
        if affected_slice is None:
            affected_slice = top_c["rule_summary"]
        score += 0.20
        chain.append(
            {
                "module": "reliability",
                "finding_id": rel3[0].id,
                "summary": (
                    f"Error Tree isolated high-error cohort '{top_c['rule_summary']}' "
                    f"(error rate = {top_c['error_rate']:.1%}, lift = {top_c['error_lift']:.2f}x)."
                ),
                "metric": {
                    "rule": top_c["rule_summary"],
                    "error_rate": top_c["error_rate"],
                    "error_lift": top_c["error_lift"],
                },
            }
        )

    # Require actual scarcity signal (not just a generic fairness finding alone)
    has_scarcity_signal = any(c["module"] == "dataset_inspector" for c in chain)
    score = min(1.0, round(score, 4))
    if not has_scarcity_signal or score < _MIN_EVIDENCE_SCORE or len(chain) < _MIN_EVIDENCE_STEPS:
        return None

    return {
        "hypothesis_id": "HYP-SCARCITY",
        "cause_type": "data_scarcity_or_subgroup_underrepresentation",
        "status": "candidate_association",
        "title": f"Candidate Cause: Subgroup Under-Representation ({affected_slice})",
        "evidence_score": score,
        "supporting_finding_ids": sorted(set(supporting_ids)),
        "evidence_chain": chain,
        "affected_slice": affected_slice,
        "jaccard_overlap": None,
        "p_value_raw": None,
        "p_value_bh": None,
        "sample_size": sample_size,
        "simple_explanation": (
            f"The subgroup '{affected_slice}' is much rarer in the training data than in the test "
            "data, which coincides with fairness disparities or concentrated errors. Collecting more "
            "representative training examples for this group is a strong next experiment."
        ),
        "technical_explanation": (
            f"Cross-module evidence score {score:.2f} linking training-set subgroup scarcity "
            f"with downstream fairness/error-cohort disparities ({len(chain)} signals)."
        ),
        "recommended_verifications": [
            "Inspect per-group recall, FPR, and bootstrap CIs in the Fairness module.",
            "Test stratified resampling, sample reweighting, or targeted data collection for the under-represented subgroup.",
        ],
        "epistemic_note": ROOT_CAUSE_DISCLAIMER,
    }


def _candidate_missingness_bias(
    findings: list[Finding],
    sections: dict[str, Any],
    dataset: LoadedDataset,
    cache: PredictionCache,
) -> dict[str, Any] | None:
    """Evaluate candidate hypothesis: Informative or Biased Missingness."""
    miss_target_findings = _find_by_id(findings, "DATA-002")
    if not miss_target_findings:
        return None

    missing_rows = list(miss_target_findings[0].evidence.get("associated_features", []))
    if not missing_rows:
        raw_assoc = sections.get("dataset_health", {}).get("missingness_target_associations", [])
        missing_rows = [
            m
            for m in raw_assoc
            if m.get("p_value_bh") is not None
            and float(m["p_value_bh"]) < 0.05
            and abs(float(m.get("rate_difference", 0.0))) >= 0.05
        ]
    if not missing_rows:
        return None

    top_m = missing_rows[0]
    feat = top_m["feature"]
    chain: list[dict[str, Any]] = [
        {
            "module": "dataset_inspector",
            "finding_id": miss_target_findings[0].id,
            "summary": (
                f"Missingness in '{feat}' is statistically associated with the target label "
                f"(BH p = {top_m.get('p_value_bh', 1.0):.4g})."
            ),
            "metric": top_m,
        }
    ]
    score = 0.40
    jaccard_val = None
    p_raw = None

    if feat in dataset.X_test.columns:
        miss_mask = dataset.X_test[feat].isna().to_numpy(dtype=bool)
        err_mask = cache.test_is_error
        jaccard_val = round(_jaccard(miss_mask, err_mask), 4)
        if miss_mask.sum() >= 5 and err_mask.sum() >= 1:
            a = int(np.sum(miss_mask & err_mask))
            b = int(np.sum(miss_mask & ~err_mask))
            c = int(np.sum(~miss_mask & err_mask))
            d_ct = int(np.sum(~miss_mask & ~err_mask))
            _, p_val = fisher_exact([[a, b], [c, d_ct]], alternative="greater")
            p_raw = float(p_val)
            err_miss = a / max(1, a + b)
            err_pres = c / max(1, c + d_ct)
            if err_miss > err_pres:
                score += 0.30 if p_raw < 0.05 else 0.15
                chain.append(
                    {
                        "module": "reliability",
                        "finding_id": None,
                        "summary": (
                            f"Test rows with missing '{feat}' have error rate {err_miss:.1%} "
                            f"vs. {err_pres:.1%} when present (Jaccard = {jaccard_val:.3f})."
                        ),
                        "metric": {
                            "error_rate_missing": round(err_miss, 4),
                            "error_rate_present": round(err_pres, 4),
                            "jaccard_overlap": jaccard_val,
                            "fisher_p": round(p_raw, 4),
                        },
                    }
                )

    score = min(1.0, round(score, 4))
    if score < _MIN_EVIDENCE_SCORE or len(chain) < _MIN_EVIDENCE_STEPS:
        return None

    return {
        "hypothesis_id": "HYP-MISSINGNESS",
        "cause_type": "missingness_bias",
        "status": "candidate_association",
        "title": f"Candidate Cause: Informative Missingness in '{feat}'",
        "evidence_score": score,
        "supporting_finding_ids": [miss_target_findings[0].id],
        "evidence_chain": chain,
        "affected_slice": f"{feat} IS MISSING",
        "jaccard_overlap": jaccard_val,
        "p_value_raw": p_raw,
        "p_value_bh": None,
        "sample_size": int(dataset.X_test[feat].isna().sum()) if feat in dataset.X_test.columns else None,
        "simple_explanation": (
            f"Whether '{feat}' is blank is linked to both the target outcome and higher test error "
            "rates. Simple median/mode imputation can erase that signal."
        ),
        "technical_explanation": (
            f"Cross-module evidence score {score:.2f} linking significant missingness-target "
            f"association in '{feat}' with elevated test errors."
        ),
        "recommended_verifications": [
            "Audit why values are missing in upstream data pipelines (MCAR vs. MAR/MNAR).",
            "Test adding an explicit binary missingness-indicator feature alongside imputation.",
        ],
        "epistemic_note": ROOT_CAUSE_DISCLAIMER,
    }


def _candidate_miscalibration(
    findings: list[Finding],
    sections: dict[str, Any],
    n_test: int,
) -> dict[str, Any] | None:
    """Evaluate candidate hypothesis: Probability Miscalibration / Overconfidence."""
    cal_findings = _find_by_id(findings, "REL-001")
    hc_findings = _find_by_id(findings, "REL-002")
    if not cal_findings and not hc_findings:
        return None

    cal = sections.get("reliability", {}).get("calibration", {})
    hc = sections.get("reliability", {}).get("high_confidence_errors", {})
    chain: list[dict[str, Any]] = []
    supporting_ids: list[str] = []
    score = 0.0

    ece = cal.get("ece")
    if cal_findings and ece is not None:
        supporting_ids.append(cal_findings[0].id)
        score += 0.45 if float(ece) >= 0.15 else 0.35
        chain.append(
            {
                "module": "reliability",
                "finding_id": cal_findings[0].id,
                "summary": (
                    f"Model probabilities are poorly calibrated (ECE = {float(ece):.3f}, "
                    f"Brier = {cal.get('brier_score'):.3f})."
                ),
                "metric": {"ece": ece, "brier_score": cal.get("brier_score")},
            }
        )

    if hc_findings and hc.get("count", 0) > 0:
        supporting_ids.append(hc_findings[0].id)
        score += 0.35 if float(hc.get("rate_of_test", 0.0)) >= 0.08 else 0.25
        chain.append(
            {
                "module": "reliability",
                "finding_id": hc_findings[0].id,
                "summary": (
                    f"{hc['count']} test mistakes ({hc['rate_of_test']:.1%} of test) occurred "
                    f"at >= {hc['confidence_threshold']:.0%} predicted confidence."
                ),
                "metric": {
                    "high_conf_errors": hc["count"],
                    "rate_of_test": hc["rate_of_test"],
                },
            }
        )

    # Corroborate with elevated Log Loss in M3
    log_loss = sections.get("performance", {}).get("test_metrics", {}).get("log_loss")
    if log_loss is not None and float(log_loss) >= 0.50:
        score += 0.15
        chain.append(
            {
                "module": "performance",
                "finding_id": None,
                "summary": f"Elevated test Log Loss ({float(log_loss):.3f}) corroborates overconfident probability errors.",
                "metric": {"test_log_loss": round(float(log_loss), 4)},
            }
        )

    score = min(1.0, round(score, 4))
    if score < _MIN_EVIDENCE_SCORE or len(chain) < _MIN_EVIDENCE_STEPS:
        return None

    return {
        "hypothesis_id": "HYP-CALIBRATION",
        "cause_type": "local_miscalibration_or_overconfidence",
        "status": "candidate_association",
        "title": "Candidate Cause: Probability Miscalibration / Overconfidence",
        "evidence_score": score,
        "supporting_finding_ids": sorted(set(supporting_ids)),
        "evidence_chain": chain,
        "affected_slice": "High-confidence probability buckets",
        "jaccard_overlap": None,
        "p_value_raw": None,
        "p_value_bh": None,
        "sample_size": n_test,
        "simple_explanation": (
            "The model's probability scores do not match its real-world accuracy, and it is making "
            "mistakes with high stated confidence. This suggests probability calibration needs "
            "attention before using scores for risk ranking or decision thresholds."
        ),
        "technical_explanation": (
            f"Cross-module evidence score {score:.2f} combining ECE/Brier miscalibration with "
            f"high-confidence errors / elevated Log Loss ({len(chain)} signals)."
        ),
        "recommended_verifications": [
            "Inspect the reliability diagram to distinguish overconfidence vs. underconfidence.",
            "Fit Platt scaling (sigmoid) or isotonic calibration on a dedicated calibration split.",
        ],
        "epistemic_note": ROOT_CAUSE_DISCLAIMER,
    }


def _candidate_underfitting(
    findings: list[Finding],
    sections: dict[str, Any],
    n_test: int,
) -> dict[str, Any] | None:
    """Evaluate candidate hypothesis: Model Underfitting or Capacity Limit."""
    mod_findings = _find_by_id(findings, "MODEL-001") + _find_by_id(findings, "MODEL-002")
    perf_underfit = _find_by_id(findings, "PERF-004") + _find_by_id(findings, "PERF-005")
    if not mod_findings and not perf_underfit:
        return None

    chain: list[dict[str, Any]] = []
    supporting_ids: list[str] = []
    score = 0.0

    for mf in mod_findings[:2]:
        supporting_ids.append(mf.id)
        score += 0.40
        chain.append(
            {
                "module": "model_inspector",
                "finding_id": mf.id,
                "summary": mf.simple_summary,
                "metric": mf.evidence,
            }
        )

    for pf in perf_underfit[:2]:
        supporting_ids.append(pf.id)
        score += 0.35
        chain.append(
            {
                "module": "performance",
                "finding_id": pf.id,
                "summary": pf.simple_summary,
                "metric": pf.evidence,
            }
        )

    score = min(1.0, round(score, 4))
    if score < _MIN_EVIDENCE_SCORE or len(chain) < _MIN_EVIDENCE_STEPS:
        return None

    return {
        "hypothesis_id": "HYP-UNDERFIT",
        "cause_type": "model_underfitting_or_capacity_limit",
        "status": "candidate_association",
        "title": "Candidate Cause: Model Underfitting or Insufficient Capacity",
        "evidence_score": score,
        "supporting_finding_ids": sorted(set(supporting_ids)),
        "evidence_chain": chain,
        "affected_slice": "Global test set",
        "jaccard_overlap": None,
        "p_value_raw": None,
        "p_value_bh": None,
        "sample_size": n_test,
        "simple_explanation": (
            "The model performs poorly on both training and test data, or fails to beat a simple "
            "baseline. This points toward underfitting, weak features, or overly strong regularization."
        ),
        "technical_explanation": (
            f"Cross-module evidence score {score:.2f} linking baseline-comparison failure "
            f"with low train/test predictive metrics ({len(chain)} signals)."
        ),
        "recommended_verifications": [
            "Compare against higher-capacity non-linear models (e.g., HistGradientBoosting or Random Forest).",
            "Inspect feature engineering and check whether target labels contain substantial noise.",
        ],
        "epistemic_note": ROOT_CAUSE_DISCLAIMER,
    }


def synthesize_root_causes(
    findings: list[Finding],
    sections: dict[str, Any],
    dataset: LoadedDataset,
    cache: PredictionCache,
) -> RootCauseResult:
    """Run the deterministic Cross-Module Root-Cause Engine across M1–M7 outputs."""
    candidates_raw = [
        _candidate_leakage(findings, sections, n_train=len(dataset.X_train)),
        _candidate_covariate_shift(findings, sections, dataset, cache),
        _candidate_data_scarcity(findings, sections, dataset),
        _candidate_missingness_bias(findings, sections, dataset, cache),
        _candidate_miscalibration(findings, sections, n_test=len(dataset.X_test)),
        _candidate_underfitting(findings, sections, n_test=len(dataset.X_test)),
    ]
    hypotheses = [c for c in candidates_raw if c is not None]

    # Apply Benjamini-Hochberg across any candidate hypotheses with raw p-values
    p_indices = [i for i, h in enumerate(hypotheses) if h.get("p_value_raw") is not None]
    if p_indices:
        bh_vals = benjamini_hochberg([hypotheses[i]["p_value_raw"] for i in p_indices])
        for idx, p_bh in zip(p_indices, bh_vals, strict=True):
            hypotheses[idx]["p_value_bh"] = round(float(p_bh), 6) if p_bh is not None else None

    # Deterministic ranking: highest evidence_score first, then more steps, then hypothesis_id
    hypotheses.sort(
        key=lambda h: (-h["evidence_score"], -len(h["evidence_chain"]), h["hypothesis_id"])
    )
    for rank, hyp in enumerate(hypotheses, start=1):
        hyp["rank"] = rank

    # Emit Findings for the top-3 ranked candidate hypotheses
    rce_findings: list[Finding] = []
    for hyp in hypotheses[:3]:
        sev = Severity.CRITICAL if hyp["evidence_score"] >= 0.75 else Severity.WARNING
        rce_findings.append(
            Finding(
                id=f"RCE-00{hyp['rank']}",
                module="root_cause",
                severity=sev,
                title=hyp["title"],
                simple_summary=hyp["simple_explanation"],
                technical_detail=hyp["technical_explanation"],
                evidence={
                    "cause_type": hyp["cause_type"],
                    "status": hyp["status"],
                    "evidence_score": hyp["evidence_score"],
                    "supporting_finding_ids": hyp["supporting_finding_ids"],
                    "n_evidence_steps": len(hyp["evidence_chain"]),
                },
                affected_slice=hyp["affected_slice"],
                sample_size=hyp["sample_size"],
                confidence=hyp["evidence_score"],
                suggested_actions=hyp["recommended_verifications"],
            )
        )

    section = {
        "n_hypotheses": len(hypotheses),
        "hypotheses": hypotheses,
        "min_evidence_score": _MIN_EVIDENCE_SCORE,
        "min_evidence_steps": _MIN_EVIDENCE_STEPS,
        "disclaimer": ROOT_CAUSE_DISCLAIMER,
        "limitations": ROOT_CAUSE_LIMITATIONS,
    }
    return RootCauseResult(section=section, findings=rce_findings)
