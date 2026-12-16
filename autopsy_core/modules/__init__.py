"""Diagnostic analyzer modules for MODEL AUTOPSY.

Phase 2 modules:
- M1: dataset_inspector (data quality, missingness, duplicates, drift+BH, leakage scan)
- M2: model_inspector (model card, pipeline inspection, majority & logistic baselines)
- M3: performance (binary metrics, stratified bootstrap CIs, threshold sweep, overfit/underfit)

Phase 3 modules:
- M4: feature_importance (permutation importance, auto TreeSHAP/KernelSHAP, PDP+ICE, correlation clusters)
- M5: local_investigator (local SHAP waterfall, LIME, Explanation Trust Indicator)
- M6: fairness (Fairlearn MetricFrame, DP/DI/EO, bootstrap CIs, small-n suppression, assistive/punitive guide)
- M7: reliability (calibration ECE/Brier, reliability curve, confidence buckets, high-conf errors, Error Tree, noise-flip)
"""

from autopsy_core.modules.dataset_inspector import (
    benjamini_hochberg,
    compute_categorical_psi,
    compute_numeric_psi,
    inspect_dataset,
)
from autopsy_core.modules.fairness import analyze_fairness
from autopsy_core.modules.feature_importance import (
    analyze_feature_importance,
    clear_shap_cache,
    compute_correlation_clusters,
    compute_pdp_ice,
    compute_permutation_importance,
    compute_shap_for_rows,
)
from autopsy_core.modules.local_investigator import (
    TRUST_INDICATOR_DISCLAIMER,
    compute_agreement_metrics,
    compute_knn_ood_percentile,
    compute_lime_stability,
    explain_row,
)
from autopsy_core.modules.model_inspector import inspect_model
from autopsy_core.modules.performance import (
    analyze_performance,
    compute_binary_metrics,
)
from autopsy_core.modules.reliability import (
    analyze_reliability,
    build_error_tree,
    compute_calibration_metrics,
    compute_confidence_buckets,
    compute_noise_flip_robustness,
    detect_high_confidence_errors,
)
from autopsy_core.modules.root_cause import (
    ROOT_CAUSE_DISCLAIMER,
    RootCauseResult,
    synthesize_root_causes,
)

__all__ = [
    "ROOT_CAUSE_DISCLAIMER",
    "TRUST_INDICATOR_DISCLAIMER",
    "RootCauseResult",
    "analyze_fairness",
    "analyze_feature_importance",
    "analyze_performance",
    "analyze_reliability",
    "benjamini_hochberg",
    "build_error_tree",
    "clear_shap_cache",
    "compute_agreement_metrics",
    "compute_binary_metrics",
    "compute_calibration_metrics",
    "compute_categorical_psi",
    "compute_confidence_buckets",
    "compute_correlation_clusters",
    "compute_knn_ood_percentile",
    "compute_lime_stability",
    "compute_noise_flip_robustness",
    "compute_numeric_psi",
    "compute_pdp_ice",
    "compute_permutation_importance",
    "compute_shap_for_rows",
    "detect_high_confidence_errors",
    "explain_row",
    "inspect_dataset",
    "inspect_model",
    "synthesize_root_causes",
]
