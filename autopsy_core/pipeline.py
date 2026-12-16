"""End-to-end deterministic diagnostic orchestrator for MODEL AUTOPSY.

Phase 3 wires M1–M4, M6, and M7 into `run_autopsy` over ModelAdapter and
PredictionCache, while keeping expensive per-row M5 (Local SHAP + 5-seed LIME +
Explanation Trust Indicator) on-demand via `explain_row` / `RunArtifacts` so
batch runs and HTTP request paths stay fast and responsive.

Completely independent of FastAPI and frontend code.
"""

from __future__ import annotations

import platform
import secrets
from dataclasses import dataclass
from typing import Any

import fairlearn
import joblib
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import skops

import autopsy_core
from autopsy_core.adapters import DemoTrainer, ModelAdapter, build_diagnostic_capabilities
from autopsy_core.cache import PredictionCache
from autopsy_core.datasets import LoadedDataset, load_builtin_dataset
from autopsy_core.exceptions import UnsupportedTaskError
from autopsy_core.modules import (
    TRUST_INDICATOR_DISCLAIMER,
    analyze_fairness,
    analyze_feature_importance,
    analyze_performance,
    analyze_reliability,
    explain_row,
    inspect_dataset,
    inspect_model,
    synthesize_root_causes,
)
from autopsy_core.schemas import (
    Finding,
    RunConfig,
    RunMetadata,
    RunResult,
    Severity,
    TaskType,
)

_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.WARNING: 1,
    Severity.INFO: 2,
}


@dataclass
class RunArtifacts:
    """In-memory diagnostic bundle enabling fast on-demand M5 row explanations."""

    result: RunResult
    dataset: LoadedDataset
    adapter: ModelAdapter
    cache: PredictionCache

    def explain_row(self, row_index: int, top_k: int = 5) -> dict[str, Any]:
        """Run on-demand M5 Local Investigator for a specific test row."""
        corr_clusters = (
            self.result.sections.get("feature_importance", {}).get("correlation_clusters")
        )
        local_res = explain_row(
            adapter=self.adapter,
            dataset=self.dataset,
            row_index=row_index,
            cache=self.cache,
            correlation_clusters=corr_clusters,
            shap_max_background=self.result.config.shap_max_background,
            lime_num_samples=self.result.config.lime_num_samples,
            lime_n_seeds=self.result.config.lime_n_seeds,
            top_k=top_k,
            random_state=self.result.config.random_state,
        )
        return {
            "explanation": local_res.section,
            "findings": [f.model_dump() for f in local_res.findings],
        }


def _sort_findings(findings: list[Finding]) -> list[Finding]:
    """Sort findings deterministically: CRITICAL -> WARNING -> INFO, then by id & title."""
    return sorted(
        findings,
        key=lambda f: (_SEVERITY_ORDER[f.severity], f.id, f.title),
    )


def run_autopsy_with_artifacts(
    config: RunConfig,
    dataset: LoadedDataset | None = None,
    adapter: ModelAdapter | None = None,
    run_id: str | None = None,
) -> RunArtifacts:
    """Execute the full MODEL AUTOPSY pipeline (M1–M4, M6–M7) and return RunArtifacts."""
    if config.task_type != TaskType.BINARY_CLASSIFICATION:
        raise UnsupportedTaskError(
            f"Task type {config.task_type.value!r} is not supported in v1. "
            "NEUROVEIL v1 supports binary_classification only."
        )

    if dataset is None:
        dataset = load_builtin_dataset(
            dataset_id=config.dataset_id,
            test_size=config.test_size,
            random_state=config.random_state,
            sensitive_features=config.sensitive_features,
        )

    if adapter is None:
        adapter = DemoTrainer.train(
            dataset=dataset,
            model_type=config.model_type,
            random_state=config.random_state,
        )

    cache = PredictionCache.build(
        adapter=adapter,
        dataset=dataset,
        decision_threshold=config.decision_threshold,
    )

    # Execute Phase 2 core diagnostic modules (M1 -> M2 -> M3)
    m1 = inspect_dataset(dataset=dataset, random_state=config.random_state)
    m2 = inspect_model(
        adapter=adapter,
        dataset=dataset,
        cache=cache,
        random_state=config.random_state,
    )
    m3 = analyze_performance(
        cache=cache,
        n_bootstrap=config.n_bootstrap,
        random_state=config.random_state,
    )

    # Execute Phase 3 modules (M4 -> M6 -> M7); M5 is invoked on-demand per row
    m4 = analyze_feature_importance(
        adapter=adapter,
        dataset=dataset,
        shap_max_background=config.shap_max_background,
        shap_max_eval_rows=config.shap_max_eval_rows,
        random_state=config.random_state,
    )
    m6 = analyze_fairness(
        dataset=dataset,
        cache=cache,
        sensitive_features=config.sensitive_features,
        min_subgroup_size=config.min_subgroup_size,
        n_bootstrap=config.n_bootstrap,
        random_state=config.random_state,
    )
    m7 = analyze_reliability(
        adapter=adapter,
        dataset=dataset,
        cache=cache,
        random_state=config.random_state,
    )

    # Surface deterministic suggested rows (worst high-conf errors, else first test rows) for M5 UI
    hc_top = m7.section.get("high_confidence_errors", {}).get("top_errors", [])
    suggested_rows = [int(e["row_index"]) for e in hc_top[:5]]
    if not suggested_rows and len(dataset.X_test) > 0:
        suggested_rows = list(range(min(5, len(dataset.X_test))))

    pre_rce_findings = (
        m1.findings + m2.findings + m3.findings + m4.findings + m6.findings + m7.findings
    )
    sections_dict: dict[str, Any] = {
        "capabilities": [
            c.model_dump()
            for c in build_diagnostic_capabilities(
                has_train_split=dataset.metadata.has_train_split,
                has_labels=dataset.metadata.has_labels,
                supports_predict_proba=adapter.supports_predict_proba,
            )
        ],
        "prediction_summary": {
            "n_train": len(cache.y_train_true),
            "n_test": len(cache.y_test_true),
            "n_test_errors": int(cache.test_is_error.sum()),
            "n_test_fp": int(cache.test_fp_mask.sum()),
            "n_test_fn": int(cache.test_fn_mask.sum()),
            "decision_threshold": cache.decision_threshold,
        },
        "dataset_health": m1.section,
        "model_inspection": m2.section,
        "performance": m3.section,
        "feature_importance": m4.section,
        "local_investigator": {
            "mode": "on_demand",
            "n_test_rows": len(dataset.X_test),
            "suggested_row_indices": suggested_rows,
            "lime_n_seeds": config.lime_n_seeds,
            "lime_num_samples": config.lime_num_samples,
            "disclaimer": TRUST_INDICATOR_DISCLAIMER,
        },
        "fairness": m6.section,
        "reliability": m7.section,
    }
    rce = synthesize_root_causes(
        findings=pre_rce_findings,
        sections=sections_dict,
        dataset=dataset,
        cache=cache,
    )
    sections_dict["root_causes"] = rce.section
    all_findings = _sort_findings(pre_rce_findings + rce.findings)

    run_meta = RunMetadata(
        run_id=run_id or secrets.token_hex(16),
        random_state=config.random_state,
        python_version=platform.python_version(),
        library_versions={
            "autopsy_core": autopsy_core.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "skops": skops.__version__,
            "joblib": joblib.__version__,
            "shap": shap.__version__,
            "fairlearn": fairlearn.__version__,
        },
        train_sha256=dataset.metadata.train_sha256,
        test_sha256=dataset.metadata.test_sha256,
    )

    result = RunResult(
        metadata=run_meta,
        config=config,
        dataset=dataset.metadata,
        model=adapter.extract_metadata(),
        findings=all_findings,
        sections=sections_dict,
    )
    return RunArtifacts(result=result, dataset=dataset, adapter=adapter, cache=cache)


def run_autopsy(
    config: RunConfig,
    dataset: LoadedDataset | None = None,
    adapter: ModelAdapter | None = None,
    run_id: str | None = None,
) -> RunResult:
    """Execute the MODEL AUTOPSY diagnostic pipeline and return RunResult."""
    return run_autopsy_with_artifacts(
        config=config,
        dataset=dataset,
        adapter=adapter,
        run_id=run_id,
    ).result
