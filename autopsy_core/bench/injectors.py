"""Six parameterized fault injectors with independent pre-scoring validation.

Each injector plants a known defect into a clean LoadedDataset (or wraps a
fitted ModelAdapter for probability miscalibration) and independently verifies
that the planted fault actually manifested before MODEL AUTOPSY is scored on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from autopsy_core.adapters.model_adapter import ModelAdapter
from autopsy_core.datasets.loaders import LoadedDataset, validate_binary_dataset
from autopsy_core.modules.reliability import compute_calibration_metrics


class TemperatureDistortedAdapter(ModelAdapter):
    """ModelAdapter wrapper that distorts predicted probabilities to plant miscalibration.

    Applies temperature sharpening plus an optional systematic logit bias so
    predicted probabilities diverge substantially from empirical accuracy.
    """

    def __init__(
        self,
        base_adapter: ModelAdapter,
        temperature: float = 0.25,
        logit_bias: float = 0.0,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive.")
        super().__init__(
            estimator=base_adapter.estimator,
            feature_names=base_adapter.feature_names,
            model_name=f"{base_adapter.model_name} (Temp={temperature:.2f}, Bias={logit_bias:+.2f})",
            training_time_sec=base_adapter.training_time_sec,
        )
        self._base = base_adapter
        self.temperature = float(temperature)
        self.logit_bias = float(logit_bias)

    def predict_proba_pos(self, X: pd.DataFrame) -> np.ndarray | None:
        base_p = self._base.predict_proba_pos(X)
        if base_p is None:
            return None
        eps = 1e-6
        clipped = np.clip(base_p, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped))
        shifted = logits / self.temperature + self.logit_bias
        distorted = 1.0 / (1.0 + np.exp(-np.clip(shifted, -30.0, 30.0)))
        return np.clip(distorted, 0.0, 1.0)


@dataclass
class InjectedScenario:
    """Result of applying a single fault injector plus its independent validation."""

    fault_id: str
    severity: float
    dataset: LoadedDataset
    adapter_override: ModelAdapter | None
    expected_finding_ids: list[str]
    expected_root_cause: str | None
    injector_validated: bool
    validation_metrics: dict[str, Any]


FAULT_INJECTORS: dict[str, dict[str, Any]] = {
    "noisy_target_leak": {
        "display_name": "Noisy Target Leak Feature",
        "expected_finding_ids": ["DATA-007"],
        "expected_root_cause": "target_or_feature_leakage",
        "description": "Adds a synthetic feature that mirrors the target with probability 0.5 + 0.49 * severity.",
    },
    "train_test_duplicates": {
        "display_name": "Train–Test Row Duplication",
        "expected_finding_ids": ["DATA-003"],
        "expected_root_cause": "target_or_feature_leakage",
        "description": "Copies a fraction of training rows verbatim into the test split.",
    },
    "subgroup_label_noise": {
        "display_name": "Subgroup Label Noise",
        "expected_finding_ids": ["REL-003", "REL-002", "FAIR-001"],
        "expected_root_cause": None,
        "description": "Flips test labels exclusively inside one subgroup to create localized errors.",
    },
    "subgroup_underrepresentation": {
        "display_name": "Subgroup Under-Representation",
        "expected_finding_ids": ["DATA-006", "FAIR-001", "RCE-001"],
        "expected_root_cause": "data_scarcity_or_subgroup_underrepresentation",
        "description": "Drops most training examples of one subgroup while keeping the test split intact.",
    },
    "test_covariate_shift": {
        "display_name": "Test Covariate Shift",
        "expected_finding_ids": ["DATA-006"],
        "expected_root_cause": "covariate_shift",
        "description": "Shifts top numeric features in X_test by multiple training standard deviations.",
    },
    "probability_miscalibration": {
        "display_name": "Probability Miscalibration (Overconfidence)",
        "expected_finding_ids": ["REL-001"],
        "expected_root_cause": "local_miscalibration_or_overconfidence",
        "description": "Distorts predicted probabilities with low-temperature logit sharpening (T < 0.25).",
    },
}


def _rebuild_dataset(
    base: LoadedDataset,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    suffix: str,
) -> LoadedDataset:
    target_col = base.metadata.target_col
    df_tr = X_train.reset_index(drop=True).copy()
    df_tr[target_col] = y_train.reset_index(drop=True).astype(int)
    df_te = X_test.reset_index(drop=True).copy()
    df_te[target_col] = y_test.reset_index(drop=True).astype(int)
    return validate_binary_dataset(
        df_train=df_tr,
        df_test=df_te,
        target_col=target_col,
        dataset_id=f"{base.metadata.dataset_id}__{suffix}",
        display_name=f"{base.metadata.display_name} ({suffix})",
        positive_label=1,
        sensitive_features=base.metadata.sensitive_features,
        caveats=base.metadata.caveats,
    )


def apply_fault_injector(
    fault_id: str,
    base_dataset: LoadedDataset,
    severity: float = 0.8,
    random_state: int = 42,
    base_adapter: ModelAdapter | None = None,
) -> InjectedScenario:
    """Apply one of the 6 fault injectors and independently verify the planted defect."""
    if fault_id not in FAULT_INJECTORS:
        raise ValueError(f"Unknown fault_id {fault_id!r}. Available: {sorted(FAULT_INJECTORS)}")
    if not (0.0 < severity <= 1.0):
        raise ValueError("severity must be in (0.0, 1.0].")

    rng = np.random.default_rng(random_state)
    spec = FAULT_INJECTORS[fault_id]
    X_tr = base_dataset.X_train.copy().reset_index(drop=True)
    X_te = base_dataset.X_test.copy().reset_index(drop=True)
    y_tr = base_dataset.y_train.copy().reset_index(drop=True)
    y_te = base_dataset.y_test.copy().reset_index(drop=True)

    if fault_id == "noisy_target_leak":
        # Continuous noisy copy of y so univariate ROC-AUC scales cleanly with severity
        noise_std = max(0.05, 0.90 * (1.0 - severity) + 0.08)
        X_tr["leaked_target_proxy"] = y_tr.to_numpy(dtype=float) + rng.normal(0.0, noise_std, size=len(y_tr))
        X_te["leaked_target_proxy"] = y_te.to_numpy(dtype=float) + rng.normal(0.0, noise_std, size=len(y_te))
        mutated = _rebuild_dataset(base_dataset, X_tr, X_te, y_tr, y_te, fault_id)
        auc_tr = float(roc_auc_score(y_tr, X_tr["leaked_target_proxy"]))
        return InjectedScenario(
            fault_id=fault_id,
            severity=severity,
            dataset=mutated,
            adapter_override=None,
            expected_finding_ids=spec["expected_finding_ids"],
            expected_root_cause=spec["expected_root_cause"],
            injector_validated=auc_tr >= 0.85,
            validation_metrics={"injected_train_auc": round(auc_tr, 4), "noise_std": round(noise_std, 4)},
        )

    if fault_id == "train_test_duplicates":
        n_copy = max(5, round(len(X_te) * (0.06 + 0.18 * severity)))
        copy_idx = rng.choice(len(X_tr), size=min(n_copy, len(X_tr)), replace=False)
        X_te_dup = pd.concat([X_te, X_tr.iloc[copy_idx]], ignore_index=True)
        y_te_dup = pd.concat([y_te, y_tr.iloc[copy_idx]], ignore_index=True)
        mutated = _rebuild_dataset(base_dataset, X_tr, X_te_dup, y_tr, y_te_dup, fault_id)
        tr_hashes = set(pd.util.hash_pandas_object(X_tr, index=False).tolist())
        te_hashes = pd.util.hash_pandas_object(X_te_dup, index=False).tolist()
        overlap_count = sum(1 for h in te_hashes if h in tr_hashes)
        return InjectedScenario(
            fault_id=fault_id,
            severity=severity,
            dataset=mutated,
            adapter_override=None,
            expected_finding_ids=spec["expected_finding_ids"],
            expected_root_cause=spec["expected_root_cause"],
            injector_validated=overlap_count >= len(copy_idx),
            validation_metrics={"copied_rows": len(copy_idx), "verified_overlap": overlap_count},
        )

    if fault_id == "subgroup_label_noise":
        sens_cols = base_dataset.metadata.sensitive_features
        if sens_cols and sens_cols[0] in X_te.columns:
            col = sens_cols[0]
            vals = X_te[col].astype(str)
            target_grp = max(vals.unique())
            grp_mask = (vals == target_grp).to_numpy(dtype=bool)
            slice_desc = f"{col} == {target_grp}"
        else:
            col = base_dataset.metadata.numeric_features[0]
            med = float(X_te[col].median())
            grp_mask = (X_te[col] > med).to_numpy(dtype=bool)
            slice_desc = f"{col} > {med:.3g}"

        flip_rate = 0.20 + 0.25 * severity
        grp_indices = np.flatnonzero(grp_mask)
        n_flip = max(3, round(len(grp_indices) * flip_rate))
        flip_idx = rng.choice(grp_indices, size=min(n_flip, len(grp_indices)), replace=False)
        y_te_noisy = y_te.copy()
        y_te_noisy.iloc[flip_idx] = 1 - y_te_noisy.iloc[flip_idx]
        mutated = _rebuild_dataset(base_dataset, X_tr, X_te, y_tr, y_te_noisy, fault_id)
        outside_flips = int((y_te_noisy.to_numpy()[~grp_mask] != y_te.to_numpy()[~grp_mask]).sum())
        actual_flips = int((y_te_noisy.to_numpy()[grp_mask] != y_te.to_numpy()[grp_mask]).sum())
        return InjectedScenario(
            fault_id=fault_id,
            severity=severity,
            dataset=mutated,
            adapter_override=None,
            expected_finding_ids=spec["expected_finding_ids"],
            expected_root_cause=spec["expected_root_cause"],
            injector_validated=(actual_flips >= 3 and outside_flips == 0),
            validation_metrics={
                "target_slice": slice_desc,
                "flipped_rows": actual_flips,
                "outside_flips": outside_flips,
            },
        )

    if fault_id == "subgroup_underrepresentation":
        sens_cols = base_dataset.metadata.sensitive_features
        if not sens_cols or sens_cols[0] not in X_tr.columns:
            raise ValueError("subgroup_underrepresentation requires a dataset with a sensitive feature.")
        col = sens_cols[0]
        vals_tr = X_tr[col].astype(str)
        target_grp = max(vals_tr.unique())
        is_grp = (vals_tr == target_grp).to_numpy(dtype=bool)
        grp_idx = np.flatnonzero(is_grp)
        other_idx = np.flatnonzero(~is_grp)
        keep_frac = max(0.06, 0.45 * (1.0 - severity) + 0.06)
        n_keep = max(10, round(len(grp_idx) * keep_frac))
        kept_grp = rng.choice(grp_idx, size=min(n_keep, len(grp_idx)), replace=False)
        keep_all = np.sort(np.concatenate([other_idx, kept_grp]))
        X_tr_sub = X_tr.iloc[keep_all].reset_index(drop=True)
        y_tr_sub = y_tr.iloc[keep_all].reset_index(drop=True)
        mutated = _rebuild_dataset(base_dataset, X_tr_sub, X_te, y_tr_sub, y_te, fault_id)
        orig_share = float(is_grp.mean())
        new_share = float((X_tr_sub[col].astype(str) == target_grp).mean())
        test_share = float((X_te[col].astype(str) == target_grp).mean())
        return InjectedScenario(
            fault_id=fault_id,
            severity=severity,
            dataset=mutated,
            adapter_override=None,
            expected_finding_ids=spec["expected_finding_ids"],
            expected_root_cause=spec["expected_root_cause"],
            injector_validated=(new_share < orig_share * 0.6 and abs(test_share - orig_share) < 0.08),
            validation_metrics={
                "target_group": f"{col} == {target_grp}",
                "orig_train_share": round(orig_share, 4),
                "new_train_share": round(new_share, 4),
                "test_share": round(test_share, 4),
            },
        )

    if fault_id == "test_covariate_shift":
        num_cols = base_dataset.metadata.numeric_features[:3]
        shift_sd = 1.0 + 2.0 * severity
        ks_stats: dict[str, float] = {}
        for col in num_cols:
            sd = float(pd.to_numeric(X_tr[col], errors="coerce").std())
            if np.isfinite(sd) and sd > 0:
                X_te[col] = pd.to_numeric(X_te[col], errors="coerce") + shift_sd * sd
                ks_val = float(ks_2samp(X_tr[col].dropna(), X_te[col].dropna()).statistic)
                ks_stats[col] = round(ks_val, 4)
        mutated = _rebuild_dataset(base_dataset, X_tr, X_te, y_tr, y_te, fault_id)
        max_ks = max(ks_stats.values()) if ks_stats else 0.0
        return InjectedScenario(
            fault_id=fault_id,
            severity=severity,
            dataset=mutated,
            adapter_override=None,
            expected_finding_ids=spec["expected_finding_ids"],
            expected_root_cause=spec["expected_root_cause"],
            injector_validated=max_ks >= 0.25,
            validation_metrics={"shifted_features": num_cols, "shift_sd": round(shift_sd, 3), "ks_stats": ks_stats},
        )

    if fault_id == "probability_miscalibration":
        if base_adapter is None:
            raise ValueError("probability_miscalibration requires a fitted base_adapter.")
        # Flatten logits (T > 1) and add a positive logit bias to create unmistakable
        # systematic overconfidence / probability miscalibration.
        temp = 1.5 + 1.0 * severity
        logit_bias = 1.2 + 1.8 * severity
        distorted_adapter = TemperatureDistortedAdapter(
            base_adapter, temperature=temp, logit_bias=logit_bias
        )
        base_p = base_adapter.predict_proba_pos(base_dataset.X_test)
        dist_p = distorted_adapter.predict_proba_pos(base_dataset.X_test)
        assert base_p is not None and dist_p is not None
        y_te_np = base_dataset.y_test.to_numpy(dtype=int)
        base_ece = float(compute_calibration_metrics(y_te_np, base_p)["ece"] or 0.0)
        dist_ece = float(compute_calibration_metrics(y_te_np, dist_p)["ece"] or 0.0)
        return InjectedScenario(
            fault_id=fault_id,
            severity=severity,
            dataset=base_dataset,
            adapter_override=distorted_adapter,
            expected_finding_ids=spec["expected_finding_ids"],
            expected_root_cause=spec["expected_root_cause"],
            injector_validated=(dist_ece >= 0.15 and dist_ece > base_ece + 0.05),
            validation_metrics={
                "temperature": round(temp, 4),
                "logit_bias": round(logit_bias, 4),
                "base_ece": round(base_ece, 4),
                "distorted_ece": round(dist_ece, 4),
            },
        )

    raise ValueError(f"Unhandled fault_id: {fault_id}")  # pragma: no cover
