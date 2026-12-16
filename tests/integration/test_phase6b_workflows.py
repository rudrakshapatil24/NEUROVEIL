"""Sub-phase 6B integration, oracle, and reproducibility tests for Workflows A & B."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as skops_io
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from autopsy_core.adapters import DemoTrainer, ModelAdapter, load_model_securely
from autopsy_core.datasets import load_byom_evaluation_dataset, load_custom_binary_dataset
from autopsy_core.modules import TRUST_INDICATOR_DISCLAIMER
from autopsy_core.pipeline import run_autopsy_with_artifacts
from autopsy_core.report import export_run_json, render_html_report
from autopsy_core.schemas import RunConfig


def _build_synthetic_csv(path: Path, n: int = 180, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    x3 = rng.normal(0.0, 1.0, n)
    grp = rng.choice(["Group_A", "Group_B"], size=n, p=[0.55, 0.45])
    logit = 1.6 * x1 - 1.1 * x2 + rng.normal(0.0, 0.4, n)
    y = np.where(logit > 0.0, "approved", "denied")
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "group": grp, "outcome": y})
    df.to_csv(path, index=False)
    return df


def _strip_volatile(payload: dict) -> dict:
    clean = dict(payload)
    meta = dict(clean["metadata"])
    meta.pop("run_id", None)
    meta.pop("created_at_utc", None)
    clean["metadata"] = meta
    model = dict(clean["model"])
    model.pop("training_time_sec", None)
    clean["model"] = model
    sections = dict(clean["sections"])
    if "model_inspection" in sections and "model_card" in sections["model_inspection"]:
        mi = dict(sections["model_inspection"])
        mc = dict(mi["model_card"])
        mc.pop("training_time_sec", None)
        mi["model_card"] = mc
        sections["model_inspection"] = mi
    clean["sections"] = sections
    return clean


def test_workflow_a_custom_csv_end_to_end_reproducible_and_offline_report(tmp_path: Path) -> None:
    csv_path = tmp_path / "custom.csv"
    _build_synthetic_csv(csv_path, n=180, seed=42)

    cfg = RunConfig(
        dataset_id="custom_csv",
        model_type="random_forest",
        workflow="custom_train",
        random_state=42,
        n_bootstrap=60,
        shap_max_eval_rows=60,
        shap_max_background=50,
        sensitive_features=["group"],
    )

    ds1 = load_custom_binary_dataset(
        csv_path, target_col="outcome", positive_label="approved", sensitive_features=["group"], random_state=42
    )
    ad1 = DemoTrainer.train(ds1, model_type="random_forest", random_state=42, max_categories=50)
    art1 = run_autopsy_with_artifacts(cfg, dataset=ds1, adapter=ad1, run_id="run1")

    ds2 = load_custom_binary_dataset(
        csv_path, target_col="outcome", positive_label="approved", sensitive_features=["group"], random_state=42
    )
    ad2 = DemoTrainer.train(ds2, model_type="random_forest", random_state=42, max_categories=50)
    art2 = run_autopsy_with_artifacts(cfg, dataset=ds2, adapter=ad2, run_id="run2")

    assert _strip_volatile(art1.result.model_dump()) == _strip_volatile(art2.result.model_dump())
    assert art1.result.dataset.source == "custom_csv"
    assert art1.result.dataset.has_train_split is True
    assert "skops" in art1.result.metadata.library_versions

    row_exp = art1.explain_row(0)
    assert row_exp["explanation"]["trust_indicator"]["training_ood_available"] is True
    assert row_exp["explanation"]["trust_indicator"]["disclaimer"] == TRUST_INDICATOR_DISCLAIMER

    html_doc = render_html_report(art1.result)
    assert "NEUROVEIL" in html_doc
    assert "See beyond the predictions." in html_doc
    assert "custom_csv" in html_doc
    json_str = export_run_json(art1.result)
    assert '"custom_csv"' in json_str


def test_workflow_b_eval_only_byom_is_honest_and_matches_oracle(tmp_path: Path) -> None:
    train_df = _build_synthetic_csv(tmp_path / "train.csv", n=160, seed=10)
    eval_df = _build_synthetic_csv(tmp_path / "eval.csv", n=120, seed=99)

    features = ["x1", "x2", "x3", "group"]
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), ["x1", "x2", "x3"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["group"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(random_state=42))]).fit(
        train_df[features], train_df["outcome"]
    )
    model_path = tmp_path / "user_model.skops"
    skops_io.dump(pipe, model_path)

    # Direct in-memory oracle
    pos_idx = list(pipe.classes_).index("approved")
    oracle_proba = pipe.predict_proba(eval_df[features])[:, pos_idx]
    oracle_y = (eval_df["outcome"] == "approved").astype(int).to_numpy()
    oracle_auc = float(roc_auc_score(oracle_y, oracle_proba))
    oracle_brier = float(brier_score_loss(oracle_y, oracle_proba))

    # Load via secure BYOM loader (eval-only, NO train CSV passed)
    model_art = load_model_securely(model_path)
    ds_eval = load_byom_evaluation_dataset(
        tmp_path / "eval.csv",
        target_col="outcome",
        feature_columns=features,
        positive_label="approved",
        sensitive_features=["group"],
    )
    adapter = ModelAdapter(
        estimator=model_art.estimator,
        feature_names=features,
        model_name="Uploaded Logistic Pipeline",
        positive_class_label="approved",
        source="byom_skops",
        model_sha256=model_art.sha256,
        security_warnings=model_art.warnings,
    )
    cfg = RunConfig(
        dataset_id="byom_eval",
        model_type="byom_skops",
        workflow="byom",
        random_state=42,
        n_bootstrap=60,
        shap_max_eval_rows=60,
        shap_max_background=50,
        sensitive_features=["group"],
    )
    art = run_autopsy_with_artifacts(cfg, dataset=ds_eval, adapter=adapter, run_id="byom1")
    res = art.result

    # 1. Exact oracle match on evaluation metrics (< 1e-12)
    tm = res.sections["performance"]["test_metrics"]
    assert abs(tm["roc_auc"] - oracle_auc) < 1e-12
    assert abs(tm["brier_score"] - oracle_brier) < 1e-12

    # 2. Honest evaluation-only unavailability (zero fabricated drift/baselines/gaps)
    assert res.dataset.has_train_split is False
    assert res.sections["dataset_health"]["drift_available"] is False
    assert res.sections["dataset_health"]["drift"] == []
    assert res.sections["dataset_health"]["duplicates"]["train_test_overlap_available"] is False
    assert res.sections["model_inspection"]["baselines"]["available"] is False
    assert res.sections["model_inspection"]["baselines"]["majority_class"]["metrics"] is None
    assert res.sections["performance"]["train_metrics"]["n_samples"] == 0
    assert res.sections["performance"]["generalization_gaps"]["roc_auc"]["point"] is None

    # 3. Honest M5 Row Investigator: training OOD marked unavailable, trust capped at <= MEDIUM
    row_exp = art.explain_row(0)
    ti = row_exp["explanation"]["trust_indicator"]
    assert ti["training_ood_available"] is False
    assert ti["ood"]["available"] is False
    assert ti["ood"]["ood_percentile"] is None
    assert ti["trust_level"] in ("medium", "low")
    assert ti["disclaimer"] == TRUST_INDICATOR_DISCLAIMER

    # 4. Offline HTML report includes eval-only notice & model SHA-256
    html_doc = render_html_report(res)
    assert "Evaluation-Only BYOM Run" in html_doc
    assert model_art.sha256[:16] in html_doc


def test_workflow_b_with_reference_train_csv_unlocks_full_diagnostics(tmp_path: Path) -> None:
    train_df = _build_synthetic_csv(tmp_path / "train.csv", n=140, seed=1)
    _build_synthetic_csv(tmp_path / "eval.csv", n=100, seed=2)

    features = ["x1", "x2", "x3"]
    clf = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1).fit(
        train_df[features], (train_df["outcome"] == "approved").astype(int)
    )
    model_path = tmp_path / "rf.skops"
    skops_io.dump(clf, model_path)

    model_art = load_model_securely(model_path)
    ds = load_byom_evaluation_dataset(
        tmp_path / "eval.csv",
        train_path=tmp_path / "train.csv",
        target_col="outcome",
        feature_columns=features,
        positive_label="approved",
    )
    adapter = ModelAdapter(
        estimator=model_art.estimator,
        feature_names=features,
        positive_class_label="1",
        source="byom_skops",
        model_sha256=model_art.sha256,
    )
    cfg = RunConfig(
        dataset_id="byom_with_train",
        model_type="byom_skops",
        workflow="byom",
        random_state=42,
        n_bootstrap=50,
        shap_max_eval_rows=50,
        shap_max_background=40,
    )
    art = run_autopsy_with_artifacts(cfg, dataset=ds, adapter=adapter, run_id="byom2")
    assert art.result.dataset.has_train_split is True
    assert art.result.sections["dataset_health"]["drift_available"] is True
    assert len(art.result.sections["dataset_health"]["drift"]) == 3
    assert art.result.sections["model_inspection"]["baselines"]["available"] is True
    assert art.result.sections["performance"]["generalization_gaps"]["roc_auc"]["point"] is not None
