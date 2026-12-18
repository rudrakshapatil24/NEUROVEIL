# NEUROVEIL — Technical Reference

> **Product:** NEUROVEIL — *See beyond the predictions.*  
> **Core Engine:** `autopsy_core` (UI-independent Python package; zero FastAPI or React imports)

This document describes the actual implemented behavior of every NEUROVEIL diagnostic engine, workflow, and export pipeline—without describing unimplemented algorithms.

---

## 1. Unified Model & Dataset Contracts

- **`ModelAdapter` (`autopsy_core/adapters/model_adapter.py`):** Wraps built-in trained models, custom CSV models, and BYOM uploaded models behind a single binary classification interface. Enforces binary `classes_` validation, maps `positive_class_label` to `{0, 1}`, aligns feature columns, detects `predict_proba` / `decision_function`, and extracts Model Card metadata.
- **`PredictionCache` (`autopsy_core/cache.py`):** Executes model inference once on `X_train` (when `has_train_split=True`) and `X_test`, sharing predicted labels and probabilities across M2, M3, M6, M7, and RCE.
- **Schemas (`autopsy_core/schemas/contracts.py`, `uploads.py`):** Pydantic v2 models lock all internal and HTTP payloads (`RunConfig`, `RunResult`, `Finding`, `TrustLevel`, `DiagnosticCapabilityItem`, etc.).

---

## 2. Diagnostic Modules (M1–M8) & Validation

### M1 — Dataset Profiling & Drift (`autopsy_core/modules/dataset_inspector.py`)
- **Purpose:** Surface data quality issues, leakage risks, duplicates, and train-vs-test distribution shifts.
- **Inputs:** `LoadedDataset` (`X_train`, `y_train`, `X_test`, `y_test`, `has_train_split`).
- **Processing:** Column-level missingness & Fisher/Chi-square missingness-vs-target tests (Benjamini–Hochberg adjusted), exact within-split duplicates and train↔test row overlap, constant/ID-like/outlier scans, class balance, numeric KS/PSI and categorical Chi-square/PSI drift tests (requiring both BH `p < 0.05` and effect size `>= 0.10`), and univariate ROC-AUC leakage scan (`>= 0.92`).
- **Outputs:** Column profiles, drift table, overlap stats, and severity-ranked `DATA-*` findings.
- **Limitations:** Univariate leakage scan is heuristic (a genuinely dominant domain feature can trigger `DATA-007`). Train-vs-test drift and overlap are marked unavailable when `has_train_split=False`.
- **Interpretation:** Investigate `DATA-003` (overlap) and `DATA-007` (leakage) before trusting high accuracy; pair drift p-values with PSI/KS magnitudes.

### M2 — Model Profiling & Baselines (`autopsy_core/modules/model_inspector.py`)
- **Purpose:** Verify preprocessing hygiene and compare the target model against simple reference baselines.
- **Inputs:** `ModelAdapter`, `LoadedDataset`, `PredictionCache`.
- **Processing:** Extracts Model Card (estimator family, hyperparameters, sklearn pipeline stages: imputer, scaler, `OneHotEncoder(handle_unknown='ignore')`). When `has_train_split=True`, fits `DummyClassifier(strategy='prior')` and a leak-free `LogisticRegression` baseline for metric deltas.
- **Outputs:** Model Card, pipeline hygiene flags, baseline comparison table, and `MOD-*` findings.
- **Limitations:** Reference baselines are unavailable in evaluation-only BYOM (`has_train_split=False`).
- **Interpretation:** A complex model that barely beats a simple `LogisticRegression` baseline may not justify its added complexity or calibration risk.

### M3 — Performance Analyzer (`autopsy_core/modules/performance.py`)
- **Purpose:** Evaluate discrimination, threshold sensitivity, uncertainty, and train-vs-test generalization.
- **Inputs:** `PredictionCache`, decision threshold, `bootstrap_resamples`, `random_state`.
- **Processing:** Computes Accuracy, Precision, Recall, F1, Specificity, Balanced Accuracy, ROC-AUC, PR-AUC, Log Loss, Brier score, confusion matrix, ROC/PR curves, threshold sweep, and stratified percentile bootstrap 95% confidence intervals (verified `< 1e-12` vs scikit-learn).
- **Outputs:** Test & train metrics (when available), CI bounds, ROC/PR curve points, threshold curve, and `PERF-*` findings.
- **Limitations:** Bootstrap CIs assume i.i.d. data and can be noisy for `n < 50` or minority class `< 15`. Thresholds tuned on the test set carry mild optimistic bias.
- **Interpretation:** Use PR-AUC and threshold sweeps alongside ROC-AUC on imbalanced datasets; inspect train-vs-test gaps for overfitting.

### M4 — Global Explainability: Permutation, SHAP, PDP & ICE (`autopsy_core/modules/feature_importance.py`)
- **Purpose:** Quantify global feature reliance, marginal feature effects, heterogeneity across rows, and collinearity.
- **Inputs:** `ModelAdapter`, `LoadedDataset`, `shap_eval_cap`, `random_state`.
- **Processing:**
  - **Permutation Importance:** Batched repeat permutation scoring on held-out data with mean/std variability.
  - **Global SHAP:** Automatic `TreeSHAP` (for tree ensembles) or `KernelSHAP` fallback, aggregating one-hot encoded contributions back to raw input features (local additivity verified `< 1e-4`), with bounded LRU caching keyed by model behavior SHA.
  - **PDP & ICE:** Batched Partial Dependence curves plus Individual Conditional Expectation trajectories for top features.
  - **Correlation Clusters:** Pearson correlation grouping (`|r| >= 0.80`) to warn when attribution may split across collinear features.
- **Outputs:** Ranked feature importances, SHAP summary data, PDP/ICE series, correlation clusters, and `XAI-*` findings.
- **Limitations:** `RandomForestClassifier` TreeSHAP explains probability space while `HistGradientBoostingClassifier` explains log-odds margin. Correlated features can dilute individual importance scores.
- **Interpretation:** Compare permutation importance against SHAP and inspect ICE spread to see whether a feature's effect is uniform or subgroup-dependent.

### M5 — Local Row Investigator & Explanation Trust Indicator (`autopsy_core/modules/local_investigator.py`)
- **Purpose:** Explain individual predictions on demand and quantify how consistent/stable the local explanation is.
- **Inputs:** `RunArtifacts`, `row_index`.
- **Processing:** Computes Local SHAP waterfall, 5-seed LIME with categorical/NaN handling, and the **Explanation Trust Indicator** (`High` / `Medium` / `Low`) combining: (1) SHAP vs. LIME top-$k$ feature & sign agreement, (2) 5-seed LIME stability, (3) order-invariant k-NN OOD distance percentile against `X_train`, and (4) correlated-feature cluster warnings.
- **Outputs:** Per-row SHAP & LIME attributions, trust level, component scores, and mandatory non-proof disclaimer.
- **Limitations:** Measures consistency and in-distribution support—**never** proof of causal or factual correctness. Capped at `Medium` in evaluation-only BYOM (`has_train_split=False`) because training-distribution OOD cannot be checked.
- **Interpretation:** Treat `Low` trust as a signal to inspect OOD distance or feature collinearity rather than taking a single waterfall chart at face value.

### M6 — Fairness Diagnostics (`autopsy_core/modules/fairness.py`)
- **Purpose:** Measure subgroup performance and error-rate disparities across user-selected sensitive attributes.
- **Inputs:** `PredictionCache`, sensitive feature columns, `min_subgroup_size` (default `30`).
- **Processing:** Uses Fairlearn `MetricFrame` to compute Demographic Parity Difference, Disparate Impact Ratio, Equalized Odds Difference, TPR/FPR gaps, subgroup sample sizes, and bootstrap 95% CIs. Suppresses headline disparity claims for subgroups below `min_subgroup_size`.
- **Outputs:** Per-attribute subgroup tables, disparity gaps, Assistive vs. Punitive metric guidance, and `FAIR-*` findings.
- **Limitations:** Never reduces fairness to a single universal score (fairness impossibility theorems). Cannot prove a model is "fair" or detect unmeasured proxy discrimination.
- **Interpretation:** Choose the primary disparity metric based on deployment harm (TPR gap for assistive decisions; FPR gap for punitive decisions).

### M7 — Reliability Diagnostics (`autopsy_core/modules/reliability.py`)
- **Purpose:** Assess probability calibration, high-confidence failures, error cohorts, and perturbation stability.
- **Inputs:** `PredictionCache`, `ModelAdapter`, `LoadedDataset`.
- **Processing:** Uniform-bin reliability diagram, ECE/MCE/Brier score, confidence buckets, high-confidence error extraction, shallow Error Tree cohort discovery, and Gaussian noise-flip prediction robustness.
- **Outputs:** Calibration curve, error cohorts, flip rates, and `REL-*` findings.
- **Limitations:** In evaluation-only BYOM, noise-flip perturbation scales fall back to the evaluation split (explicitly disclosed).
- **Interpretation:** High ROC-AUC with high ECE means ranking is strong but raw probabilities should be calibrated before threshold- or risk-based decisions.

### Cross-Module Root-Cause Engine (`autopsy_core/modules/root_cause.py`)
- **Purpose:** Synthesize deterministic failure hypotheses across M1–M7.
- **Inputs:** Outputs and findings from M1–M7.
- **Processing:** Evaluates 6 candidate failure mechanisms using Jaccard slice overlap, Fisher's exact tests with Benjamini–Hochberg correction, and a mandatory **`>= 2` corroborating evidence gate**.
- **Outputs:** Ranked `RCE-*` association hypotheses with supporting evidence steps.
- **Limitations:** Observational cross-module synthesis cannot prove causation; isolated single-module signals are intentionally not elevated to keep clean-control FPR at `0.0%`.
- **Interpretation:** Use ranked hypotheses as prioritized investigation leads, then verify with domain knowledge.

### Autopsy Bench (`autopsy_core/bench/injectors.py`, `runner.py`)
- **Purpose:** Empirically validate whether NEUROVEIL's detectors actually catch known planted faults without triggering false alarms on clean controls.
- **Inputs:** `dataset_id`, `model_type`, `seeds` (capped `1–10` via API), `severity`.
- **Processing:** Runs 6 independently pre-validated fault injectors (`noisy_target_leak`, `train_test_duplicates`, `subgroup_label_noise`, `subgroup_underrepresentation`, `test_covariate_shift`, `probability_miscalibration`) plus clean control runs.
- **Outputs:** Detector Recall, Root-Cause Top-1/Top-3 accuracy, clean-control FPR, and per-injector validation evidence (see [Autopsy Bench Results](AUTOPSY_BENCH_RESULTS.md)).
- **Limitations:** Synthetic planted-fault benchmarks measure controlled sensitivity at chosen severities and do not guarantee identical recall on arbitrary real-world datasets.

---

## 3. Custom CSV, BYOM & Offline Report Generation

- **Custom CSV Pipeline (`autopsy_core/datasets/csv_loader.py`):** Enforces `25 MB` / `100,000` rows / `500` cols caps, UTF-8/Latin-1 fallback, automatic exclusion of 100%-missing feature columns (surfaced as caveats), strict binary target validation, stratified train/test splitting, and leak-free `ColumnTransformer` fitting strictly on `X_train` (`max_categories=50`).
- **BYOM Loader (`autopsy_core/adapters/model_loader.py`):** Enforces `50 MB` file cap, ZIP-bomb checks (`<= 5,000` entries, `<= 250 MB` uncompressed), exact 17-type `TRUSTED_SKOPS_TYPES` allowlist, server-disabled unsafe pickle (`ALLOW_UNSAFE_PICKLE=false`), and a 7-point compatibility check + 5-row dry-run inference probe.
- **M8 Offline Report Generator (`autopsy_core/report/generator.py`):** Renders Jinja2-autoescaped self-contained HTML reports (`autopsy_report.html.j2`, inline SVGs, embedded base64 logo, zero external CDNs, Windows-safe filenames) and strict JSON (`allow_nan=False`) with SHA-256 provenance.
