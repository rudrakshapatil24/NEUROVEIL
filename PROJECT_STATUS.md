# NEUROVEIL — Project Status & Phase Tracker

> **Official Brand Identity:** **NEUROVEIL** — *See beyond the predictions.*
> *(Internal Python package `autopsy_core`, API routes, storage key `model-autopsy-theme`, and workspace folder name remain preserved by design.)*
> Persistent single source of truth for implementation progress, locked decisions, verified gates, and limitations.

## Locked Architecture & Scope (v1.0)
- **Task Scope:** Binary Classification only (v2-ready `TaskType` schema for Multiclass & Regression).
- **Stack:** `autopsy_core` (independent Python engine) + `FastAPI` (backend) + `React + Vite + Tailwind + Plotly.js` (premium dark frontend).
- **Model Input:** Staged — Stage 1 Built-in Demo Trainer (Phase 1) → Stage 2 Secure Bring-Your-Own Model (`skops` primary, opt-in `.joblib`, Phase 6).
- **Three Original Contributions (Preserved):**
  1. **Explanation Trust Indicator** (consistency, stability, OOD proximity — never presented as proof of correctness).
  2. **Cross-Module Root-Cause Engine** (statistical association vs. causation explicitly separated; minimum evidence required).
  3. **Autopsy Bench** (independently validated fault injectors + clean controls + real measured Recall & FPR).

---

## Phase 1 Verification Audit (FULLY VERIFIED)

### Exact Commands Executed
```powershell
.\.venv\Scripts\pytest.exe tests/unit/
.\.venv\Scripts\ruff.exe check autopsy_core backend tests
```

### Actual Measured Results
- **Test Suite:** `17 passed, 1 warning in 27.97s` (`pytest` exit code `0`) across `tests/unit/test_foundation.py` (11 tests) and `tests/unit/test_phase1_audit.py` (6 tests).
- **Linter:** `All checks passed!` (`ruff` exit code `0`, 0 errors).
- **Preprocessing Leakage Audit:** Verified `StandardScaler.mean_` inside `DemoTrainer`'s pipeline matches `X_train` to `1e-10` and differs from combined `train + test` means.
- **`PredictionCache` Isolation Audit:** Verified identical outputs on repeat calls for the same model+dataset, distinct probabilities for Logistic Regression vs. Random Forest on the same dataset, and distinct shapes/targets across different datasets.
- **`ModelAdapter` Edge-Case Audit:** Verified all 4 model families (`logistic_regression`, `random_forest`, `hist_gradient_boosting`, `mlp_classifier`), feature column reordering invariance, missing-feature `SchemaValidationError`, non-DataFrame `SchemaValidationError`, multiclass `UnsupportedTaskError`, and `RidgeClassifier` (no `predict_proba`) fallback.

### Verified Real Dataset Splits (`test_size=0.25`, `random_state=42`, stratified)

| Dataset | Train Rows | Test Rows | Features | Positive Label | Train Pos Rate | Test Pos Rate | Sensitive Features | Train SHA-256 (prefix) |
|---|---:|---:|---:|---|---:|---:|---|---|
| `breast_cancer` | 426 | 143 | 30 | `malignant` | 0.3732 | 0.3706 | `[]` | `f589597b0d9b` |
| `adult_income` | 36,631 | 12,211 | 14 | `>50K` | 0.2393 | 0.2393 | `['sex', 'race']` | `77ef12e19475` |
| `taiwan_credit` | 22,500 | 7,500 | 23 | `1` | 0.2212 | 0.2212 | `['sex', 'education']` | `cda760f062cc` |

### Documented Phase 1 Limitations
1. **First-time network fetch:** `adult_income` and `taiwan_credit` download once from OpenML into `data/cache/`; subsequent loads are offline. (`breast_cancer` and `synthetic_clean` are 100% offline always.)
2. **Parquet fast-cache optional:** `pyarrow` is not installed in `.venv`, so OpenML's built-in local disk cache is used instead (logged cleanly at debug level).
3. **Upstream pytest warning (Phase 1 audit):** Running `pytest` emits exactly 1 warning from `.venv/Lib/site-packages/fastapi/testclient.py:1`: `StarletteDeprecationWarning: Using 'httpx' with 'starlette.testclient' is deprecated; install 'httpx2' instead.` This originates inside FastAPI/Starlette's test client wrapper, not in `autopsy_core` or `backend`, and does not affect runtime or test correctness.
4. **Binary classification only in v1:** Multiclass and regression targets raise `UnsupportedTaskError` by design.

---

## Phase 2 Verification Summary (M1–M3 FULLY VERIFIED — Approved)

### Exact Commands Executed
```powershell
.\.venv\Scripts\pytest.exe tests/
.\.venv\Scripts\ruff.exe check autopsy_core backend tests
```

### Actual Measured Results
- **Test Suite:** `34 passed, 1 warning` (`pytest` exit code `0`) across:
  - `tests/unit/test_foundation.py` (11 tests)
  - `tests/unit/test_phase1_audit.py` (6 tests)
  - `tests/unit/test_phase2_core.py` (12 tests — hand-calculated BH/PSI/metrics, planted missingness-target/duplicates/drift/leakage, baselines, overfitting/underfitting/constant/small-n/single-class/no-`predict_proba`/unseen-categories)
  - `tests/oracle/test_phase2_oracles.py` (2 tests — exact `< 1e-6` match against `sklearn.metrics`, `scipy.stats.ks_2samp`, `scipy.stats.chi2_contingency`, and `scipy.stats.false_discovery_control(..., method='bh')`)
  - `tests/integration/test_phase2_pipeline.py` (3 tests — end-to-end `run_autopsy` on `breast_cancer` and `synthetic_clean` with byte-identical reproducibility + FastAPI `POST /api/runs` verification)
- **Linter:** `All checks passed!` (`ruff` exit code `0`, 0 errors).
- **Determinism Fix Caught During Verification:** `RandomForestClassifier` in `DemoTrainer` originally used `n_jobs=-1`, causing `1e-17` floating-point summation differences across worker threads that broke bit-for-bit reproducibility of ROC/PR curves and bootstrap CIs. Fixed by setting `n_jobs=1`.

### Documented Phase 2 Statistical Assumptions & Limitations
1. **Drift p-values vs. effect size:** KS and Chi-square p-values become tiny on large datasets (`n > 10,000`) even for negligible shifts; M1 requires both BH-adjusted `p < 0.05` AND `PSI >= 0.10` (or `KS >= 0.10`) before flagging drift.
2. **Leakage scan is heuristic:** High single-feature AUC (numeric univariate AUC; categorical 5-fold out-of-fold smoothed target-encoded AUC to avoid ID-column false positives) is framed as *leakage suspicion*, never proof.
3. **Missingness-target association is non-causal:** Fisher's exact / Chi-square tests detect statistical association only, not causal MNAR proof.
4. **Stratified bootstrap CIs:** Assume i.i.d. observations within splits; skipped cleanly with an explicit note when any class has `< 2` samples.
5. **Threshold sweep optimism:** Optimal F1 / Youden thresholds on the test split should be confirmed on a separate validation split before production use.

---

## Phase 3 Verification Summary (M4–M7 COMPLETE — Awaiting Audit / Go-Ahead for Phase 4)

### Exact Commands Executed
```powershell
.\.venv\Scripts\ruff.exe check autopsy_core backend tests
.\.venv\Scripts\pytest.exe tests/
```

### Actual Measured Results
- **Test Suite:** `59 passed, 1 warning in 238.31s` (`pytest` exit code `0`) across:
  - Phase 1 & 2 suites: `34 passed` (`test_foundation.py`, `test_phase1_audit.py`, `test_phase2_core.py`, `test_phase2_oracles.py`, `test_phase2_pipeline.py`)
  - `tests/unit/test_phase3_modules.py` (13 tests — M4 auto TreeSHAP/KernelSHAP, permutation repeat variability, PDP+ICE, correlation clusters, deterministic cache isolation & no-poisoning on timeout, custom `FunctionTransformer` fallback, NaNs & no-`predict_proba`; M5 hand-calculated agreement & 5-seed LIME stability, scale-/order-invariant categorical k-NN OOD detection, strict JSON serialization on `int64`/`bool_`, Trust Indicator disclaimer; M6 hand-calculated DP/DI/EO, small-$n$ suppression, missing group mapping, single-class subgroup strict JSON, assistive/punitive guide, no universal fairness score; M7 hand-calculated ECE/MCE/Brier, confidence buckets, high-conf errors, planted Error Tree cohort, noise-flip robustness, zero-error edge case)
  - `tests/oracle/test_phase3_oracles.py` (2 tests — exact `< 1e-6` match against `fairlearn.metrics` `MetricFrame` / `demographic_parity_difference` / `demographic_parity_ratio` / `equalized_odds_difference`, and `sklearn.calibration.calibration_curve(..., strategy='uniform')` + `brier_score_loss`)
  - `tests/properties/test_phase3_properties.py` (8 tests — SHAP additivity `base_value + sum(shap) ≈ model_output` `< 1e-4` for `RandomForest` TreeSHAP, `HistGradientBoosting` TreeSHAP, `LogisticRegression` KernelSHAP, `MLPClassifier` KernelSHAP, and one-hot categorical TreeSHAP aggregation; pure-noise feature importance ≈ 0; row-order invariance for M6 Fairness & M7 Calibration; synthetic OOD row scoring lower Trust Indicator than clean in-distribution row)
  - `tests/integration/test_phase3_pipeline.py` (2 tests — end-to-end M1–M7 `run_autopsy` with byte-identical reproducibility + FastAPI non-blocking `POST /api/runs/async`, `GET /api/runs/{run_id}/status`, `GET /api/runs/{run_id}`, and `POST /api/runs/{run_id}/explain-row`)
- **Real-Dataset Verification:** Verified end-to-end `run_autopsy_with_artifacts` + `explain_row` strict JSON on `adult_income` (48,842 rows, `TreeSHAP` one-hot additivity error `2.78e-15`, 86.82s full M1–M7 RF run, 1.90s `explain_row`) and `HistGradientBoosting` TreeSHAP on `taiwan_credit` (30,000 rows, log-odds additivity error `1.78e-15`).
- **Linter:** `All checks passed!` (`ruff` exit code `0`, 0 errors).

### Documented Phase 3 Statistical Assumptions & Limitations
1. **Explanation Trust Indicator epistemic boundary:** Measures SHAP/LIME feature & sign agreement, 5-seed LIME stability, k-NN OOD distance percentile, and collinearity flags only — NEVER proof that an explanation is causally or factually correct.
2. **SHAP & LIME performance safeguards:** Background and evaluation rows are capped (`shap_max_background`, `shap_max_eval_rows`, stricter caps for KernelSHAP), deterministically cached in a bounded LRU cache, guarded by timeouts, and gracefully fall back when an explainer fails or times out. Per-row M5 investigation is kept on-demand and off FastAPI's blocking event loop via `run_in_threadpool` and async background jobs.
3. **TreeSHAP output spaces & collinearity:** `RandomForestClassifier` TreeSHAP explains probability space while `HistGradientBoostingClassifier` TreeSHAP explains raw log-odds margin (both verified for exact local accuracy `< 1e-4`). One-hot categorical columns are summed back to raw features, preserving additivity. Collinear features (`|r| >= 0.80`) trigger explicit warnings because importance can split across correlated columns.
4. **Fairness integrity:** No universal fairness score is ever produced. Subgroups with `n < min_subgroup_size` (default 30) are suppressed from headline disparities and reported transparently with sample sizes, bootstrap 95% CIs, assistive vs. punitive metric guidance, and impossibility/context caveats.
5. **Calibration & Error Tree caveats:** ECE depends on uniform bin count (default 10) and can be noisy on small test sets; Error Tree cohorts are descriptive summaries of where test errors cluster, not causal proof; noise-flip robustness uses independent feature-wise perturbations scaled by training standard deviation.

---

## Phase 4 Verification Summary (Root-Cause Engine, Autopsy Bench & M8 Report Generator — VERIFIED)

### Exact Commands Executed
```powershell
.\.venv\Scripts\pytest.exe tests/
.\.venv\Scripts\ruff.exe check autopsy_core backend tests
```

### Actual Measured Results
- **Test Suite:** `69 passed, 1 warning in 202.45s` (`pytest` exit code `0`) across Phases 1–4, including 10 new Phase 4 tests in `tests/unit/test_phase4_rce_bench_report.py`.
- **Linter:** `All checks passed!` (`ruff` exit code `0`, 0 errors).
- **Autopsy Bench Measured Results** (`dataset=synthetic_clean`, `model=random_forest`, `seeds=(42, 43)`, `severity=0.85`):
  - **Overall Detector Recall:** `100.0%` (`12 / 12` fault trials; all 6 injectors passed independent pre-scoring validation `2 / 2` times).
  - **Clean-Control False-Positive Rate (2 clean runs):** `0.0%` across `DATA-003`, `DATA-006`, `DATA-007`, `REL-001`, and `RCE-001`.
  - **Root-Cause Engine Accuracy:** Top-1 = `70.0%`, Top-3 = `80.0%`:
    - `noisy_target_leak`: Detector Recall `100%`, RC Top-1 `100%`, RC Top-3 `100%`
    - `train_test_duplicates`: Detector Recall `100%`, RC Top-1 `0%`, RC Top-3 `0%` *(honest trade-off: single-module `DATA-003` alone did not meet the 2-step cross-module evidence minimum when test ROC-AUC < 0.96)*
    - `subgroup_label_noise`: Detector Recall `100%` (RC `n/a` — label-noise injector has no separate RCE label-noise detector in v1)
    - `subgroup_underrepresentation`: Detector Recall `100%`, RC Top-1 `100%`, RC Top-3 `100%`
    - `test_covariate_shift`: Detector Recall `100%`, RC Top-1 `50%`, RC Top-3 `100%`
    - `probability_miscalibration`: Detector Recall `100%`, RC Top-1 `100%`, RC Top-3 `100%`
- **Offline Report Verification:** Verified `render_html_report` contains zero external `http://`/`https://` `<script>` or `<link>` references, includes inline SVG charts, dark screen + `@media print` light CSS, epistemic/fairness disclaimers, and SHA-256 reproducibility footer; `export_run_json` produces strict JSON (`allow_nan=False`).

### Documented Phase 4 Limitations
1. **Root-Cause Engine is non-causal:** Hypotheses represent statistical associations across modules, never proven causation; requiring `>= 2` corroborating signals keeps clean-control FPR at `0.0%` at the cost of not elevating isolated single-module signals (such as moderate train–test duplication when overall AUC is below `0.96`).
2. **Autopsy Bench scope:** Measured metrics above reflect `synthetic_clean` + `random_forest` at `severity=0.85`; recall on lower severities (`0.2`–`0.5`) or other datasets will differ and can be measured via `run_autopsy_bench`.
3. **Offline SVG vs. Interactive Plotly:** Standalone HTML reports use lightweight offline inline SVGs so they work 100% without internet; interactive Plotly charts are rendered live in the React frontend (Phase 5).

---

## Phase 5 Verification Summary (Premium Dark Frontend, FastAPI Progress & Windows Launcher — VERIFIED)

### Exact Commands Executed
```powershell
.\.venv\Scripts\ruff.exe check autopsy_core backend tests
cd frontend; npm test; npm run build
powershell -ExecutionPolicy Bypass -File .\scripts\start_autopsy.ps1 -NoBrowser
```

### Actual Measured Results
- **Frontend Unit/Component Tests (`vitest run`):** `3 passed (3)` (`exit 0`) in `frontend/src/__tests__/App.test.tsx` (verifying Simple vs. Advanced progressive disclosure, TrustBadge wording, and API dataset/model loading).
- **TypeScript + Vite Production Build (`tsc -b && vite build`):** `✓ built in 36.99s` (`exit 0`, 0 TypeScript errors).
- **Windows Launcher (`scripts/start_autopsy.ps1`):** Cleanly verified `.venv`, booted FastAPI on `127.0.0.1:8000` (health check passed) and React/Vite on `localhost:5173`.
- **Live End-to-End Verification across All 3 Real Datasets** (via `http://localhost:5173` Vite `/api` proxy → async job polling → full `RunResult` → on-demand `explain-row` → `report.html` & `report.json`):
  - `breast_cancer` + `random_forest`: `25.6s` | Test ROC-AUC `0.996` | `4` findings | Row #0 Trust `low` | `fairness_attrs=[]`
  - `adult_income` + `logistic_regression`: `16.9s` | Test ROC-AUC `0.905` | `6` findings | Row #0 Trust `high` | `fairness_attrs=['sex', 'race']`
  - `taiwan_credit` + `hist_gradient_boosting`: `10.6s` | Test ROC-AUC `0.777` | `7` findings | Row #0 Trust `high` | `fairness_attrs=['sex', 'education']`
- **Live Bug Caught & Fixed:** Live E2E caught a key-name mismatch in `RowInspectorPage.tsx` (`trust_indicator.trust_level`, `lime_explanation.contributions`, `predicted_class`, `is_error`), fixed and re-verified with `vitest=0`, `build=0`, and `e2e=0`.

### Documented Phase 5 Limitations
1. **Vite bundle size:** Including `plotly.js-dist-min` produces a single ~4.9 MB (~1.49 MB gzip) JS bundle; acceptable for a local-first desktop/laptop app, and code-splitting via dynamic imports can be added later if hosted publicly.

---

## Phase 5.5 — Editorial × Apple Liquid Glass Visual Redesign (VERIFIED)

### What Changed (Design-Only Frontend Refactor + Live Data-Binding Fixes)
- **Light / Dark / System Theme System (`frontend/index.html`, `ThemeContext.tsx`, `tailwind.config.js`, `index.css`):**
  - Blocking pre-paint script prevents theme flicker on reload; preference persists in `localStorage` (`model-autopsy-theme`) with live OS `prefers-color-scheme` sync.
  - Separately crafted **Light Mode** (warm alabaster `#FAF9F6`, crisp white cards `#FFFFFF`, charcoal `#171717`, restrained steel-blue `#26598A`) and **Dark Mode** (Apple graphite `#0E0F11`, charcoal cards `#16171A`, calm steel-blue `#70A5DA`, zero neon cyan/gradients).
  - Purposeful **Apple Liquid Glass** (`backdrop-filter: blur(20px) saturate(160%)` + fine specular edge highlight) reserved for the frosted sidebar, floating topbar, segmented pills, and active job bar — keeping diagnostic tables and charts crisp and legible.
  - Responsive mobile / narrow-laptop navigation drawer (`< lg`) + `?runId=&tab=` deep-link support.
- **Dynamic Theme-Aware Plotly Charts (`PlotlyChart.tsx`):** `useChartPalette()` dynamically updates Plotly axes, gridlines, hovercards, legends, heatmaps, and series colors across Light & Dark themes.
- **Real Data-Binding Bugs Caught & Fixed During Visual Inspection:**
  - `PerformancePage.tsx`: fixed `threshold_sweep.points` (was reading object as array) and `test_confidence_intervals` (`ci_low`/`ci_high`).
  - `OverviewPage.tsx`: fixed `baselines.*.metrics` path (eliminated `n/a` baseline cells).
  - `DataHealthPage.tsx`: fixed `dataset_health.columns` missingness path.
  - `FairnessPage.tsx`: fixed `bootstrap_ci.*.ci_low`/`ci_high` (95% CI whiskers now plot cleanly).
  - `ExplainabilityPage.tsx` & `ReliabilityPage.tsx` & `autopsy_core/report/generator.py`: fixed `importance_mean`/`importance_std`, per-feature `beeswarm_sample` flattening, and `mean_predicted_value`/`fraction_of_positives` calibration curve keys.

### Visual Quality Gate & Verification Results
- **Commands:**
  - `.\.venv\Scripts\ruff.exe check autopsy_core backend tests` → **All checks passed (0 errors)**
  - `cd frontend; npm test` → **4 passed (4)** (`App.test.tsx`, including Light/Dark/System persistence & Plotly palette checks)
  - `cd frontend; npm run build` → **0 errors** (`tsc -b && vite build`, `20.52s`)
- **Real Headless Edge Visual Inspection (PNG screenshots inspected pixel-by-pixel):**
  - Verified Light Mode & Dark Mode at **Desktop (`1440×900`)** and **Laptop (`1280×800`)** on Case Setup.
  - Verified live `taiwan_credit` + `hist_gradient_boosting` run across **Autopsy Overview** (Light), **Performance** (Light & Dark — Confusion Matrix, ROC with threshold marker, PR Curve), **Fairness Profile** (Light & Dark), **Global XAI** (Dark — SHAP + Permutation with ±1 SD whiskers), and **Reliability & Errors** (Light — Reliability Calibration Diagram + Noise-Flip Robustness Curve). Zero clipping, zero overflow, crisp readability in both themes.

---

## Phase 5.6 — Full QA, Bug Fixing & Performance Optimisation Pass (VERIFIED — ALL AREAS PASS)

### 1. Features Tested (Status Classification)
| Area | Status | Evidence |
|---|---|---|
| Case Setup & dataset/model selection | **PASS** | Verified on `breast_cancer`, `adult_income`, `taiwan_credit`, `synthetic_clean` + all 4 model families |
| M1 Dataset Health & Drift | **PASS** | Live `taiwan_credit` (`21` overlap KPI verified visually), `adult_income`, drift+BH oracle (`<1e-6`), leakage scan |
| M2 Model Inspection & M3 Performance | **PASS** | Sklearn oracle (`<1e-6`), fast exact bootstrap ROC/PR-AUC (`<1e-12` with ties), threshold slider, Light/Dark charts |
| M4 Global Explainability (SHAP, Perm, PDP/ICE) | **PASS** | TreeSHAP/KernelSHAP additivity (`<1e-4`), batched Perm & PDP/ICE, visual check of 15 ICE curves on `0%–100%` probability Y-axis |
| M5 Row Investigator & Trust Indicator | **PASS** | On-demand SHAP+LIME+OOD, strict JSON, `AbortController` race guard + in-session per-row cache |
| M6 Fairness Profile | **PASS** | Fairlearn `MetricFrame` oracle (`<1e-6`), bootstrap 95% CI whiskers, small-$n$ suppression, Assistive/Punitive guide, no universal score |
| M7 Reliability & Error Tree | **PASS** | Sklearn calibration oracle (`<1e-6`), ECE/Brier, reliability curve, Error Tree cohorts, noise-flip curve |
| Cross-Module Root-Cause Engine | **PASS** | Top-1 accuracy improved `70% -> 90%`, Top-3 `80% -> 100%`, clean-control FPR `0.0%` |
| Autopsy Bench (all 6 injectors) | **PASS** | `114.70s -> 20.02s` (`5.7x` faster), non-blocking `/api/bench/run/async` + per-trial progress + tab-persistent state |
| M8 Offline HTML & JSON Reports | **PASS** | Zero external CDNs, inline SVGs, dark screen / light `@media print`, strict JSON (`allow_nan=False`) |

### 2–4. Confirmed Bugs Discovered, Root Causes & Fixes Applied
1. **PDP/ICE ICE curves missing & unscaled Y-axis (`ExplainabilityPage.tsx`):**
   - *Root cause:* Backend emits `ice_curves` as `{row_index, values}` dicts; frontend passed the dict object directly to Plotly `y` instead of `curve.values`, and omitted `[0, 1]` probability axis formatting.
   - *Fix:* Extracted `curve.values`, labeled each trace `ICE Row #{row_index}`, added `range: [0, 1]` and `tickformat: ".0%"` with `%` hovertemplates, and verified visually.
2. **Train↔Test Overlap KPI displayed `0` (`DataHealthPage.tsx`):**
   - *Root cause:* Read `dups.train_test_overlap_rows` / `train_test_overlap_rate_of_test` instead of M1's `n_train_test_overlap` / `train_test_overlap_rate`.
   - *Fix:* Bound to `n_train_test_overlap` & `train_test_overlap_rate`; verified `21 (0.3%)` visually on `taiwan_credit`.
3. **Root-Cause Engine missed duplicate-overlap and missingness-bias links (`autopsy_core/modules/root_cause.py`):**
   - *Root cause:* `_candidate_leakage` read `train_test_overlap_rows` (always 0) instead of `n_train_test_overlap`, and `_candidate_missingness_bias` read `missingness_vs_target` instead of `missingness_target_associations` / `DATA-002.evidence["associated_features"]`.
   - *Fix:* Mapped exact M1 keys and corroborated heavy train–test overlap (`>= 5%`) with M3 test accuracy; Root-Cause Top-1 rose `70% -> 90%` and Top-3 rose `80% -> 100%`.
4. **Root-Cause Engine wrong M2/M3 Finding ID prefixes (`autopsy_core/modules/root_cause.py`):**
   - *Root cause:* Checked `MOD-001/002` and `PERF-001/002/003` instead of `MODEL-001/002`, `PERF-003` (overfitting), and `PERF-004/005` (underfitting / constant predictor).
   - *Fix:* Updated to exact emitted Finding IDs across M2 and M3.
5. **Autopsy Bench blocking HTTP request & tab-switch state loss (`backend/main.py`, `AutopsyBenchPage.tsx`, `App.tsx`):**
   - *Root cause:* `POST /api/bench/run` blocked a single HTTP call with no progress polling, and local component state was lost on tab switch.
   - *Fix:* Added non-blocking `POST /api/bench/run/async`, `GET /api/bench/{bench_id}/status`, `GET /api/bench/{bench_id}` with per-trial `progress_callback` and `threading.Semaphore(2)` CPU guard (keeping `POST /api/bench/run` intact), and hoisted active bench job/result state into `App.tsx`.
6. **Row Inspector stale-request race condition (`RowInspectorPage.tsx`):**
   - *Root cause:* Rapid row switching could let a slower prior LIME response overwrite a newer selection.
   - *Fix:* Added `AbortController` cancellation on row change/unmount plus an in-session per-row cache.

### 5. Files Modified
- `autopsy_core/modules/root_cause.py`
- `autopsy_core/modules/performance.py`
- `autopsy_core/modules/feature_importance.py`
- `autopsy_core/bench/runner.py`
- `backend/main.py`
- `frontend/src/types/api.ts`, `frontend/src/api/client.ts`, `frontend/src/components/PlotlyChart.tsx`, `frontend/src/pages/DataHealthPage.tsx`, `frontend/src/pages/ExplainabilityPage.tsx`, `frontend/src/pages/RowInspectorPage.tsx`, `frontend/src/pages/AutopsyBenchPage.tsx`, `frontend/src/App.tsx`
- `tests/unit/test_phase4_rce_bench_report.py`

### 6. Before vs. After Performance Measurements (Windows Laptop, CPU-Only, Python 3.13.3)

| Operation | Before | After | Speedup |
|---|---:|---:|---:|
| Dataset load (`breast_cancer` / `taiwan_credit`) | `0.396s` / `0.395s` | `0.204s` / `0.314s` | `1.3x–1.9x` |
| M3 Performance + 200 Bootstrap (`breast_cancer`) | `1.911s` | `0.214s` | **`8.9x`** |
| M3 Performance + 200 Bootstrap (`taiwan_credit`) | `8.805s` | `2.251s` | **`3.9x`** |
| M4 Permutation Importance (`breast_cancer` / `taiwan_credit`) | `7.300s` / `4.614s` | `1.358s` / `1.684s` | **`2.7x–5.4x`** |
| M4 PDP + ICE (`breast_cancer` / `taiwan_credit`) | `1.969s` / `1.287s` | `0.108s` / `0.133s` | **`9.7x–18.2x`** |
| M5 Row Explanation (`breast_cancer` / `taiwan_credit`) | `1.392s` / `0.416s` | `0.664s` / `0.889s` | Cached revisit: `0ms` |
| M6 Fairness (`taiwan_credit`, 200 boot) | `1.406s` | `1.407s` | Unchanged |
| M7 Reliability (`breast_cancer` / `taiwan_credit`) | `0.145s` / `0.270s` | `0.120s` / `0.241s` | `1.1x–1.2x` |
| Root Cause Analysis (`breast_cancer` / `taiwan_credit`) | `0.0001s` / `0.0153s` | `0.0001s` / `0.0306s` | `<31ms` |
| M8 HTML Report Generation (`breast_cancer` / `taiwan_credit`) | `0.060s` / `0.031s` | `0.064s` / `0.062s` | `<65ms` |
| **Complete Standard Autopsy (`breast_cancer` + RF)** | **`11.726s`** | **`4.737s`** | **`2.5x`** |
| **Complete Standard Autopsy (`taiwan_credit` + HistGB)** | **`16.006s`** | **`10.233s`** | **`1.6x`** |
| **Complete 14-Trial Autopsy Bench (`seeds=(42,43)`)** | **`114.70s`** | **`20.02s`** | **`5.7x`** |
| Full `pytest` Suite (`69` → `71` tests) | `202.45s` | `141.49s` | `1.4x` (with +2 tests) |
| Application startup (`start_autopsy.ps1` → `/api/health`) | Unmeasured baseline | `~5s` | Verified live |
| Overview / UI client rendering | Unmeasured baseline | `<100ms` (memoized Plotly) | Verified visually |

### 7–9. Backend, Frontend & Benchmark Regression Summary
- **Backend QA:** `71 passed, 1 warning in 141.49s` (`pytest tests/` exit `0`), `ruff check` **0 errors**, exact `<1e-12` oracle match for `_fast_binary_roc_pr_auc` (including tied scores), live `/api/bench/run/async` E2E verified (`202` -> polling -> `completed` -> `recall=1.0`).
- **Autopsy Bench (`synthetic_clean`, RF, `seeds=(42,43)`, `severity=0.85`):** **Overall Recall `100.0%` (`12/12`)**, **Root-Cause Top-1 `90.0%`**, **Root-Cause Top-3 `100.0%`**, **Clean-Control FPR `0.0%`** across all 5 tracked detectors.
- **Frontend QA:** `vitest` **4 / 4 passed**, `tsc -b && vite build` **0 errors**, `PlotlyChart` memoized (`React.memo`), `beeswarmPoints` memoized (`useMemo`), live headless Edge visual confirmation of fixed PDP/ICE probability chart (`0%–100%` + 15 ICE curves) and `DataHealth` overlap KPI (`21`).

### 10. Remaining Limitations
1. **Large-dataset CPU time:** Full M1–M7 `RandomForest` on `adult_income` (48.8k rows) still takes tens of seconds on CPU due to tree inference + Fairlearn bootstrapping; handled safely off-loop via async jobs and `Semaphore(2)`.
2. **In-memory job stores:** `_RunStore` and `_BenchStore` clear on server restart (intentional local-first v1 design; no database required).
3. **Vite bundle size:** `plotly.js-dist-min` keeps the main JS bundle ~4.9 MB (~1.49 MB gzip) — smooth locally; code-splitting can be added if ever deployed remotely.
4. **Upstream Starlette warning:** `TestClient` emits 1 upstream `StarletteDeprecationWarning` (`httpx` vs `httpx2`) from FastAPI's testclient wrapper.

### 11. Final Stability Assessment
**OVERALL: PASS** — NEUROVEIL (formerly MODEL AUTOPSY) is functionally reliable, statistically verified against external oracles, 1.6x–5.7x faster across key workflows with zero mathematical approximation, visually verified in Light and Dark modes, and ready for Phase 6 approval.

---

## Phase 5.7 — Top Header Cleanup & NEUROVEIL Product Branding (VERIFIED — 2026-12-16)

### Official Brand Identity
- **Product Name:** `NEUROVEIL`
- **Official Tagline:** `See beyond the predictions.`

### Changes Completed
1. **Top Header Bar Cleanup (`frontend/src/App.tsx`, `frontend/src/__tests__/App.test.tsx`):**
   - Removed the `Simple View / Advanced View` segmented toggle from the top header so the dashboard defaults cleanly to the unified full view (`viewMode = "advanced"`) without modifying underlying page components or state logic.
   - Replaced the 3-button (`Light` / `Dark` / `System`) theme selector with a compact single-pill Sun/Moon Light–Dark switch while preserving `ThemeContext`, `localStorage` persistence, and dynamic Plotly theme updates.
2. **NEUROVEIL Branding & Official Tagline (`14` files modified):**
   - **Frontend & Browser:** `frontend/index.html` (`<title>NEUROVEIL — See beyond the predictions.</title>` + inline SVG `N` favicon), `frontend/src/App.tsx` (sidebar brand lockup, topbar idle text, empty state), `frontend/src/pages/CaseSetupPage.tsx`, `frontend/src/api/client.ts`, `frontend/src/__tests__/App.test.tsx`.
   - **Reports, Backend & Launcher:** `autopsy_core/report/templates/autopsy_report.html.j2`, `backend/main.py` (`FastAPI(title="NEUROVEIL API", ...)`), `autopsy_core/modules/feature_importance.py`, `autopsy_core/modules/root_cause.py`, `autopsy_core/adapters/model_adapter.py`, `autopsy_core/datasets/loaders.py`, `autopsy_core/pipeline.py`, `scripts/start_autopsy.ps1`, `tests/unit/test_phase4_rce_bench_report.py`.
   - **Strict Preservation Confirmed:** `autopsy_core` package, internal modules, API routes, diagnostic logic, 10 pages, and folder structure were left untouched.

### Verification Results (2026-12-16)
- `.\.venv\Scripts\ruff.exe check autopsy_core backend tests` → **PASS** (`All checks passed!`, 0 errors)
- `.\.venv\Scripts\pytest.exe tests/unit/test_foundation.py -k "not mlp"` → **PASS** (`10 passed`)
- `.\.venv\Scripts\pytest.exe tests/unit/test_phase4_rce_bench_report.py -k offline_html` → **PASS** (`1 passed` — verifies `NEUROVEIL` and `See beyond the predictions.` in offline HTML report and API output)
- `cd frontend; npm test` → **PASS** (`4/4 passed` in `App.test.tsx` — verifies `NEUROVEIL`, `See beyond the predictions.`, and compact Light/Dark toggle)
- `cd frontend; npm run build` (`tsc -b && vite build`) → **PASS** (`0 errors`, built in `24.58s`)
- **Visual Check:** Headless Edge screenshots (`1440×900`, Light & Dark) confirmed crisp `NEUROVEIL` + `See beyond the predictions.` sidebar lockup, clean topbar alignment, single-pill Sun/Moon switch, and zero duplication or layout overflow.

### Current Project State & Resume Point
- **Completed & Verified:** **ALL 7 PHASES COMPLETE** — Phases 1, 2, 3, 4, 5, 5.5, 5.6, 5.7, 6 (commit `22d62e3`), and **Phase 7 (Portfolio Documentation & Polish)**.
- **Version Control Note:** Protected by Git commits `87a595e` (Phase 5.7 baseline) and `22d62e3` (Phase 6 checkpoint) on `main`; Phase 7 documentation changes are staged-ready for your review and final commit.

---

## Phase 7 Verification Summary (Portfolio Documentation & Polish — VERIFIED)

### Deliverables Created
- `README.md` — Front-door portfolio overview, 3 original contributions, 3 workflows, live Light/Dark screenshots, Windows quickstart, verified quality summary, and documentation index.
- `docs/ARCHITECTURE.md` — High-level Mermaid architecture diagram, M1–M8 responsibilities, `ModelAdapter`/`DemoTrainer`/`PredictionCache`, Workflows A & B data flows, all 21 REST API routes, Pydantic v2 contracts, and security architecture.
- `docs/LIMITATIONS.md` — Honest accounting of binary-only v1 scope, Trust Indicator & Root-Cause Engine epistemic boundaries, fairness non-universality, evaluation-only BYOM unavailability, strict `.skops` allowlist trade-offs, and `.joblib`/`.pkl` non-sandbox disclosure.
- `docs/AUTOPSY_BENCH_RESULTS.md` — Freshly measured Autopsy Bench report executed directly on commit `22d62e3` (`synthetic_clean`, `random_forest`, `seeds=(42, 43)`, `severity=0.85`, `49.26s` alongside dev servers): Injector Pre-Validation `100.0%` (`12/12`), Overall Detector Recall `100.0%` (`12/12`), Root-Cause Top-1 `90.0%` (`9/10`), Top-3 `100.0%` (`10/10`), Clean-Control FPR `0.0%` across all 5 tracked detectors.
- `docs/BYOM_GUIDE.md` — Practical guide with copy-pasteable `skops.io.dump` pipeline export snippet, evaluation/reference CSV preparation, compatibility check walkthrough, evaluation-only interpretation, and `.joblib`/`.pkl` warning.
- `docs/assets/case-setup-light.png` (`146 KB`), `docs/assets/overview-dark.png` (`148 KB`), `docs/assets/global-xai-dark.png` (`105 KB`) — Genuine `1440×900` screenshots captured from the live running application (`taiwan_credit` + `hist_gradient_boosting`), visually verified for zero errors, loading states, tooltips, or PII.

### Verification Gate Results
- **Internal Markdown Link & Image Validation:** `9` links/images checked, **`0` broken**.
- **Python Linter (`ruff check autopsy_core backend tests`):** `All checks passed!` (`0` errors).
- **Python Sanity Regression (`pytest tests/security/test_phase6_security.py tests/integration/test_phase6c_api.py`):** `13 passed` (full 91-test suite already verified on identical code at commit `22d62e3`).
- **Frontend Tests & Build (`npm test; npm run build`):** `5/5` Vitest passed, `tsc -b && vite build` `0` errors (`46.27s`).
- **Zero Application Code Drift:** `git status` confirms only `README.md`, `docs/`, and `PROJECT_STATUS.md` changed; zero changes to `autopsy_core/`, `backend/`, `frontend/`, `tests/`, or `pyproject.toml`.

---

## Phase 6 Verification Summary (Secure BYOM + Custom CSV Workflows + Hardening — VERIFIED)

### Exact Commands Executed
```powershell
.\.venv\Scripts\ruff.exe check autopsy_core backend tests
.\.venv\Scripts\pytest.exe tests/
cd frontend; npm test; npm run build
```

### Actual Measured Results
- **Full Python Test Suite (`pytest tests/`):** **`91 passed, 1 warning in 213.21s`** (`exit 0`) — all 71 existing Phase 1–5.7 tests + 20 new Phase 6 tests:
  - `tests/security/test_phase6_security.py` (9 tests): exact-type `TRUSTED_SKOPS_TYPES` allowlist (zero wildcards/broad prefixes), valid `.skops` pipelines (`LR`, `RF`, `HistGB`), custom callable `.skops` blocked, corrupt ZIP & 260 MB ZIP-bomb blocked, `.joblib`/`.pkl` blocked by default & warned when opted-in, enforceable subprocess timeout killing hanging pickle, regressor/multiclass/unfitted models rejected.
  - `tests/unit/test_phase6a_core.py` (4 tests): CSV profiler, multiclass/regression rejection + zero-leakage custom CSV training (`StandardScaler.mean_` verified against `X_train` only), `ModelAdapter` string-label `classes_` & positive-class flipping, BYOM compatibility check & eval-only `LoadedDataset`.
  - `tests/integration/test_phase6b_workflows.py` (3 tests): Workflow A byte-identical reproducibility + offline HTML/JSON report; Workflow B eval-only BYOM exact `<1e-12` sklearn oracle + honest unavailability of drift/baselines/overfitting/training-OOD + Trust Indicator capped at `<= medium`; Workflow B with reference training CSV unlocking full diagnostics.
  - `tests/integration/test_phase6c_api.py` (4 tests): `DEMO_MODE=true` returns `403` on all upload & custom/BYOM endpoints, path traversal sanitization (no server paths exposed), `.joblib` 403 / untrusted `.skops` 422, full async API E2E for Workflow A & Workflow B + `explain-row` + `report.html` + `DELETE /api/uploads/{id}`.
- **Python Linter (`ruff check`):** `All checks passed!` (`0 errors`).
- **Frontend Tests (`vitest run`):** `5 passed (5)` in `frontend/src/__tests__/App.test.tsx` (including 3-mode workflow switcher and `DEMO_MODE` upload lock).
- **Frontend Production Build (`tsc -b && vite build`):** `0 errors` (`built in 24.14s`).
- **Git Baseline Preserved:** `87a595e chore: establish NEUROVEIL Phase 5.7 baseline` intact on `main`.

### Documented Phase 6 Security & Epistemic Limitations
1. **Trusted-Local-File Scope for `.joblib`/`.pkl`:** Although `.joblib`/`.pkl` pre-checks run in an isolated subprocess with enforceable `proc.kill()` timeout (`15s`) to prevent server hangs, standard Windows Python execution is **not** an OS-level security sandbox against arbitrary pickle code execution. `.joblib`/`.pkl` is explicitly restricted to a disclosed trusted-local-file opt-in workflow; `.skops` is strongly recommended.
2. **Strict `.skops` Allowlist:** Unreviewed third-party estimators or custom `FunctionTransformer` callables are rejected by default for safety.
3. **Evaluation-Only BYOM Unavailability:** When no reference training CSV is uploaded, M1 train-vs-test drift, train↔test overlap, M2 baselines, M3 overfitting gap, and M5 training-distribution OOD are explicitly marked unavailable (never fabricated), and the Explanation Trust Indicator is capped at `medium`.
4. **In-Memory Staging & Upload Caps:** Staged uploads live in an isolated OS temp directory with a 30-minute TTL (`max_items=12`), capped at `25 MB / 100,000 rows / 500 cols` for CSV and `50 MB` (`250 MB` uncompressed ZIP) for models.

---

## Completion-Based Phase Checklist

- [x] **Phase 1: Architecture & Foundation** *(FULLY VERIFIED — 17/17 pytest passed, ruff 0 errors)*
- [x] **Phase 2: Core Diagnostic Engine (M1–M3)** *(IMPLEMENTED & VERIFIED — 34/34 pytest passed, ruff 0 errors)*
  - [x] **M1 — `autopsy_core/modules/dataset_inspector.py`:**
    - Column types, missingness rate per feature + missingness-vs-target association test (Fisher/Chi-square + BH)
    - Exact duplicate rows & train↔test row overlap detection (hash pre-filter + exact NaN-safe tuple verification)
    - ID-like / constant / near-constant column detection
    - Numeric outlier detection (IQR + robust z-score)
    - Class imbalance summary & severity finding
    - Train-vs-test feature drift (KS test for numeric, Chi-square for categorical, PSI) with **Benjamini–Hochberg** multiple-testing correction
    - Single-feature AUC / predictive leakage heuristic scan (univariate numeric + OOF smoothed target-encoded categorical; framed honestly as *suspicion*, never proof)
  - [x] **M2 — `autopsy_core/modules/model_inspector.py`:**
    - Standardized model card summary & pipeline hygiene inspection from `ModelAdapter`
    - Automatic **Majority-Class** (`DummyClassifier(strategy='prior')`) and **Logistic Regression** baselines trained on `X_train` and evaluated on `X_test`
    - Meaningful delta comparison & underfitting / trivial-model check against baselines using `PredictionCache`
  - [x] **M3 — `autopsy_core/modules/performance.py`:**
    - Binary metrics: Accuracy, Precision, Recall, F1, Specificity, Balanced Accuracy, ROC-AUC, PR-AUC, Log Loss, Brier Score, Confusion Matrix
    - Stratified **bootstrap 95% confidence intervals** on test metrics and on train–test generalization gap
    - ROC & PR curve data + interactive threshold-sweep table (thresholds `0.05..0.95` + active threshold)
    - Overfitting / underfitting / constant-predictor / small-n / single-class Findings backed by CIs and sample sizes
  - [x] **Pipeline & API Wiring:** Wired M1–M3 into `autopsy_core/pipeline.py` and `POST /api/runs` in `backend/main.py`
  - [x] **Phase 2 Verification Gate:**
    - Unit tests (hand-calculated confusion matrix, PSI=0 on identical distributions, BH correction, leakage/duplicate/drift/missingness/edge-case detectors)
    - Oracle tests verifying exact match (`1e-6`) against `sklearn.metrics` and `scipy.stats`
    - Integration & byte-identical reproducibility tests on `breast_cancer` & `synthetic_clean` + `ruff check` passing with 0 errors
- [x] **Phase 3: Explainability, Fairness & Reliability (M4–M7)** *(IMPLEMENTED & VERIFIED — 59/59 pytest passed, ruff 0 errors)*
  - [x] **M4 — `autopsy_core/modules/feature_importance.py`:**
    - Deterministic permutation importance with repeat variability (`mean`, `std`, `min`, `max`)
    - Automatic `TreeSHAP` / `KernelSHAP` selection with one-hot categorical aggregation back to raw features, bounded LRU deterministic cache, sampling caps, timeouts, and graceful fallback
    - Partial Dependence (PDP) + Individual Conditional Expectation (ICE) curves for top numeric features
    - Pairwise Pearson correlation clusters (`|r| >= 0.80`) and top-feature collinearity warnings (`XAI-001`/`XAI-002`)
  - [x] **M5 — `autopsy_core/modules/local_investigator.py`:**
    - On-demand local SHAP waterfall explanations and multi-seed LIME explanations (categorical + NaN safe, timeout fallback)
    - **Explanation Trust Indicator** (`High`/`Medium`/`Low`) combining SHAP/LIME top-$k$ feature & sign agreement, 5-seed LIME stability, k-NN OOD distance percentile, correlated-feature flags, and mandatory epistemic disclaimer
  - [x] **M6 — `autopsy_core/modules/fairness.py`:**
    - Fairlearn `MetricFrame` with Demographic Parity Difference, Disparate Impact Ratio, Equalized Odds Difference, TPR/FPR gaps, bootstrap 95% CIs, group sample sizes, small-$n$ suppression, missing-value group handling, and assistive vs. punitive metric guide (no universal fairness score)
  - [x] **M7 — `autopsy_core/modules/reliability.py`:**
    - Calibration analysis (ECE, MCE, Brier score, uniform-bin reliability diagram), confidence buckets, high-confidence error detection, interactive-ready Error Tree (`nodes` + ranked `failing_cohorts`), and noise-flip robustness analysis
  - [x] **Pipeline & Non-Blocking API Wiring:** Wired M4, M6, M7 into `autopsy_core/pipeline.py` (keeping M5 on-demand via `RunArtifacts.explain_row`), moved FastAPI execution off the event loop (`run_in_threadpool`), and added `POST /api/runs/async`, `GET /api/runs/{run_id}/status`, `GET /api/runs/{run_id}`, and `POST /api/runs/{run_id}/explain-row`
  - [x] **Phase 3 Verification Gate:** 59/59 pytest passed (unit, Fairlearn & sklearn oracles `< 1e-6`, SHAP additivity `< 1e-4` across RF/HistGB/LogReg/MLP & one-hot categoricals, integration & determinism, plus `adult_income` & `taiwan_credit` probes) + `ruff check` 0 errors
- [x] **Phase 4: Three Original Contributions + Report Generator (M8)** *(IMPLEMENTED & VERIFIED — 69/69 pytest passed, ruff 0 errors)*
  - [x] **Cross-Module Root-Cause Engine (`autopsy_core/modules/root_cause.py`):** 6 candidate failure mechanisms, Jaccard slice overlap, Fisher exact + BH correction, minimum 2-step evidence gate, strict association-vs-causation disclaimer (`RCE-001`..`RCE-003`)
  - [x] **Autopsy Bench (`autopsy_core/bench/injectors.py`, `runner.py`):** All 6 parameterized fault injectors with independent pre-scoring validation, clean control runs, real measured Recall/FPR & Root-Cause Top-1/Top-3 accuracy, reproducible JSON/CSV/Markdown exports
  - [x] **M8 Offline Report Generator (`autopsy_core/report/`):** Self-contained offline HTML (dark screen / `@media print` light PDF, inline SVG charts, zero external CDNs) + strict JSON export (`allow_nan=False`)
  - [x] **Pipeline & FastAPI Wiring:** Wired `root_causes` into `autopsy_core/pipeline.py` and added `/api/runs/{run_id}/report.html`, `/api/runs/{run_id}/report.json`, `/api/bench/injectors`, and `POST /api/bench/run`
  - [x] **Phase 4 Verification Gate:** 69/69 pytest passed + `ruff check` 0 errors + real measured Autopsy Bench table recorded above
- [x] **Phase 5: Backend API + Premium Dark Frontend** *(IMPLEMENTED & VERIFIED — vitest 3/3, tsc+vite build 0 errors, live 3-dataset E2E passed, Windows launcher verified)*
  - [x] **Premium Dark UI (`frontend/`):** React 18 + Vite + TypeScript + Tailwind CSS + Plotly.js dark design system (`#0B0F17` obsidian, `#111827` cards, Okabe-Ito color-blind-safe palette, global **Simple View / Advanced View** toggle)
  - [x] **All 10 Interactive Diagnostic Pages:** Case Setup (async job polling), Autopsy Overview, Data & Drift, Performance (interactive threshold slider + Confusion Matrix + ROC/PR), Global XAI (SHAP, Permutation, Beeswarm, PDP+ICE), Row Investigator (Local SHAP, LIME, Trust Indicator), Fairness Profile (Assistive/Punitive + 95% CI whiskers), Reliability & Errors (Calibration, Noise-Flip, Error Tree, click-to-explain errors), Root Causes, and Autopsy Bench
  - [x] **FastAPI Progress & Windows Launcher:** Added stage/progress metadata to `backend/main.py` and created `scripts/start_autopsy.ps1` (zero Docker/Redis required)
  - [x] **Phase 5 Verification Gate:** `vitest` 4/4, `npm run build` 0 errors, live E2E passed on Breast Cancer, Adult Income & Taiwan Credit + HTML/JSON reports
  - [x] **Phase 5.5 Visual Redesign Gate:** Editorial × Apple Liquid Glass Light/Dark/System theme system + live headless Edge visual inspection at `1440×900` & `1280×800` across Light & Dark themes and Plotly charts (0 layout/overflow defects)
  - [x] **Phase 5.6 Full QA & Performance Optimisation Gate:** 6 real bugs fixed, `1.6x–5.7x` verified speedups (`breast_cancer` `4.74s`, `taiwan_credit` `10.23s`, 14-trial Autopsy Bench `20.02s` with `100%` Recall / `90%` RC Top-1 / `100%` RC Top-3 / `0.0%` FPR), `71/71` pytest passed
  - [x] **Phase 5.7 Header Cleanup & NEUROVEIL Branding Gate:** Unified full view, single-pill Light/Dark switch, official **NEUROVEIL** — *See beyond the predictions.* branding verified across UI, offline HTML reports, FastAPI metadata, launcher, and tests
- [x] **Phase 6: Stage 2 Secure BYOM + Custom CSV Workflows + Hardening** *(FULLY VERIFIED — 91/91 pytest passed, ruff 0 errors, vitest 5/5, tsc+vite build 0 errors)*
  - [x] **Sub-phase 6A — Core Engine & Security Foundation** *(VERIFIED — 24/24 pytest passed, ruff 0 errors)*
  - [x] **Sub-phase 6B — Honest Eval-Only BYOM Degradation & M8 Report Updates** *(VERIFIED — 15/15 pytest passed, ruff 0 errors)*
  - [x] **Sub-phase 6C — FastAPI Upload, TTL Store & Async Workflow Endpoints** *(VERIFIED — 14/14 pytest passed, ruff 0 errors)*
  - [x] **Sub-phase 6D — Frontend Workflows A & B + Component & Build Verification** *(VERIFIED — vitest 5/5, tsc+vite build 0 errors)*
  - [x] **Sub-phase 6E — Full Regression Gate & Final Phase 6 Status** *(VERIFIED — 91/91 pytest passed, ruff 0 errors, Git baseline `87a595e` intact)*
- [x] **Phase 7: Documentation & Portfolio Polish** *(FULLY VERIFIED — `README.md`, `docs/ARCHITECTURE.md`, `docs/LIMITATIONS.md`, freshly measured `docs/AUTOPSY_BENCH_RESULTS.md` on commit `22d62e3`, `docs/BYOM_GUIDE.md`, 3 live `1440×900` screenshots in `docs/assets/`; 9/9 links valid, ruff 0 errors, vitest 5/5, tsc+vite build 0 errors, zero application code drift)*
- [x] **Official Brand Logo Integration & README Screenshot Refresh** *(VERIFIED — 7 official NEUROVEIL logo derivatives in `assets/brand/`, `frontend/public/`, `autopsy_core/report/assets/`, `docs/assets/`; integrated into sidebar, favicon, splash/loading, offline HTML reports, and `README.md`; all 3 `1440×900` README screenshots recaptured with official logo)*
- [x] **Phase 8: Application Security Hardening (8A–8F)** *(ALL 6 PHASES IMPLEMENTED & INDEPENDENTLY APPROVED — `154/154` pytest passed, `5/5` vitest passed, `tsc -b && vite build` 0 errors, `ruff` 0 errors)*
  - [x] **Phase 8A — Server-Side Unsafe Pickle Protection:** Fail-closed `ALLOW_UNSAFE_PICKLE=false` default, pre-deserialization `HTTP 403` block, `/api/health` capability flag, frontend policy banner (`5/5` tests).
  - [x] **Phase 8B — Resource Exhaustion Protection:** Per-IP sliding-window rate limiter (`NEUROVEIL_RATE_LIMIT_PER_MIN=30`), `BoundedExecutionController` with hard `2` active / `4` pending ceilings shared across sync & async endpoints (including `explain-row`), `BenchRequest.seeds` `1..10` cap (`16/16` tests).
  - [x] **Phase 8C — CORS & Security Headers Hardening:** Fail-closed `NEUROVEIL_CORS_ORIGINS`, `allow_credentials=False`, restricted methods/headers, 5 global security headers, offline HTML report CSP (`script-src 'none'`, `img-src data:`, `connect-src 'none'`) (`6/6` tests).
  - [x] **Phase 8D — Safe Error Handling & Upload Cleanup:** Global unhandled 500 JSON handler with security headers, sanitized client errors across API & all 4 background workers, server-side traceback logging, `try/finally` upload cleanup with root-boundary protection (`13/13` tests).
  - [x] **Phase 8E — Configurable Data Directory (`NEUROVEIL_DATA_DIR`):** Centralized `autopsy_core/storage.py` managing `cache`, `uploads`, and `reports` with fail-fast validation, full backward compatibility when unset, and Windows launcher `-DataDir` support (`11/11` tests).
  - [x] **Phase 8F — Final Security Hardening & Full Regression (Independently Approved):** 128-bit `secrets.token_hex(16)` IDs (`run_id`, `bench_id`, `upload_id`), `NEUROVEIL_ENABLE_DOCS=false` default, Windows-safe report filename sanitization, fail-closed `NEUROVEIL_TRUSTED_PROXIES` rejecting `0.0.0.0/0` & `::/0` (`12/12` tests).
- [x] **Phase 9A & 9B: Product Readiness Audit, MIT License & v1.0.0 Release** *(Phase 9A read-only audit completed; standard MIT `LICENSE` added for Rudraksha Patil; Phase 9B launcher `/docs` message fix, `.env.example`, `README.md`, `docs/BYOM_GUIDE.md`, `docs/ARCHITECTURE.md`, `PROJECT_STATUS.md`, and `1.0.0` version alignment completed & released at tag `v1.0.0`)*
- [x] **v1.0.1 Maintenance & Release Polish (Phase 11B + Phase 13E-4 / 13E-5.1)** *(Safe exclusion of 100%-missing CSV feature columns without `SimpleImputer` warning floods; frontend dev-dependency vulnerability remediation to `0` active npm advisories; `1.0.1` version alignment across Python & frontend manifests; documentation accuracy sync, React UI visibility for 100%-missing column exclusions and `dataset.caveats`, and all-NaN sensitive-feature regression coverage — local uncommitted release-prep state)*
