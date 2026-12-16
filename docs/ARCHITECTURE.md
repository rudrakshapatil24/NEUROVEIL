# NEUROVEIL — System Architecture

> **Product:** NEUROVEIL — *See beyond the predictions.* (`ML Model Intelligence & Diagnostics`)
>
> **Internal Package:** `autopsy_core` (100% independent of FastAPI and React)
>
> **Baseline Verified Against:** Commit `22d62e3`

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph FE["Frontend — React 18 + Vite + TypeScript + Tailwind + Plotly.js"]
        UI1["CaseSetupPage (3 Modes: Built-in | Custom CSV | BYOM)"]
        UI2["9 Diagnostic Pages (Overview, Data & Drift, Performance, Global XAI, Row Investigator, Fairness, Reliability, Root Causes, Autopsy Bench)"]
        UI3["ThemeContext (Light / Dark) + api/client.ts"]
    end

    subgraph API["Backend — FastAPI (backend/main.py + backend/upload_store.py)"]
        GW["REST Endpoints + Async Job Polling + DEMO_MODE Guard"]
        US["UploadStore (Isolated OS Temp UUIDs, 30-min TTL, Streaming Caps)"]
        RS["_RunStore (Bounded LRU) + _BenchStore + Semaphore(2) CPU Guard"]
    end

    subgraph CORE["Diagnostic Engine — autopsy_core (UI-Independent Python Package)"]
        AD["Adapters: ModelAdapter · DemoTrainer · model_loader.py (skops allowlist / opt-in pickle)"]
        DS["Datasets: loaders.py (4 Built-ins) · csv_loader.py (Profiler + Leak-Free Split + BYOM Eval)"]
        PC["PredictionCache (Single Inference Pass Shared Across Modules)"]
        PIPE["pipeline.py — run_autopsy_with_artifacts()"]
        MODS["M1 Dataset · M2 Model · M3 Performance · M4 Global XAI · M5 Local Investigator (On-Demand) · M6 Fairness · M7 Reliability"]
        RCE["Cross-Module Root-Cause Engine (Association Synthesis, >=2 Evidence Steps)"]
        BENCH["Autopsy Bench (6 Validated Fault Injectors + Clean Controls)"]
        REP["M8 Report Generator (Offline HTML + Inline SVGs + Strict JSON)"]
    end

    UI1 --> GW
    UI2 --> GW
    GW --> US
    GW --> RS
    GW --> PIPE
    GW --> BENCH
    GW --> REP
    PIPE --> DS
    PIPE --> AD
    PIPE --> PC
    PIPE --> MODS
    MODS --> RCE
    PIPE --> REP
```

---

## 2. Core Design Principles

1. **Engine Independence:** `autopsy_core` has zero imports from `fastapi`, `uvicorn`, or frontend code. Every diagnostic module can be called directly from Python, CLI scripts, notebooks, or pytest.
2. **Unified `ModelAdapter` Contract (`autopsy_core/adapters/model_adapter.py`):** Built-in demo models, custom CSV-trained models, and uploaded BYOM models are all wrapped in `ModelAdapter`. It enforces binary `classes_` validation, explicit `positive_class_label` → `{0, 1}` alignment (handling string and numeric labels cleanly), feature-column alignment, `predict_proba` detection, and Model Card extraction.
3. **Single-Pass Inference (`autopsy_core/cache.py`):** `PredictionCache.build()` runs model inference once on `X_train` (when `has_train_split=True`) and `X_test`, sharing cached predictions and probabilities across M2, M3, M6, M7, and RCE.
4. **Non-Blocking Execution on CPU:** Heavy diagnostic runs and Autopsy Bench jobs execute in background daemon threads behind a `threading.Semaphore(2)` CPU guard, while on-demand M5 row explanations and upload profiling run off FastAPI's event loop via `starlette.concurrency.run_in_threadpool`.
5. **Typed Data Contracts (`autopsy_core/schemas/`):** All internal and HTTP payloads are locked by Pydantic v2 schemas in `contracts.py` (`RunConfig`, `RunResult`, `RunMetadata`, `DatasetMetadata`, `ModelMetadata`, `Finding`, `TaskType`, `Severity`, `TrustLevel`) and `uploads.py` (`UploadedDatasetProfile`, `UploadedModelProfile`, `CompatibilityCheckRequest/Result`, `DiagnosticCapabilityItem`, `CustomTrainRunRequest`, `ByomRunRequest`).

---

## 3. Diagnostic Modules (M1–M8) & Original Contributions

| Module | Source File | Responsibilities |
|---|---|---|
| **M1 — Dataset Inspector** | `autopsy_core/modules/dataset_inspector.py` | Column quality profiling, missingness-vs-target association (Fisher/Chi-square + Benjamini–Hochberg), within-split duplicates & train↔test overlap, ID-like/constant/outlier scans, class imbalance, train-vs-test drift (KS, Chi-square, PSI + BH), and heuristic single-feature leakage scan. |
| **M2 — Model Inspector** | `autopsy_core/modules/model_inspector.py` | Standardized Model Card, sklearn `Pipeline` hygiene inspection (imputer, scaler, `OneHotEncoder(handle_unknown='ignore')`), automatic `DummyClassifier(strategy='prior')` and leak-free `LogisticRegression` baselines, and metric deltas. |
| **M3 — Performance Analyzer** | `autopsy_core/modules/performance.py` | Binary metrics (Accuracy, Precision, Recall, F1, Specificity, Balanced Accuracy, ROC-AUC, PR-AUC, Log Loss, Brier, Confusion Matrix), fast exact stratified bootstrap 95% CIs (`<1e-12` vs sklearn), ROC/PR curves, threshold sweep, and overfitting/underfitting diagnostics. |
| **M4 — Global Feature Importance** | `autopsy_core/modules/feature_importance.py` | Batched permutation importance with repeat variability, automatic `TreeSHAP` / `KernelSHAP` selection with one-hot aggregation back to raw features, bounded LRU cache keyed by model behavior SHA, timeouts/fallbacks, batched PDP + ICE curves, and Pearson correlation clusters (`|r| >= 0.80`). |
| **M5 — Local Investigator** | `autopsy_core/modules/local_investigator.py` | On-demand per-row Local SHAP waterfall, 5-seed LIME with categorical/NaN handling, and **Explanation Trust Indicator** (SHAP/LIME top-$k$ feature & sign agreement, LIME stability, order-invariant k-NN OOD percentile, collinearity flag, mandatory non-proof disclaimer). |
| **M6 — Fairness Analyzer** | `autopsy_core/modules/fairness.py` | Fairlearn `MetricFrame` with Demographic Parity Difference, Disparate Impact Ratio, Equalized Odds Difference, TPR/FPR gaps, bootstrap 95% CIs, subgroup sample sizes, small-$n$ suppression (`min_subgroup_size`), and Assistive vs. Punitive metric guidance (never a single universal fairness score). |
| **M7 — Reliability Analyzer** | `autopsy_core/modules/reliability.py` | Uniform-bin Calibration Diagram, ECE/MCE/Brier score, confidence buckets, high-confidence error extraction, interactive Error Tree cohort discovery, and noise-flip prediction robustness. |
| **Root-Cause Engine** | `autopsy_core/modules/root_cause.py` | Deterministic cross-module synthesis over 6 candidate failure mechanisms requiring `>= 2` corroborating signals, Jaccard slice overlap, Fisher's exact + BH correction, and explicit non-causal framing. |
| **Autopsy Bench** | `autopsy_core/bench/injectors.py`, `runner.py` | 6 independently validated fault injectors + clean control runs measuring detector Recall, Root-Cause Top-1/Top-3 accuracy, and clean-control FPR with JSON/CSV/Markdown exports. |
| **M8 — Report Generator** | `autopsy_core/report/generator.py`, `templates/autopsy_report.html.j2` | 100% offline self-contained HTML (inline SVG charts, dark screen + `@media print` light CSS, zero external CDNs, Jinja2 autoescaping, SHA-256 provenance) + strict JSON (`allow_nan=False`). |

---

## 4. Workflow Data Flows

### Workflow A — Custom CSV → Leak-Free Trained Model
1. `POST /api/uploads/csv` streams the file into `UploadStore` (`25 MB` max), profiles schema via `csv_loader.profile_csv()` (`100k` rows / `500` cols max), and returns 5-row preview + candidate binary targets.
2. `POST /api/runs/custom/async` invokes `load_custom_binary_dataset()`: drops user-excluded columns & missing-target rows, enforces strictly 2 target classes, performs stratified `train_test_split`, and calls `validate_binary_dataset(source="custom_csv")`.
3. `DemoTrainer.train(..., max_categories=50)` fits `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore", max_categories=50)`) strictly on `X_train`.
4. Executes `run_autopsy_with_artifacts()` and serves standard `/api/runs/{run_id}/*` polling, row investigation, and report endpoints.

### Workflow B — Bring Your Own Model (BYOM)
1. `POST /api/uploads/model` validates extension/size (`50 MB` max) and calls `model_loader.load_model_securely()`.
2. `POST /api/uploads/csv` uploads the required labelled evaluation CSV (`role="eval"`) and optional reference training CSV (`role="train"`).
3. `POST /api/uploads/validate-compatibility` runs `validate_byom_compatibility()` (7-point schema, class, dtype, `predict_proba`, sklearn version, and 5-row dry-run probe) and returns `DiagnosticCapabilityItem[]`.
4. `POST /api/runs/byom/async` builds `LoadedDataset(has_train_split=(train_path is not None))` and `ModelAdapter(positive_class_label=...)`, then runs `run_autopsy_with_artifacts()`. When `has_train_split=False`, train-dependent diagnostics are explicitly marked unavailable and M5 caps Trust Indicator at `<= medium`.

---

## 5. REST API Surface (`backend/main.py`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service health, `demo_mode`, supported tasks, Python/sklearn versions |
| `GET` | `/api/datasets` | Built-in benchmark dataset catalog |
| `GET` | `/api/models` | Stage 1 demo trainer model catalog |
| `POST` | `/api/runs` | Synchronous built-in diagnostic run (off event loop) |
| `POST` | `/api/runs/async` | Asynchronous built-in diagnostic run (`202 Accepted`) |
| `GET` | `/api/runs/{run_id}/status` | Poll queued / running / completed / failed job status |
| `GET` | `/api/runs/{run_id}` | Fetch completed `RunResult` JSON |
| `POST` | `/api/runs/{run_id}/explain-row` | On-demand M5 Local SHAP + 5-seed LIME + Trust Indicator |
| `GET` | `/api/runs/{run_id}/report.html` | Self-contained offline HTML report |
| `GET` | `/api/runs/{run_id}/report.json` | Strict JSON export (`allow_nan=False`) |
| `GET` | `/api/bench/injectors` | List all 6 Autopsy Bench fault injectors |
| `POST` | `/api/bench/run` & `/api/bench/run/async` | Run Autopsy Bench synchronously or asynchronously |
| `GET` | `/api/bench/{bench_id}/status` & `/api/bench/{bench_id}` | Poll & fetch Autopsy Bench summary |
| `POST` | `/api/uploads/csv` | Upload & profile custom/eval/train CSV (`403` in `DEMO_MODE`) |
| `POST` | `/api/uploads/model` | Securely scan & inspect `.skops` / opt-in `.joblib`/`.pkl` (`403` in `DEMO_MODE`) |
| `POST` | `/api/uploads/validate-compatibility` | Pre-flight BYOM compatibility & 5-row dry-run check |
| `POST` | `/api/runs/custom/async` | Launch Workflow A async diagnostic run |
| `POST` | `/api/runs/byom/async` | Launch Workflow B async diagnostic run |
| `DELETE` | `/api/uploads/{upload_id}` | Explicitly delete staged upload from OS temp storage |

---

## 6. Security Architecture & Upload Lifecycle

- **Strict `.skops` Exact-Type Allowlist (`TRUSTED_SKOPS_TYPES`):** Zero broad module prefixes (`sklearn.*`, `numpy.*` are never auto-trusted). Every type reported by `skops.io.get_untrusted_types()` must appear in the explicitly audited 17-entry `frozenset[str]`. Unknown or custom callables (e.g., `FunctionTransformer` lambdas) are rejected with `ModelLoadSecurityError` (`HTTP 422`).
- **ZIP-Bomb Protection:** Before invoking `skops.io`, `_validate_skops_zip_safety()` verifies valid ZIP headers, `<= 5,000` archive entries, and `<= 250 MB` total uncompressed size.
- **Explicit Unsafe Pickle Opt-In (`.joblib` / `.pkl`):** Blocked by default (`HTTP 403`) unless `allow_unsafe_pickle=True`. Runs an isolated subprocess pre-check (`python -I`, enforceable `proc.kill()` after `15s`) to prevent server hangs, and attaches `UNSAFE_PICKLE_DISCLOSURE` explicitly noting that standard Windows Python execution is **not** an OS-level security sandbox.
- **Isolated Temporary Upload Storage (`backend/upload_store.py`):** Every uploaded file is streamed in `1 MB` chunks into a per-process OS temp directory (`tempfile.mkdtemp(prefix="neuroveil_uploads_")`) under a random UUID filename (`<uuid16>.<validated_ext>`). User-supplied filenames are sanitized for display only and never used in filesystem paths; server paths are never returned in API responses. Staged files auto-expire after **30 minutes** (`max_items=12`) or on process exit (`atexit`).
- **`DEMO_MODE` Guard:** Setting `DEMO_MODE=true` returns `HTTP 403 Forbidden` on all upload and custom/BYOM run endpoints and locks upload tabs in the frontend.
