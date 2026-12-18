# NEUROVEIL — System Architecture

> **Product:** NEUROVEIL — *See beyond the predictions.* (`ML Model Intelligence & Diagnostics`)
>
> **Internal Package:** `autopsy_core` (100% independent of FastAPI and React)
>
> **Baseline Verified Against:** Commit `4e15bda` (v1.0.1 + Static Showcase + Security & Ownership Hardening)

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph FE["Frontend — React 18 + Vite + TypeScript + Tailwind + Plotly.js"]
        UI1["CaseSetupPage (3 Modes: Built-in | Custom CSV | BYOM)"]
        UI2["9 Diagnostic Pages (Overview, Data & Drift, Performance, Global XAI, Row Investigator, Fairness, Reliability, Root Causes, Autopsy Bench)"]
        UI3["ThemeContext (Light / Dark) + api/client.ts"]
    end

    subgraph API["Backend — FastAPI (backend/main.py + backend/security.py + backend/upload_store.py)"]
        GW["REST Endpoints + Async Job Polling + DEMO_MODE & Rate-Limit Guards"]
        US["UploadStore (Isolated UUID Sessions, 30-min TTL, Streaming Caps)"]
        RS["_RunStore (Bounded LRU) + _BenchStore + BoundedExecutionController (2 active / 4 pending)"]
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

### 1B. Public Static Showcase vs. Complete Local Application

```mermaid
flowchart LR
    subgraph PUB["Public Static Showcase (Cloudflare Pages Free — ₹0/mo)"]
        CDN["Static React + Vite SPA\n(VITE_STATIC_DEMO=true)"]
        SMP["Precomputed v1.0.1 Samples\n(/samples/*.json, *.html)"]
        HDR["Edge Security Headers\n(frontend/public/_headers)"]
        CDN --> SMP
        HDR -.-> CDN
    end

    subgraph LOC["Complete Local Application (User's Machine — 127.0.0.1)"]
        LUI["Local React UI\n(localhost:5173)"]
        LAPI["FastAPI Backend\n(127.0.0.1:8000, No Auth)"]
        LENG["autopsy_core Engine\n(M1–M8, RCE, Autopsy Bench)"]
        LFS["Local Storage\n(UploadStore TTL + NEUROVEIL_DATA_DIR)"]
        LUI --> LAPI --> LENG --> LFS
    end

    OML["OpenML (Optional First-Time Fetch\nfor adult_income / taiwan_credit only)"]
    LENG -. "Optional, cached locally" .-> OML
```

- **Zero shared backend:** The public showcase never receives user CSVs or models and makes zero `/api/*` requests.
- **Full privacy locally:** Custom CSV uploads, BYOM `.skops` evaluation, live training, and on-demand row explanations run strictly on the user's machine.

---

## 2. Core Design Principles

1. **Engine Independence:** `autopsy_core` has zero imports from `fastapi`, `uvicorn`, or frontend code. Every diagnostic module can be called directly from Python, CLI scripts, notebooks, or pytest.
2. **Unified `ModelAdapter` Contract (`autopsy_core/adapters/model_adapter.py`):** Built-in demo models, custom CSV-trained models, and uploaded BYOM models are all wrapped in `ModelAdapter`. It enforces binary `classes_` validation, explicit `positive_class_label` → `{0, 1}` alignment (handling string and numeric labels cleanly), feature-column alignment, `predict_proba` detection, and Model Card extraction.
3. **Single-Pass Inference (`autopsy_core/cache.py`):** `PredictionCache.build()` runs model inference once on `X_train` (when `has_train_split=True`) and `X_test`, sharing cached predictions and probabilities across M2, M3, M6, M7, and RCE.
4. **Non-Blocking Bounded Execution on CPU:** Heavy diagnostic runs, Autopsy Bench jobs, and on-demand M5 row explanations share a global `BoundedExecutionController` (`backend/security.py`) backed by a fixed `ThreadPoolExecutor` enforcing hard ceilings of **2 active** CPU executions and **4 pending** background jobs. Excess async submissions fail fast (`HTTP 429`) without spawning threads, while busy synchronous endpoints return `HTTP 503` + `Retry-After`.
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
- **Server-Side Unsafe Pickle Policy (`ALLOW_UNSAFE_PICKLE=false`):** `.joblib` and `.pkl` uploads are rejected pre-deserialization (`HTTP 403`) unless the server is explicitly launched with `ALLOW_UNSAFE_PICKLE=true` (and `DEMO_MODE=false`) **and** the user explicitly opts in. Opt-in loading runs an isolated subprocess pre-check (`python -I`, `15s` timeout) to prevent server hangs and attaches `UNSAFE_PICKLE_DISCLOSURE` noting that standard Windows Python execution is **not** an OS-level security sandbox.
- **Per-IP Rate Limiting & Bounded Execution (`backend/security.py`):** In-memory, thread-safe per-IP sliding-window limiter (`NEUROVEIL_RATE_LIMIT_PER_MIN=30`, per-process, non-distributed) paired with `BoundedExecutionController` (hard ceilings: `2` active, `4` pending) and `BenchRequest.seeds` capped at `1..10`.
- **CORS, Security Headers & Offline Report CSP:** `NEUROVEIL_CORS_ORIGINS` defaults to local Vite origins with `allow_credentials=False` and restricted methods/headers; wildcards fail closed. All API responses (including unhandled 500s) attach `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, and strict CSP; `/api/runs/{id}/report.html` serves an offline-compatible CSP (`script-src 'none'`, `img-src data:`, `connect-src 'none'`).
- **Safe Errors & Upload Cleanup (`backend/main.py`, `backend/upload_store.py`):** Unexpected API and background worker exceptions return sanitized client messages while logging full tracebacks server-side. `try/finally` cleanup removes partial writes, failed registrations, and failed upload validations without affecting sibling uploads or masking original exceptions.
- **Isolated Temporary Upload Storage (`backend/upload_store.py`):** Every uploaded file is streamed in `1 MB` chunks into an isolated per-session directory (`tempfile.mkdtemp(prefix="neuroveil_uploads_")`) under a 128-bit cryptographic filename (`secrets.token_hex(16)` + validated extension). When `NEUROVEIL_DATA_DIR` is unset, session directories live in the OS temporary directory; when `NEUROVEIL_DATA_DIR` is configured, session directories are created under `<NEUROVEIL_DATA_DIR>/uploads` (see Section 7). User-supplied filenames are sanitized for display only and never used in filesystem paths; server paths are never returned in API responses. Staged files auto-expire after **30 minutes** (`max_items=12`) or on process exit (`atexit`).
- **Local-Only API Trust Boundary:** The FastAPI backend is designed for single-user `localhost` (`127.0.0.1`) operation and does not implement user authentication or multi-tenant isolation. It must not be exposed directly to the public internet; remote access requires an appropriately secured authentication layer and deployment architecture.
- **`DEMO_MODE` Guard:** Setting `DEMO_MODE=true` returns `HTTP 403 Forbidden` on all upload and custom/BYOM run endpoints and locks upload tabs in the frontend.

---

## 7. Configurable Data Directory (`NEUROVEIL_DATA_DIR`)

Application-owned storage paths are managed centrally in `autopsy_core/storage.py` via the optional `NEUROVEIL_DATA_DIR` environment variable:

- **Default behavior (unset or empty):** Preserves the existing local layout — dataset cache at `<repo>/data/cache`, default report bundle output at `<repo>/data/reports`, and per-session temporary uploads in the OS temp directory (`tempfile.gettempdir()`).
- **Custom directory layout (when `NEUROVEIL_DATA_DIR` is set):**
  - `<NEUROVEIL_DATA_DIR>/cache` — cached benchmark datasets (`adult_income.parquet`, `taiwan_credit.parquet`, OpenML cache).
  - `<NEUROVEIL_DATA_DIR>/uploads` — parent directory for per-session isolated UUID upload directories (30-minute TTL, `max_items=12`, automatic cleanup).
  - `<NEUROVEIL_DATA_DIR>/reports` — default output directory for `save_report_bundle()` when no explicit `out_dir` is supplied.
- **Validation:** Invalid, blank, control-character, non-directory, or unwritable paths fail fast at startup with `StorageConfigError` instead of silently falling back. Absolute filesystem paths are never returned in API responses.
- **Windows PowerShell example:**
  ```powershell
  $env:NEUROVEIL_DATA_DIR = "D:\NEUROVEIL Data"
  .\scripts\start_autopsy.ps1
  ```
  *(Or pass `-DataDir "D:\NEUROVEIL Data"` when `NEUROVEIL_DATA_DIR` is not already set.)*
- **Restoring defaults & migration note:** Unset the variable (`Remove-Item Env:\NEUROVEIL_DATA_DIR`) to return to default locations. Changing `NEUROVEIL_DATA_DIR` does **not** automatically migrate, move, or delete data stored in previous directories.

---

## 8. Additional Runtime Security Configuration

- **API Documentation Exposure (`NEUROVEIL_ENABLE_DOCS`):** Defaults to `false` (disabling `/docs`, `/redoc`, and `/openapi.json` fail-closed). Set `NEUROVEIL_ENABLE_DOCS=true` locally when interactive OpenAPI docs are desired.
- **Trusted Reverse-Proxy Handling (`NEUROVEIL_TRUST_PROXY_HEADERS`, `NEUROVEIL_TRUSTED_PROXIES`):** `NEUROVEIL_TRUST_PROXY_HEADERS` defaults to `false` (rate limiting uses only the direct TCP socket peer IP). When set to `true` alongside a comma-separated IP/CIDR allowlist in `NEUROVEIL_TRUSTED_PROXIES` (e.g., `127.0.0.1,10.0.0.0/8`), `X-Forwarded-For` is walked right-to-left only if the immediate socket peer belongs to the allowlist; wildcard CIDRs (`0.0.0.0/0`, `::/0`) or any invalid entry cause the entire allowlist to fail closed to empty, and malformed/spoofed headers fall back to the direct peer IP.
- **Cryptographic Identifiers & Windows-Safe Report Filenames:** Run, benchmark, and upload IDs use 128-bit `secrets.token_hex(16)` entropy and strict format validation. Offline report exports sanitize Windows-forbidden characters, control characters, trailing spaces/dots, and reserved device names (`CON`, `NUL`, `COM1`, etc.) while keeping outputs strictly within the target directory.
