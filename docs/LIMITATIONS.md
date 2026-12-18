# NEUROVEIL — Limitations & Epistemic Boundaries

> **Product:** NEUROVEIL — *See beyond the predictions.*
>
> NEUROVEIL is designed to surface honest, statistically grounded diagnostic evidence rather than overstate certainty. This document records all known scope, statistical, epistemic, security, and operational limitations in Version 1.

---

## 1. Task Scope: Binary Classification Only (v1)
- Version 1 strictly supports **tabular binary classification** (`2` classes).
- Multiclass classification (`> 2` classes) and continuous regression targets are explicitly rejected with `UnsupportedTaskError`.
- Image, audio, time-series forecasting, and unstructured text models are out of scope for v1.

---

## 2. Epistemic Boundaries of Explainability & Root-Cause Synthesis

### Explanation Trust Indicator Is NOT Proof of Correctness
- The M5 **Explanation Trust Indicator** (`High` / `Medium` / `Low`) measures:
  1. Top-$k$ feature and sign agreement between Local SHAP and LIME.
  2. Stability of LIME explanations across 5 random seeds.
  3. Distance of the explained row from the training distribution (k-NN OOD percentile).
  4. Whether top attributed features belong to strongly correlated clusters (`|r| >= 0.80`).
- **What it does NOT prove:** Two explainers can agree and be stable while still failing to reflect true causal mechanisms in the real world. A `High` rating indicates local consistency and in-distribution support—**never** proof that an explanation is causally or factually correct.

### Cross-Module Root-Cause Engine Does NOT Establish Causation
- The Root-Cause Engine ranks candidate failure mechanisms based on deterministic cross-module statistical associations (requiring `>= 2` corroborating evidence steps, Jaccard slice overlap, and Fisher's exact + Benjamini–Hochberg p-values).
- Statistical association across observational diagnostic signals cannot prove causation; every hypothesis is presented as a **candidate investigation lead** requiring domain verification.
- Requiring `>= 2` corroborating signals keeps clean-control False-Positive Rate at `0.0%` at the intentional trade-off of not elevating isolated single-module signals.

---

## 3. Fairness & Statistical Limitations

### Fairness Cannot Be Reduced to a Single Universal Score
- NEUROVEIL **never** computes a single composite "fairness score."
- By fairness impossibility results (Chouldechova 2017; Kleinberg et al. 2016), Demographic Parity, Equalized Odds, and Calibration cannot generally be satisfied simultaneously when base rates differ across groups.
- Choosing between Demographic Parity, Equalized Odds (TPR/FPR gaps), and Precision parity depends on whether the deployment context is **assistive** (false negatives cause harm) or **punitive** (false positives cause harm).
- Subgroups with `n < min_subgroup_size` (default `30`) are suppressed from headline disparity claims and reported with explicit sample sizes and bootstrap 95% confidence intervals.

### Other Statistical Caveats
- **Drift p-values vs. effect sizes:** On large datasets (`n > 10,000`), KS and Chi-square p-values become tiny even for trivial shifts. M1 requires both BH-adjusted `p < 0.05` AND `PSI >= 0.10` (or `KS >= 0.10`).
- **Leakage scan is heuristic:** High single-feature ROC-AUC (`>= 0.92`) can flag either true target leakage or a genuinely dominant domain predictor (e.g., tumor radius in clinical diagnosis).
- **Bootstrap CIs & Threshold Sweeps:** Stratified percentile bootstrap CIs assume i.i.d. observations and can be noisy when `n < 50` or minority class count `< 15`. Thresholds selected on the test split carry mild optimistic bias and should be verified on a separate validation set before production deployment.
- **SHAP output spaces & collinearity:** `RandomForestClassifier` TreeSHAP explains probability space while `HistGradientBoostingClassifier` TreeSHAP explains raw log-odds margin (both verified for exact local additivity `< 1e-4`). Strongly correlated features can split attribution across columns.

---

## 4. Evaluation-Only BYOM Limitations
When a user uploads a trained model + labelled evaluation CSV **without** an optional reference training CSV (`has_train_split=False`):
- **Marked Unavailable (Never Fabricated):**
  - M1 Train-vs-Test distribution drift (KS / Chi-square / PSI)
  - M1 Train↔Test row overlap
  - M2 Majority-Class and Logistic Regression reference baselines
  - M3 Train metrics and Train-vs-Test overfitting / generalization gap
  - M5 Training-distribution k-NN OOD distance percentile
  - RCE drift and subgroup-underrepresentation rules
- **Evaluation-Only Approximations (Explicitly Disclosed):**
  - M4 SHAP background sample and numeric correlation clusters fall back to the evaluation CSV (`eval_split_approximation`).
  - M5 LIME perturbation reference and M7 noise-flip perturbation scales fall back to the evaluation CSV.
  - M5 **Explanation Trust Indicator is capped at `Medium`** (never `High`) because training-distribution OOD cannot be verified.

---

## 5. Security Limitations

### Strict `.skops` Allowlist Trade-Off
- NEUROVEIL uses an explicitly audited exact-type `TRUSTED_SKOPS_TYPES` allowlist (`17` types) with **no broad module prefixes**.
- Standard scikit-learn classifiers and preprocessors (`ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `RobustScaler`, `MinMaxScaler`, `OneHotEncoder`, `OrdinalEncoder`, `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `MLP`, `RidgeClassifier`, `SVC`, `KNN`, `GaussianNB`) are supported.
- Custom Python classes, `FunctionTransformer` with user-defined functions, or unreviewed third-party estimators are rejected by default (`HTTP 422`) to prevent arbitrary type instantiation.

### `.joblib` and `.pkl` Arbitrary Code Execution Risk (NO OS Sandbox Claim)
- Python `pickle` and `joblib` files can execute **arbitrary code** during deserialization.
- NEUROVEIL disables `.joblib`/`.pkl` loading at the server level by default (`ALLOW_UNSAFE_PICKLE=false`, returning `HTTP 403` before deserialization). Loading them requires **both** explicit server-side permission (`ALLOW_UNSAFE_PICKLE=true`) **and** explicit client-side risk acknowledgement.
- Setting `DEMO_MODE=true` overrides `ALLOW_UNSAFE_PICKLE` and disables unsafe pickle as well as all custom CSV and model uploads (`HTTP 403`).
- **Explicit Disclosure:** Enabling `ALLOW_UNSAFE_PICKLE=true` is **not** equivalent to an OS-level security sandbox. While NEUROVEIL runs a pre-check in an isolated subprocess with an enforceable `proc.kill()` timeout (`15s`) to protect FastAPI against hangs, **standard Windows Python execution is NOT an OS-level security sandbox** against malicious pickle payloads. `.joblib`/`.pkl` loading is strictly a **trusted-local-file workflow** for models you created yourself. Always prefer `.skops`.

### Local-Only API Trust Boundary (No Built-In Authentication)
- The local FastAPI backend (`backend/main.py`) is designed for **single-user `localhost` operation** (`127.0.0.1:8000`).
- It does **not** provide user authentication or multi-tenant isolation.
- Do **not** expose the FastAPI backend directly to the public internet. Any remote access requires an appropriately secured authentication layer and deployment architecture in front of the service.

---

## 6. Operational, Hardware & Storage Constraints
- **Local-First In-Memory State:** Completed diagnostic runs (`_RunStore`, max `20`), Autopsy Bench jobs (`_BenchStore`, max `8`), and staged uploads (`UploadStore`, max `12`, **30-minute TTL**) are stored in memory / isolated OS temp directories and clear when the server restarts.
- **Laptop CPU Resource Caps:** Uploaded CSVs are capped at **25 MB / 100,000 rows / 500 columns**; model files are capped at **50 MB** (`250 MB` uncompressed ZIP / `5,000` entries); custom CSV `OneHotEncoder` caps categories at `max_categories=50`; concurrent CPU-heavy jobs (sync/async runs, Autopsy Bench, and on-demand `explain-row`) are bounded globally by `BoundedExecutionController` (`backend/security.py`) with hard ceilings of **2 active** executions and **4 pending** background jobs (failing fast with `HTTP 429` for excess async submissions or `HTTP 503` + `Retry-After` when synchronous slots are busy), paired with an in-memory per-IP sliding-window rate limiter (`NEUROVEIL_RATE_LIMIT_PER_MIN=30`).
- **Large-Dataset CPU Latency:** Full M1–M7 `RandomForest` runs on 30k–48k row datasets (e.g., UCI Adult Income) can take `30–90s` on a laptop CPU due to tree inference, TreeSHAP, and Fairlearn bootstrapping; all runs execute asynchronously off the event loop with live progress polling.
- **Optional First-Time OpenML Dataset Downloads:** The built-in `adult_income` and `taiwan_credit` datasets can be fetched optionally from OpenML on first use through scikit-learn (`fetch_openml`) and cached locally under `data/cache/` (or `<NEUROVEIL_DATA_DIR>/cache`) for offline reuse thereafter. This is optional public benchmark dataset acquisition only—not telemetry and never uploads user datasets (`breast_cancer` and `synthetic_clean` require no network access).
- **In-Memory Per-Process Rate Limiting:** `SlidingWindowRateLimiter` (`backend/security.py`) tracks request counts in process memory (bounded to `4,096` IPs). It is not shared across multiple worker processes or distributed nodes.
- **Python Dependency Reproducibility (Deferred Maintenance `M-1`):** `pyproject.toml` declares `>=` lower bounds for its 14 runtime and 3 development dependencies without upper version caps or a committed Python lockfile (`requirements.lock`/`uv.lock`). While current OSV PyPI (`64` packages) and npm (`289` packages) scans report `0` known vulnerabilities and all tests pass, fresh installations in future environments could pull incompatible upstream major releases; reproducible Python locking is tracked as a dedicated future maintenance item.
- **Upstream Dependency Warning:** Running `pytest` emits 1 upstream `StarletteDeprecationWarning` (`httpx` vs `httpx2`) originating inside FastAPI's `testclient.py` wrapper, not in NEUROVEIL code.
