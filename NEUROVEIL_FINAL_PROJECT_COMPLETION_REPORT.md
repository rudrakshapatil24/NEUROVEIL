# NEUROVEIL — Final Project Completion Report

> **Product:** NEUROVEIL — *See beyond the predictions.*  
> **Creator:** An independent software project by Rudraksha Patil.  
> **GitHub Repository:** [https://github.com/rudrakshapatil24/NEUROVEIL](https://github.com/rudrakshapatil24/NEUROVEIL)  
> **Live Static Showcase:** [https://neuroveil-lab.pages.dev/](https://neuroveil-lab.pages.dev/)  
> **Verified Commit Baseline:** `7f7709d37289aa4fa36be8994b2afd54e9f20c00` (`main`)

---

## 1. Project Overview
NEUROVEIL is a local-first, CPU-oriented machine-learning intelligence and diagnostics platform for tabular binary classification. It unifies data profiling, drift and leakage detection, performance uncertainty, global and local explainability, subgroup fairness, calibration reliability, cross-module root-cause synthesis, planted-fault self-validation, and offline HTML/JSON reporting behind a cohesive FastAPI + React/Plotly workspace.

## 2. Problem Addressed
Headline accuracy or ROC-AUC alone conceals train-test overlap, target leakage, covariate drift, unstable local explanations, unequal subgroup error rates, and overconfident probability miscalibration. In typical workflows, checking these requires fragmented, ad-hoc scripts across incompatible libraries. NEUROVEIL consolidates these checks behind one deterministic contract while keeping private datasets and models local.

## 3. Core Features & Diagnostic Modules
- **Seven Analytical Modules (M1–M7):**
  - `M1` Dataset Inspector (missingness-vs-target tests, duplicates, train↔test overlap, KS/Chi-square/PSI drift, heuristic leakage scan).
  - `M2` Model Inspector (Model Card, pipeline hygiene, `DummyClassifier` & leak-free `LogisticRegression` baselines).
  - `M3` Performance Analyzer (binary metrics, ROC/PR curves, threshold sweep, stratified bootstrap 95% CIs).
  - `M4` Global Explainability (batched permutation importance, TreeSHAP/KernelSHAP with raw-feature aggregation, PDP/ICE curves, correlation clusters `|r| >= 0.80`).
  - `M5` Local Row Investigator (on-demand Local SHAP waterfall, 5-seed LIME, **Explanation Trust Indicator** with explicit non-proof framing).
  - `M6` Fairness Analyzer (Fairlearn `MetricFrame`, Demographic Parity, Disparate Impact, Equalized Odds, TPR/FPR gaps, bootstrap CIs, small-$n$ suppression, Assistive vs. Punitive guidance).
  - `M7` Reliability Analyzer (uniform-bin calibration diagram, ECE/MCE/Brier, high-confidence errors, Error Tree cohorts, noise-flip robustness).
- **Cross-Module Root-Cause Engine:** Deterministic synthesis requiring `>= 2` corroborating signals, Jaccard slice overlap, and Fisher/BH tests—explicitly framed as statistical association hypotheses.
- **Autopsy Bench:** Self-verifying validation harness with 6 pre-validated fault injectors + clean control runs.
- **M8 Offline Report Generator:** Self-contained HTML reports (inline SVGs, embedded logo, zero external CDNs, Jinja2 autoescaping) and strict JSON (`allow_nan=False`).
- **Three Supported Workflows:** Built-in Benchmarks, Custom CSV → Leak-Free Training, and Bring Your Own Model (BYOM via `.skops`).

## 4. Technical Architecture
- **`autopsy_core`:** 100% UI-independent Python 3.11+ package (`ModelAdapter`, `PredictionCache`, Pydantic v2 contracts, deterministic seeding, SHA-256 provenance).
- **`backend`:** Local FastAPI + Uvicorn API (`127.0.0.1:8000`) with `UploadStore`, `_RunStore` (max `20`), `_BenchStore` (max `8`), `SlidingWindowRateLimiter`, and `BoundedExecutionController`.
- **`frontend`:** React 18, TypeScript, Vite 6, Tailwind CSS, Light/Dark themes, focus-trapped `OwnershipModal`, and lazy-loaded `PlotlyChartInner`.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full diagrams and REST API contracts.

## 5. Public Static Showcase vs. Local Diagnostic Engine
- **Public Static Showcase (`https://neuroveil-lab.pages.dev/`):** Built with `VITE_STATIC_DEMO=true` and hosted on Cloudflare Pages Free with no central backend. Serves precomputed genuine `v1.0.1` samples (`Breast Cancer Wisconsin`, `Synthetic Clean`, `Autopsy Bench`) and offline reports with zero `/api/*` calls and zero user uploads.
- **Complete Local Engine (`127.0.0.1:8000` + `localhost:5173`):** Launched via `.\scripts\start_autopsy.ps1` for custom CSV training, BYOM `.skops` evaluation, arbitrary row explanations, and live Autopsy Bench sweeps—private data never leaves the user's machine.

## 6. Security & Privacy Design
- **Model & Upload Safety:** Exact 17-type `TRUSTED_SKOPS_TYPES` allowlist (zero wildcards), ZIP-bomb guard (`<= 5,000` entries, `<= 250 MB`), disabled-by-default unsafe pickle (`ALLOW_UNSAFE_PICKLE=false`, `HTTP 403`), streaming `1 MB` chunked uploads (`25 MB` CSV / `50 MB` model caps), isolated `128-bit` UUID session directories, `30-minute` TTL, `try/finally` and `atexit` cleanup.
- **API & Edge Hardening:** Hard execution ceilings (`2` active / `4` pending), per-IP rate limiter (`30/min`), fail-closed CORS and reverse-proxy parsing (`0.0.0.0/0` & `::/0` rejected), `NEUROVEIL_ENABLE_DOCS=false`, sanitized HTTP 500/worker errors, global security headers, and strict report CSP (`default-src 'none'`).
- **Privacy:** Zero telemetry or analytics; only optional outbound network call in local mode is first-time `fetch_openml()` for `adult_income`/`taiwan_credit` (cached locally thereafter).

## 7. Testing & Validation Results (Freshly Executed on Commit `7f7709d`)
- **Python `pytest -q tests/`:** **158 passed**, `0` failed, `1` upstream `StarletteDeprecationWarning` (`171.57s`, Python `3.13.3`).
- **Python Linter (`ruff check autopsy_core backend tests`):** **PASS (`0` errors)**.
- **Python App Import Check:** **PASS** (`NEUROVEIL API 1.0.1`).
- **Frontend `npm test` (`vitest run`):** **15 passed** across 2 test files (`App.test.tsx` 8/8, `StaticShowcase.test.tsx` 7/7).
- **TypeScript (`npx tsc -b`):** **PASS (`0` errors)**.
- **Standard & Static Production Builds:** **PASS** (`index-CWtVitUL.js` `293.33 kB`, `index-BemFFTvB.js` `293.37 kB`, lazy `PlotlyChartInner` `4,683.84 kB`).
- **Dependency Audits:** `npm audit --omit=dev` = **`0` vulnerabilities**; `npm audit` = **`0` vulnerabilities**; `npm ls --all` = exit `0`; OSV PyPI batch scan (`64` installed packages, Phase 18) = **`0` known CVEs**.

## 8. Autopsy Bench Results & Limitations
From [docs/AUTOPSY_BENCH_RESULTS.md](docs/AUTOPSY_BENCH_RESULTS.md) (`synthetic_clean`, `RandomForest`, `seeds=(42,43)`, `severity=0.85`, 14 trials):
- **Injector Pre-Validation:** `100.0%` (`12/12`)
- **Overall Detector Recall:** `100.0%` (`12/12`)
- **Root-Cause Top-1 / Top-3:** `90.0%` (`9/10`) / `100.0%` (`10/10`)
- **Clean-Control FPR:** `0.0%` (`0/2` across 5 tracked detectors)
- **Limitation:** Controlled high-severity synthetic trials validate detector wiring and sensitivity; they do not guarantee identical recall on subtle or noisy real-world shifts.

## 9. Performance Characteristics
- Single-pass `PredictionCache` eliminates redundant inference across M2, M3, M6, M7, and RCE.
- Frontend entry bundle stays lightweight (`~293 kB` raw / `~81.7 kB` gzip) by code-splitting `plotly.js-dist-min` (`4.68 MB`) into a lazy chunk loaded only when charts mount.
- CPU-heavy runs (30k–48k rows, e.g., Adult Income + RandomForest) execute asynchronously off the FastAPI event loop (`30–90s` typical laptop CPU latency) under hard concurrency caps (`2` active / `4` pending).

## 10. Deployment Details
- **Live URL:** `https://neuroveil-lab.pages.dev/` (Cloudflare Pages Free, Git integration on `main`, `VITE_STATIC_DEMO=true`, root `frontend`, build `npm run build`, output `dist`).
- **Live Verification on `7f7709d`:** Homepage `HTTP 200`, entry JS `/assets/index-BemFFTvB.js` (`293,369 B`, `HAS_WORKFLOW_STRIP=True`, `HAS_F98F502=True`), all 8 `/samples/*` assets `HTTP 200`, all 5 global security headers exact, stricter `/samples/*.html` CSP exact, `/api/health` returns static HTML (no exposed backend).

## 11. GitHub Repository & Release History
- **Repository:** `https://github.com/rudrakshapatil24/NEUROVEIL` (public, branch `main`, HEAD `7f7709d37289aa4fa36be8994b2afd54e9f20c00`).
- **Published Releases (Intact):**
  - `v1.0.0` (`b0b6f8ed...`, tag `39738db5...`) — First stable public release (MIT).
  - `v1.0.1` (`e35b4ffd...`, tag `bb3b3e94...`) — All-NaN CSV handling, frontend dev dependency security remediation, UX/docs polish (MIT).

## 12. Ownership & Licensing
- **Attribution:** An independent software project by Rudraksha Patil.
- **Historical MIT Boundary:** `v1.0.0`, `v1.0.1`, and all commits on `main` through `f98f50291ade5179b895313f9200f5350637be20` retain permanent MIT License permissions.
- **Future Original Changes:** Eligible original changes after `f98f502` are © 2026 Rudraksha Patil — All rights reserved, subject to applicable third-party licenses and historical MIT release terms (see [`LICENSE`](LICENSE)).

## 13. Third-Party Attribution
All upstream open-source libraries (7 bundled frontend prod packages, 14 direct Python runtime deps, transitive `certifi`/`tqdm` MPL-2.0 notices; 0 GPL/LGPL/AGPL dependencies) and public benchmark datasets remain under their respective authors' licenses in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## 14. Known Limitations & Deferred Maintenance
- **Deferred Maintenance `M-1`:** `pyproject.toml` uses open-ended `>=` lower bounds without upper caps or a committed Python lockfile (retained as documented maintenance; `0` current OSV CVEs).
- **Localhost Single-User Trust Boundary:** Local FastAPI backend has no built-in authentication and must not be exposed directly to the public internet.
- **Unsafe Pickle Boundary:** Opt-in `.joblib`/`.pkl` loading is not an OS security sandbox.
- **Live Browser Visual Verification & Pending Screenshots:** Automated live Chrome DevTools rendering was unavailable (`DevToolsActivePort` not enabled); 6 secondary portfolio screenshots remain pending genuine capture.
- **Trademark Clearance:** No formal trademark search has been performed for `"NEUROVEIL"`.

## 15. Final Deliverables & Live Download Links
- **PDF Handbook (`1,608,565 B`, 45 pp., 66 clickable links):** `docs/downloads/NEUROVEIL_Documentation_Handbook.pdf`
- **DOCX Handbook (`1,200,623 B`, editable, 50 hyperlinks):** `docs/downloads/NEUROVEIL_Documentation_Handbook.docx`
- **12-Slide Presentation (`621,750 B`, visually verified 12/12 + speaker notes):** `NEUROVEIL_Project_Presentation.pptx`
- **Presentation Preview PDF (`621,155 B`):** `NEUROVEIL_Project_Presentation_Preview.pdf`
- **Complete 23-File ZIP (`4,628,255 B`):** `docs/downloads/NEUROVEIL_Complete_Deliverables.zip`
- **QA & Audit Records:** `NEUROVEIL_Project_Presentation_QA.md`, `docs/downloads/LINK_AUDIT_REPORT.md`, `docs/RESPONSIBLE_USE_AND_PROJECT_LIMITATIONS.md`

## 16. Local Recovery Backup
- **Archive Name:** `NEUROVEIL_v1.0.1_Final_Recovery_Backup_7f7709d.zip` *(stored offline outside the Git repository)*
- **Contents:** `137` files (complete source snapshot, docs, presentation, handbooks, deliverables ZIP, diagrams; excludes `.git`, `node_modules`, `.venv`, caches, `.env`, temp files).
- **Size:** `13,691,692` bytes (`13.06 MB`) | **Integrity:** `testzip() == None`
- **SHA-256:** `4ec42e469128f5e4b4e698fd69eb9c66b9d03436359eac9ebd21c40ddb41469f`

## 17. Cost Summary
Confirmed: **₹0 additional spend** across all phases (Phases 1 through 20). Public static showcase uses free-tier Cloudflare Pages subject to provider terms and limits; all engineering, testing, presentation, and documentation deliverables used free/existing local tools only.

## 18. Final Completion Status
**Status: READY WITH DOCUMENTED LIMITATIONS** — NEUROVEIL is complete, verified end-to-end, publicly accessible, and ready for portfolio, internship, and technical evaluation with all limitations transparently documented.
