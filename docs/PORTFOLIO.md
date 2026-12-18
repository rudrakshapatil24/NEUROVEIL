# NEUROVEIL — Portfolio & Internship Presentation Material

> **Product:** NEUROVEIL — *See beyond the predictions.*  
> **Creator:** Rudraksha Patil  
> **Live Static Showcase:** [https://neuroveil-lab.pages.dev/](https://neuroveil-lab.pages.dev/)  
> **GitHub Repository:** [https://github.com/rudrakshapatil24/NEUROVEIL](https://github.com/rudrakshapatil24/NEUROVEIL)  
> **Latest Published Release:** `v1.0.1`

---

## 1. Portfolio Project Descriptions

### A. Short Version (Portfolio Card)
**NEUROVEIL — ML Model Intelligence & Diagnostics Platform**  
A local-first diagnostic workbench for tabular binary classification that unifies data quality & drift, performance CIs, SHAP/PDP/ICE explainability, Fairlearn subgroup fairness, calibration reliability, and corroborated root-cause synthesis behind a FastAPI + React/Plotly workspace—with a zero-cost Cloudflare Pages public showcase and self-contained offline HTML/JSON reports.

### B. Detailed Version (Portfolio Project Page)
- **Problem Solved:** Evaluating machine-learning classifiers on headline accuracy or ROC-AUC alone hides target leakage, train-test overlap, distribution shift, subgroup error disparities, overconfident probability miscalibration, and unstable local explanations. In practice, teams scatter these checks across incompatible scripts.
- **Technical Solution:** NEUROVEIL consolidates **eight modular diagnostic engines (M1–M8)** inside a UI-independent Python package (`autopsy_core`) behind a single `ModelAdapter` contract and single-pass `PredictionCache`. A local FastAPI backend exposes asynchronous job orchestration, and a React 18 + TypeScript + Tailwind + lazy-loaded Plotly frontend renders interactive Light/Dark diagnostics plus downloadable offline HTML and strict JSON reports.
- **Core Capabilities:**
  - Three workflows: Built-in Benchmarks, Custom CSV → Leak-Free Training, and Bring Your Own Model (`.skops` recommended).
  - Global & Local Explainability: Permutation importance, TreeSHAP/KernelSHAP, PDP/ICE curves, 5-seed LIME, and an **Explanation Trust Indicator** combining SHAP/LIME agreement, stability, k-NN OOD distance, and collinearity warnings.
  - Subgroup Fairness (Fairlearn `MetricFrame` with bootstrap CIs, small-$n$ suppression, and Assistive vs. Punitive guidance) and Reliability (ECE/MCE/Brier, Error Tree cohorts, noise-flip robustness).
  - Deterministic **Cross-Module Root-Cause Engine** (`>= 2` corroborating signals, Jaccard overlap, Fisher/BH tests, framed as statistical leads rather than causal proof) and **Autopsy Bench** (6 pre-validated planted-fault injectors + clean controls).
- **Engineering & Security Hardening:** Exact 17-type `TRUSTED_SKOPS_TYPES` allowlist, ZIP-bomb checks, disabled-by-default unsafe pickle (`ALLOW_UNSAFE_PICKLE=false`), streaming upload caps (`25 MB` CSV / `50 MB` model) with isolated 128-bit UUID temp directories and 30-min TTL cleanup, per-IP rate limiting (`30/min`), bounded CPU concurrency (`2` active / `4` pending), fail-closed CORS/proxy config, and strict CSP on offline HTML reports (`default-src 'none'`).
- **Technology Stack:** Python 3.11+ (`scikit-learn`, `SciPy`, `NumPy`, `Pandas`, `SHAP`, `LIME`, `Fairlearn`, `skops`, `Pydantic v2`, `Jinja2`), FastAPI, Uvicorn, React 18, TypeScript, Vite 6, Tailwind CSS, Plotly.js, Cloudflare Pages Free.
- **Links:** [Live Showcase](https://neuroveil-lab.pages.dev/) · [GitHub Repository](https://github.com/rudrakshapatil24/NEUROVEIL)

### C. Resume-Ready Version
**NEUROVEIL — Local-First ML Model Diagnostics Platform** | *Python, FastAPI, scikit-learn, SHAP, Fairlearn, React, TypeScript, Plotly* | [Live Demo](https://neuroveil-lab.pages.dev/) · [GitHub](https://github.com/rudrakshapatil24/NEUROVEIL)
- Architected an 8-module tabular binary classification diagnostics engine (`autopsy_core`) unifying drift/leakage detection, stratified bootstrap CIs, SHAP/PDP/ICE explainability, Fairlearn subgroup fairness, calibration/Error Tree reliability, and deterministic multi-signal root-cause synthesis.
- Built **Autopsy Bench**, a self-verifying planted-fault harness across 6 validated fault injectors and clean controls, achieving `100.0%` detector recall (`12/12`), `90.0%` Root-Cause Top-1 / `100.0%` Top-3 accuracy, and `0.0%` clean-control FPR (`synthetic_clean`, `RandomForest`, `severity=0.85`).
- Hardened local BYOM and CSV workflows with an exact 17-type `.skops` allowlist, ZIP-bomb guards, disabled-by-default pickle loading, streaming upload TTL isolation, bounded CPU concurrency (`2` active / `4` pending), and strict CSP headers; deployed a ₹0 Cloudflare Pages static showcase (`VITE_STATIC_DEMO=true`) backed by `158` Python tests and `15` Vitest tests (`0` known npm/PyPI CVEs).

---

## 2. Verified Technical Achievements

| Area | Verifiable Accomplishment | Measured Evidence |
|---|---|---|
| **Diagnostic Core** | Implemented M1–M8 + RCE + Autopsy Bench in UI-independent `autopsy_core` | `158 / 158` Python tests passing (`pytest`), `0` Ruff lint errors |
| **Statistical Parity** | Verified metrics & bootstrap CIs against external oracles | `< 1e-6` exact match (`sklearn`/`scipy`/`fairlearn`); `< 1e-12` bootstrap ROC/PR-AUC |
| **Explainability Math** | Verified SHAP local additivity across 4 model families & one-hot features | `< 1e-4` additivity error (`tests/properties/test_phase3_properties.py`) |
| **Detector Validation** | Measured Autopsy Bench planted-fault sensitivity (`docs/AUTOPSY_BENCH_RESULTS.md`) | `100.0%` Recall (`12/12`), `90.0%` RC Top-1, `100.0%` RC Top-3, `0.0%` Clean-Control FPR |
| **Frontend & Accessibility** | React 18 + TypeScript + lazy-loaded Plotly + Light/Dark themes + focus-trapped modal | `15 / 15` Vitest tests passing, `0` TypeScript errors, standard & static builds passing |
| **Security & Supply Chain** | Phases 8A–8F hardening + Cloudflare Pages edge headers/CSP | `0` npm vulnerabilities (`289` pkgs), `0` OSV PyPI vulnerabilities (`64` pkgs) |
| **Zero-Cost Public Demo** | Deployed `VITE_STATIC_DEMO=true` static showcase on Cloudflare Pages Free | Live `HTTP 200` at `https://neuroveil-lab.pages.dev/` with zero `/api/*` backend exposure |

> **Verification Note:** Automated test suites and synthetic Autopsy Bench trials confirm software correctness, statistical parity, and security invariants under controlled inputs. They do not guarantee identical detection rates on arbitrary noisy real-world datasets.

---

## 3. Portfolio Architecture Diagram (Public Showcase vs. Local Execution)

```mermaid
flowchart LR
    subgraph PUBLIC["Public Static Showcase — Cloudflare Pages Free (₹0/mo)"]
        SPA["React 18 + TypeScript + Lazy Plotly\n(VITE_STATIC_DEMO=true)"]
        ASSETS["Precomputed v1.0.1 Samples\n(JSON + Offline HTML Reports)"]
        CSP["Edge Security Headers & Strict Report CSP"]
        SPA --> ASSETS
        CSP -.-> SPA
    end

    subgraph LOCAL["Complete Local Application — User's Machine (127.0.0.1)"]
        UI["Local React UI\n(localhost:5173)"]
        API["FastAPI Backend\n(127.0.0.1:8000, No Auth)"]
        CORE["autopsy_core Engine\n(M1–M8, RCE, Autopsy Bench)"]
        DATA["Private CSVs, BYOM .skops &\nIsolated TTL UploadStore"]
        UI --> API --> CORE --> DATA
    end
```

- **Public Website:** Browser-only exploration of genuine precomputed `v1.0.1` diagnostics. Accepts zero uploads and makes zero backend API calls.
- **Local Application:** Complete live diagnostic execution for private CSVs, custom training, and BYOM `.skops` models—data never leaves the user's machine.

---

## 4. Project Screenshot Collection Inventory

### Captured Genuine Application Screenshots (in `docs/assets/`)
1. **Case Setup (Light Mode — 3-Workflow Switcher):** [`docs/assets/case-setup-light.png`](assets/case-setup-light.png)
2. **Autopsy Overview (Dark Mode — Taiwan Credit + HistGradientBoosting):** [`docs/assets/overview-dark.png`](assets/overview-dark.png)
3. **Global Explainability (Dark Mode — SHAP, Permutation Importance & PDP/ICE):** [`docs/assets/global-xai-dark.png`](assets/global-xai-dark.png)

### Pending Genuine Captures (Not Fabricated)
Because automated live Chrome DevTools capture was unavailable in this environment (`DevToolsActivePort` not enabled), the following additional portfolio views are tracked as **pending genuine browser capture** rather than substituted with mockups:
- Public Static Showcase Homepage (Desktop & Mobile `390 × 844`)
- Fairness Profile view
- Reliability & Errors view
- Root Causes view
- Autopsy Bench results view
- Ownership & Licensing footer modal (Light & Dark themes)
