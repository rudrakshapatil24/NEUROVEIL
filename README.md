<p align="left">
  <img src="docs/assets/neuroveil-logo-readme.png" alt="NEUROVEIL Logo" width="72" height="72" />
</p>

# NEUROVEIL

**See beyond the predictions.**

*ML Model Intelligence & Diagnostics — Local-First, CPU-Oriented Binary Classification Diagnostic Platform*

**An independent software project by Rudraksha Patil.**

- **Live Static Showcase:** [https://neuroveil-lab.pages.dev/](https://neuroveil-lab.pages.dev/) *(precomputed `v1.0.1` interactive demo on Cloudflare Pages Free — no central backend)*
- **Latest Stable Release:** [`v1.0.1`](https://github.com/rudrakshapatil24/NEUROVEIL/releases/tag/v1.0.1)
- **Technology Stack:** Python 3.11+ · `autopsy_core` (scikit-learn, SciPy, SHAP, LIME, Fairlearn, skops, Pydantic) · FastAPI · React 18 · TypeScript · Vite · Tailwind CSS · Plotly.js

---

## What is NEUROVEIL?

NEUROVEIL is a local-first machine-learning diagnostic and investigation platform built to answer **why** a tabular binary classification model succeeds, fails, drifts, or behaves inequitably—not just report a headline accuracy score.

Most ML tooling fragments diagnostics across separate scripts and libraries (metrics in one place, SHAP/LIME in another, Fairlearn in a third, ad-hoc drift scripts in a fourth). NEUROVEIL unifies **eight modular diagnostic engines (M1–M8)** behind a single `ModelAdapter` interface, a FastAPI backend, an interactive React + Plotly workspace (Light and Dark themes), and offline self-contained HTML/JSON case reports—running locally on a standard Windows CPU laptop with no central cloud backend, Docker, or external databases (only optional first-time OpenML dataset downloads for `adult_income` and `taiwan_credit`, cached locally thereafter).

### Version 1 Scope
- **Task Type:** Tabular **binary classification** strictly (`TaskType.BINARY_CLASSIFICATION`). Multiclass classification and regression are explicitly rejected with `UnsupportedTaskError` (schema-ready for v2).
- **Execution Model:** Local-first, CPU-only, deterministic seeding, bounded in-memory job & upload stores.

---

## Three Original Engineering Contributions

1. **Autopsy Bench (`autopsy_core/bench/`)** — A self-verifying validation harness with **six parameterized fault injectors** (`noisy_target_leak`, `train_test_duplicates`, `subgroup_label_noise`, `subgroup_underrepresentation`, `test_covariate_shift`, `probability_miscalibration`) plus **clean control runs**. Every injector is independently validated before scoring, measuring real detector Recall, Root-Cause Top-1/Top-3 accuracy, and clean-control False-Positive Rate (FPR). See [Autopsy Bench Results](docs/AUTOPSY_BENCH_RESULTS.md).
2. **Cross-Module Root-Cause Engine (`autopsy_core/modules/root_cause.py`)** — Deterministic evidence synthesis across M1–M7 using Jaccard slice overlap, Fisher's exact tests with Benjamini–Hochberg correction, and a minimum **2-step corroborating evidence gate**. Explicitly frames outputs as *statistical association hypotheses*, never proof of causation.
3. **Explanation Trust Indicator (`autopsy_core/modules/local_investigator.py`)** — Per-row consistency and stability signal combining **SHAP vs. LIME top-$k$ feature & sign agreement**, **5-seed LIME stability**, **order-invariant k-NN OOD distance percentile**, and **correlated-feature cluster warnings**. Explicitly bounded: it measures explanation consistency and stability—**never** proof that an explanation is causally or factually correct.

---

## Three Supported Workflows

| Workflow | Summary | Key Safeguards |
|---|---|---|
| **1. Built-in Benchmark** | One-click runs on 4 benchmark datasets (`breast_cancer`, `adult_income`, `taiwan_credit`, `synthetic_clean`) across 4 model families (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `MLP`). | Stratified splits, leak-free `ColumnTransformer` pipelines, deterministic SHA-256 provenance. |
| **2. Custom CSV → Train** | Upload any tabular CSV, inspect a 5-row preview and column profiles, pick a binary target & optional sensitive attributes, train a leak-free classifier, and run M1–M8 + offline reports. | `25 MB / 100,000 rows / 500 cols` caps, strict binary target validation, preprocessing fit strictly on `X_train`, high-cardinality OHE cap (`max_categories=50`). |
| **3. Bring Your Own Model (BYOM)** | Upload your own fitted `.skops` model (recommended) or opt-in `.joblib`/`.pkl` + labelled evaluation CSV (+ optional reference training CSV), validate schema & 5-row dry-run compatibility, and run full supported diagnostics. | Exact reviewed `TRUSTED_SKOPS_TYPES` allowlist (zero wildcards), ZIP-bomb guard, explicit `.joblib`/`.pkl` risk acknowledgement, honest evaluation-only unavailability (no fabricated drift/gaps/OOD). |

---

## Application Preview

### Case Setup (Light Mode — 3-Workflow Switcher)
![NEUROVEIL Case Setup in Light Mode](docs/assets/case-setup-light.png)

### Autopsy Overview (Dark Mode — Taiwan Credit Default + Histogram Gradient Boosting)
![NEUROVEIL Autopsy Overview in Dark Mode](docs/assets/overview-dark.png)

### Global Explainability (Dark Mode — SHAP, Permutation Importance & PDP/ICE)
![NEUROVEIL Global XAI in Dark Mode](docs/assets/global-xai-dark.png)

---

## Quickstart (Windows)

### Prerequisites
- **Python 3.11+** (verified on Python `3.13.3`)
- **Node.js 18+** & **npm**

### 1. Set Up Backend & Python Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

### 3. Launch NEUROVEIL
```powershell
.\scripts\start_autopsy.ps1
```
This starts FastAPI on `http://127.0.0.1:8000` and the React/Vite UI on `http://localhost:5173`.

> **Demo / Read-Only Mode & Configuration:** Set `$env:DEMO_MODE="true"` before launching to disable all custom CSV and BYOM file-upload endpoints (`HTTP 403`) while keeping built-in benchmarks and Autopsy Bench active. See [`.env.example`](.env.example) for all supported runtime security and storage environment variables (`ALLOW_UNSAFE_PICKLE=false`, `NEUROVEIL_DATA_DIR`, `NEUROVEIL_CORS_ORIGINS`, `NEUROVEIL_ENABLE_DOCS=false`, rate-limit/concurrency controls, and trusted-proxy settings).
>
> **Network Access & Local API Trust Boundary:** NEUROVEIL includes zero telemetry and never uploads user datasets or models. The only optional outbound network call in local mode is first-time acquisition of the built-in `adult_income` and `taiwan_credit` datasets from OpenML via scikit-learn (cached locally thereafter; `breast_cancer` and `synthetic_clean` require no network access). The local FastAPI backend is designed for single-user `localhost` (`127.0.0.1`) operation, does not provide user authentication, and should not be exposed directly to the public internet; any remote deployment requires an appropriately secured authentication layer and deployment architecture.

### Static Showcase Mode (Zero-Backend Public Frontend)
- **Live Public Showcase:** **[https://neuroveil-lab.pages.dev/](https://neuroveil-lab.pages.dev/)** *(hosted on Cloudflare Pages Free — precomputed `v1.0.1` diagnostic samples, no central backend)*

NEUROVEIL includes an optional static showcase build (`VITE_STATIC_DEMO=true`) designed for `$0` static hosting with no central Python backend:

```powershell
cd frontend
$env:VITE_STATIC_DEMO="true"
npm run build
```

- **Precomputed authentic samples:** Serves genuine, deterministic outputs generated by NEUROVEIL `v1.0.1` (`frontend/public/samples/`) for `Breast Cancer Wisconsin`, `Synthetic Clean`, and `Autopsy Bench`, plus downloadable offline HTML/JSON reports.
- **Public sample exploration vs. local execution:** Static Showcase Mode lets visitors explore all diagnostic pages and interactive charts in the browser without running FastAPI, clearly labelled as precomputed results. Live model training, custom CSV uploads, BYOM `.skops` evaluation, arbitrary row explanations, and live Autopsy Bench sweeps remain strictly local so private datasets and models never leave your machine.

---

## Verification & Quality Summary

All results below are measured directly against the repository (`Python 3.13.3`, `scikit-learn 1.10.0`, `skops 0.16.0`, `shap 0.54.1`, `fairlearn 0.15.0`, Windows 11 CPU):

| Verification Gate | Command | Verified Result |
|---|---|---|
| Python Linter | `.\.venv\Scripts\ruff.exe check autopsy_core backend tests` | **PASS** (`0` errors) |
| Full Python Suite (Unit, Oracle, Property, Security, Integration) | `.\.venv\Scripts\pytest.exe -q tests/` | **PASS** (`158 passed`) |
| External Statistical Oracles | `tests/oracle/` (`sklearn`, `scipy`, `fairlearn`) | **PASS** (`< 1e-6` exact match; `< 1e-12` bootstrap ROC/PR-AUC) |
| SHAP Local Additivity Property | `tests/properties/test_phase3_properties.py` | **PASS** (`< 1e-4` across RF, HistGB, LogReg, MLP & one-hot categoricals) |
| Autopsy Bench (`synthetic_clean`, RF, `seeds=(42,43)`, `severity=0.85`) | `autopsy_core.bench.run_autopsy_bench` | **Recall `100.0%` (`12/12`)**, **RC Top-1 `90.0%`**, **RC Top-3 `100.0%`**, **Clean-Control FPR `0.0%`** |
| Frontend Tests, TypeScript & Production Builds | `cd frontend; npm test; npx tsc -b; npm run build` | **PASS** (`15/15` Vitest, `0` TypeScript/Vite errors) |
| Dependency Vulnerability Audits | `npm audit` & OSV PyPI batch scan (64 packages) | **PASS** (`0` known vulnerabilities) |

---

## Documentation

- **[User Guide](docs/USER_GUIDE.md)** — Step-by-step walkthrough for exploring the public showcase, reading diagnostics, running Autopsy Bench, downloading reports, and using local CSV/BYOM workflows.
- **[Installation & Troubleshooting Guide](docs/INSTALLATION_AND_TROUBLESHOOTING.md)** — Verified Windows setup, environment variables, startup/health checks, safe shutdown, and practical fixes for common errors.
- **[Architecture & System Design](docs/ARCHITECTURE.md)** — Public static showcase vs. local execution architecture, module breakdown (M1–M8), data flows, REST API contracts, storage management, and security controls.
- **[Technical Reference](docs/TECHNICAL_REFERENCE.md)** — Implementation-level guide to dataset/model profiling, SHAP, PDP/ICE, fairness, reliability, root-cause synthesis, Autopsy Bench, BYOM, custom CSVs, and offline report generation.
- **[Security & Privacy Guide](docs/SECURITY_AND_PRIVACY.md)** — Local-first data handling, optional OpenML fetch, `.skops` allowlist, unsafe pickle boundaries, localhost trust boundary, and HTTP security headers/CSP.
- **[Limitations & Epistemic Boundaries](docs/LIMITATIONS.md)** — Honest accounting of v1 scope, statistical caveats, evaluation-only BYOM behavior, localhost no-auth boundary, and deferred dependency locking (`M-1`).
- **[Bring Your Own Model (BYOM) Guide](docs/BYOM_GUIDE.md)** — `.skops` export snippet, server-side `ALLOW_UNSAFE_PICKLE` policy, evaluation CSV prep, and capability matrix.
- **[Autopsy Bench Results](docs/AUTOPSY_BENCH_RESULTS.md)** — Measured planted-fault validation results, per-injector breakdown, environment details, and methodology caveats.
- **[Portfolio & Project Overview](docs/PORTFOLIO.md)** — Concise portfolio descriptions, resume bullets, verified technical achievements, and architecture summary.
- **[Environment Configuration Reference](.env.example)** — All supported runtime environment variables, safe defaults, and fail-closed security settings.
- **[Project Status & Phase History](PROJECT_STATUS.md)** — Phase-by-phase engineering and verification log.
- **[Responsible Use & Project Limitations](docs/RESPONSIBLE_USE_AND_PROJECT_LIMITATIONS.md)** — Plain-language intended/inappropriate uses, epistemic and security boundaries, data privacy, and maintenance expectations.
- **[Final Project Completion Report](NEUROVEIL_FINAL_PROJECT_COMPLETION_REPORT.md)** — End-to-end project closure record, test/audit evidence, deployment details, and deliverables summary.
- **[Launch Announcement (Draft)](NEUROVEIL_LAUNCH_ANNOUNCEMENT.md)** — Concise portfolio and LinkedIn project summary.

### Download Project Documentation

Prefer offline reading, printing, or an editable slide deck? Download the synchronized documentation packages directly from the repository:

- **[NEUROVEIL Documentation Handbook (PDF)](docs/downloads/NEUROVEIL_Documentation_Handbook.pdf)** — Print-ready & digital handbook with cover page, Table of Contents, architecture diagrams, screenshots, and clickable links.
- **[NEUROVEIL Documentation Handbook (DOCX)](docs/downloads/NEUROVEIL_Documentation_Handbook.docx)** — Editable Microsoft Word handbook synchronized with the repository Markdown sources.
- **[NEUROVEIL Project Presentation (PPTX)](NEUROVEIL_Project_Presentation.pptx)** — Editable 12-slide widescreen presentation with speaker notes on every slide.
- **[NEUROVEIL Complete Deliverables Package (ZIP)](docs/downloads/NEUROVEIL_Complete_Deliverables.zip)** — Bundled archive containing the PDF & DOCX handbooks, 12-slide PPTX, all Markdown documentation, genuine screenshots, and architecture diagrams.

---

## Ownership, Licensing & Third-Party Notices

**An independent software project by Rudraksha Patil.**

- **Historical MIT Releases & Distributions:** NEUROVEIL `v1.0.0`, `v1.0.1`, and all publicly distributed commits on `main` through commit `f98f50291ade5179b895313f9200f5350637be20` were released under the **MIT License**. Those permissions remain permanently in effect for those versions.
- **Future Releases:** Eligible original changes and future releases after commit `f98f50291ade5179b895313f9200f5350637be20` are © 2026 Rudraksha Patil — All rights reserved, subject to applicable third-party licenses and historical MIT release terms. See [LICENSE](LICENSE) for full terms.
- **Third-Party Software:** All upstream open-source libraries and public benchmark datasets remain the property of their respective authors under their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
