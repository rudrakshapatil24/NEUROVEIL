# NEUROVEIL — Responsible Use, Project Limitations & Maintenance Policy

> **Product:** NEUROVEIL — *See beyond the predictions.*  
> **Attribution:** An independent software project by Rudraksha Patil.  
> **Notice:** This document is a plain-language technical and operational guide intended to set clear expectations for users and reviewers. It is **not** a lawyer-reviewed legal contract, regulatory certification, or guarantee of legal protection.

---

## 1. Project Purpose

NEUROVEIL is an independent, local-first machine-learning diagnostics workbench built to help developers, students, and ML engineers inspect **tabular binary classification** models—surfacing data quality issues, drift, performance uncertainty, SHAP/PDP/ICE explanations, subgroup disparity metrics, probability calibration, and corroborated root-cause hypotheses.

---

## 2. Intended & Inappropriate Uses

### Intended Uses
- Exploratory model evaluation, debugging, and educational study on tabular binary classification tasks.
- Local inspection of custom CSV datasets and trusted `.skops` scikit-learn pipelines on a single-user workstation.
- Generating offline HTML/JSON diagnostic case reports as starting points for engineering review.

### Inappropriate Uses
- **Sole basis for high-impact decisions:** Do not use NEUROVEIL outputs as the sole basis for medical, clinical, credit, hiring, legal, safety-critical, or regulatory decisions.
- **Compliance or fairness certification:** NEUROVEIL does not certify legal compliance, security certification, or freedom from algorithmic discrimination.
- **Direct public internet exposure of the local API:** The FastAPI backend is designed for single-user `localhost` (`127.0.0.1`) operation and has no built-in authentication.

---

## 3. Diagnostic & Statistical Limitations

- **Analytical indicators, not guarantees:** All metrics, alerts, and visual outputs depend on input data quality, model compatibility, configuration thresholds, and statistical assumptions.
- **Fairness metrics do not prove fairness:** Measuring Demographic Parity, Equalized Odds, or TPR/FPR gaps surfaces observed disparities across selected attributes; it cannot establish that a model is free from bias or proxy discrimination, and fairness impossibility results prevent a single universal score.
- **Explanations & root causes are not proof of causation:** The M5 **Explanation Trust Indicator** measures SHAP/LIME consistency, stability, and training-distribution proximity—never causal correctness. The **Cross-Module Root-Cause Engine** outputs ranked statistical association hypotheses requiring human domain verification.
- **Task scope:** Version 1 strictly supports tabular binary classification (`2` classes).

---

## 4. Benchmark Limitations

- **Autopsy Bench (`docs/AUTOPSY_BENCH_RESULTS.md`):** Measured synthetic planted-fault trials (`12/12` pre-validation, `12/12` recall, `9/10` Root-Cause Top-1, `10/10` Top-3, `0.0%` clean-control FPR at `severity=0.85` across 2 seeds on `synthetic_clean` + `RandomForest`) verify detector wiring and high-severity sensitivity under controlled conditions.
- Synthetic benchmark scores do **not** guarantee equivalent detection rates on subtle, noisy, or domain-specific real-world failures.

---

## 5. Data Handling & Privacy

- **Local-first processing:** Custom CSV datasets and uploaded BYOM models are processed exclusively on the user's local machine and are never transmitted to any NEUROVEIL server.
- **Zero telemetry:** Neither the backend nor frontend includes analytics, tracking scripts, or automatic user data uploads.
- **Optional OpenML downloads:** Two built-in benchmarks (`adult_income`, `taiwan_credit`) fetch public data from OpenML via scikit-learn on first use and cache it locally under `data/cache/` (or `<NEUROVEIL_DATA_DIR>/cache`). `breast_cancer` and `synthetic_clean` require no network access.
- **Temporary upload lifecycle:** Uploaded files stream into isolated per-session directories (`128-bit` UUID filenames, `25 MB` CSV / `50 MB` model caps, `30-minute` TTL, `max_items=12`), with `try/finally` failure cleanup and `atexit` removal on clean shutdown. In-memory runs (`_RunStore`, max `20`) and bench jobs (`_BenchStore`, max `8`) clear on restart.
- **Public static showcase (`https://neuroveil-lab.pages.dev/`):** Serves precomputed static `v1.0.1` samples only, accepts zero user uploads, and makes zero `/api/*` calls.

---

## 6. Security Limitations

- **Single-user localhost boundary:** Do not expose `backend/main.py` directly to the public internet without a separately reviewed authentication layer and deployment architecture.
- **Unsafe pickle restriction:** `.joblib`/`.pkl` loading is disabled by default (`ALLOW_UNSAFE_PICKLE=false`). Opting in is strictly a trusted-local-file workflow—standard Windows Python execution is **not** an OS-level security sandbox.
- **Per-process rate limiting & deferred lockfile (`M-1`):** Rate limiting is in-memory per process; `pyproject.toml` uses `>=` lower bounds without a committed Python lockfile (tracked as deferred maintenance `M-1`).

---

## 7. Third-Party Attribution & Licensing Boundaries

- **Historical MIT boundary:** Releases `v1.0.0`, `v1.0.1`, and publicly distributed commits on `main` through `f98f50291ade5179b895313f9200f5350637be20` retain their applicable MIT License permissions.
- **Future original changes:** Eligible original changes after `f98f502` are subject to the proprietary terms stated in [`LICENSE`](../LICENSE).
- **Third-party exclusions:** All upstream open-source libraries, public benchmark datasets, and externally sourced or unverified assets remain the property of their respective authors under their own licenses (see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)). NEUROVEIL claims no ownership of excluded third-party materials and implies no endorsement by any third-party organization.

---

## 8. User Responsibility

Users remain solely responsible for verifying input data legality and privacy, validating model compatibility, independently confirming diagnostic findings, and making any engineering, operational, or business decisions based on NEUROVEIL outputs.

---

## 9. Maintenance & Support Policy

NEUROVEIL is maintained as an independent software project with **no guarantee of ongoing maintenance, SLA, support, or uptime** (free-tier public showcase hosting remains subject to provider terms and limits). Future maintenance follows these operational practices:
1. Keep the last verified stable commit identifiable and preserve historical tags (`v1.0.0`, `v1.0.1`) and licensing records.
2. Review dependency security alerts and third-party license changes before upgrading; never blindly merge automated dependency PRs.
3. Create verified local recovery backups before major architectural or dependency changes.
4. Validate untrusted models/datasets strictly and never expose local services publicly without a separately reviewed security architecture.
