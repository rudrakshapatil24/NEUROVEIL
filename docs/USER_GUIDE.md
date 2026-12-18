# NEUROVEIL — User Guide

> **Product:** NEUROVEIL — *See beyond the predictions.*  
> **Live Public Showcase:** [https://neuroveil-lab.pages.dev/](https://neuroveil-lab.pages.dev/)

This guide walks through using NEUROVEIL in both **Public Static Showcase Mode** (browser-only, zero setup) and **Complete Local Mode** (custom CSVs, Bring Your Own Model, live training, and arbitrary row explanations).

---

## 1. Exploring the Public Static Showcase

1. Open **[https://neuroveil-lab.pages.dev/](https://neuroveil-lab.pages.dev/)**.
2. On the **Case Setup** landing view, NEUROVEIL loads genuine precomputed `v1.0.1` diagnostic samples without making any `/api/*` requests:
   - **Breast Cancer Wisconsin** (`Random Forest`)
   - **Synthetic Clean** (`Random Forest`)
3. Click **Open Diagnostics** (or **Load Sample** on the second dataset) to inspect the loaded run, or switch between samples at any time using the top showcase banner.
4. Use the top-right **Light / Dark** toggle to switch themes. All Plotly charts update to match the active theme.
5. Click **Ownership & Licensing** in the footer at any time to review authorship, historical MIT release boundaries (`v1.0.0`, `v1.0.1`, commits through `f98f502`), and third-party acknowledgements.

---

## 2. Navigating Diagnostic Pages

Use the left sidebar (or the mobile navigation menu on narrow screens) to move across the eight diagnostic sections:

| Section | What You See |
|---|---|
| **Autopsy Overview** | Executive summary, headline test metrics, severity-ranked findings, and top root-cause hypotheses. |
| **Data & Drift** | Feature quality table, missingness-vs-target tests, duplicate/overlap counts, class balance, train-vs-test drift (KS, Chi-square, PSI), and heuristic leakage alerts. |
| **Performance** | Confusion matrix, ROC & PR curves, bootstrap 95% confidence intervals, threshold sweep trade-offs, and train-vs-test generalization gap. |
| **Global XAI** | Permutation importance, global SHAP summary, Partial Dependence Plots (PDP) + Individual Conditional Expectation (ICE) curves, and correlated feature clusters (`\|r\| >= 0.80`). |
| **Row Investigator** | Per-row Local SHAP waterfall, 5-seed LIME explanation, and **Explanation Trust Indicator** (`High` / `Medium` / `Low`) with explicit non-proof caveats. *(In Static Showcase Mode, precomputed suggested rows are available; in Local Mode, any held-out test row can be explained on demand.)* |
| **Fairness Profile** | Fairlearn subgroup metrics (Demographic Parity, Disparate Impact, Equalized Odds, TPR/FPR gaps), bootstrap 95% CIs, subgroup counts, and Assistive vs. Punitive guidance. |
| **Reliability & Errors** | Calibration diagram (ECE/MCE/Brier), confidence buckets, high-confidence errors, Error Tree cohorts, and noise-flip robustness. |
| **Root Causes** | Corroborated cross-module failure hypotheses requiring `>= 2` evidence signals, framed explicitly as statistical association leads rather than proof of causation. |

---

## 3. Using Autopsy Bench

1. Select **Autopsy Bench** in the sidebar under **Validation**.
2. In **Static Showcase Mode**, NEUROVEIL loads a genuine precomputed `v1.0.1` Autopsy Bench run showing Detector Recall, Root-Cause Top-1/Top-3 accuracy, clean-control False-Positive Rate (FPR), and per-injector breakdowns.
3. In **Local Mode**, you can configure the dataset, model family, random seeds (`1–10`), and fault severity (`0.0–1.0`) and execute a fresh planted-fault sweep locally.

---

## 4. Downloading Offline Reports

- From the top bar or Case Setup cards, click **HTML Report** to open/save a self-contained offline HTML report (inline SVGs, dark screen + print-friendly light stylesheet, zero external CDNs).
- Click **JSON** to download the strict JSON case report (`allow_nan=False`, complete SHA-256 provenance).

---

## 5. Running the Complete Local Application

For custom CSV training, Bring Your Own Model (BYOM), live Autopsy Bench sweeps, and on-demand explanations for arbitrary rows, run NEUROVEIL locally on your machine:

1. Follow the **[Installation & Troubleshooting Guide](INSTALLATION_AND_TROUBLESHOOTING.md)** to set up Python and Node.js.
2. Start the local stack from the repository root:
   ```powershell
   .\scripts\start_autopsy.ps1
   ```
3. Open `http://localhost:5173`. The sidebar status indicator will show **Engine: Connected** along with your local Python and scikit-learn versions.

### Local Workflows on Case Setup
- **Built-in Benchmark:** Choose one of 4 datasets (`breast_cancer`, `adult_income`, `taiwan_credit`, `synthetic_clean`) and 4 model families (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `MLP`).
- **Custom CSV → Train:** Upload a tabular binary CSV (`<= 25 MB`, `<= 100,000` rows, `<= 500` columns), review the 5-row preview and column profile, select the binary target and optional sensitive columns, and run a leak-free diagnostic pipeline.
- **Bring Your Own Model (BYOM):** Upload a fitted `.skops` model (recommended; see [BYOM Guide](BYOM_GUIDE.md)) plus a labelled evaluation CSV (and optional reference training CSV), run the 7-point compatibility check, and inspect all supported diagnostics.

---

## 6. Understanding Common Messages & Errors

- **`Cannot reach the NEUROVEIL backend`:** The local FastAPI server is not running on `127.0.0.1:8000`. Launch `.\scripts\start_autopsy.ps1` or inspect the FastAPI console window.
- **`DEMO_MODE` (`HTTP 403`):** Custom CSV and BYOM uploads are intentionally disabled when the backend is launched with `DEMO_MODE=true`.
- **`ModelLoadSecurityError` (`HTTP 422`):** An uploaded `.skops` archive contains a type outside NEUROVEIL's audited 17-type `TRUSTED_SKOPS_TYPES` allowlist.
- **`HTTP 403` on `.joblib`/`.pkl`:** Unsafe pickle deserialization is disabled by default (`ALLOW_UNSAFE_PICKLE=false`). Export your model to `.skops` instead.
- **`UnsupportedTaskError`:** Version 1 strictly supports tabular binary classification (`2` target classes).
- **`HTTP 429` / `HTTP 503`:** Per-IP rate limiting (`30/min`) or bounded CPU execution limits (`2` active / `4` pending jobs) were reached; wait for in-flight runs to finish and retry.
