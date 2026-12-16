# NEUROVEIL — Bring Your Own Model (BYOM) Guide

> **Product:** NEUROVEIL — *See beyond the predictions.*
>
> This guide walks through exporting your own trained binary classification model and inspecting it safely in NEUROVEIL.

---

## 1. Supported Model Formats

| Format | Status | Security Policy |
|---|---|---|
| **`.skops`** | **Recommended** | Verified against NEUROVEIL's strict exact-type allowlist (`TRUSTED_SKOPS_TYPES`) + ZIP-bomb check before loading. |
| **`.joblib`** | Server-Disabled by Default (Local Opt-In Only) | Blocked at the server level by default (`ALLOW_UNSAFE_PICKLE=false`, `HTTP 403`). Requires **both** `ALLOW_UNSAFE_PICKLE=true` (with `DEMO_MODE=false`) **and** explicit UI risk acknowledgement. |
| **`.pkl`** | Server-Disabled by Default (Local Opt-In Only) | Blocked at the server level by default (`ALLOW_UNSAFE_PICKLE=false`, `HTTP 403`). Requires **both** `ALLOW_UNSAFE_PICKLE=true` (with `DEMO_MODE=false`) **and** explicit UI risk acknowledgement. |

### Why `.skops` Is Strongly Preferred
Python's `pickle` and `joblib` formats execute arbitrary Python callables during deserialization. A malicious `.joblib` or `.pkl` file can run arbitrary code on your machine the moment it is loaded, and NEUROVEIL's validation/subprocess timeout does **not** constitute an OS-level security sandbox. UI acknowledgement alone cannot override the server's `ALLOW_UNSAFE_PICKLE=false` default, and `DEMO_MODE=true` always blocks uploads regardless of `ALLOW_UNSAFE_PICKLE`. Only enable `ALLOW_UNSAFE_PICKLE=true` locally for model files you explicitly trust. By contrast, `.skops` stores model state in a structured ZIP archive whose referenced Python types are inspected **before** deserialization via `skops.io.get_untrusted_types()`. NEUROVEIL only loads `.skops` files whose types appear in its explicitly audited exact-type allowlist.

---

## 2. Exporting a scikit-learn Pipeline to `.skops`

Always wrap preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and your binary classifier inside a single `sklearn.pipeline.Pipeline` fit on a `pandas.DataFrame` so `feature_names_in_` is preserved automatically:

```python
import pandas as pd
import skops.io as sio
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load your binary dataset and split BEFORE preprocessing
df = pd.read_csv("my_data.csv")
target_col = "churn"
X = df.drop(columns=[target_col])
y = df[target_col]  # 2 classes (e.g. 0/1 or "no"/"yes")

X_train, X_eval, y_train, y_eval = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 2. Build a leak-free Pipeline
num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)),
])
pipe.fit(X_train, y_train)

# 3. Export model safely to .skops
sio.dump(pipe, "my_churn_model.skops")

# 4. Save labelled evaluation CSV (required) and optional reference training CSV
X_eval.assign(**{target_col: y_eval}).to_csv("eval_data.csv", index=False)
X_train.assign(**{target_col: y_train}).to_csv("train_reference.csv", index=False)
```

> **Tip:** Avoid custom Python functions inside `FunctionTransformer` when exporting for `.skops`, as unreviewed custom callables are rejected by NEUROVEIL's strict allowlist.

---

## 3. Preparing Your CSV Files

### Required: Labelled Evaluation CSV
- Must contain all input features expected by your model **plus** the ground-truth binary target column (`2` unique non-null classes).
- Limits: **25 MB**, **100,000 rows**, **500 columns** (UTF-8 / UTF-8-SIG / Latin-1 supported).
- Missing tokens (`""`, `NA`, `N/A`, `?`, `null`, `None`) are parsed cleanly as `NaN`.

### Optional: Reference Training CSV
- Uploading your training split (`train_reference.csv`) is **optional**, but recommended if you want full M1–M8 coverage.
- With a reference training CSV, NEUROVEIL unlocks:
  - M1 Train-vs-Test distribution drift (KS, Chi-square, PSI) & Train↔Test overlap
  - M2 Majority-Class & Logistic Regression reference baselines
  - M3 Train metrics & overfitting / generalization gap
  - M5 Training-distribution k-NN OOD distance percentile
  - Full Root-Cause Engine drift & subgroup-underrepresentation rules

---

## 4. Running BYOM in the NEUROVEIL UI

1. Open **Case Setup** and select the **Bring Your Own Model** tab.
2. **Upload Model:** Select `my_churn_model.skops` (verified immediately against `TRUSTED_SKOPS_TYPES`).
3. **Upload CSV(s):** Upload `eval_data.csv` (required) and optionally `train_reference.csv`.
4. **Target & Positive Class Selection:** Choose your target column and specify which of the 2 values represents the positive class (e.g., `1`, `yes`, `malignant`). NEUROVEIL aligns both `predict()` and `predict_proba()` to your chosen positive class automatically.
5. **Feature Mapping:** If your model exposes `feature_names_in_`, matching CSV columns are auto-mapped. If a column was renamed in your evaluation CSV, map it using the dropdowns.
6. **Validate Compatibility & Dry-Run:** Click **Validate Compatibility & Dry-Run**. NEUROVEIL checks:
   - Binary `classes_` length (`== 2`)
   - Feature name/order & dtype alignment
   - `predict_proba` availability (models without `predict_proba`, such as `RidgeClassifier`, still run with probability-dependent metrics marked unavailable)
   - `scikit-learn` version warnings
   - A 5-row live inference dry-run probe
7. **Inspect the Capability Matrix & Run:** Review which modules are `Available`, `Eval Approx`, or `Unavailable`, then click **Run Diagnostics on Uploaded Model**.

---

## 5. Understanding Evaluation-Only Results

If you run BYOM **without** a reference training CSV:
- Train-dependent checks (M1 drift/overlap, M2 baselines, M3 overfitting gap, M5 training OOD) are explicitly marked **Unavailable**—NEUROVEIL never fabricates self-comparison drift or fake training scores.
- Global SHAP background, LIME perturbations, and noise-flip scales fall back to the evaluation CSV with an explicit `eval_split_approximation` disclosure.
- The **Explanation Trust Indicator** is capped at **`Medium`** (never `High`) because training-distribution OOD cannot be verified.
- Offline HTML and JSON reports include an **Evaluation-Only BYOM Run** banner and your uploaded model's **SHA-256 hash**.

---

## 6. Warning on `.joblib` and `.pkl` Files

If you upload a `.joblib` or `.pkl` file, NEUROVEIL pauses and displays a red **High-Risk Format** card requiring you to check an explicit acknowledgement box before any deserialization occurs:
- **Arbitrary code execution risk:** Pickle/joblib files can run arbitrary code when loaded.
- **No OS-level security sandbox:** Although NEUROVEIL runs a pre-check in an isolated subprocess with an enforceable `15s` kill timeout to prevent server hangs, standard Windows Python execution is **not** a security sandbox.
- **Rule of thumb:** Only opt in for trusted local `.joblib`/`.pkl` files you trained yourself, and never enable unsafe loading on shared or untrusted files. In `DEMO_MODE=true`, all uploads are blocked (`HTTP 403`).
