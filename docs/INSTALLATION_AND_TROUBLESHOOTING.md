# NEUROVEIL — Installation, Setup & Troubleshooting Guide

> **Product:** NEUROVEIL — *See beyond the predictions.*  
> **Target Platform:** Windows 10/11 (PowerShell 5.1+), CPU-only (no GPU or Docker required)

---

## 1. Prerequisites

- **Python 3.11+** (verified on Python `3.13.3`)
- **Node.js 18+** & **npm** (verified on Node `24.8.0` / npm `11.6.0`)
- **Git** (to clone the repository)

Verify prerequisites in PowerShell:

```powershell
python --version
node --version
npm --version
```

---

## 2. Installation Steps (Windows PowerShell)

### Step 1 — Clone the Repository
```powershell
git clone https://github.com/rudrakshapatil24/NEUROVEIL.git
cd NEUROVEIL
```

### Step 2 — Create Python Virtual Environment & Install Backend
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Step 3 — Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## 3. Optional Environment Configuration

NEUROVEIL works out of the box with safe local defaults. See [`.env.example`](../.env.example) for every supported runtime variable:

| Variable | Default | Purpose |
|---|---|---|
| `DEMO_MODE` | `false` | Set `true` to disable all CSV/BYOM uploads (`HTTP 403`) while keeping built-in benchmarks active. |
| `ALLOW_UNSAFE_PICKLE` | `false` | Keep `false`. Only set `true` for trusted local `.joblib`/`.pkl` files when `.skops` is not possible. |
| `NEUROVEIL_DATA_DIR` | *(unset)* | Optional custom root for `cache/`, `uploads/`, and `reports/`. Fails fast if invalid or unwritable. |
| `NEUROVEIL_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed browser origins (`allow_credentials=False`; wildcards rejected). |
| `NEUROVEIL_ENABLE_DOCS` | `false` | Set `true` locally if you want `/docs`, `/redoc`, and `/openapi.json` enabled. |
| `NEUROVEIL_RATE_LIMIT_PER_MIN` | `30` | Per-IP sliding-window request limit. |
| `NEUROVEIL_MAX_ACTIVE_JOBS` | `2` | Active CPU-heavy job cap (hard ceiling: `2`). |
| `NEUROVEIL_MAX_PENDING_JOBS` | `4` | Queued background job cap (hard ceiling: `4`). |

---

## 4. Starting NEUROVEIL Locally

From the repository root:

```powershell
.\scripts\start_autopsy.ps1
```

Optional launcher parameters:
- `-DemoMode`: Starts with `DEMO_MODE=true`.
- `-DataDir "D:\NEUROVEIL Data"`: Sets `NEUROVEIL_DATA_DIR` if not already set in the shell.
- `-NoBrowser`: Starts backend and frontend without opening a browser tab automatically.

**Localhost Endpoints:**
- **Frontend UI:** `http://localhost:5173`
- **Backend API:** `http://127.0.0.1:8000` (bound to localhost only)

---

## 5. Verifying the Installation Is Running

1. Check backend health in PowerShell:
   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health"
   ```
   Expected response includes `"status": "ok"`, `version`, `python_version`, and `sklearn_version`.
2. Open `http://localhost:5173` and verify the bottom-left sidebar shows **Engine: Connected**.
3. Optionally run the automated verification suites:
   ```powershell
   .\.venv\Scripts\pytest.exe -q tests/
   .\.venv\Scripts\ruff.exe check autopsy_core backend tests
   cd frontend; npm test; npx tsc -b; cd ..
   ```

---

## 6. Safe Shutdown

- Close the two PowerShell windows opened by `start_autopsy.ps1` (or press `Ctrl+C` in each window).
- On clean exit, `UploadStore`'s `atexit` handler automatically removes staged per-session temporary upload directories.

---

## 7. Troubleshooting Guide

### Python Environment Problems
- **PowerShell blocks `Activate.ps1`:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or invoke `.venv` tools directly (`.\.venv\Scripts\python.exe`, `.\.venv\Scripts\pytest.exe`).
- **`ModuleNotFoundError` on startup:** Ensure you installed in editable mode inside `.venv` (`.\.venv\Scripts\pip.exe install -e ".[dev]"`).

### Node / npm Problems
- **Vite or TypeScript errors after pulling updates:** Re-sync packages cleanly with `cd frontend; npm ci; cd ..`.
- **Unsupported Node version:** Upgrade to Node.js 18+ LTS.

### Port Conflicts (`8000` or `5173` Already in Use)
- Identify the process using the port in PowerShell:
  ```powershell
  Get-NetTCPConnection -LocalPort 8000,5173 -ErrorAction SilentlyContinue | Select-Object LocalPort, State, OwningProcess
  ```
- Stop the conflicting process or close an earlier NEUROVEIL launcher session, then restart `.\scripts\start_autopsy.ps1`.

### Backend Startup Errors
- **`StorageConfigError`:** `NEUROVEIL_DATA_DIR` points to an invalid, file-occupied, or unwritable path. Unset it (`Remove-Item Env:\NEUROVEIL_DATA_DIR`) or point it to a writable directory.
- **CORS errors in browser console:** Ensure you opened `http://localhost:5173` (or added your local origin to `NEUROVEIL_CORS_ORIGINS`).

### Dataset Loading & Upload Validation Failures
- **OpenML download fails (`adult_income` / `taiwan_credit`):** First-time use requires internet access to OpenML; once cached under `data/cache/`, these datasets run offline. `breast_cancer` and `synthetic_clean` never require internet access.
- **CSV rejected (`HTTP 422`):** Verify the file is `<= 25 MB`, `<= 100,000` rows, `<= 500` columns, has strictly `2` target classes (binary classification), and contains non-empty valid UTF-8/Latin-1 text. All-NaN feature columns are automatically excluded and surfaced as a caveat.

### Model Compatibility & BYOM Failures
- **`.skops` rejected (`ModelLoadSecurityError`):** Your pipeline includes an estimator or custom callable outside `TRUSTED_SKOPS_TYPES`. Rebuild with standard scikit-learn transformers/classifiers.
- **`.joblib`/`.pkl` rejected (`HTTP 403`):** Unsafe pickle loading is disabled by default. Re-export using `skops.io.dump()` (see [BYOM Guide](BYOM_GUIDE.md)).
- **Feature/column mismatch:** Ensure your evaluation CSV contains the exact feature columns expected by `model.feature_names_in_` (if present) and the binary target column.

### Report Generation & Browser Issues
- **Blank/stale UI after local update:** Hard-refresh the browser (`Ctrl+Shift+R`) to clear cached Vite assets.
- **Downloaded HTML report blocked by strict iframe embed:** Open the downloaded `.html` file directly in a browser tab; offline reports carry `frame-ancestors 'none'` and `script-src 'none'` by design.
