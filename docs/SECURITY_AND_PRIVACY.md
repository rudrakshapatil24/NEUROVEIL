# NEUROVEIL — Security & Privacy Guide

> **Product:** NEUROVEIL — *See beyond the predictions.*

This document states precisely what NEUROVEIL's security and privacy controls guarantee—and where their boundaries lie.

---

## 1. Local-First Data Processing & Privacy

- **Zero telemetry or analytics:** Neither the Python backend nor the React frontend includes analytics SDKs, crash telemetry, tracking pixels, or advertising scripts.
- **User datasets & models stay local:** Custom CSVs and uploaded BYOM models are processed exclusively by the local FastAPI engine on the user's machine and are never transmitted to any NEUROVEIL server.
- **Browser storage:** The frontend stores only the user's UI theme preference (`model-autopsy-theme`) in `localStorage`.

---

## 2. Public Static Showcase Isolation (`https://neuroveil-lab.pages.dev/`)

- Built with `VITE_STATIC_DEMO=true` and hosted on **Cloudflare Pages Free** with **no central Python backend**.
- Serves only static precomputed `v1.0.1` JSON and offline HTML sample files from `/samples/*`.
- Makes **zero `/api/*` requests** and accepts **zero user file uploads**.
- Standard hosting provider access logs and TLS termination apply only to Cloudflare Pages (website delivery) and GitHub (public repository hosting).

---

## 3. Optional OpenML Network Access (Local Mode Only)

- Two built-in benchmark datasets—`adult_income` and `taiwan_credit`—use `sklearn.datasets.fetch_openml()` on first use to download public benchmark data and cache it locally under `data/cache/` (or `<NEUROVEIL_DATA_DIR>/cache`).
- After the first download, they run completely offline.
- `breast_cancer` and `synthetic_clean` never make network requests.
- This is optional public benchmark acquisition only—never telemetry and never an upload of user data.

---

## 4. Upload Handling & Temporary File Lifecycle

- **Streaming size caps:** Uploads stream in `1 MB` chunks with strict caps of **25 MB** for CSVs (`100,000` rows / `500` cols) and **50 MB** for model files.
- **Isolated storage:** Each server session creates a dedicated directory (`tempfile.mkdtemp(prefix="neuroveil_uploads_")`, or under `<NEUROVEIL_DATA_DIR>/uploads` when configured) and stores files under 128-bit cryptographic filenames (`secrets.token_hex(16)` + validated extension). User-supplied filenames are sanitized for display only and never used in filesystem paths.
- **Automatic cleanup & retention:** Staged files expire after **30 minutes** (`max_items=12`), partial writes and failed validations are cleaned up in `try/finally` blocks, and session directories are removed on clean process exit (`atexit`). Completed in-memory runs (`_RunStore`, max `20`) and bench jobs (`_BenchStore`, max `8`) clear on restart.

---

## 5. Model Deserialization Controls

- **`.skops` (Recommended):** Before loading, NEUROVEIL validates ZIP integrity, entry count (`<= 5,000`), and uncompressed size (`<= 250 MB`), then enforces an exact 17-entry `TRUSTED_SKOPS_TYPES` allowlist with **zero module-prefix wildcards**. Unknown types or custom callables are rejected with `HTTP 422`.
- **`.joblib` / `.pkl` (Disabled by Default):** Rejected pre-deserialization (`HTTP 403`) unless the server is explicitly launched with `ALLOW_UNSAFE_PICKLE=true` (and `DEMO_MODE=false`) **and** the user explicitly opts in.
- **Explicit boundary:** Even when `ALLOW_UNSAFE_PICKLE=true` is enabled, the 15-second isolated `python -I` subprocess pre-check protects against hangs only—**standard Windows Python execution is NOT an OS-level security sandbox** against malicious pickle payloads. Treat `.joblib`/`.pkl` strictly as a trusted-local-file workflow.

---

## 6. Local API Trust Boundary & `DEMO_MODE`

- **Single-user localhost design:** The FastAPI backend binds to `127.0.0.1:8000` by default and **does not provide user authentication or multi-tenant isolation**.
- **Do not expose directly to the public internet:** Remote or multi-user access requires an appropriately secured authentication layer, TLS termination, and deployment architecture in front of the service.
- **Built-in API hardening:**
  - `DEMO_MODE=true` disables all upload and custom/BYOM endpoints (`HTTP 403`) and forces `ALLOW_UNSAFE_PICKLE=false`.
  - `NEUROVEIL_ENABLE_DOCS=false` disables `/docs`, `/redoc`, and `/openapi.json` by default.
  - Fail-closed CORS (`allow_credentials=False`, wildcards rejected).
  - Fail-closed reverse-proxy handling (`NEUROVEIL_TRUST_PROXY_HEADERS=false`; `NEUROVEIL_TRUSTED_PROXIES` rejects `0.0.0.0/0`, `::/0`, or any invalid entry).
  - Per-IP in-memory sliding-window rate limiter (`30/min`, bounded `4,096` IPs) + `BoundedExecutionController` (hard ceilings: `2` active / `4` pending CPU jobs).
  - Sanitized HTTP 500 and worker error responses (no stack traces or filesystem paths leaked to clients).

---

## 7. HTTP Security Headers & Content Security Policy

- **Backend API & Offline Reports (`backend/main.py`):** Attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, and strict CSP headers (including unhandled 500s). Offline HTML reports enforce `script-src 'none'` and `connect-src 'none'`.
- **Public Static Showcase (`frontend/public/_headers`):** Applies all 4 global security headers plus a site-wide CSP (`script-src 'self' 'unsafe-inline' 'unsafe-eval'` required by `plotly.js-dist-min` and pre-paint theme init; zero unsafe HTML sinks exist in `frontend/src/`), and overrides `/samples/*` with a stricter report CSP (`default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`).

---

## 8. Third-Party Dependencies

- Frontend (`289` packages in `frontend/package-lock.json`) and Python (`64` installed packages in `.venv`) were audited with `npm audit` and OSV PyPI batch queries, showing **0 known vulnerabilities** and **0 GPL/LGPL/AGPL** licenses.
- See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for complete attribution and license texts.
