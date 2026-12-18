# NEUROVEIL — Complete Hyperlink & Navigation Audit Report (Phase 19F.1)

**Scope:** All presentation, documentation handbook, Markdown, and ZIP deliverables created or repackaged in Phases 19, 19E, and 19F.

---

## 1. Consolidated Link Audit Table

| File | Links found | Working internal links | Verified external links | Broken links |
|---|---:|---:|---:|---:|
| PPTX (`NEUROVEIL_Project_Presentation.pptx`) | 7 | 0 (not applicable) | 7 (4 unique URLs, all `HTTP 200`) | 0 |
| PDF (`NEUROVEIL_Documentation_Handbook.pdf` + `NEUROVEIL_Project_Presentation_Preview.pdf`) | 73 (`66` handbook + `7` preview) | 37 (`16` TOC + `21` internal chapter/bookmark jumps; `134` PDF `/Dest` targets) | 36 (`29` handbook + `7` preview; all `HTTP 200`) | 0 |
| DOCX (`docs/downloads/NEUROVEIL_Documentation_Handbook.docx`) | 50 (Word COM total: `29` external + `7` body internal + `14` TOC links) | 21 (`7` internal chapter bookmark links + `14` clickable TOC links; `27` bookmarks) | 29 (13 unique URLs, all `HTTP 200`) | 0 *(4 caught & fixed during audit)* |
| Markdown (`README.md` + `docs/*.md`, 10 files) | 42 (`31` internal relative + `11` external) | 31 (all verified on disk; `0` local `file:///C:` paths) | 11 (5 unique URLs, all `HTTP 200`) | 0 |
| ZIP (`docs/downloads/NEUROVEIL_Complete_Deliverables.zip`) | 23 files (`START_HERE.md` has `16` internal + `3` external links) | 16 (all `START_HERE.md` relative targets verified inside archive) | 3 (all `HTTP 200`) | 0 |

---

## 2. Status Classification Breakdown

### Verified Working (Live `HTTP 200` External & Verified Internal)
All external destinations across PPTX, DOCX, PDF, Markdown, and `START_HERE.md` were independently queried via HTTP `HEAD`:
- `https://neuroveil-lab.pages.dev/` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL/releases` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL/releases/tag/v1.0.1` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL/releases/tag/v1.0.0` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL/blob/main/docs/AUTOPSY_BENCH_RESULTS.md` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL/blob/main/.env.example` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL/blob/main/docs/assets/case-setup-light.png` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL/blob/main/docs/assets/overview-dark.png` — **HTTP 200**
- `https://github.com/rudrakshapatil24/NEUROVEIL/blob/main/docs/assets/global-xai-dark.png` — **HTTP 200**
- `https://github.com/certifi/python-certifi` — **HTTP 200**
- `https://github.com/tqdm/tqdm` — **HTTP 200**
- `https://mozilla.org/MPL/2.0/` — **HTTP 200**
- `https://spdx.org/licenses/MIT.html` — **HTTP 200**
- `https://www.apache.org/licenses/LICENSE-2.0` — **HTTP 200**

### Broken and Corrected During Audit
1. **DOCX `.env.example` relative link:** Stripped leading `.` (`.../blob/main/env.example`) → **Fixed** to `.../blob/main/.env.example` (`HTTP 200`).
2. **DOCX `docs/PORTFOLIO.md` asset links (`case-setup-light.png`, `overview-dark.png`, `global-xai-dark.png`):** Missing `docs/` prefix (`.../blob/main/assets/...`) → **Fixed** to `.../blob/main/docs/assets/...` (`HTTP 200`).

### Intentionally Unavailable on GitHub Until Publication (Commit & Push)
- Repository-relative download links in `README.md` (`docs/downloads/NEUROVEIL_Documentation_Handbook.pdf`, `docs/downloads/NEUROVEIL_Documentation_Handbook.docx`, `NEUROVEIL_Project_Presentation.pptx`, `docs/downloads/NEUROVEIL_Complete_Deliverables.zip`) and newly created Phase 19 docs (`docs/USER_GUIDE.md`, `docs/INSTALLATION_AND_TROUBLESHOOTING.md`, `docs/TECHNICAL_REFERENCE.md`, `docs/SECURITY_AND_PRIVACY.md`, `docs/PORTFOLIO.md`) **exist and pass local path verification on disk**, and will resolve on GitHub immediately once Phase 19/19E/19F is committed and pushed to `origin/main`.

### Standalone vs. ZIP Handbook PDF Synchronization (Phase 19F.2 Verified)
- Both the standalone `docs/downloads/NEUROVEIL_Documentation_Handbook.pdf` and `handbook/NEUROVEIL_Documentation_Handbook.pdf` inside `docs/downloads/NEUROVEIL_Complete_Deliverables.zip` are byte-for-byte identical (`1,608,565` bytes, `66` clickable link annotations, `134` internal destinations, `0` broken links, SHA-256 `e878bfd3d49b8e26af9998b0c081b5dfdc21cd83522cf8448b8de2fa0c5277ff`).

### Not Applicable / Valid Without External Test
- **Email addresses:** None present in deliverables (not applicable).
- **Localhost URLs (`http://127.0.0.1:8000`, `http://localhost:5173`):** Intentionally kept as formatted monospace code spans rather than external hyperlinks.
