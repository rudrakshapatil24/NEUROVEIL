# NEUROVEIL — Presentation Redesign QA Record (Phase 19F)

**Deliverables Audited:**
- `NEUROVEIL_Project_Presentation.pptx` (`621,750` bytes, 16:9 widescreen, 12 slides)
- `NEUROVEIL_Project_Presentation_Preview.pdf` (`621,155` bytes, exported directly from Microsoft PowerPoint)

---

## 1. Design Identity & Editorial Direction

- **Visual System:** Warm editorial paper canvas (`#F6F5F1`), deep charcoal ink (`#18181B`), warm muted stone secondary text (`#52525B` / `#71717A`), hairline rules (`#D6D3CD`), and a single restrained deep-teal accent (`#0F766E`) with muted amber (`#B45309`) reserved strictly for limitations/caveats. Deep charcoal (`#18181B`) is used selectively on Slide 12 as a quiet editorial closing bookend with a high-contrast warm-paper contact strip.
- **Typography:** `Segoe UI` + `Consolas` monospace labels, generous whitespace, varied slide compositions (no repeated 4-card grids, no gradients, no glassmorphism, no glowing borders, no decorative AI artwork).
- **Plain-Language Storytelling:** Every technical concept (data leakage, data drift, SHAP, PDP, ICE, TPR/FPR, Demographic Parity, Equalized Odds, calibration, root-cause corroboration) is explained simply before or alongside technical terminology.

---

## 2. Slide-by-Slide Verification (12 / 12 Visually Inspected)

All 12 slides were opened in **Microsoft PowerPoint (`Office16\POWERPNT.EXE`)**, exported to `1280 × 720` PNGs, and visually inspected individually:

| Slide | Title / Purpose | Visual Assets Used | Speaker Notes | Hyperlinks | Visual QA Status |
|---:|---|---|---:|---:|---|
| 1 | Product Identity — *See beyond the predictions.* | Official logo + genuine `overview-dark.png` | 599 chars | 2 | **PASS** |
| 2 | The Problem — *A good prediction doesn't always mean a good model.* | Opening question callout + 4-row hairline index | 824 chars | 0 | **PASS** |
| 3 | The Solution — *One workbench. A deeper understanding of model behaviour.* | 2×3 hairline USP grid | 695 chars | 0 | **PASS** |
| 4 | Workflow — *How NEUROVEIL turns a dataset and model into actionable findings* | Native 6-stage horizontal flow + 3 input modes | 806 chars | 0 | **PASS** |
| 5 | Explainability — *Understanding predictions — and when to trust them* | Genuine `global-xai-dark.png` + Trust Indicator callout | 797 chars | 0 | **PASS** *(headline shortened to 1 line during visual QA)* |
| 6 | Fairness Diagnostics — *Overall performance can hide unequal outcomes.* | Native illustrative disparity diagram (no fabricated UI) | 950 chars | 0 | **PASS** |
| 7 | Reliability & Root-Cause Investigation | 3-col reliability band + native `>=2` corroboration diagram | 824 chars | 0 | **PASS** |
| 8 | Self-Validation · Autopsy Bench | Data-driven 300-DPI matplotlib bar chart (`docs/AUTOPSY_BENCH_RESULTS.md`) | 800 chars | 1 | **PASS** |
| 9 | Product Demonstration — Public Showcase vs. Local App | Genuine `case-setup-light.png` & `overview-dark.png` | 763 chars | 1 | **PASS** |
| 10 | Security & Privacy — Practical safeguards & honest boundaries | Two-column architectural ledger | 792 chars | 0 | **PASS** |
| 11 | Engineering & Verification | Tech stack list + hairline quality-gate table | 746 chars | 0 | **PASS** |
| 12 | Conclusion — Three Takeaways & Project Identity | Official logo + high-contrast warm-paper link bar | 547 chars | 3 | **PASS** *(link bar contrast upgraded during visual QA)* |

---

## 3. Verified Hyperlinks (All 7 Real OOXML Relationships + Live `HTTP 200`)

- **Slide 1:** `Open NEUROVEIL Live Showcase` → `https://neuroveil-lab.pages.dev/` (`HTTP 200`); `View GitHub Repository` → `https://github.com/rudrakshapatil24/NEUROVEIL` (`HTTP 200`).
- **Slide 8:** `Read Autopsy Bench Results` → `https://github.com/rudrakshapatil24/NEUROVEIL/blob/main/docs/AUTOPSY_BENCH_RESULTS.md` (`HTTP 200`).
- **Slide 9:** `Open Live Showcase` → `https://neuroveil-lab.pages.dev/` (`HTTP 200`).
- **Slide 12:** `Open NEUROVEIL Live Showcase` → `https://neuroveil-lab.pages.dev/` (`HTTP 200`); `View GitHub Repository` → `https://github.com/rudrakshapatil24/NEUROVEIL` (`HTTP 200`); `Releases` → `https://github.com/rudrakshapatil24/NEUROVEIL/releases` (`HTTP 200`).
- **PDF Preview Preservation:** Binary PDF annotation audit confirmed all **7/7 `/Subtype /Link` annotations** survived export in `NEUROVEIL_Project_Presentation_Preview.pdf`.

---

## 4. Technical Accuracy & Integrity Checks

- **Archive Integrity:** `zipfile.testzip() == None`; opens cleanly in Microsoft PowerPoint with zero repair warnings.
- **Fact Alignment:** All metrics (`12/12` pre-validation, `12/12` recall, `9/10` RC Top-1, `10/10` RC Top-3, `0.0%` clean-control FPR, `158/158` Python tests, `15/15` Vitest tests, `0` Ruff/TS errors, `0` npm/OSV PyPI CVEs) match repository documentation verbatim.
- **No Overclaiming:** Removed `"₹0 forever"` in favor of accurate free-tier provider language; explicitly states localhost no-auth boundary, non-sandbox pickle limitation, non-causal RCE framing, non-proof Trust Indicator framing, and deferred `M-1` lockfile.
- **Remaining Limitation:** Live UI screenshots for Fairness, Reliability, Root Causes, and Autopsy Bench views remain pending genuine browser capture (conceptual native diagrams were used instead of fabricating screenshots).
