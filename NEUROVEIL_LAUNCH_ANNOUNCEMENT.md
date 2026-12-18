# NEUROVEIL — Launch Announcement (Draft — Unpublished)

> **Status:** Draft prepared for LinkedIn / portfolio publication. **Not published anywhere.**

---

**Introducing NEUROVEIL — See beyond the predictions.**

When evaluating a machine-learning model, a high accuracy or ROC-AUC score only tells part of the story. Behind a strong headline number, a tabular classifier can still suffer from train-test overlap, target leakage, distribution drift, unequal subgroup error rates, overconfident probabilities, or unstable local explanations.

I built **NEUROVEIL** — an independent, local-first machine-learning diagnostics platform for tabular binary classification — to bring these essential checks into one cohesive workbench instead of scattering them across ad-hoc scripts.

**What NEUROVEIL brings together:**
- **Seven analytical diagnostic modules (M1–M7):** Data quality & drift, baseline comparison, bootstrap performance CIs, global & local explainability (SHAP, PDP, ICE, 5-seed LIME + an Explanation Trust Indicator), subgroup fairness via Fairlearn, and calibration / Error Tree reliability.
- **Cross-Module Root-Cause Engine:** Connects corroborated warning signs (`>= 2` independent signals) into ranked investigation hypotheses — framed transparently as statistical leads, not causal proof.
- **Autopsy Bench:** A self-verifying planted-fault harness that tests whether NEUROVEIL's own detectors catch controlled synthetic faults without raising false alarms on clean controls.
- **Local-first by design:** Custom CSV training and Bring Your Own Model (`.skops`) evaluation run strictly on your own machine with zero telemetry and downloadable offline HTML/JSON reports.

**Explore the project:**
- **Interactive Public Static Showcase (precomputed v1.0.1 examples, no backend):** https://neuroveil-lab.pages.dev/
- **GitHub Repository, Full Documentation & Downloadable Handbook:** https://github.com/rudrakshapatil24/NEUROVEIL

*NEUROVEIL is an independent software project by Rudraksha Patil. Diagnostic outputs are analytical indicators intended to support engineering review, not guarantees or certifications.*
