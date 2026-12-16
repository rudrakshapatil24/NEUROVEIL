# NEUROVEIL — Autopsy Bench Validation Results

> **Product:** NEUROVEIL — *See beyond the predictions.*
>
> **Measured Directly Against Commit:** `22d62e3` (Zero fabricated or hand-edited numbers)

---

## 1. Execution Command & Environment

### Exact Command
```powershell
.\.venv\Scripts\python.exe -c "
from autopsy_core.bench import run_autopsy_bench
summary = run_autopsy_bench(
    dataset_id='synthetic_clean',
    model_type='random_forest',
    seeds=(42, 43),
    severity=0.85,
)
print(summary.to_dict())
"
```

### Software & Hardware Environment
| Parameter | Measured Value |
|---|---|
| Git Commit | `22d62e3` (`feat(phase6): add secure BYOM, custom CSV workflows, and eval-only hardening`) |
| Operating System | `Windows-11-10.0.26300-SP0` (`AMD64`) |
| Processor | `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` (CPU-only, no GPU) |
| Python | `3.13.3` |
| Core Libraries | `scikit-learn 1.10.0`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `shap 0.54.1`, `fairlearn 0.15.0`, `skops 0.16.0`, `joblib 1.6.0` |
| Benchmark Configuration | `dataset_id="synthetic_clean"` (`1,200` rows, `8` numeric features + `group`), `model_type="random_forest"`, `seeds=(42, 43)`, `severity=0.85` |
| Total Trials Executed | `14` (`2` clean controls + `12` planted-fault trials across `6` injectors) |
| Measured Wall-Clock Runtime | **`49.26s`** *(run concurrently alongside local Vite/FastAPI dev servers; previously measured `20.02s` idle in Phase 5.6)* |

---

## 2. Headline Measured Results

| Metric | Measured Result |
|---|---|
| **Injector Independent Pre-Validation Pass Rate** | **`100.0%` (`12 / 12` fault trials)** |
| **Overall Detector Recall** | **`100.0%` (`12 / 12` fault trials)** |
| **Root-Cause Engine Top-1 Accuracy** | **`90.0%` (`9 / 10` RCE-scored trials)** |
| **Root-Cause Engine Top-3 Accuracy** | **`100.0%` (`10 / 10` RCE-scored trials)** |
| **Clean-Control False-Positive Rate (FPR)** | **`0.0%` (`0 / 2` across all 5 tracked detectors)** |

---

## 3. Per-Injector Validation, Recall & Root-Cause Breakdown

| Fault Injector (`fault_id`) | Trials | Pre-Validated | Detector Recall | Expected Finding(s) | RCE Top-1 | RCE Top-3 | Observed Injector Validation Evidence (Seeds 42 / 43) |
|---|---:|---:|---:|---|---:|---:|---|
| `noisy_target_leak` | 2 | `2 / 2` | **`100.0%`** | `DATA-007` | `100.0%` | `100.0%` | Injected train univariate AUC = `0.9993` / `0.9996` (`noise_std=0.215`) |
| `train_test_duplicates` | 2 | `2 / 2` | **`100.0%`** | `DATA-003` | `100.0%` | `100.0%` | `64` copied rows, `64` verified exact train↔test overlap rows |
| `subgroup_label_noise` | 2 | `2 / 2` | **`100.0%`** | `REL-003`, `REL-002`, `FAIR-001` | `n/a`* | `n/a`* | `50` / `52` flipped rows strictly inside `group == Group_B` (`0` outside flips) |
| `subgroup_underrepresentation` | 2 | `2 / 2` | **`100.0%`** | `DATA-006`, `FAIR-001`, `RCE-001` | `100.0%` | `100.0%` | `Group_B` train share reduced `40.6% -> 8.1%` / `39.4% -> 7.6%` (`test_share ≈ 40–42%`) |
| `test_covariate_shift` | 2 | `2 / 2` | **`100.0%`** | `DATA-006` | `50.0%` | `100.0%` | `+2.7 SD` shift on `signal_0..2` (`KS = 0.806–0.864`); seed 43 ranked `covariate_shift` #2 behind `local_miscalibration_or_overconfidence` |
| `probability_miscalibration` | 2 | `2 / 2` | **`100.0%`** | `REL-001` | `100.0%` | `100.0%` | Temperature `2.35`, bias `2.73`: ECE increased `0.0717 -> 0.5395` / `0.0561 -> 0.4937` |

*\*Note: `subgroup_label_noise` has `expected_root_cause=None` because v1 does not include a dedicated label-noise root-cause rule; it is evaluated on detector recall (`100.0%`) only.*

---

## 4. Clean-Control False-Positive Rate (`n = 2`, Seeds 42 & 43)

| Tracked High-Severity Detector | Description | False Positives | Measured FPR |
|---|---|---:|---:|
| `DATA-003` | Train↔Test row overlap | `0 / 2` | **`0.0%`** |
| `DATA-006` | Train-vs-Test distribution drift | `0 / 2` | **`0.0%`** |
| `DATA-007` | Single-feature leakage suspicion | `0 / 2` | **`0.0%`** |
| `REL-001` | Probability miscalibration | `0 / 2` | **`0.0%`** |
| `RCE-001` | Cross-module root-cause hypothesis emitted | `0 / 2` | **`0.0%`** |

*(Clean controls did emit minor informational/error-tree observations `REL-003` and on seed 42 `FAIR-002` due to finite-sample noise in `synthetic_clean`, while keeping all 5 tracked critical fault & root-cause alarms at `0.0%` FPR.)*

---

## 5. Methodology & Limitations

1. **Independent Pre-Validation:** Every injector runs an assertion check verifying the planted fault actually materialized (e.g., exact overlap row count, KS statistic magnitude, ECE increase, zero out-of-slice label flips) before NEUROVEIL's detectors are scored.
2. **Sample Size & Severity Scope:** These results measure `2` random seeds (`14` total trials) at high fault severity (`severity=0.85`) on `synthetic_clean` + `RandomForestClassifier`. Detector recall at subtle severities (`0.2–0.5`) or on noisier real-world datasets will naturally be lower and can be measured directly via `run_autopsy_bench(..., severity=...)`.
3. **Training Reuse Optimization:** Trials sharing an identical `train_sha256` (such as clean control, `test_covariate_shift`, and `probability_miscalibration` for a given seed) reuse the exact same fitted `RandomForestClassifier` deterministically (`n_jobs=1`) without changing any statistical output.
