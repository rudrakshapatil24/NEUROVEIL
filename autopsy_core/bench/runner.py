"""Autopsy Bench runner: clean controls + 6 fault injectors + real measured Recall/FPR."""

from __future__ import annotations

import csv
import json
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from autopsy_core.adapters import DemoTrainer
from autopsy_core.bench.injectors import FAULT_INJECTORS, apply_fault_injector
from autopsy_core.datasets import load_builtin_dataset
from autopsy_core.pipeline import run_autopsy
from autopsy_core.schemas import RunConfig

_TRACKED_CONTROL_DETECTORS = ("DATA-003", "DATA-006", "DATA-007", "REL-001", "RCE-001")


@dataclass
class BenchTrialRecord:
    """Single clean-control or planted-fault evaluation record."""

    trial_type: str  # "clean_control" or "planted_fault"
    fault_id: str | None
    seed: int
    severity: float | None
    injector_validated: bool | None
    detected: bool | None
    expected_finding_ids: list[str]
    triggered_finding_ids: list[str]
    expected_root_cause: str | None
    top1_root_cause: str | None
    top3_root_causes: list[str]
    root_cause_top1_hit: bool | None
    root_cause_top3_hit: bool | None
    validation_metrics: dict[str, Any]


@dataclass
class BenchSummary:
    """Real measured Recall, Root-Cause accuracy, and Clean-Control FPR summary."""

    dataset_id: str
    model_type: str
    seeds: list[int]
    severity: float
    python_version: str
    platform_info: str
    n_clean_controls: int
    n_fault_trials: int
    clean_control_fpr: dict[str, float]
    fault_recall: dict[str, dict[str, Any]]
    overall_detector_recall: float
    root_cause_top1_accuracy: float | None
    root_cause_top3_accuracy: float | None
    trials: list[BenchTrialRecord]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_autopsy_bench(
    dataset_id: str = "synthetic_clean",
    model_type: str = "random_forest",
    seeds: tuple[int, ...] = (42, 43),
    severity: float = 0.85,
    fault_ids: tuple[str, ...] | None = None,
    n_bootstrap: int = 50,
    shap_max_eval_rows: int = 60,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> BenchSummary:
    """Execute clean controls and validated fault injections, measuring real Recall & FPR."""
    active_faults = list(fault_ids or FAULT_INJECTORS.keys())
    trials: list[BenchTrialRecord] = []
    total_trials = len(seeds) * (1 + len(active_faults))
    completed_trials = 0

    control_hits: dict[str, int] = {det: 0 for det in _TRACKED_CONTROL_DETECTORS}
    n_controls = 0

    for seed in seeds:
        base_ds = load_builtin_dataset(dataset_id, test_size=0.25, random_state=seed)
        base_cfg = RunConfig(
            dataset_id=dataset_id,
            model_type=model_type,
            random_state=seed,
            n_bootstrap=n_bootstrap,
            shap_max_eval_rows=shap_max_eval_rows,
            shap_max_background=50,
        )
        base_adapter = DemoTrainer.train(base_ds, model_type=model_type, random_state=seed)

        # 1. Clean control run
        if progress_callback is not None:
            progress_callback(completed_trials, total_trials, f"Clean control (seed {seed})")
        clean_res = run_autopsy(base_cfg, dataset=base_ds, adapter=base_adapter, run_id=f"ctrl-{seed}")
        completed_trials += 1
        clean_fids = sorted({f.id for f in clean_res.findings})
        clean_hyps = [
            h["cause_type"]
            for h in clean_res.sections.get("root_causes", {}).get("hypotheses", [])
        ]
        n_controls += 1
        for det in _TRACKED_CONTROL_DETECTORS:
            if det in clean_fids:
                control_hits[det] += 1

        trials.append(
            BenchTrialRecord(
                trial_type="clean_control",
                fault_id=None,
                seed=seed,
                severity=None,
                injector_validated=None,
                detected=None,
                expected_finding_ids=[],
                triggered_finding_ids=clean_fids,
                expected_root_cause=None,
                top1_root_cause=clean_hyps[0] if clean_hyps else None,
                top3_root_causes=clean_hyps[:3],
                root_cause_top1_hit=None,
                root_cause_top3_hit=None,
                validation_metrics={},
            )
        )

        # 2. Planted fault runs
        for fid in active_faults:
            if progress_callback is not None:
                progress_callback(completed_trials, total_trials, f"Evaluating {fid} (seed {seed})")
            scenario = apply_fault_injector(
                fault_id=fid,
                base_dataset=base_ds,
                severity=severity,
                random_state=seed + 100,
                base_adapter=base_adapter if fid == "probability_miscalibration" else None,
            )
            # Reuse base_adapter whenever training data is byte-identical (avoids redundant retraining)
            if scenario.adapter_override is not None:
                mut_adapter = scenario.adapter_override
            elif scenario.dataset.metadata.train_sha256 == base_ds.metadata.train_sha256:
                mut_adapter = base_adapter
            else:
                mut_adapter = DemoTrainer.train(
                    scenario.dataset, model_type=model_type, random_state=seed
                )
            fault_res = run_autopsy(
                base_cfg,
                dataset=scenario.dataset,
                adapter=mut_adapter,
                run_id=f"{fid[:6]}-{seed}",
            )
            completed_trials += 1
            fids = sorted({f.id for f in fault_res.findings})
            hyps = [
                h["cause_type"]
                for h in fault_res.sections.get("root_causes", {}).get("hypotheses", [])
            ]
            detected = any(exp in fids for exp in scenario.expected_finding_ids)
            rc_top1: bool | None = None
            rc_top3: bool | None = None
            if scenario.expected_root_cause is not None:
                rc_top1 = bool(hyps and hyps[0] == scenario.expected_root_cause)
                rc_top3 = scenario.expected_root_cause in hyps[:3]

            trials.append(
                BenchTrialRecord(
                    trial_type="planted_fault",
                    fault_id=fid,
                    seed=seed,
                    severity=severity,
                    injector_validated=scenario.injector_validated,
                    detected=detected,
                    expected_finding_ids=scenario.expected_finding_ids,
                    triggered_finding_ids=fids,
                    expected_root_cause=scenario.expected_root_cause,
                    top1_root_cause=hyps[0] if hyps else None,
                    top3_root_causes=hyps[:3],
                    root_cause_top1_hit=rc_top1,
                    root_cause_top3_hit=rc_top3,
                    validation_metrics=scenario.validation_metrics,
                )
            )

    clean_fpr = {
        det: round(control_hits[det] / max(1, n_controls), 4)
        for det in _TRACKED_CONTROL_DETECTORS
    }

    fault_trials = [t for t in trials if t.trial_type == "planted_fault"]
    fault_recall: dict[str, dict[str, Any]] = {}
    for fid in active_faults:
        sub = [t for t in fault_trials if t.fault_id == fid]
        n_sub = len(sub)
        n_val = sum(1 for t in sub if t.injector_validated)
        n_det = sum(1 for t in sub if t.detected)
        rc_sub = [t for t in sub if t.root_cause_top1_hit is not None]
        fault_recall[fid] = {
            "display_name": FAULT_INJECTORS[fid]["display_name"],
            "n_trials": n_sub,
            "n_injector_validated": n_val,
            "n_detected": n_det,
            "recall": round(n_det / max(1, n_sub), 4),
            "root_cause_top1_rate": (
                round(sum(1 for t in rc_sub if t.root_cause_top1_hit) / len(rc_sub), 4)
                if rc_sub
                else None
            ),
            "root_cause_top3_rate": (
                round(sum(1 for t in rc_sub if t.root_cause_top3_hit) / len(rc_sub), 4)
                if rc_sub
                else None
            ),
        }

    overall_recall = round(
        sum(1 for t in fault_trials if t.detected) / max(1, len(fault_trials)), 4
    )
    rc_trials = [t for t in fault_trials if t.root_cause_top1_hit is not None]
    rc_top1_acc = (
        round(sum(1 for t in rc_trials if t.root_cause_top1_hit) / len(rc_trials), 4)
        if rc_trials
        else None
    )
    rc_top3_acc = (
        round(sum(1 for t in rc_trials if t.root_cause_top3_hit) / len(rc_trials), 4)
        if rc_trials
        else None
    )

    return BenchSummary(
        dataset_id=dataset_id,
        model_type=model_type,
        seeds=list(seeds),
        severity=severity,
        python_version=platform.python_version(),
        platform_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
        n_clean_controls=n_controls,
        n_fault_trials=len(fault_trials),
        clean_control_fpr=clean_fpr,
        fault_recall=fault_recall,
        overall_detector_recall=overall_recall,
        root_cause_top1_accuracy=rc_top1_acc,
        root_cause_top3_accuracy=rc_top3_acc,
        trials=trials,
    )


def export_bench_results(summary: BenchSummary, out_dir: Path) -> dict[str, Path]:
    """Write reproducible JSON, CSV, and Markdown benchmark reports to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "autopsy_bench_summary.json"
    csv_path = out_dir / "autopsy_bench_trials.csv"
    md_path = out_dir / "autopsy_bench_report.md"

    json_path.write_text(
        json.dumps(summary.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
    )

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "trial_type",
                "fault_id",
                "seed",
                "severity",
                "injector_validated",
                "detected",
                "expected_finding_ids",
                "triggered_finding_ids",
                "expected_root_cause",
                "top1_root_cause",
                "root_cause_top1_hit",
                "root_cause_top3_hit",
            ]
        )
        for t in summary.trials:
            writer.writerow(
                [
                    t.trial_type,
                    t.fault_id or "",
                    t.seed,
                    t.severity if t.severity is not None else "",
                    t.injector_validated if t.injector_validated is not None else "",
                    t.detected if t.detected is not None else "",
                    ";".join(t.expected_finding_ids),
                    ";".join(t.triggered_finding_ids),
                    t.expected_root_cause or "",
                    t.top1_root_cause or "",
                    t.root_cause_top1_hit if t.root_cause_top1_hit is not None else "",
                    t.root_cause_top3_hit if t.root_cause_top3_hit is not None else "",
                ]
            )

    lines = [
        "# Autopsy Bench — Measured Detector Validation Report",
        "",
        f"- **Dataset:** `{summary.dataset_id}` | **Model:** `{summary.model_type}` | **Severity:** `{summary.severity}`",
        f"- **Seeds:** `{summary.seeds}` | **Environment:** Python `{summary.python_version}` on `{summary.platform_info}`",
        f"- **Overall Detector Recall:** `{summary.overall_detector_recall:.1%}` ({summary.n_fault_trials} fault trials)",
        f"- **Root-Cause Top-1 / Top-3 Accuracy:** `{summary.root_cause_top1_accuracy}` / `{summary.root_cause_top3_accuracy}`",
        "",
        "## Per-Fault Recall & Injector Validation",
        "",
        "| Fault Injector | Trials | Injector Validated | Detected | Recall | RC Top-1 | RC Top-3 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fid, rec in summary.fault_recall.items():
        rc1 = f"{rec['root_cause_top1_rate']:.1%}" if rec["root_cause_top1_rate"] is not None else "n/a"
        rc3 = f"{rec['root_cause_top3_rate']:.1%}" if rec["root_cause_top3_rate"] is not None else "n/a"
        lines.append(
            f"| `{fid}` ({rec['display_name']}) | {rec['n_trials']} | {rec['n_injector_validated']} "
            f"| {rec['n_detected']} | {rec['recall']:.1%} | {rc1} | {rc3} |"
        )

    lines.extend(
        [
            "",
            f"## Clean-Control False-Positive Rate ({summary.n_clean_controls} clean runs)",
            "",
            "| Detector ID | Clean-Control FPR |",
            "|---|---:|",
        ]
    )
    for det, fpr in summary.clean_control_fpr.items():
        lines.append(f"| `{det}` | {fpr:.1%} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}
