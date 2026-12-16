"""Autopsy Bench — Planted-Fault Diagnostic Validator (Original Contribution #1)."""

from autopsy_core.bench.injectors import (
    FAULT_INJECTORS,
    InjectedScenario,
    TemperatureDistortedAdapter,
    apply_fault_injector,
)
from autopsy_core.bench.runner import (
    BenchSummary,
    export_bench_results,
    run_autopsy_bench,
)

__all__ = [
    "FAULT_INJECTORS",
    "BenchSummary",
    "InjectedScenario",
    "TemperatureDistortedAdapter",
    "apply_fault_injector",
    "export_bench_results",
    "run_autopsy_bench",
]
