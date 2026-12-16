"""M8 — Offline Self-Contained HTML & Strict JSON Report Generator."""

from autopsy_core.report.generator import (
    export_run_json,
    render_html_report,
    save_report_bundle,
)

__all__ = ["export_run_json", "render_html_report", "save_report_bundle"]
