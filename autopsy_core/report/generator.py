"""M8 — Offline Self-Contained HTML & JSON Report Generator.

Generates a single standalone HTML file with:
- Zero external CDN/network dependencies (works 100% offline).
- Premium dark-mode palette on screen (#0B0F17 obsidian canvas, #111827 cards,
  Okabe-Ito color-blind-safe accents) + automatic @media print light theme for
  clean browser Print-to-PDF on Windows.
- Inline SVG charts (Top Feature Importance bars and Reliability Diagram).
- Full reproducibility footer (SHA-256 hashes, seed, Python & library versions).
"""

from __future__ import annotations

import base64
import html
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from autopsy_core.exceptions import AutopsyError
from autopsy_core.schemas import RunResult
from autopsy_core.storage import get_storage_paths

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_LOGO_ASSET_PATH = Path(__file__).resolve().parent / "assets" / "neuroveil-logo-report.png"
_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _sanitize_filename_component(raw: str, *, fallback: str = "report", max_len: int = 64) -> str:
    """Sanitize a filename segment for safe cross-platform (Windows + POSIX) writes."""
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", str(raw))
    cleaned = cleaned.replace("..", "_")
    cleaned = re.sub(r"_+", "_", cleaned).strip(" ._")
    cleaned = cleaned[:max_len].strip(" ._")
    if not cleaned:
        cleaned = fallback
    stem_check = cleaned.split(".")[0].upper()
    if stem_check in _WINDOWS_RESERVED_NAMES:
        cleaned = f"file_{cleaned}"[:max_len].strip(" ._")
    return cleaned or fallback


@lru_cache(maxsize=1)
def _load_report_logo_data_uri() -> str:
    """Return the official NEUROVEIL report logo as a self-contained base64 data URI."""
    if not _LOGO_ASSET_PATH.exists():
        return ""
    encoded = base64.b64encode(_LOGO_ASSET_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _svg_feature_importance(rows: list[dict[str, Any]], max_items: int = 8) -> str:
    """Render an offline inline SVG horizontal bar chart for top feature importance."""
    top = rows[:max_items]
    if not top:
        return "<p class='muted'>No feature importance data available.</p>"

    vals = [
        max(
            0.0,
            float(
                r.get("mean_abs_shap")
                or r.get("importance_mean")
                or r.get("mean_importance")
                or 0.0
            ),
        )
        for r in top
    ]
    max_val = max(vals) if max(vals) > 0 else 1.0
    width, bar_h, gap, label_w, pad = 620, 22, 10, 180, 16
    height = pad * 2 + len(top) * (bar_h + gap)
    bar_area = width - label_w - 85

    parts = [
        (
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' "
            "role='img' aria-label='Top Feature Importance Bar Chart' class='svg-chart'>"
        )
    ]
    for i, (row, val) in enumerate(zip(top, vals, strict=True)):
        y = pad + i * (bar_h + gap)
        bw = max(2.0, (val / max_val) * bar_area)
        name = html.escape(str(row.get("feature", ""))[:24])
        parts.append(
            f"<text x='{label_w - 10}' y='{y + 15}' text-anchor='end' class='svg-label'>{name}</text>"
            f"<rect x='{label_w}' y='{y}' width='{bw:.1f}' height='{bar_h}' rx='4' fill='#38BDF8' />"
            f"<text x='{label_w + bw + 8:.1f}' y='{y + 15}' class='svg-num'>{val:.4f}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _svg_reliability_diagram(calibration: dict[str, Any]) -> str:
    """Render an offline inline SVG reliability diagram (predicted vs. observed)."""
    bins = [b for b in calibration.get("bins", []) if b.get("count", 0) > 0]
    if not calibration.get("available") or not bins:
        return "<p class='muted'>Calibration curve unavailable (model lacks predict_proba or empty bins).</p>"

    w, h, pad = 380, 260, 42
    plot_w, plot_h = w - 2 * pad, h - 2 * pad

    def _px(v: float) -> float:
        return pad + max(0.0, min(1.0, v)) * plot_w

    def _py(v: float) -> float:
        return h - pad - max(0.0, min(1.0, v)) * plot_h

    pts = []
    for b in bins:
        mp = b.get("mean_predicted_value", b.get("mean_predicted"))
        fp = b.get("fraction_of_positives", b.get("fraction_positive"))
        if mp is not None and fp is not None:
            pts.append((_px(float(mp)), _py(float(fp))))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    circles = "".join(
        f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.5' fill='#2DD4BF' stroke='#0B0F17' stroke-width='1.5' />"
        for x, y in pts
    )

    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' "
        "role='img' aria-label='Reliability Calibration Diagram' class='svg-chart'>"
        f"<rect x='{pad}' y='{pad}' width='{plot_w}' height='{plot_h}' fill='none' stroke='#334155' />"
        f"<line x1='{_px(0):.1f}' y1='{_py(0):.1f}' x2='{_px(1):.1f}' y2='{_py(1):.1f}' "
        "stroke='#94A3B8' stroke-dasharray='5,4' stroke-width='1.5' />"
        f"<polyline points='{poly}' fill='none' stroke='#2DD4BF' stroke-width='2.5' />"
        f"{circles}"
        f"<text x='{w / 2:.1f}' y='{h - 10}' text-anchor='middle' class='svg-label'>Mean Predicted Probability</text>"
        f"<text x='14' y='{h / 2:.1f}' text-anchor='middle' transform='rotate(-90 14 {h / 2:.1f})' class='svg-label'>Observed Positive Rate</text>"
        "</svg>"
    )


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    return obj


def export_run_json(result: RunResult) -> str:
    """Serialize RunResult to strict, deterministic JSON (allow_nan=False)."""
    payload = _sanitize_json_obj(result.model_dump(mode="json"))
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def render_html_report(result: RunResult) -> str:
    """Render a 100% offline, self-contained HTML autopsy report for a RunResult."""
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("autopsy_report.html.j2")

    perf = result.sections.get("performance", {})
    fi = result.sections.get("feature_importance", {})
    rel = result.sections.get("reliability", {})
    fair = result.sections.get("fairness", {})
    rce = result.sections.get("root_causes", {})
    data_h = result.sections.get("dataset_health", {})

    perm_block = fi.get("permutation_importance", {})
    perm_rows = perm_block.get("features", []) if isinstance(perm_block, dict) else perm_block
    imp_rows = fi.get("shap_global", {}).get("features") or perm_rows
    svg_imp = _svg_feature_importance(imp_rows)
    svg_cal = _svg_reliability_diagram(rel.get("calibration", {}))

    severity_counts = {
        "critical": sum(1 for f in result.findings if f.severity.value == "critical"),
        "warning": sum(1 for f in result.findings if f.severity.value == "warning"),
        "info": sum(1 for f in result.findings if f.severity.value == "info"),
    }

    return template.render(
        result=result,
        perf=perf,
        fi=fi,
        rel=rel,
        fair=fair,
        rce=rce,
        data_h=data_h,
        severity_counts=severity_counts,
        svg_imp=svg_imp,
        svg_cal=svg_cal,
        logo_data_uri=_load_report_logo_data_uri(),
    )


def save_report_bundle(result: RunResult, out_dir: Path | None = None) -> dict[str, Path]:
    """Write both standalone HTML and strict JSON reports to out_dir.

    When ``out_dir`` is omitted, writes to the configured NEUROVEIL reports
    directory (``<NEUROVEIL_DATA_DIR>/reports`` or ``<repo>/data/reports``).
    Filenames are sanitized for Windows and POSIX safety and verified to stay
    inside ``target_dir``.
    """
    target_dir = out_dir if out_dir is not None else get_storage_paths(ensure_dirs=True).reports_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = target_dir.resolve(strict=False)

    safe_dataset = _sanitize_filename_component(result.dataset.dataset_id, fallback="dataset")
    safe_run = _sanitize_filename_component(result.metadata.run_id, fallback="run")
    stem = f"autopsy_{safe_dataset}_{safe_run}"
    html_path = target_dir / f"{stem}.html"
    json_path = target_dir / f"{stem}.json"

    for candidate in (html_path, json_path):
        if resolved_dir not in candidate.resolve(strict=False).parents:
            raise AutopsyError("Generated report path escaped the target output directory.")

    html_path.write_text(render_html_report(result), encoding="utf-8")
    json_path.write_text(export_run_json(result), encoding="utf-8")
    return {"html": html_path, "json": json_path}
