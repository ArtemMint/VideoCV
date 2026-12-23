"""JSON and Markdown/console table reporters for benchmark runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _json_default(value: Any) -> str:
    """Fallback JSON serializer converting Path/custom objects to strings."""
    return str(value)


def _fmt_num(value: Any, digits: int = 3) -> str:
    """Format numeric metrics cleanly, returning ``'-'`` when absent."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.{digits}f}"
    return "-"


def _fmt_imgsz(value: Any) -> str:
    """Format square or rectangular ``imgsz`` values for compact tables."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return f"{value[0]}x{value[1]}"
    return str(value) if value is not None else "-"


def write_model_report(report_dir: Path, result: dict[str, Any]) -> None:
    """Write a single model's complete structured benchmark result to ``report.json``."""
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def format_summary_table(results: list[dict[str, Any]]) -> str:
    """Render a compact Markdown table summarizing DET, MOT, latency, FPS, and CPU load."""
    headers = [
        "Model",
        "Fmt",
        "imgsz",
        "mAP50",
        "mAP50-95",
        "MOTA",
        "IDF1",
        "p50 ms",
        "p95 ms",
        "p99 ms",
        "FPS",
        "CPU %",
        "RAM MB",
        "Status",
    ]
    rows: list[list[str]] = []
    for result in results:
        cfg = result.get("configuration", {})
        metrics = result.get("metrics", {})
        inference = metrics.get("inference", {})
        latency = inference.get("end_to_end_frame", {})
        fps = inference.get("fps", {})
        tracking = result.get("tracking_metrics", {})
        resources = result.get("resources", {})

        rows.append(
            [
                str(result.get("name", "-")),
                str(cfg.get("model_format", "-")),
                _fmt_imgsz(cfg.get("imgsz")),
                _fmt_num(metrics.get("map50"), 3),
                _fmt_num(metrics.get("map50_95"), 3),
                _fmt_num(tracking.get("mota"), 3),
                _fmt_num(tracking.get("idf1"), 3),
                _fmt_num(latency.get("p50_ms"), 1),
                _fmt_num(latency.get("p95_ms"), 1),
                _fmt_num(latency.get("p99_ms"), 1),
                _fmt_num(fps.get("p50_fps"), 1),
                _fmt_num(resources.get("process_cpu_percent_avg"), 0),
                _fmt_num(resources.get("rss_peak_mb"), 0),
                str(result.get("status", "-")),
            ]
        )

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def write_summary_report(output_dir: Path, results: list[dict[str, Any]]) -> str:
    """Persist ``summary.json`` and ``summary.md`` and return the Markdown table text."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"runs": results}
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )

    table = format_summary_table(results)
    markdown = "# Model Benchmark Summary\n\n" + table
    (output_dir / "summary.md").write_text(markdown, encoding="utf-8")
    return table
