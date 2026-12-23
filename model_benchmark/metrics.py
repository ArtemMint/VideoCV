"""Pure metric extraction, latency percentiles (p50/p95/p99), and host profile helpers."""

from __future__ import annotations

import importlib.metadata
import math
import os
import platform
import statistics
from pathlib import Path
from typing import Any


def float_or_none(value: Any) -> float | None:
    """Convert ``value`` to a finite ``float``, returning ``None`` on NaN or conversion failure."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _percentile(sorted_samples: list[float], fraction: float) -> float:
    """Return the nearest-rank percentile from a non-empty sorted list."""
    index = max(0, math.ceil(fraction * len(sorted_samples)) - 1)
    return sorted_samples[index]


def distribution_summary_ms(samples_ms: list[float]) -> dict[str, Any]:
    """Summarize millisecond timings with p50, p95, p99, mean, stddev, min, and max."""
    samples = sorted(samples_ms)
    if not samples:
        return {}
    return {
        "p50_ms": statistics.median(samples),
        "p95_ms": _percentile(samples, 0.95),
        "p99_ms": _percentile(samples, 0.99),
        "mean_ms": statistics.fmean(samples),
        "stddev_ms": statistics.pstdev(samples),
        "min_ms": samples[0],
        "max_ms": samples[-1],
        "sample_count": len(samples),
    }


def latency_summary(samples_seconds: list[float]) -> dict[str, Any]:
    """Convert raw second-unit timing samples into a millisecond percentile summary."""
    return distribution_summary_ms([sample * 1000.0 for sample in samples_seconds])


def fps_summary(latencies_ms: list[float]) -> dict[str, Any]:
    """Convert millisecond latencies into an equivalent FPS distribution summary."""
    fps_values = [1000.0 / latency for latency in latencies_ms if latency > 0.0]
    if not fps_values:
        return {}
    summary = distribution_summary_ms(fps_values)
    return {key.replace("_ms", "_fps"): value for key, value in summary.items()}


def extract_detection_metrics(
    validation_results: Any,
    class_names: Any | None = None,
) -> dict[str, Any]:
    """Extract precision, recall, mAP50, mAP50-95, per-class AP, and stage speeds from YOLO val."""
    box_metrics = getattr(validation_results, "box", None)
    metric_map = {
        "precision": "mp",
        "recall": "mr",
        "map50": "map50",
        "map50_95": "map",
    }
    metrics: dict[str, Any] = {}

    for output_name, attr_name in metric_map.items():
        value = float_or_none(getattr(box_metrics, attr_name, None))
        if value is not None:
            metrics[output_name] = value

    speed = getattr(validation_results, "speed", None)
    if isinstance(speed, dict):
        metrics["latency_ms_per_image"] = {
            key: float_or_none(value) for key, value in speed.items()
        }
        measured = [v for v in metrics["latency_ms_per_image"].values() if v is not None]
        if measured:
            total_ms = sum(measured)
            metrics["fps_from_validation_speed"] = 1000.0 / total_ms if total_ms > 0 else None

    maps = getattr(box_metrics, "maps", None)
    names = class_names or getattr(validation_results, "names", None)
    if maps is not None and names is not None:
        per_class: dict[str, float] = {}
        for class_id, value in enumerate(maps):
            if isinstance(names, dict):
                class_name = names.get(class_id, str(class_id))
            elif isinstance(names, (list, tuple)) and class_id < len(names):
                class_name = names[class_id]
            else:
                class_name = str(class_id)
            class_map = float_or_none(value)
            if class_map is not None:
                per_class[class_name] = class_map
        metrics["per_class_map50_95"] = per_class

    return metrics


def runtime_profile(device: str) -> dict[str, Any]:
    """Collect CPU hardware details and installed ML runtime package versions."""
    cpu_model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith(("model name", "hardware")) and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break

    versions: dict[str, str | None] = {}
    for package in ("ultralytics", "torch", "onnxruntime", "openvino", "psutil"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    return {
        "host": platform.node(),
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu_model": cpu_model or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "device": device,
        "runtime_versions": versions,
        "python_version": platform.python_version(),
    }
