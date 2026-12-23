"""Orchestrator for single-model CPU latency, VisDrone-DET, and VisDrone-MOT benchmarks."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from .config import ModelRunConfig
from .metrics import (
    distribution_summary_ms,
    extract_detection_metrics,
    float_or_none,
    fps_summary,
    latency_summary,
    runtime_profile,
)
from .mot import evaluate_mot_sequences
from .profiler import CpuResourceSampler
from .report import write_model_report
from .visdrone import ensure_visdrone_dataset

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
# Preserve extract_metrics name for concise imports and tests.
extract_metrics = extract_detection_metrics


def _safe_name(value: str) -> str:
    """Convert an arbitrary model/run label into a filesystem-safe slug."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._")
    return cleaned or "model"


def _resolve_device(config: ModelRunConfig) -> str:
    """Resolve ``device='auto'`` to ``'cpu'`` for CPU-only edge benchmarking."""
    return "cpu" if config.device.lower() == "auto" else config.device


def _representative_frame(dataset: str) -> tuple[Any, str]:
    """Load the first readable validation image from ``dataset`` for latency probing."""
    import cv2
    from ultralytics.data.utils import check_det_dataset

    builtin_coco8 = dataset.strip().lower() == "coco8.yaml"
    dataset_info = check_det_dataset(dataset, autodownload=builtin_coco8)
    val_sources = dataset_info["val"]
    if not isinstance(val_sources, (list, tuple)):
        val_sources = [val_sources]

    def candidate_paths(source: Any):
        source_path = Path(source).expanduser()
        if source_path.is_dir():
            for image_path in sorted(source_path.rglob("*")):
                if image_path.suffix.lower() in IMAGE_SUFFIXES:
                    yield image_path
        elif source_path.is_file() and source_path.suffix.lower() == ".txt":
            for line in source_path.read_text(encoding="utf-8").splitlines():
                listed = Path(line.strip()).expanduser()
                if not listed.is_absolute():
                    listed = source_path.parent / listed
                if listed.suffix.lower() in IMAGE_SUFFIXES:
                    yield listed
        elif source_path.suffix.lower() in IMAGE_SUFFIXES:
            yield source_path

    for source in val_sources:
        for image_path in candidate_paths(source):
            frame = cv2.imread(str(image_path))
            if frame is not None:
                return frame, str(image_path)
    raise ValueError("No readable validation image found for inference measurements")


def _predict_once(
    model: Any,
    frame: Any,
    config: ModelRunConfig,
    device: str,
) -> tuple[float, dict[str, float]]:
    """Run a single ``model.predict()`` call and return wall seconds + Ultralytics stage ms."""
    started = time.perf_counter()
    predictions = model.predict(
        source=frame,
        imgsz=config.imgsz,
        device=device,
        conf=config.conf,
        iou=config.iou,
        verbose=False,
        save=False,
    )
    elapsed = time.perf_counter() - started
    speed = getattr(predictions[0], "speed", {}) if predictions else {}
    stages: dict[str, float] = {}
    if isinstance(speed, dict):
        for stage in ("preprocess", "inference", "postprocess"):
            value = float_or_none(speed.get(stage))
            if value is not None:
                stages[stage] = value
    return elapsed, stages


def _measure_inference(
    model: Any,
    frame: Any,
    config: ModelRunConfig,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute untimed warmup followed by repeated timed inference passes."""
    warmup_samples = [
        _predict_once(model, frame, config, device)[0] for _ in range(config.warmup_iterations)
    ]
    warmup_summary = {
        "iterations": len(warmup_samples),
        "total_seconds": sum(warmup_samples),
        "per_frame_latency": latency_summary(warmup_samples),
    }

    total_iters = config.repeats * config.inference_iterations
    inference_samples: list[float] = []
    stage_samples: dict[str, list[float]] = {
        "preprocess": [],
        "inference": [],
        "postprocess": [],
        "total_stages": [],
    }
    for _ in range(total_iters):
        elapsed, stages = _predict_once(model, frame, config, device)
        inference_samples.append(elapsed)
        for stage in ("preprocess", "inference", "postprocess"):
            if stage in stages:
                stage_samples[stage].append(stages[stage])
        if stages:
            stage_samples["total_stages"].append(sum(stages.values()))

    inference_metrics = {
        "end_to_end_frame": latency_summary(inference_samples),
        "fps": fps_summary([sample * 1000.0 for sample in inference_samples]),
        "stage_latency_ms": {
            stage: distribution_summary_ms(samples)
            for stage, samples in stage_samples.items()
            if samples
        },
    }
    return warmup_summary, inference_metrics


def _run_validation(
    model: Any,
    config: ModelRunConfig,
    device: str,
    output_dir: Path,
    run_name: str,
) -> tuple[dict[str, Any], float, Any]:
    """Run deterministic Ultralytics detection validation once and capture batch latency."""
    batch_started: list[float] = []
    batch_latencies: list[float] = []

    def on_batch_start(*_: Any) -> None:
        batch_started.append(time.perf_counter())

    def on_batch_end(*_: Any) -> None:
        if batch_started:
            batch_latencies.append(time.perf_counter() - batch_started.pop())

    model.add_callback("on_val_batch_start", on_batch_start)
    model.add_callback("on_val_batch_end", on_batch_end)

    started = time.perf_counter()
    validation_results = model.val(
        data=config.dataset,
        imgsz=config.imgsz,
        batch=config.batch,
        device=device,
        conf=config.conf,
        iou=config.iou,
        plots=False,
        verbose=False,
        project=str(output_dir / "ultralytics"),
        name=run_name,
        exist_ok=True,
    )
    wall_seconds = time.perf_counter() - started

    metrics = extract_detection_metrics(validation_results, getattr(model, "names", None))
    metrics["validation_batch_latency"] = latency_summary(batch_latencies)
    return metrics, wall_seconds, validation_results


def run_one(config: ModelRunConfig, output_dir: Path, index: int) -> dict[str, Any]:
    """Evaluate one model (latency + DET validation + optional MOT) and persist ``report.json``."""
    base_name = config.name or f"{Path(config.model).stem}-{config.model_format}"
    run_name = f"{index:02d}-{_safe_name(base_name)}"
    report_dir = output_dir / run_name
    report_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "name": config.name or run_name,
        "status": "failed",
        "configuration": config.as_dict(),
        "resolved_device": None,
        "metrics": {},
        "resources": {},
        "timings": {},
        "runtime": {},
        "notes": [],
        "tracking_metrics": {
            "status": "not_evaluated",
            "reason": "No tracking_dataset configured",
        },
    }
    if "coco8" in config.dataset.lower():
        result["notes"].append(
            "COCO8 is a tiny smoke-test dataset; metrics are not reliable for model selection."
        )

    try:
        setup_started = time.perf_counter()
        dataset_setup = ensure_visdrone_dataset(config.dataset)
        result["timings"]["dataset_setup_seconds"] = time.perf_counter() - setup_started
        if dataset_setup.get("downloaded"):
            result["notes"].append("VisDrone validation data was downloaded and prepared.")

        from ultralytics import YOLO

        device = _resolve_device(config)
        result["resolved_device"] = device
        result["runtime"] = runtime_profile(device)

        with CpuResourceSampler() as sampler:
            load_started = time.perf_counter()
            model = YOLO(str(config.model), task="detect")
            result["timings"]["model_load_seconds"] = time.perf_counter() - load_started

            frame, probe_source = _representative_frame(config.dataset)
            result["runtime"]["inference_probe_source"] = probe_source

            warmup, inference_metrics = _measure_inference(model, frame, config, device)
            result["timings"]["warmup"] = warmup
            result["metrics"]["inference"] = inference_metrics

            val_metrics, val_wall, _ = _run_validation(model, config, device, output_dir, run_name)
            result["timings"]["validation_wall_seconds"] = val_wall
            result["metrics"].update(val_metrics)

            if config.tracking_dataset is not None:
                tracking_started = time.perf_counter()
                result["tracking_metrics"] = evaluate_mot_sequences(
                    model,
                    Path(config.tracking_dataset),
                    tracker=config.tracker,
                    imgsz=config.imgsz,
                    device=device,
                    conf=config.tracking_conf,
                    iou=config.iou,
                )
                result["timings"]["tracking_wall_seconds"] = time.perf_counter() - tracking_started

        result["resources"] = sampler.as_dict()
        result["status"] = "completed"
    except Exception as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}

    write_model_report(report_dir, result)
    result["report_json"] = str(report_dir / "report.json")
    return result
