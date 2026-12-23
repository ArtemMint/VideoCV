"""Configuration schema and validation for CPU-focused YOLO benchmark runs."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ModelPath = str | Path
ImageSize = int | tuple[int, int]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def detect_model_format(model_path: ModelPath) -> str:
    """Infer supported YOLO model format (``pt``, ``onnx``, or ``openvino``) from path."""
    path = Path(model_path).expanduser()

    if path.is_dir():
        xml_models = list(path.glob("*.xml"))
        if len(xml_models) != 1:
            raise ValueError("An OpenVINO model directory must contain exactly one .xml file")
        return "openvino"

    if not path.is_file():
        raise ValueError(f"Model path does not exist or is not a regular file: {path}")

    suffix = path.suffix.lower()
    if suffix in {".pt", ".onnx"}:
        return suffix[1:]
    if suffix == ".xml":
        return "openvino"

    raise ValueError(
        f"Unsupported model format '{suffix or '<no extension>'}'; "
        "use .pt, .onnx, or OpenVINO .xml/directory"
    )


def _normalize_imgsz(value: Any) -> ImageSize:
    """Normalize ``imgsz`` into a positive int or ``(height, width)`` int pair."""
    if isinstance(value, bool):
        raise ValueError("imgsz must be a positive integer or [height, width] pair")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("imgsz must be greater than zero")
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        h, w = value
        if (
            isinstance(h, int)
            and isinstance(w, int)
            and not isinstance(h, bool)
            and not isinstance(w, bool)
            and h > 0
            and w > 0
        ):
            return (h, w)
    raise ValueError("imgsz must be a positive integer or [height, width] pair")


def _validate_positive_int(name: str, value: Any, *, allow_zero: bool = False) -> None:
    """Validate integer timing/loop parameters while rejecting booleans."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        qualifier = "cannot be negative" if allow_zero else "must be greater than zero"
        raise ValueError(f"{name} {qualifier}")


@dataclass(frozen=True)
class ModelRunConfig:
    """Immutable settings shared across reproducible YOLO DET/MOT CPU evaluations.

    Attributes:
        model: Path to ``.pt``, ``.onnx``, or OpenVINO ``.xml``/model directory.
        name: Optional human-readable label for summary tables and output folders.
        dataset: Ultralytics dataset YAML path or built-in name (e.g. ``coco8.yaml``).
        tracking_dataset: Optional VisDrone-MOT directory for MOTA/IDF1 evaluation.
        tracker: Ultralytics tracker YAML (e.g. ``bytetrack.yaml``).
        imgsz: Square int (``640``) or rectangular ``(height, width)`` pair (``(384, 640)``).
        device: Inference device string (defaults to ``"cpu"``).
        batch: Batch size used for detection validation.
        conf: Detection validation confidence threshold (``0.001`` for standard mAP).
        tracking_conf: Operating confidence threshold used for MOT tracking (``0.1`` keeps
            ByteTrack's second-stage low-score recovery active without ``0.001`` noise).
        iou: IoU threshold passed to NMS / tracker association.
        repeats: Number of latency measurement passes (``model.val`` runs once since mAP is deterministic).
        warmup_iterations: Untimed warmup calls before latency sampling.
        inference_iterations: Timed ``predict()`` calls per repeat.
        quantize: Optional bit-width metadata/flag (``None``, ``8``, ``16``, or ``32``).
    """

    model: ModelPath
    name: str = ""
    dataset: str = "datasets/visdrone-val.yaml"
    tracking_dataset: str | None = None
    tracker: str = "bytetrack.yaml"
    imgsz: ImageSize = 640
    device: str = "cpu"
    batch: int = 1
    conf: float = 0.001
    tracking_conf: float = 0.1
    iou: float = 0.7
    repeats: int = 3
    warmup_iterations: int = 5
    inference_iterations: int = 20
    quantize: int | None = None

    def __post_init__(self) -> None:
        self._resolve_paths()
        self._validate_parameters()

    def _resolve_paths(self) -> None:
        """Resolve and verify model, detection dataset, and optional tracking dataset paths."""
        model_path = Path(self.model).expanduser()
        detect_model_format(model_path)
        object.__setattr__(self, "model", model_path)

        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("Dataset must be a non-empty name or path")
        dataset_path = Path(self.dataset).expanduser()
        if dataset_path.is_absolute() or "/" in self.dataset or "\\" in self.dataset:
            if not dataset_path.is_absolute():
                dataset_path = PROJECT_ROOT / dataset_path
            dataset_path = dataset_path.resolve()
            if not dataset_path.exists():
                raise ValueError(f"Dataset path does not exist: {dataset_path}")
            object.__setattr__(self, "dataset", str(dataset_path))

        if self.tracking_dataset is not None:
            if not isinstance(self.tracking_dataset, str) or not self.tracking_dataset.strip():
                raise ValueError("tracking_dataset must be a non-empty directory path")
            tracking_path = Path(self.tracking_dataset).expanduser()
            if not tracking_path.is_absolute():
                tracking_path = PROJECT_ROOT / tracking_path
            tracking_path = tracking_path.resolve()
            if not tracking_path.is_dir():
                raise ValueError(f"Tracking dataset directory does not exist: {tracking_path}")
            object.__setattr__(self, "tracking_dataset", str(tracking_path))

    def _validate_parameters(self) -> None:
        """Validate scalar thresholds, loop counts, and precision settings."""
        if not isinstance(self.name, str):
            raise ValueError("name must be a string")
        if not self.tracker.strip():
            raise ValueError("Tracker must be a non-empty Ultralytics tracker config")
        if not self.device.strip():
            raise ValueError("Device must be a non-empty device name")

        object.__setattr__(self, "imgsz", _normalize_imgsz(self.imgsz))
        _validate_positive_int("batch", self.batch)
        _validate_positive_int("repeats", self.repeats)
        _validate_positive_int("warmup_iterations", self.warmup_iterations, allow_zero=True)
        _validate_positive_int("inference_iterations", self.inference_iterations)

        if self.quantize not in (None, 8, 16, 32):
            raise ValueError("quantize must be 8 (INT8), 16 (FP16), 32 (FP32), or null")
        for field_name in ("conf", "tracking_conf", "iou"):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between 0 and 1")

    @property
    def model_format(self) -> str:
        """Return inferred model format string (``pt``, ``onnx``, or ``openvino``)."""
        return detect_model_format(self.model)

    @classmethod
    def from_json(cls, config_path: ModelPath) -> ModelRunConfig:
        """Load a single ``ModelRunConfig`` from a JSON object file."""
        with Path(config_path).open("r", encoding="utf-8") as config_file:
            values = json.load(config_file)
        if not isinstance(values, dict):
            raise ValueError("Run configuration JSON must contain an object")
        return cls(**values)

    @classmethod
    def many_from_json(cls, config_path: ModelPath) -> list[ModelRunConfig]:
        """Load one or more ``ModelRunConfig`` objects from a single-run or ``{\"runs\": [...]}`` JSON."""
        with Path(config_path).open("r", encoding="utf-8") as config_file:
            values = json.load(config_file)
        if isinstance(values, dict) and "runs" in values:
            runs = values["runs"]
            if not isinstance(runs, list) or not runs:
                raise ValueError("'runs' must be a non-empty list")
            return [cls(**run) for run in runs]
        if isinstance(values, dict):
            return [cls(**values)]
        raise ValueError("Run configuration JSON must contain an object")

    def as_dict(self) -> dict[str, Any]:
        """Serialize configuration together with model format and host metadata."""
        values = asdict(self)
        values["model"] = str(self.model)
        values["imgsz"] = list(self.imgsz) if isinstance(self.imgsz, tuple) else self.imgsz
        values["model_format"] = self.model_format
        values["environment"] = {
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        }
        return values
