import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from model_benchmark import ModelRunConfig
from model_benchmark.report import write_summary_report
from model_benchmark.runner import extract_metrics, run_one


class ModelRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def test_extracts_detection_latency_and_per_class_metrics(self):
        validation = SimpleNamespace(
            box=SimpleNamespace(mp=0.8, mr=0.7, map50=0.75, map=0.55, maps=[0.6, 0.5]),
            speed={"preprocess": 1.0, "inference": 9.0, "postprocess": 2.0},
        )

        metrics = extract_metrics(validation, {0: "person", 1: "car"})

        self.assertEqual(metrics["precision"], 0.8)
        self.assertEqual(metrics["recall"], 0.7)
        self.assertEqual(metrics["map50"], 0.75)
        self.assertEqual(metrics["map50_95"], 0.55)
        self.assertAlmostEqual(metrics["fps_from_validation_speed"], 1000 / 12)
        self.assertEqual(metrics["per_class_map50_95"], {"person": 0.6, "car": 0.5})

    def test_run_measures_warmup_inference_single_val_and_tracking_conf(self):
        model_path = self.root / "model.pt"
        model_path.touch()
        tracking_dataset = self.root / "mot"
        tracking_dataset.mkdir()
        config = ModelRunConfig(
            model=model_path,
            name="unit-test",
            tracking_dataset=str(tracking_dataset),
            conf=0.001,
            tracking_conf=0.1,
            repeats=2,
            warmup_iterations=1,
            inference_iterations=2,
        )
        validation_result = SimpleNamespace(
            box=SimpleNamespace(mp=0.9, mr=0.8, map50=0.85, map=0.65, maps=[0.65]),
            speed={"inference": 10.0},
        )
        calls: dict[str, Any] = {"val_count": 0}

        class FakeYOLO:
            names = {0: "object"}

            def __init__(self, path, task):
                calls["model"] = (path, task)
                self.callbacks = {}

            def predict(self, **kwargs):
                calls.setdefault("predict", []).append(kwargs)
                return [
                    SimpleNamespace(speed={"preprocess": 1.0, "inference": 8.0, "postprocess": 2.0})
                ]

            def add_callback(self, event, callback):
                self.callbacks[event] = callback

            def val(self, **kwargs):
                calls["val_count"] += 1
                calls["val"] = kwargs
                for _ in range(2):
                    self.callbacks["on_val_batch_start"](None)
                    self.callbacks["on_val_batch_end"](None)
                return validation_result

        class FakeSampler:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def as_dict(self):
                return {
                    "process_cpu_percent_avg": 20.0,
                    "rss_baseline_mb": 100.0,
                    "rss_peak_mb": 120.0,
                    "rss_peak_increase_mb": 20.0,
                }

        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=FakeYOLO)}):
            with patch("model_benchmark.runner.CpuResourceSampler", FakeSampler):
                with patch(
                    "model_benchmark.runner.ensure_visdrone_dataset",
                    return_value={"downloaded": True, "images": 548},
                ) as ensure_dataset:
                    with patch(
                        "model_benchmark.runner._representative_frame",
                        return_value=(object(), "test-frame.jpg"),
                    ):
                        with patch(
                            "model_benchmark.runner.evaluate_mot_sequences",
                            return_value={"status": "evaluated", "mota": 0.9, "idf1": 0.85},
                        ) as evaluate_tracking:
                            result = run_one(config, self.root / "reports", 1)

        self.assertEqual(result["status"], "completed")
        ensure_dataset.assert_called_once_with(config.dataset)
        self.assertEqual(calls["model"], (str(model_path), "detect"))
        # Deterministic validation runs once even when latency repeats=2
        self.assertEqual(calls["val_count"], 1)
        self.assertEqual(calls["val"]["conf"], 0.001)
        # 1 warmup + 2*2 timed predict calls = 5
        self.assertEqual(len(calls["predict"]), 5)
        # MOT evaluation receives tracking_conf (0.1), not DET conf (0.001)
        self.assertEqual(evaluate_tracking.call_args.kwargs["conf"], 0.1)

        report_data = json.loads(Path(result["report_json"]).read_text(encoding="utf-8"))
        self.assertEqual(report_data["metrics"]["map50"], 0.85)
        self.assertIn("p99_ms", report_data["metrics"]["inference"]["end_to_end_frame"])
        self.assertEqual(report_data["metrics"]["inference"]["end_to_end_frame"]["sample_count"], 4)
        self.assertEqual(report_data["tracking_metrics"]["mota"], 0.9)
        self.assertEqual(report_data["resources"]["rss_peak_mb"], 120.0)

    def test_failed_model_run_is_reported_cleanly(self):
        model_path = self.root / "model.pt"
        model_path.touch()
        config = ModelRunConfig(model=model_path, dataset="coco8.yaml")

        class BrokenYOLO:
            def __init__(self, path, task):
                raise RuntimeError("model load failed")

        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=BrokenYOLO)}):
            result = run_one(config, self.root / "reports", 1)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"]["message"], "model load failed")
        self.assertTrue(Path(result["report_json"]).is_file())

    def test_writes_json_and_markdown_summary(self):
        output = self.root / "reports"
        runs = [
            {
                "name": "yolo26n-ov",
                "status": "completed",
                "configuration": {"model_format": "openvino", "imgsz": [384, 640]},
                "metrics": {
                    "map50": 0.32,
                    "map50_95": 0.18,
                    "inference": {
                        "end_to_end_frame": {"p50_ms": 20.0, "p95_ms": 24.0, "p99_ms": 26.0},
                        "fps": {"p50_fps": 50.0},
                    },
                },
                "tracking_metrics": {"mota": 0.42, "idf1": 0.55},
                "resources": {"process_cpu_percent_avg": 180.0, "rss_peak_mb": 420.0},
            }
        ]

        table = write_summary_report(output, runs)

        self.assertTrue((output / "summary.json").is_file())
        self.assertTrue((output / "summary.md").is_file())
        self.assertIn("yolo26n-ov", table)
        self.assertIn("384x640", table)
        self.assertIn("0.420", table)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["runs"][0]["name"], "yolo26n-ov")


if __name__ == "__main__":
    unittest.main()
