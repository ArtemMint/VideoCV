# YOLO CPU Model Benchmark (`model_benchmark`)

`model_benchmark` evaluates YOLO detection and tracking models on **CPU** (edge simulation), measuring detection mAP, optional MOTA/IDF1 tracking metrics, per-frame `p50/p95/p99` latency, FPS, and process CPU/RAM usage.

Supported model formats (auto-detected from path):

- **PyTorch:** `.pt`
- **ONNX:** `.onnx`
- **OpenVINO:** `.xml` file or a directory containing exactly one `.xml` file

Install optional inference runtimes (OpenVINO / ONNX Runtime) before benchmarking exported models:

```bash
uv sync --extra backends
```

---

## 1. Quick Run Commands

```bash
# Single model — VisDrone-DET with bundled OpenVINO FP16 model
uv run --no-sync python -m model_benchmark.cli run \
  model_benchmark/config.example.json \
  --output model_benchmark_results

# Multi-model — compare OpenVINO FP16 vs. PyTorch on VisDrone-DET
uv run --no-sync python -m model_benchmark.cli run \
  model_benchmark/config.multi.example.json \
  --output model_benchmark_results

# Detection + Tracking — VisDrone-DET + VisDrone-MOT (MOTA / IDF1)
uv run --no-sync python -m model_benchmark.cli run \
  model_benchmark/config.visdrone-mot.example.json \
  --output model_benchmark_results
```

Override timing loops or tracking confidence from the CLI without editing JSON:

```bash
uv run --no-sync python -m model_benchmark.cli run \
  model_benchmark/config.visdrone-mot.example.json \
  --repeats 3 --warmup-iterations 5 --inference-iterations 20 \
  --tracking-conf 0.2 \
  --output model_benchmark_results
```

---

## 2. Dataset Setup

### VisDrone-DET (default)

`datasets/visdrone-val.yaml` is prepared automatically on first run if missing, or you can prepare it explicitly (~82 MB download):

```bash
uv run --no-sync python -m model_benchmark.cli prepare-visdrone
```

- Uses the 10-class VisDrone label map (`models/yolo26n_visdrone*`).
- Do **not** evaluate COCO-pretrained models against `datasets/visdrone-val.yaml` — set `"dataset": "coco8.yaml"` (or another COCO-labeled YAML) instead.
- Custom datasets: point `"dataset"` to any Ultralytics YOLO YAML (relative paths resolve from the repo root).

### VisDrone-MOT (optional tracking evaluation)

Download `VisDrone2019-MOT-val.zip` (~1.48 GB) from the [VisDrone dataset page](https://github.com/VisDrone/VisDrone-Dataset#task-4-multi-object-tracking), then extract and validate it:

```bash
uv run --no-sync python -m model_benchmark.cli prepare-visdrone-mot \
  --archive ~/Downloads/VisDrone2019-MOT-val.zip
```

To verify an already-extracted `datasets/VisDrone-MOT/` directory, run `prepare-visdrone-mot` without `--archive`.

Supported directory layouts:

```text
datasets/VisDrone-MOT/
  sequences/<sequence>/<frame>.jpg
  annotations/<sequence>.txt
```

or MOTChallenge-style:

```text
datasets/VisDrone-MOT/<sequence>/img1/<frame>.jpg
datasets/VisDrone-MOT/<sequence>/gt/gt.txt
```

VisDrone-MOT categories `1–10` map to YOLO class IDs `0–9`; ignored categories and non-positive confidence rows are skipped. Tracking evaluation uses class-aware frame matching at IoU `0.5` and reports `MOTA`, `IDF1`, `ID switches`, `FP`, `FN`, and matches.

---

## 3. Configuration Schema

A config JSON can define a single run object or a `{"runs": [...]}` list:

```json
{
  "runs": [
    {
      "name": "yolo26n-ov-640",
      "model": "models/yolo26n_visdrone_openvino_model",
      "dataset": "datasets/visdrone-val.yaml",
      "tracking_dataset": "datasets/VisDrone-MOT",
      "tracker": "bytetrack.yaml",
      "imgsz": 640,
      "device": "cpu",
      "conf": 0.001,
      "tracking_conf": 0.1,
      "iou": 0.7
    },
    {
      "name": "yolo26n-ov-384x640",
      "model": "models/yolo26n_visdrone_openvino_model",
      "imgsz": [384, 640],
      "quantize": 16
    }
  ]
}
```

### Supported Fields (`ModelRunConfig`)

| Field | Default | Description |
| --- | --- | --- |
| `model` | *(required)* | Path to `.pt`, `.onnx`, or OpenVINO `.xml` / model directory |
| `name` | `""` | Label for output folder and summary table |
| `dataset` | `"datasets/visdrone-val.yaml"` | Ultralytics dataset YAML path or built-in name (e.g. `coco8.yaml`) |
| `tracking_dataset` | `null` | Optional VisDrone-MOT directory to enable MOTA/IDF1 evaluation |
| `tracker` | `"bytetrack.yaml"` | Ultralytics tracker config |
| `imgsz` | `640` | Square `int` (`640`) or rectangular `[height, width]` pair (`[384, 640]`) |
| `device` | `"cpu"` | Inference device passed to Ultralytics |
| `batch` | `1` | Batch size for detection validation |
| `conf` | `0.001` | Detection validation confidence threshold (standard mAP eval) |
| `tracking_conf` | `0.1` | Operating confidence threshold for MOT tracking (avoids `0.001` FP flood while keeping ByteTrack low-score recovery active) |
| `iou` | `0.7` | IoU threshold for NMS / tracker association |
| `repeats` | `3` | Number of latency measurement passes (`model.val` runs once) |
| `warmup_iterations` | `5` | Untimed warmup calls before latency sampling |
| `inference_iterations` | `20` | Timed `predict()` calls per repeat |
| `quantize` | `null` | Optional precision metadata/flag: `8` (INT8), `16` (FP16), `32` (FP32), or `null` |

---

## 4. Outputs & Reports

Each run writes:

- `<output>/<index>-<name>/report.json` — full config, host metadata, detection metrics (`Precision`, `Recall`, `mAP50`, `mAP50-95`, per-class mAP), optional tracking metrics (`MOTA`, `IDF1`, `IDSW`, `FP`, `FN`), load/warmup/validation times, per-stage & end-to-end latency (`p50`, `p95`, `p99`, `mean`, `stddev`), FPS, and process CPU/RAM usage.
- `<output>/summary.json` — combined structured results for all runs.
- `<output>/summary.md` — compact Markdown comparison table (also printed to stdout).

Failed runs are recorded with an explicit `failed` status and error details; the CLI continues remaining runs and exits non-zero if any run fails.

### Exporting Models for Comparison

```bash
yolo export model=models/yolo26n_visdrone.pt format=onnx imgsz=640 device=cpu
yolo export model=models/yolo26n_visdrone.pt format=openvino imgsz=640 device=cpu
```

---

## 5. Measurement Notes & Tests

- The per-frame latency probe repeats a single validation image through `predict()` (preprocess + model + postprocess) to keep input content fixed; it does not include camera capture, video decoding, or HUD rendering.
- Process CPU `%` is measured across the process tree relative to one logical CPU (multi-threaded runs can exceed `100%`).
- For official VisDrone-MOT leaderboard submissions, validate with the official VisDrone toolkit.

Run the benchmark unit test suite (32 tests):

```bash
uv run --no-sync python -m unittest discover -s model_benchmark/tests -v
```
