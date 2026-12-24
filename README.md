# VideoCV

Modular computer-vision and tracking platform for UAV/camera streams built with **C++23 (`pybind11` + OpenCV)**, **Python 3.12 (`uv`)**, **GStreamer**, **Ultralytics YOLO / OpenVINO**, and **MAVLink (`pymavlink`)**.

- Architecture, C++ ownership & ASan/UBSan guide: [docs/QUICKSTART.md](docs/QUICKSTART.md)
- YOLO CPU benchmark guide (DET + MOT): [docs/MODEL_BENCHMARK.md](docs/MODEL_BENCHMARK.md)
- Live project status & known issues: [STATUS.md](STATUS.md)
- CV/ML practice roadmap: [ROADMAP.md](ROADMAP.md)

---

## Quick Setup

### 1. System dependencies (Ubuntu/Debian)

```bash
sudo apt install build-essential cmake libopencv-dev python3-dev \
  python3-gi python3-gst-1.0 gir1.2-gstreamer-1.0 \
  gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-ugly gstreamer1.0-libav
```

### 2. Python environment (`uv`)

`--system-site-packages` is required so `.venv` can import system `python3-gi` / GStreamer bindings.

```bash
uv venv --system-site-packages --python /usr/bin/python3
uv sync --extra backends
```

> Always run Python commands with `uv run --no-sync python ...` so `uv` keeps the optional `backends` (`openvino`, `onnxruntime`) installed.

### 3. Build & install the C++23 extension (`tracker_ops`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages
```

Verify the import:

```bash
uv run --no-sync python -c "import tracker_ops; print(tracker_ops.__file__, dir(tracker_ops))"
```

---

## Run Each Part of the Application

### 1. Live Video Tracking & UDP H.264 Stream

Captures frames via GStreamer, runs YOLO + ByteTrack in a background worker, draws tracks/HUD, and streams H.264 over UDP (`127.0.0.1:5000`).

- **Requires:** camera (`/dev/video0`) or configured GStreamer video source.

```bash
# Terminal 1 — start tracker + UDP H.264 sender
uv run --no-sync python run_video_processing.py

# Terminal 2 — open the live UDP stream viewer
./video_monitor.sh
```

Press `Ctrl+C` in Terminal 1 to stop cleanly.

### 2. Drone PID Tracking & MAVLink Control

Connects to an ArduPilot MAVLink endpoint (`DroneController`), arms and takes off, tracks a target (`truck`) with 3-axis `PID` velocity control (`vx`, `vy`, `vz`), streams HUD + telemetry over UDP port `5000`, and executes hover + RTL on `Ctrl+C`.

- **Requires:** ArduPilot SITL or MAVLink connection + camera/video source.

```bash
uv run --no-sync python main.py
```

Open `./video_monitor.sh` in a second terminal to view the annotated HUD stream.

### 3. C++ `tracker_ops` Webcam Demo

Captures `/dev/video0` with OpenCV, stores frames in `tracker_ops.FrameRingBuffer`, runs in-place Canny + contour detection with `tracker_ops.FramePipeline`, and displays oldest/newest buffered frames on exit.

- **Requires:** webcam (`/dev/video0`) + GUI display.

```bash
uv run --no-sync python frame_ring_buffer.py
```

Press `q` in the OpenCV window to finish and view the buffered frames.

### 4. C++ `tracker_ops` Latency Micro-Benchmark

Measures `mean / p50 / p95 / p99` latency (microseconds) for `FrameRingBuffer`, `FramePipeline`, `render_roi_zoom`, and `combine_and_annotate` on synthetic frames.

- **Requires:** nothing beyond the built `tracker_ops` module.

```bash
uv run --no-sync python bench_tracker_ops.py

# Custom resolution / iterations
uv run --no-sync python bench_tracker_ops.py --width 1280 --height 720 --warmup 50 --iterations 500
```

### 5. YOLO CPU Benchmark (VisDrone-DET & VisDrone-MOT)

Evaluates `.pt`, `.onnx`, or OpenVINO models on CPU, measuring mAP, optional MOTA/IDF1, per-frame `p50/p95/p99` latency, FPS, and process CPU/RAM. Writes `report.json`, `summary.json`, and `summary.md`.

- **Requires:** `uv sync --extra backends` for OpenVINO/ONNX models.

```bash
# Single model (OpenVINO FP16 on VisDrone-DET; auto-downloads VisDrone-val if missing)
uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.example.json \
  --output model_benchmark_results

# Compare OpenVINO vs. PyTorch on VisDrone-DET
uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.multi.example.json \
  --output model_benchmark_results

# Detection + Multi-Object Tracking (VisDrone-MOT, requires datasets/VisDrone-MOT)
uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.visdrone-mot.example.json \
  --output model_benchmark_results
```

See [docs/MODEL_BENCHMARK.md](docs/MODEL_BENCHMARK.md) for dataset preparation (`prepare-visdrone`, `prepare-visdrone-mot`) and config/CLI options.

### 6. Standalone OpenCV Examples

Self-contained classical CV scripts (colorspaces, Canny, contours, homography, optical flow, background subtraction, stereo depth) live in `image_processing_examples/`:

```bash
uv run --no-sync python image_processing_examples/6_canny_edge.py
```

---

## Development, Tests & Quality Gates

```bash
# Fast C++ rebuild + install after editing cpp/
cmake --build build -j && cmake --install build --prefix .venv/lib/python3.12/site-packages

# Lint, format check & static type check
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy

# Unit tests (44 + 32 = 76 tests)
uv run --no-sync python -m unittest discover -s Tracker/tests -v
uv run --no-sync python -m unittest discover -s model_benchmark/tests -v
```

For Debug + AddressSanitizer/UBSan builds (`-DENABLE_ASAN=ON`), see [docs/QUICKSTART.md](docs/QUICKSTART.md#debug--addresssanitizer--ubsan). GitHub Actions CI (`.github/workflows/ci.yml`) runs lint/typecheck, Release `-Werror` + all 76 unit tests, and Debug+ASan/UBSan C++ tests automatically.

---

## Project Layout

| Path | Purpose |
| --- | --- |
| `cpp/`, `tracker_ops.pyi` | C++23 `pybind11` zero-copy frame ops (`FrameRingBuffer`, `FramePipeline`, `render_roi_zoom`, `combine_and_annotate`) + type stubs |
| `Tracker/` | `runtime.py` (OpenVINO-before-GStreamer init), `pid.py` (`PID`), `overlay.py` (HUD/ROI/tracks), `controller.py` (`CameraTracker`) |
| `MavLinkCTRL/` | `DroneController` over `pymavlink` (arm/takeoff, NED velocity, waypoints, patrol, RTL, telemetry) |
| `model_benchmark/` | CPU-focused YOLO benchmark CLI (VisDrone-DET & VisDrone-MOT, `p50/p95/p99` latency, CPU/RAM profiler, JSON + Markdown reports) |
| `main.py`, `run_video_processing.py`, `frame_ring_buffer.py`, `bench_tracker_ops.py`, `video_monitor.sh` | Runnable entrypoints & stream viewer |
| `image_processing_examples/` | Standalone OpenCV exercises |
| `Tracker/tests/`, `model_benchmark/tests/` | `unittest` test suites (76 tests total) |

---

## Known Limitations

- **Aspect-ratio distortion in GStreamer capture:** `CameraTracker` defaults to `(640, 640)` without `videoscale add-borders=true`, stretching 16:9 feeds into squares.
- **C++ `render_roi_zoom` input edge cases:** accepts only `list` (not `tuple`), throws on `None` track IDs, and stretches crops to square instead of letterboxing.
- **`FrameRingBuffer::clear()` memory retention:** resets ring indices only; allocated `cv::Mat` slots are released when overwritten.
- **`MavLinkCTRL` wait loops:** `_wait_mode`, `_wait_altitude`, `_wait_location`, `wait_gps_fix`, and `smart_patrol` do not yet have overall timeouts or cancellation tokens.
