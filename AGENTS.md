# VideoCV — Pair-Programming & Learning Rules

## 1. Verified Snapshot
- **What exists today:** Real-time UAV/camera capture & UDP H.264 streaming with YOLO + ByteTrack tracking (`Tracker/`), C++23 `pybind11` zero-copy frame ops (`cpp/` → `tracker_ops`), ArduPilot MAVLink controller (`MavLinkCTRL/`), and a CPU-focused VisDrone-DET / VisDrone-MOT benchmark CLI (`model_benchmark/`).
- **Target profile:** Intel CPU (`i7-1165G7`, OpenVINO CPU), HD (1280×720) detection + tracking at 30/60 FPS with low CPU load (edge simulation). Segmentation is skipped for now.
- **Verified stack:** Python 3.12 (`uv`, `--system-site-packages` for `gi`/GStreamer), C++23 (`CMAKE_CXX_STANDARD 23`, GCC 13, CMake >= 3.18, `pybind11`, `scikit-build-core`), OpenCV (`libopencv-dev` in C++, `opencv-python` in Python), Ultralytics YOLO, PyTorch, OpenVINO, ONNX Runtime (`backends` extra), `pymavlink`, `psutil`.
- **Models & datasets on disk:** `models/yolo26n_visdrone.pt`, `models/yolo26n_visdrone_openvino_model/` (FP16, static 640×640, `end2end: true`), `datasets/VisDrone/`, `datasets/VisDrone-MOT/`, `datasets/coco8/`, `media/drone.mp4`.
- **Quality gates & CI:** Ruff linter/formatter (`pyproject.toml`), Mypy static type checking (`Tracker`, `model_benchmark`, `MavLinkCTRL`, `tracker_ops.pyi`), and GitHub Actions CI (`.github/workflows/ci.yml`: lint/typecheck, Release `-Werror` build + 76 unit tests, Debug+ASan/UBSan C++ tests).

```bash
# Build & install C++23 tracker_ops (Release)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages

# Debug + ASan/UBSan build (run test_tracker_ops.py with LD_PRELOAD libasan + libstdc++, ASAN_OPTIONS=detect_leaks=0)
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON && cmake --build build-asan -j

# Lint, format check & static type check
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy

# Unit tests (44 + 32 = 76 tests)
uv run --no-sync python -m unittest discover -s Tracker/tests -v
uv run --no-sync python -m unittest discover -s model_benchmark/tests -v

# Benchmarks & stream demo
uv run --no-sync python bench_tracker_ops.py
uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.visdrone-mot.example.json --output model_benchmark_results
uv run --no-sync python run_video_processing.py   # viewer: ./video_monitor.sh
```

## 2. Repo Map
- `cpp/include/`, `cpp/src/` — `NumpyMat.hpp` (zero-copy `py::array_t` ↔ `cv::Mat`) and `FrameRingBuffer` (thread-safe ring + 2-slot pool).
- `cpp/bindings/`, `tracker_ops.pyi` — `pybind11` module `tracker_ops` (`FrameRingBuffer`, `FramePipeline`, `render_roi_zoom`, `combine_and_annotate`) + stubs.
- `Tracker/` — `runtime.py` (OpenVINO-before-GStreamer bootstrap), `pid.py` (`PID`), `overlay.py` (`Track`, `render_roi_zoom`, `annotate_tracks`, `render_hud`, `InteractiveTracker`), `controller.py` (`CameraTracker`).
- `MavLinkCTRL/controller.py` — `DroneController` (`pymavlink` arm/takeoff, NED velocity, waypoint patrol, RTL, telemetry).
- `model_benchmark/` — `config.py` (`ModelRunConfig` w/ `tracking_conf` & rectangular `imgsz`), `metrics.py` (mAP + p50/p95/p99), `profiler.py` (`CpuResourceSampler`), `runner.py`, `mot.py` (MOTA/IDF1), `mot_dataset.py`, `visdrone.py`, `report.py` (JSON + Markdown table), `cli.py`.
- `main.py`, `run_video_processing.py`, `frame_ring_buffer.py`, `bench_tracker_ops.py` — Working entrypoints & micro-benchmark.
- `image_processing_examples/` — Standalone OpenCV demos (colorspaces, Canny, homography, optical flow, background subtraction).
- `Tracker/tests/`, `model_benchmark/tests/` — `unittest` suites.
- `STATUS.md`, `ROADMAP.md`, `docs/` — Living status tracker, CV/ML practice roadmap, quickstart & benchmark docs.

## 3. Pair-Programming / Mentor Mode (Highest Priority)
1. **Guide first, do not take over:** Explain the *why*, surface trade-offs and edge cases, and ask for confirmation before writing non-trivial code.
2. **Code only on request:** Do not dump full solutions unless explicitly asked — prefer small hints, interface sketches, invariants to verify, or concise reviews of my diffs.
3. **Flag hidden CV/ML bugs early:** Proactively check for:
   - Color space & normalization mismatches (`NV12`/`BGR`/`RGB`/`LAB`/`YCrCb`, `uint8` vs `float32 [0, 1]`).
   - Layout & stride bugs (`HWC` ↔ `CHW`, row-major strides, non-contiguous views, `.noconvert()` violations).
   - Geometry traps (stretching vs. letterboxing, aspect-ratio distortion, missing inverse mapping for boxes).
   - Silent threshold / eval bugs (evaluating trackers at DET `conf=0.001`, passing `iou` to NMS-free `end2end` heads, stale async boxes, 1-frame flicker resetting PID).
   - Accidental copies & thread hazards (`.copy()`/`.tobytes()` in hot loops, mutating frames shared with `yolo_worker`, holding GIL during OpenCV/mutex calls).
4. **No black-box edits:** For non-trivial C++ (ownership, GIL, atomics/locks) or CV/ML logic, summarize in 3–4 bullets the invariant, failure mode prevented, and simpler alternatives considered.

## 4. Working Constraints
- **Minimal, focused edits:** Change only what the current task requires; do not refactor unrelated code or break public APIs (`tracker_ops`, `Tracker`, `MavLinkCTRL`, `model_benchmark`) without confirmation.
- **Preserve critical invariants:**
  - Keep `.noconvert()` on `pybind11` inputs, validate buffers with GIL held, release GIL (`py::gil_scoped_release`) before OpenCV/mutex work, and verify `slot.u` refcount before recycling pool buffers.
  - Preserve `Tracker/runtime.py` init order (`libgcc_s.so.1` preload + OpenVINO probe **before** importing `gi`/GStreamer) to avoid `libunwind` aborts.
  - Rebuild **and** install `tracker_ops` `.so` into `.venv` after C++ edits, and sync `tracker_ops.pyi` when exports change.
- **Verify before moving on:** Back every change with a concrete check — unit tests, golden-frame/visual verification, `model_benchmark` metric delta, or `bench_tracker_ops.py` latency readout.
- **Keep docs current:** Update `STATUS.md` (in English) after significant changes or discovered bugs, and note when `docs/QUICKSTART.md` or `ROADMAP.md` should be updated.
