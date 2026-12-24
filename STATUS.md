> **For AI Agents:** Read this file before starting work. After completing a task or finding a bug, update Done / Known Issues / TODO with exact file paths and test results.

# VideoCV — Project Status

## 1. Snapshot

| Module | Path | Status | Notes |
| --- | --- | --- | --- |
| C++23 `tracker_ops` | `cpp/`, `tracker_ops.pyi`, `CMakeLists.txt` | `Stable` | 4 exports (`FrameRingBuffer`, `FramePipeline`, `render_roi_zoom`, `combine_and_annotate`), 0 warnings (Release & Debug+ASan) |
| Tracker / GStreamer / HUD | `Tracker/` (`runtime.py`, `pid.py`, `overlay.py`, `controller.py`) | `Stable` | Modularized; fixed in-place `frame_processor` race condition and aligned `INTER_LINEAR` fallback |
| MavLinkCTRL | `MavLinkCTRL/controller.py` | `In Progress` | Covered by 5 mock tests; wait loops lack overall timeouts/cancellation |
| YOLO Benchmark (CPU) | `model_benchmark/` (`config.py`, `metrics.py`, `profiler.py`, `runner.py`, `mot.py`, `report.py`, `cli.py`) | `Stable` | Simplified for CPU edge simulation: `tracking_conf=0.1`, rectangular `imgsz`, p50/p95/p99, JSON + Markdown summary |
| Root Entrypoints | `main.py`, `run_video_processing.py`, `frame_ring_buffer.py`, `bench_tracker_ops.py` | `Stable` | Broken/duplicate root scripts and `VideoRecorder/` removed |
| Quality Gates & CI | `.github/workflows/ci.yml`, `pyproject.toml` | `Stable` | Ruff lint/format, Mypy typecheck, Release `-Werror` + unit tests, Debug+ASan/UBSan C++ tests |

**Latest Verified Run (2026-12-24):**
- **Lint & Typecheck:** `ruff check .` (0 issues), `ruff format --check .` (56 files formatted), `mypy` (0 issues across 28 files).
- **Tests:** `Tracker/tests` — **53/53 OK** (0.54s); `model_benchmark/tests` — **32/32 OK** (0.30s); total **85/85 OK**; `tracker_ops` Release & Debug+ASan/UBSan (`-Werror`, 11/11 OK) green.
- **Micro-benchmark (`bench_tracker_ops.py`, 640x480x3, 500 iters):** `push` p50 `160.3 us` / p95 `271.6 us`; `get_as_batch` p50 `21.9 us` / p95 `33.3 us`; `FramePipeline.process` p50 `6.14 ms` / p95 `8.13 ms`; `render_roi_zoom` p50 `492.9 us` / p95 `706.2 us`; `combine_and_annotate` p50 `436.3 us`.

---

## 2. Done / Changelog

- **2026-12-24** — Completed Roadmap Item #1 (Aspect-Preserving Letterbox Capture & Consistent ROI Zoom):
  - Updated `DEFAULT_FRAME_SIZE` to `(1280, 720)` and added `videoscale add-borders=true` + `pixel-aspect-ratio=1/1` in `Tracker/controller.py` capture pipelines so mismatched aspect ratios are letterboxed instead of stretched.
  - Added reusable `LetterboxTransform` (`from_sizes`, `apply_image`, `map_box_to_dst`, `map_box_to_src`) in `Tracker/overlay.py` (re-exported in `Tracker/__init__.py`).
  - Updated C++ `tracker_ops.render_roi_zoom` (`cpp/bindings/main_bindings.cpp`, `tracker_ops.pyi`) and Python fallback (`Tracker/overlay.py`) to preserve crop aspect ratio via letterbox padding (`INTER_AREA` downscale / `INTER_LINEAR` upscale), accept any Python sequence (`list` or `tuple`), and safely skip `None` track IDs with bit-exact PiP parity.
  - Added 9 unit/regression tests in `Tracker/tests/test_controller.py` and `Tracker/tests/test_tracker_ops.py` (real GStreamer `add-borders=true` test, 16:9→640×640 circle aspect test, box round-trip, C++/Python PiP parity, tuple + `None` track IDs).
  - Fixed 720p UDP H.264 stream artifacts / green bottom corruption in `Tracker/controller.py` and `video_monitor.sh`: forced `video/x-raw,format=I420` + `profile=main` (previously negotiated `Y444` High 4:4:4), switched `x264enc` to `speed-preset=veryfast bitrate=8000 key-int-max=<fps> vbv-buf-capacity=300`, `mtu=1400`, and added `buffer-size=2097152` + `rtpjitterbuffer` + `h264parse` to `video_monitor.sh`.
- **2026-12-24** — Refreshed documentation (`README.md`, `docs/QUICKSTART.md`, `docs/MODEL_BENCHMARK.md`) for readability and accurate per-component run instructions (removed stale `VideoRecorder/`, HTML/GPU/Pareto benchmark references, and synced with current 76-test suite, CI, and CPU-focused `model_benchmark`).
- **2026-12-23** — Added automated code verification & GitHub Actions CI:
  - Configured Ruff (`E`, `F`, `W`, `I`, `B`, `UP` + formatter) and Mypy (`Tracker`, `model_benchmark`, `MavLinkCTRL`, `tracker_ops.pyi`) in `pyproject.toml`; added `pymavlink`, `ruff`, and `mypy` to the `ci` dependency group.
  - Resolved all baseline lint, formatting, and static typing issues (including `frame_processor` returning `np.ndarray | None` and `telemetry` accepting `None` values).
  - Added `.github/workflows/ci.yml` with three jobs: `lint-and-typecheck`, `build-and-test` (Release `-Werror` + 76 unit tests + `py_compile`), and `cpp-asan` (Debug+ASan/UBSan `-Werror` C++ tests).
- **2026-12-23** — Architectural cleanup & documentation pass:
  - Dropped `VideoRecorder/` and broken/duplicate root scripts (`yolo_drone_segment_track.py`, `yolo_drone_video.py`, `yolo_custom_trainer.py`, `video_stream.py`); cleaned unused `fps` in `frame_ring_buffer.py`.
  - Split `Tracker/controller.py` into `Tracker/runtime.py`, `Tracker/pid.py`, `Tracker/overlay.py`, and `Tracker/controller.py`; fixed in-place `frame_processor` race condition (and `None` return handling) with regression test; aligned Python `render_roi_zoom` fallback to `INTER_LINEAR`.
  - Simplified & modularized `model_benchmark/` for CPU-only edge benchmarking (`metrics.py`, `profiler.py`, lean `runner.py`, JSON + Markdown `report.py`, local-archive `mot_dataset.py`), dropped GPU/NVML/HTML/Pareto/acceptance-gate bloat, added `tracking_conf=0.1`, rectangular `imgsz` support, `quantize=8`, and `p99_ms` reporting.
  - Created `ROADMAP.md` and updated `AGENTS.md` for pair-programming mentor workflow.
- **2026-12-19** — Completed initial project audit, `uv` migration, `tracker_ops` C++23 refactor (`m_pool` refcount safety, `ENABLE_ASAN`), and `bench_tracker_ops.py`.

---

## 3. Known Issues

1. **Memory retention after `FrameRingBuffer::clear()`** — `cpp/src/FrameRingBuffer.cpp:27-34`: resets only `m_head` and `m_size`, keeping allocated `cv::Mat` slots until overwritten.
2. **Unbounded wait loops in `MavLinkCTRL`** — `MavLinkCTRL/controller.py`: `_wait_mode`, `_wait_altitude`, `_wait_location`, `wait_gps_fix`, and `smart_patrol` lack overall timeouts/cancellation.

---

## 4. TODO / Next Steps

- [ ] **Run VisDrone-MOT baseline with `tracking_conf=0.1` (`model_benchmark/config.visdrone-mot.example.json`)**
  - *DoD:* Measure `MOTA`, `IDF1`, `FP`, `IDSW` vs. previous `conf=0.001` baseline (`MOTA=0.078`), then sweep `tracking_conf ∈ {0.1, 0.2, 0.3}`.
- [ ] **HD 30/60 FPS CPU optimization (`imgsz` + OpenVINO INT8 PTQ + 16:9 rectangular input)**
  - *DoD:* Benchmark `yolo26n` OpenVINO FP16 vs. INT8 across `640×640` and `384×640` on `datasets/VisDrone` + `VisDrone-MOT` (track mAP50-95, MOTA, p50/p95/p99 latency, FPS, CPU %).
- [ ] **Decoupled HD tracking & geometry fixes (`Tracker/`)**
  - *DoD:* Add aspect-preserving capture (`1280×720` / letterbox) and asynchronous detection + lightweight track coasting so HD stream runs at 30/60 FPS with low CPU load.
- [x] **Add GitHub Actions CI workflow (`.github/workflows/ci.yml`)**
  - *DoD:* Builds `tracker_ops` (Release `-Werror` and Debug+ASan/UBSan), runs Ruff + Mypy, and runs all 76+ unit tests automatically on push/PR.
