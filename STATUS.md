> **For AI Agents:** Read this file before starting work. After completing a task or finding a bug, update Done / Known Issues / TODO with exact file paths and test results.

# VideoCV — Project Status

## 1. Snapshot

| Module | Path | Status | Notes |
| --- | --- | --- | --- |
| C++23 `tracker_ops` | `cpp/`, `tracker_ops.pyi`, `CMakeLists.txt` | `Stable` | 4 exports (`FrameRingBuffer`, `FramePipeline`, `render_roi_zoom`, `combine_and_annotate`), 0 warnings (Release & Debug+ASan) |
| Tracker / GStreamer / HUD | `Tracker/controller.py` | `Needs Fix` | Core pipeline works, but has a race condition when `frame_processor` mutates frames in-place |
| MotionRecorder | `VideoRecorder/motion_recorder.py` | `Stable` | Pre-event ring buffer (`FrameRingBuffer` or `deque` fallback) works; minor locking gaps |
| MavLinkCTRL | `MavLinkCTRL/controller.py` | `In Progress` | Covered by 5 mock tests; wait loops lack overall timeouts/cancellation |
| YOLO Benchmark | `model_benchmark/` | `Stable` | DET + VisDrone-MOT (MOTA/IDF1), HTML/JSON reports, 33 tests |
| Root Scripts (working) | `main.py`, `run_video_processing.py`, `frame_ring_buffer.py`, `bench_tracker_ops.py` | `Stable` | `frame_ring_buffer.py` has unused `fps` variable; `video_stream.py` duplicates `run_video_processing.py` |
| Experimental YOLO Scripts | `yolo_drone_*.py`, `yolo_custom_trainer.py` | `Needs Fix` | Hardcode missing local weights/videos or remote URLs; uncommitted local edits in 2 files |

**Latest Verified Run (2026-12-19):**
- **Build:** `cmake --build build -j` (Release, GCC 13.3, OpenCV 4.6, pybind11 3.1) — **OK**; Debug + `-DENABLE_ASAN=ON` — **OK**.
- **Tests:** `Tracker/tests` — **45/45 OK** (0.41s); `model_benchmark/tests` — **33/33 OK** (0.22s); total **78/78 OK**.
- **Micro-benchmark (`bench_tracker_ops.py`, 640x480x3, 200 iters):** `push` p50 `114 us` / p95 `717 us`; `get_as_batch` p50 `20.4 us` / p95 `22.3 us`; `FramePipeline.process` p50 `6.0 ms` / p95 `8.8 ms`; `render_roi_zoom` p50 `450 us`; `combine_and_annotate` p50 `414 us`.

---

## 2. Done / Changelog

- **2026-12-19** — Completed full project audit; restructured `README.md`, updated `docs/QUICKSTART.md`, `docs/MODEL_BENCHMARK.md`, and `AGENTS.md`; created `STATUS.md`.
- **2026-12-19 (`f16f2c6`)** — Improved `DroneController` mode handling, `CameraTracker` telemetry checks, and `VideoWriter` dimensions in `yolo_drone_segment_track.py`.
- **2026-12-19 (`5706114`)** — Added `Tracker/tests/test_tracker_ops.py` (10 tests) and `test_extensions.py` (10 tests), `ENABLE_ASAN` option in `CMakeLists.txt`, `bench_tracker_ops.py`, exported `render_roi_zoom` and `combine_and_annotate` in `main_bindings.cpp`, added pre-event ring buffer to `MotionRecorder` and HUD/stats to `CameraTracker`.
- **2026-12-19 (`429ffb7`, `8657aa4`)** — Migrated Python environment to `uv` (`pyproject.toml`, `uv.lock`, system Python 3.12 + `--system-site-packages`).
- **2026-12-19 (`6046280`)** — Refactored `FrameRingBuffer` (2-slot `m_pool`, refcount checks, `copyTo` outside mutex) and `FramePipeline` (in-place with `PyBUF_WRITABLE`).
- **2026-10-31 (`12a0fdb`, `9fe8cf8`)** — Added VisDrone-MOT support (MOTA/IDF1), dataset preparation, and resource profiling in `model_benchmark`.

---

## 3. Known Issues

1. **Race condition with in-place `frame_processor`** — `Tracker/controller.py:657-679`: `on_new_sample()` stores `self._latest_frame = frame` under `frame_lock`, then passes the same `frame` object to `self.frame_processor(frame)`. An in-place processor (e.g., `tracker_ops.FramePipeline.process`) can mutate the frame while `yolo_worker()` concurrently copies/infers on it.
2. **C++ vs Python `render_roi_zoom` discrepancies** — `cpp/bindings/main_bindings.cpp:45-118` vs `Tracker/controller.py:121-197`:
   - C++ uses `cv::INTER_LINEAR` (`:101`), while Python fallback uses `cv2.INTER_CUBIC` (`:176`).
   - C++ accepts only `py::list` (`:47`), rejecting `tuple`; `t[6].cast<int>()` (`:73`) throws `RuntimeError` (`cast_error`) if a track ID is `None`.
3. **Memory retention after `FrameRingBuffer::clear()`** — `cpp/src/FrameRingBuffer.cpp:27-34`: resets only `m_head` and `m_size`, keeping up to `m_capacity` old `cv::Mat` buffers allocated in `m_buffer` until overwritten by future `push()` calls. (Safe, no corruption, but retains RAM.)
4. **Unsynchronized state access in `MotionRecorder`** — `VideoRecorder/motion_recorder.py:173,177-179`: `is_recording` is read without `self._lock`; when `tracker_ops` is unavailable, fallback `deque` (`:57`) is not lock-protected between `buffer_frame()` and `start_recording()`.
5. **Unbounded wait loops in `MavLinkCTRL`** — `MavLinkCTRL/controller.py:41-47,64-72,91-105,169-182,378-401`: `_wait_mode`, `_wait_altitude`, `_wait_location`, `wait_gps_fix`, and `smart_patrol` loop indefinitely without an overall timeout or cancellation event.
6. **ASan + OpenVINO / editable `.pth` caveat** — `Tracker/controller.py:43-48`: `LD_PRELOAD=libasan.so` without `libstdc++.so.6` aborts inside `ov::Core().available_devices` (`CHECK failed: real___cxa_throw != 0`); `_editable_skbc_tracker_ops.pth` overrides `PYTHONPATH` when testing out-of-tree `.so` builds.
7. **Broken experimental scripts & minor dead code** — `yolo_drone_segment_track.py:5,14-15,20` and `yolo_custom_trainer.py:59,71` reference missing files; `frame_ring_buffer.py:34-36` computes an unused `fps` variable; `.github/workflows/` is empty (no CI).

---

## 4. TODO / Next Steps

- [ ] **Fix race condition in `CameraTracker.on_new_sample()` (`Tracker/controller.py:657-679`)**
  - *DoD:* `frame_processor` cannot mutate `self._latest_frame` read by `yolo_worker` (copy before `frame_processor` or isolate buffer); add an in-place `FramePipeline.process` regression test in `Tracker/tests/test_controller.py`.
- [ ] **Align C++ `render_roi_zoom` with Python fallback & add edge-case tests (`cpp/bindings/main_bindings.cpp:45-118`, `Tracker/tests/test_tracker_ops.py`)**
  - *DoD:* align interpolation mode (`INTER_LINEAR` vs `INTER_CUBIC`), accept `py::sequence`, safely skip invalid track IDs (`None`), and cover `(H, W, 1)`, `zoom_size > frame`, `tuple`, and malformed tracks in tests.
- [ ] **Add timeouts/cancellation to `DroneController` and locking to `MotionRecorder` (`MavLinkCTRL/controller.py`, `VideoRecorder/motion_recorder.py`)**
  - *DoD:* `_wait_*` / `wait_gps_fix` accept `timeout` raising `TimeoutError`; `MotionRecorder` guards `is_recording` and fallback `deque` under `_lock`; add unit tests in `Tracker/tests/test_extensions.py`.
- [ ] **Add GitHub Actions CI workflow (`.github/workflows/ci.yml`)**
  - *DoD:* builds `tracker_ops` (Release + ASan) and runs all 78+ unit tests automatically on push/PR.
- [ ] **Clean up root scripts**
  - *DoD:* remove or relocate broken `yolo_drone_*.py` / `yolo_custom_trainer.py`, drop unused `fps` in `frame_ring_buffer.py`, and deduplicate `video_stream.py` vs `run_video_processing.py`.
