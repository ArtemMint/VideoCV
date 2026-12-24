# VideoCV Quickstart & Architecture Notes

Technical reference for `VideoCV`: module layout, C++23/Python zero-copy ownership, build & ASan/UBSan commands, and environment gotchas.

> - Runnable entrypoints & quick setup: [README.md](../README.md)
> - YOLO CPU benchmark guide: [docs/MODEL_BENCHMARK.md](MODEL_BENCHMARK.md)
> - Live status & known issues: [STATUS.md](../STATUS.md)

---

## 1. Architecture & Key Modules

```text
[V4L2 / MP4 / GStreamer appsink]
        │  uint8 BGR np.ndarray (copied out of Gst.Buffer before unmap)
        ▼
┌──────────────────────────────────────────────────────────────┐
│ Python: Tracker/ (CameraTracker, InteractiveTracker, PID)    │
│   ├─ runtime.py    : libgcc_s + OpenVINO init before gi/Gst  │
│   ├─ controller.py : GStreamer capture -> UDP H.264 + YOLO   │
│   ├─ overlay.py    : Track annotations, HUD, PiP ROI zoom    │
│   └─ pid.py        : Anti-windup PID -> MavLinkCTRL (main.py)│
└───────────────┬──────────────────────────────────────────────┘
                │  pybind11 (.noconvert(), zero-copy view)
                ▼
┌──────────────────────────────────────────────────────────────┐
│ C++23: tracker_ops (cpp/)  [py::gil_scoped_release in hot op]│
│   ├─ NumpyMat.hpp         : zero-copy NumPy <-> cv::Mat      │
│   ├─ FrameRingBuffer      : thread-safe ring + 2-slot pool   │
│   ├─ FramePipeline        : in-place Canny + contours        │
│   └─ render_roi_zoom / combine_and_annotate                  │
└───────────────┬──────────────────────────────────────────────┘
                │  Zero-copy return (py::array_t + py::capsule)
                ▼
         Python np.ndarray / list[np.ndarray]
```

### Project Files

- **`cpp/include/NumpyMat.hpp`** — zero-copy `py::array_t<std::uint8_t>` ↔ `cv::Mat` conversion validating `ndim` (2/3), channels (1/3/4), row-major strides, and `PyBUF_WRITABLE`.
- **`cpp/include/FrameRingBuffer.hpp`, `cpp/src/FrameRingBuffer.cpp`** — thread-safe frame ring buffer (`alignas(64) std::mutex`, `std::atomic<std::size_t> m_size`) with a 2-slot reuse pool (`m_pool`).
- **`cpp/bindings/bind_frame_ring_buffer.cpp`** — `pybind11` bindings for `FrameRingBuffer` (`push` with `.noconvert()`, `get_as_batch`, `clear`, `get_size`, `get_capacity`).
- **`cpp/bindings/bind_frame_pipeline.cpp`** — `FramePipeline` (single-threaded per instance) reusing scratch mats (`m_gray`, `m_blurred`, `m_edges`, `m_contours`, `m_hierarchy`) and drawing contour bounding boxes in-place.
- **`cpp/bindings/main_bindings.cpp`** — `PYBIND11_MODULE(tracker_ops, m)` exporting `FrameRingBuffer`, `FramePipeline`, `combine_and_annotate`, and `render_roi_zoom`.
- **`tracker_ops.pyi`** — PEP 484 type stubs kept in sync with `main_bindings.cpp`.
- **`Tracker/`** — split into:
  - `runtime.py`: preloads `libgcc_s.so.1` and probes OpenVINO before importing `gi`/GStreamer.
  - `pid.py`: anti-windup `PID` controller.
  - `overlay.py`: `Track` type, `render_roi_zoom` (uses `tracker_ops.render_roi_zoom` with `INTER_LINEAR` Python fallback), `annotate_tracks`, `render_hud`, and `InteractiveTracker`.
  - `controller.py`: `CameraTracker` (GStreamer capture → UDP H.264, `yolo_worker` with ByteTrack, telemetry HUD, `get_stats()`).
- **`MavLinkCTRL/controller.py`** — `DroneController` over `pymavlink` (arm/takeoff, NED velocity, waypoint patrol, RTL, telemetry).
- **`model_benchmark/`** — CPU-focused YOLO benchmark CLI (`config.py`, `metrics.py`, `profiler.py`, `runner.py`, `mot.py`, `mot_dataset.py`, `visdrone.py`, `report.py`, `cli.py`).
- **Root entrypoints:**
  - `run_video_processing.py` — live `CameraTracker` streaming annotated video over UDP port `5000`.
  - `video_monitor.sh` — GStreamer UDP H.264 receiver for port `5000`.
  - `main.py` — full loop: `DroneController` + `CameraTracker` + 3-axis `PID` tracking + telemetry HUD.
  - `frame_ring_buffer.py` — webcam demo exercising `FrameRingBuffer` + `FramePipeline`.
  - `bench_tracker_ops.py` — `p50/p95/p99` latency jitter micro-benchmark for `tracker_ops`.

---

## 2. Data Flow & Memory Ownership

1. **Python → C++ (Zero-Copy View):** Inputs are bound with `.noconvert()` to forbid hidden `pybind11` copies. With the GIL held, `NumpyMat::numpyToMat()` wraps `buffer.ptr` in a non-owning `cv::Mat` (`mat.u == nullptr`).
2. **GIL Release:** Immediately after buffer validation, C++ methods release the GIL (`py::gil_scoped_release`) before OpenCV operations, buffer copies, or `std::mutex` locking.
3. **In-Place Processing (`FramePipeline::process`):** Requires `require_writeable=true` (`PyBUF_WRITABLE`), reuses internal scratch buffers, and draws contour boxes directly into the caller's NumPy memory (0 input/output frame copies).
4. **Ring Buffer (`FrameRingBuffer::push` → `get_as_batch`):**
   - `push()` pops a pool slot under a short lock, checks `slot.u` refcount outside the lock (allocating fresh storage if Python still holds a view), copies `input_frame.copyTo(slot)`, and swaps the slot into the ring under a short lock.
   - `get_as_batch()` takes shallow refcounted `cv::Mat` copies under the lock and returns `list[np.ndarray]` via `NumpyMat::matToNumpy()` — **zero-copy** with a `py::capsule` keeping `cv::Mat` alive until Python GC.
5. **GStreamer Callback (`CameraTracker`):** `on_new_sample()` maps `Gst.Buffer` (`READ`), copies out a contiguous BGR `np.ndarray` before unmapping, hands a copy to `yolo_worker` when an in-place `frame_processor` is active, and wraps `stream_frame.tobytes()` for `appsrc`.

---

## 3. Build, ASan/UBSan & Verification Commands

### Build C++ Extension (`tracker_ops`)

```bash
# Release (-O3 -Wall -Wextra) — default
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages

# RelWithDebInfo (-O2 -g) — for profiling
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages

# Alternative: editable build via scikit-build-core
uv pip install --no-build-isolation --no-deps -e .
```

### Debug + AddressSanitizer / UBSan

`CMakeLists.txt` provides `-DENABLE_ASAN=ON` (`-fsanitize=address,undefined -fno-omit-frame-pointer`):

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON
cmake --build build-asan -j
```

> **Running under ASan:**
> 1. If `tracker_ops` is installed into `.venv`, `PYTHONPATH=build-asan` will not override `.venv/.../tracker_ops*.so` — install `build-asan` into `.venv` for the ASan run, then reinstall Release afterwards.
> 2. Preload both `libasan.so` and `libstdc++.so.6`, disable LeakSanitizer for CPython (`ASAN_OPTIONS=detect_leaks=0`), and run `test_tracker_ops.py` directly (without importing `Tracker`/OpenVINO):
>
> ```bash
> cmake --install build-asan --prefix .venv/lib/python3.12/site-packages
> LD_PRELOAD="$(gcc -print-file-name=libasan.so):/usr/lib/x86_64-linux-gnu/libstdc++.so.6" \
>   ASAN_OPTIONS=detect_leaks=0 \
>   .venv/bin/python Tracker/tests/test_tracker_ops.py -v
> # Restore Release build when done
> cmake --install build --prefix .venv/lib/python3.12/site-packages
> ```

### Lint, Typecheck, Tests & Micro-Benchmark

```bash
# Ruff lint & format check + Mypy static typecheck
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy

# 44 tests: CameraTracker, InteractiveTracker, PID, overlay, MavLinkCTRL (mocks), tracker_ops
uv run --no-sync python -m unittest discover -s Tracker/tests -v

# 32 tests: model_benchmark (CLI, config, runner, profiler, VisDrone-DET, VisDrone-MOT)
uv run --no-sync python -m unittest discover -s model_benchmark/tests -v

# p50/p95/p99 latency jitter micro-benchmark for C++ tracker_ops
uv run --no-sync python bench_tracker_ops.py --width 640 --height 480 --warmup 50 --iterations 500
```

---

## 4. Environment Gotchas

1. **`--system-site-packages` + system Python (`uv`):**
   GStreamer Python bindings (`gi.repository.Gst`) come from `apt` (`python3-gi`). `pyproject.toml` sets `python-preference = "only-system"`. Use `uv run --no-sync python ...` so `uv` does not strip optional `backends` packages.
2. **Verified toolchain:**
   - C++23 (`CMAKE_CXX_STANDARD 23`), GCC 13, CMake `>= 3.18`, `scikit-build-core >= 0.8.0`.
   - Python `3.12`, `pybind11`, `numpy >= 2.5`.
   - System OpenCV (`libopencv-dev`) links into `tracker_ops.so`, while `.venv` uses `opencv-python`. This is ABI-safe because only raw `uint8` NumPy buffers cross the C++/Python boundary.
3. **`libunwind` conflict between GStreamer and OpenVINO:**
   `Tracker/runtime.py` preloads `libgcc_s.so.1` (`RTLD_GLOBAL`), disables `openvino_telemetry`, and probes `ov.Core().available_devices` **before** importing `gi`/GStreamer. Always import `Tracker` before `gi.repository` in new scripts.
4. **3D single-channel arrays in `NumpyMat`:**
   `(H, W, 1)` is accepted by `numpyToMat()` as `CV_8UC1`, and `matToNumpy()` returns it as 2D `(H, W)`.
5. **Keep `tracker_ops.pyi` in sync:**
   Whenever `cpp/bindings/*.cpp` exports or signatures change, update `tracker_ops.pyi`, rebuild/install `.so` into `.venv`, and re-run `.venv/bin/mypy`.
