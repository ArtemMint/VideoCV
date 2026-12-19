---
description: Specialized development, testing, and optimization rules for the VideoCV repository (C++23, pybind11, OpenCV, Python, GStreamer, YOLO).
---

# VideoCV — Agent Instructions (AGENTS.md)

This file defines mandatory engineering standards, development protocols, and testing procedures for the `VideoCV` project.

## 1. Stack & Technical Standards

- **C++:** `CMAKE_CXX_STANDARD 23` (see `CMakeLists.txt`, GCC 13+), warnings `-Wall -Wextra`, OpenCV (`libopencv-dev`), `pybind11` (`pybind11_add_module`).
- **Python:** Python 3.12 (managed via `uv`, `.venv` with `--system-site-packages` on `/usr/bin/python3`), NumPy, OpenCV (`opencv-python`), GStreamer (`gi.repository.Gst`), Ultralytics YOLO, OpenVINO, `pymavlink`.
- **Zero-Copy Contract (`cpp/include/NumpyMat.hpp`):**
  - Input frames from Python are accepted as `py::array_t<std::uint8_t>` with `.noconvert()` in `pybind11` bindings.
  - `NumpyMat::numpyToMat(arr, require_writeable)` returns a **non-owning** `cv::Mat` (`mat.u == nullptr`) backed directly by `buffer.ptr`.
  - `NumpyMat::matToNumpy(mat)` returns a **zero-copy** `py::array_t<std::uint8_t>` with a `py::capsule` owning a heap-allocated `cv::Mat` (sharing OpenCV's `UMatData` refcount). Cloning is only allowed as a fallback when `mat.u == nullptr`.
- **GIL (`py::gil_scoped_release`):**
  - Perform `py::array_t` / `buffer_info` validation and `py::list` / `py::array_t` construction **while holding the GIL**.
  - Release the GIL via `py::gil_scoped_release` before any OpenCV processing, frame copying, or `std::mutex` locking.
  - Never call Python C-API functions or touch `py::object` while the GIL is released.
- **Performance & Latency (p95 / p99 Latency Jitter):**
  - Minimize dynamic allocations in per-frame hot loops: reuse scratch buffers (`FramePipeline`: `m_gray`, `m_blurred`, `m_edges`, `m_contours`, `m_hierarchy`) and the slot pool (`FrameRingBuffer::m_pool`).
  - Keep critical sections under `std::mutex` as short as possible — move heavy operations (`copyTo`, filtering, inference) **outside the lock**.

## 2. Development Protocol

Before making any changes to C++ code or hot Python loops:

1. **Verify buffer ownership and lifetime:**
   - Never store a non-owning `cv::Mat` from `numpyToMat()` beyond the call lifetime or pass it across threads without explicit ownership.
   - Before overwriting a recycled `cv::Mat` from the pool, check its refcount (`slot.u && CV_XADD(&slot.u->refcount, 0) > 1`) to avoid corrupting data still referenced by Python.
   - For in-place modification (`FramePipeline::process`), always pass `require_writeable=true`.
2. **Verify thread safety:**
   - `FrameRingBuffer` is thread-safe (`alignas(64) std::mutex` + `std::atomic<std::size_t> m_size`) — preserve memory ordering (`acquire`/`release`) and avoid false sharing.
   - `FramePipeline` is **not thread-safe** for a shared instance (it uses unsynchronized member fields) — keep this documented and never call the same instance concurrently without external synchronization.
   - In `CameraTracker`, maintain state isolation via `frame_lock`, `tracks_lock`, and `telemetry_lock`.
3. **No hidden copies:**
   - Do not add `cv::Mat::clone()`, `np.copy()`, `tobytes()`, or unnecessary type conversions in hot paths without explicit technical justification.
   - Never remove `.noconvert()` from `pybind11` bindings, so implicit dtype/stride conversions cannot silently allocate copies.
4. **Preserve OpenVINO / GStreamer initialization order:**
   - In `Tracker/controller.py`, preloading `libgcc_s.so.1` (`RTLD_GLOBAL`), disabling `openvino_telemetry`, and probing `ov.Core().available_devices` early are critical **before** importing `gi`/GStreamer due to the `libunwind` conflict.

## 3. Testing Protocol

### After C++ changes (`cpp/**`, `CMakeLists.txt`)

1. Rebuild and **install** the `.so` into `.venv` (`cmake --build build` alone is not enough, because `.venv` imports the installed module from `site-packages`):
   ```bash
   cmake --build build -j
   cmake --install build --prefix .venv/lib/python3.12/site-packages
   ```
   *(Alternative: `uv pip install --no-build-isolation --no-deps -e .`)*
2. Verify that the updated module is imported and the public API is intact:
   ```bash
   uv run --no-sync python -c "import tracker_ops; print(tracker_ops.__file__, dir(tracker_ops))"
   ```
3. If the public C++ API changed, update `tracker_ops.pyi`.
4. Run Python unit tests:
   ```bash
   uv run --no-sync python -m unittest discover -s Tracker/tests -v
   uv run --no-sync python -m unittest discover -s model_benchmark/tests -v
   ```

### After Python changes (`Tracker/**`, `model_benchmark/**`, scripts)

- Run the relevant test suite (or both for shared changes):
  ```bash
  uv run --no-sync python -m unittest discover -s Tracker/tests -v
  uv run --no-sync python -m unittest discover -s model_benchmark/tests -v
  ```

### Memory Checking (ASan) & Performance Regressions

- **ASan (`TODO`):** `CMakeLists.txt` does not yet define an `ENABLE_ASAN` option. Do not invent nonexistent CMake presets; when leak/UB checks are needed in C++, propose adding `-DENABLE_ASAN=ON` (`-fsanitize=address,undefined -fno-omit-frame-pointer`) and running the test driver with `LD_PRELOAD=$(gcc -print-file-name=libasan.so)`.
- **C++ / `tracker_ops` unit tests (`TODO`):** Until a dedicated test suite for `tracker_ops` exists, manually verify edge cases for changes to `FrameRingBuffer` / `FramePipeline` / `NumpyMat` (empty frame, read-only array, non-contiguous slice, ring wrap-around overwrite, refcount safety after `get_as_batch()`).
- **Performance regressions:**
  - For YOLO models: `uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.example.json --output model_benchmark_results` (monitor p95 latency and RAM).
  - For C++ hot paths (`TODO`): a p50/p95/p99 latency jitter micro-benchmark is not yet implemented in the repository; measure ad-hoc with `time.perf_counter_ns()` after warmup when needed.

## 4. Constraints

- **No unnecessary refactoring:** Do not rewrite or reformat code outside the scope of the current task.
- **Public API stability:** Do not change signatures, class/method names, or behavior of the public Python API (`tracker_ops`, `Tracker`, `MavLinkCTRL`, `model_benchmark`) without prior user confirmation.
- **Keep documentation up to date:** After significant changes to architecture, frame pipelines, build commands, or public APIs, always remind the user to update `docs/QUICKSTART.md` (and `README.md` / `tracker_ops.pyi` when affected).
