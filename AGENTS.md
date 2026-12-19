---
description: Specialized development, testing, and optimization rules for the VideoCV repository (C++23, pybind11, OpenCV, Python, GStreamer, YOLO).
---

# VideoCV — Agent Instructions (AGENTS.md)

This file defines mandatory engineering standards, development protocols, and testing procedures for the `VideoCV` project.

Always read STATUS.md at the start of a session and update it (only in English) after significant changes or discovered bugs.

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

- **ASan / UBSan:** `CMakeLists.txt` provides `-DENABLE_ASAN=ON` (`-fsanitize=address,undefined -fno-omit-frame-pointer`):
  ```bash
  cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON
  cmake --build build-asan -j
  ```
  When running under ASan, preload both `libasan.so` and `libstdc++.so.6`, set `ASAN_OPTIONS=detect_leaks=0`, and run `Tracker/tests/test_tracker_ops.py` directly (importing `Tracker` triggers OpenVINO `ov::Core().available_devices`, which aborts under `libasan` without `libstdc++`). Note that an editable `scikit-build-core` `.pth` install in `.venv` takes precedence over `PYTHONPATH`, so install the ASan `.so` into `.venv` for verification and reinstall Release afterward.
- **C++ / `tracker_ops` unit tests:** `Tracker/tests/test_tracker_ops.py` covers `FrameRingBuffer`, `FramePipeline`, `render_roi_zoom`, and `combine_and_annotate` (run via `unittest discover -s Tracker/tests -v`). Add regression tests there whenever changing C++ code or edge cases.
- **Performance regressions:**
  - For YOLO models: `uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.example.json --output model_benchmark_results` (monitor p95 latency and RAM).
  - For C++ hot paths: `uv run --no-sync python bench_tracker_ops.py` (reports mean / p50 / p95 / p99 latency jitter after warmup).

## 4. Constraints

- **No unnecessary refactoring:** Do not rewrite or reformat code outside the scope of the current task.
- **Public API stability:** Do not change signatures, class/method names, or behavior of the public Python API (`tracker_ops`, `Tracker`, `MavLinkCTRL`, `model_benchmark`) without prior user confirmation.
- **Keep documentation up to date:** After significant changes to architecture, frame pipelines, build commands, or public APIs, update `STATUS.md` (in English) and remind the user to update `docs/QUICKSTART.md` (and `README.md` / `tracker_ops.pyi` when affected).

## 5. Simplicity & Explainability (C++23 / `pybind11` & Complex Python)

- **Prefer simple, readable code:** Avoid clever template metaprogramming, over-engineered Python abstractions, or unnecessary indirection. Choose the simplest idiomatic C++23 or Python solution that preserves zero-copy behavior, thread safety, and predictable latency.
- **No "black-box" edits:** Whenever you introduce or modify non-trivial logic — in C++ (buffer ownership/lifetime, `py::array_t` / `cv::Mat` views, `py::gil_scoped_release`, atomics/mutexes, ring buffer indexing) or in complex Python (cross-thread state/locking, GStreamer callbacks and buffer views, in-place NumPy mutations, OpenVINO/GStreamer init order, MAVLink control/wait loops) — **do not just edit silently**. Briefly explain in 3–4 bullet points:
  1. What invariant it maintains and why this approach is needed.
  2. Where a hidden copy, dangling reference, or race condition could happen (and how it is prevented).
  3. Any simpler alternative you considered and why it wasn't chosen.
- **Comment the *why*, not the *what*:** Leave a concise 1–2 line inline comment on non-obvious lifetime, GIL, memory-ordering, locking, or initialization-order decisions so they remain clear after a break.
- **Pause before big refactors:** If a fix requires changing public Python APIs or restructuring core modules, propose the minimal plan first and wait for confirmation.
