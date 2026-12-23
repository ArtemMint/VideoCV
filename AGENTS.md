# VideoCV — Agent Engineering Rules

## 1. Context & Target
- **Stack:** Python 3.12 (`uv`, `--system-site-packages` for `gi`/GStreamer), C++23 (`pybind11`, OpenCV, CMake), Ultralytics YOLO + OpenVINO CPU, `pymavlink`.
- **Target:** Intel CPU (`i7-1165G7`, OpenVINO CPU), 1280×720 HD detection + tracking at 30/60 FPS with low CPU load.
- **Modules:** `cpp/` + `tracker_ops.pyi` (C++23 `tracker_ops`), `Tracker/` (`runtime.py`, `pid.py`, `overlay.py`, `controller.py`), `MavLinkCTRL/`, `model_benchmark/`, root entrypoints (`main.py`, `run_video_processing.py`, `frame_ring_buffer.py`, `bench_tracker_ops.py`). See `STATUS.md` for current state and `docs/QUICKSTART.md` for architecture details.

## 2. Autonomous Workflow (Develop → Test → Verify)
1. **Inspect first:** Read `STATUS.md` and target files before editing. Keep changes minimal and avoid breaking public APIs (`tracker_ops`, `Tracker`, `MavLinkCTRL`, `model_benchmark`) unless requested.
2. **Implement completely:** Write clean, typed, well-tested code end-to-end (implementation + unit/regression tests + doc updates when behavior/CLI changes). Don't leave half-finished stubs or unverified edits.
3. **Verify every change before finishing:** Never assume code works—run the relevant gates below and fix all failures.
4. **Update `STATUS.md`:** Record significant changes, test counts, or newly discovered bugs in English.

## 3. Verification Commands
Always use `uv run --no-sync python ...` so `uv` keeps optional `backends` (`openvino`, `onnxruntime`).

```bash
# C++23 Release build + install into .venv (required after any cpp/ edit)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages

# C++23 Debug + ASan/UBSan check (after memory/ownership/threading edits in cpp/)
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON && cmake --build build-asan -j
cmake --install build-asan --prefix .venv/lib/python3.12/site-packages
LD_PRELOAD="$(gcc -print-file-name=libasan.so):/usr/lib/x86_64-linux-gnu/libstdc++.so.6" \
  ASAN_OPTIONS=detect_leaks=0 .venv/bin/python Tracker/tests/test_tracker_ops.py -v
cmake --install build --prefix .venv/lib/python3.12/site-packages  # restore Release

# Lint, format & static types (must pass with 0 errors)
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy

# Unit tests (must all pass)
uv run --no-sync python -m unittest discover -s Tracker/tests -v
uv run --no-sync python -m unittest discover -s model_benchmark/tests -v
```

For performance or CV/ML changes, also verify with `bench_tracker_ops.py` or `model_benchmark.cli` and report the measured delta.

## 4. Critical Invariants & Mistake Prevention
- **OpenVINO-before-GStreamer init order:** Always import `Tracker` (which runs `Tracker/runtime.py`: `libgcc_s.so.1` preload + OpenVINO probe) **before** `gi` / `GLib` / `Gst` to avoid `libunwind` aborts. Guard late `gi` imports from Ruff import-sorting (`# noqa: E402` / `# isort: skip`).
- **C++ / `pybind11` safety:** Keep `.noconvert()` on array inputs; validate buffers under GIL; release GIL (`py::gil_scoped_release`) before OpenCV/mutex work; check `slot.u` refcount before recycling pool slots; keep `tracker_ops.pyi` synced with `cpp/bindings/*.cpp`; always rebuild **and** install `.so` into `.venv`.
- **CV / ML correctness traps:** Double-check color space & normalization (`BGR`/`RGB`/`LAB`, `uint8` vs `float32 [0,1]`), contiguous `HWC`/`CHW` strides, letterbox vs. stretch & inverse box mapping, DET (`conf=0.001`) vs. MOT (`tracking_conf=0.1`), NMS-free `end2end` YOLO26 heads (`iou` no-op), and stale async boxes / 1-frame PID resets.
- **Hot-loop performance & thread safety:** Avoid unnecessary `.copy()` / `.tobytes()` in frame callbacks, and never mutate a frame shared with `yolo_worker` in-place.
