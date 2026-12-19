# VideoCV

> **Швидкий старт (архітектура, data flow, команди білду/тестів, gotchas):** див. [docs/QUICKSTART.md](docs/QUICKSTART.md).

## Project layout

- `cpp/` contains the C++ implementation, public headers, and pybind11 bindings:
  `cpp/src/`, `cpp/include/`, and `cpp/bindings/`.
- Python applications and packages remain in their current top-level locations
  (`Tracker/`, `MavLinkCTRL/`, `VideoRecorder/`, `model_benchmark/`, and the
  root-level entry-point scripts).
- `models/` contains example YOLO weights and exported model formats.

## Environment setup & build

Create the virtual environment (using system Python so `apt`-installed GStreamer
`python3-gi` bindings are visible) and install the project's Python packages with:

```bash
uv venv --system-site-packages --python /usr/bin/python3
uv sync --extra backends --extra gpu
```

The camera/video streamer and C++ extension also need Linux system packages,
which pip cannot provide:

```bash
sudo apt install build-essential cmake libopencv-dev python3-dev \
  python3-gi python3-gst-1.0 gir1.2-gstreamer-1.0 \
  gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-ugly gstreamer1.0-libav
```

Use the matching Python development package for the Python version in the
virtual environment. Select a PyTorch build suitable for the operating system
and CUDA version when GPU inference is needed.

The C++ extension is built from the repository root with:

```bash
cmake -S . -B build
cmake --build build
```

## YOLO model benchmark

The `model_benchmark` package evaluates YOLO detection and tracking models
(`.pt`, `.onnx`, OpenVINO), measures latency and CPU/RAM/GPU usage, and writes
per-model and comparison reports.

See [docs/MODEL_BENCHMARK.md](docs/MODEL_BENCHMARK.md) for dataset setup,
configuration, CLI usage, reports, and tests.
