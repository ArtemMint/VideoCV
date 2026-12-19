# VideoCV Quickstart & Architecture Notes

Технічна шпаргалка для швидкого повернення в контекст `VideoCV`: архітектура, володіння пам'яттю, білд/ASan-команди та відомі підводні камені.

> - Короткий вхід і список модулів: [README.md](../README.md)
> - Живий статус і задачі: [STATUS.md](../STATUS.md)
> - Документація бенчмарку YOLO (`model_benchmark`): [docs/MODEL_BENCHMARK.md](MODEL_BENCHMARK.md)

---

## 1. Архітектура та ключові модулі

```text
[V4L2 / MP4 / GStreamer appsink]
        │  uint8 BGR frame (NumPy)
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Python: Tracker/controller.py (CameraTracker / Interactive) │
│   ├─ GStreamer capture / UDP H.264 send pipelines           │
│   ├─ YOLO + ByteTrack worker thread (OpenVINO / PyTorch)    │
│   ├─ HUD overlay & runtime FPS/track stats                  │
│   └─ PID + MavLinkCTRL/controller.py (main.py)              │
└───────────────┬─────────────────────────────────────────────┘
                │  pybind11 (.noconvert(), zero-copy view)
                ▼
┌─────────────────────────────────────────────────────────────┐
│ C++23 extension: tracker_ops (cpp/)                         │
│   ├─ NumpyMat.hpp         : zero-copy NumPy ↔ cv::Mat       │
│   ├─ FrameRingBuffer      : thread-safe кільце + 2-slot pool│
│   ├─ FramePipeline        : in-place Canny + контури        │
│   └─ render_roi_zoom / combine_and_annotate                 │
└─────────────────────────────────────────────────────────────┘
```

### Файли проєкту

- **`cpp/include/NumpyMat.hpp`** — zero-copy конвертація `py::array_t<std::uint8_t>` ↔ `cv::Mat` із валідацією `ndim` (2/3), каналів (1/3/4), row-major strides та `PyBUF_WRITABLE`.
- **`cpp/include/FrameRingBuffer.hpp`, `cpp/src/FrameRingBuffer.cpp`** — потокобезпечний кільцевий буфер кадрів (`alignas(64) std::mutex`, `std::atomic<std::size_t> m_size`) із 2-слотовим пулом перевикористання (`m_pool`).
- **`cpp/bindings/bind_frame_ring_buffer.cpp`** — `pybind11`-біндинг `FrameRingBuffer` (`push` із `.noconvert()`, `get_as_batch`, `clear`, `get_size`, `get_capacity`).
- **`cpp/bindings/bind_frame_pipeline.cpp`** — клас `FramePipeline` (не потокобезпечний для спільного екземпляра) і його біндинг (`process(frame)` із `.noconvert()`): перевикористовує `m_gray`, `m_blurred`, `m_edges`, `m_contours`, `m_hierarchy` і малює bounding boxes контурів in-place.
- **`cpp/bindings/main_bindings.cpp`** — `PYBIND11_MODULE(tracker_ops, m)`. Експортує `FrameRingBuffer`, `FramePipeline`, `combine_and_annotate` та `render_roi_zoom`.
- **`tracker_ops.pyi`** — type stubs для IDE та статичної перевірки типів (синхронізовані з `main_bindings.cpp`).
- **`Tracker/controller.py`** — `CameraTracker` (GStreamer capture → UDP H.264 stream, `yolo_worker` із ByteTrack, HUD та `get_stats()`), `InteractiveTracker` (вибір цілі мишею + PiP ROI zoom), `PID` (anti-windup), `render_roi_zoom` (викликає `tracker_ops.render_roi_zoom`, із Python/OpenCV fallback).
- **`MavLinkCTRL/controller.py`** — `DroneController` поверх `pymavlink` (arm/takeoff, NED velocity, waypoint patrol, RTL, телеметрія).
- **`VideoRecorder/motion_recorder.py`** — `MotionRecorder` (асинхронний запис MP4 із опційним pre-event кільцевим буфером на базі `tracker_ops.FrameRingBuffer` або `collections.deque` fallback).
- **`model_benchmark/`** — CLI-бенчмарк YOLO-моделей (`.pt`, `.onnx`, OpenVINO), детекція VisDrone/COCO8, MOT-метрики (MOTA/IDF1), телеметрія CPU/RAM/GPU та HTML/JSON звіти.
- **Робочі root-скрипти:**
  - `bench_tracker_ops.py` — мікробенчмарк p50/p95/p99 latency jitter для `tracker_ops`.
  - `frame_ring_buffer.py` — демо `FrameRingBuffer` + `FramePipeline` на веб-камері (`cv2.VideoCapture(0)`).
  - `main.py` — повний цикл: `DroneController` + `CameraTracker` + PID-наведення по треках + телеметрія.
  - `run_video_processing.py` / `video_stream.py` — запуск `CameraTracker` на UDP портах `5000` / `5600`.
  - `video_monitor.sh` — GStreamer-приймач для перегляду UDP H.264 потоку на порту `5000`.

---

## 2. Data Flow & Ownership

1. **Вхід у C++ (Zero-Copy View):** Python передає `np.ndarray` (`uint8`, row-major) у `tracker_ops` із `.noconvert()`, щоб заборонити приховані копії `pybind11`. `NumpyMat::numpyToMat()` під утриманим GIL створює non-owning `cv::Mat` поверх `buffer.ptr` (`mat.u == nullptr`).
2. **Звільнення GIL:** Одразу після валідації буфера C++-методи викликають `py::gil_scoped_release`, виконуючи OpenCV-обробку, копіювання або захоплення `std::mutex` без блокування інших Python-потоків.
3. **In-Place Pipeline (`FramePipeline::process`):** Вимагає `require_writeable=true` (`PyBUF_WRITABLE`), обробляє кадр через перевикористовувані внутрішні буфери і малює прямокутники **in-place** прямо у пам'ять переданого NumPy-масиву (0 копій вхідного/вихідного кадру).
4. **Кільцевий буфер (`FrameRingBuffer::push` → `get_as_batch`):**
   - `push()` бере буфер із `m_pool` під коротким локом, поза м'ютексом перевіряє `refcount > 1` (щоб не перезаписати дані, на які ще посилається Python) і робить одну явну копію `input_frame.copyTo(slot)`, після чого під коротким локом підміняє слот у кільці.
   - `get_as_batch()` під м'ютексом робить лише shallow copy (інкремент OpenCV `UMatData` refcount), а потім під GIL повертає `list[np.ndarray]` через `NumpyMat::matToNumpy()` — **zero-copy** із `py::capsule`, що володіє `cv::Mat` до GC у Python.
5. **GStreamer-потік (`CameraTracker`):** У `on_new_sample()` буфер GStreamer мапиться через `buf.map(READ)` і копіюється в `np.ndarray` (`copy()`), щоб безпечно відмапити `Gst.Buffer`; перед відправкою в `appsrc` створюється `Gst.Buffer.new_wrapped(stream_frame.tobytes())`.

---

## 3. Команди білду, ASan і тестів

### Білд C++-розширення (`tracker_ops`)

```bash
# Release (за замовчуванням у CMakeLists.txt: -O3 -Wall -Wextra)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages

# RelWithDebInfo (-O2 -g) — для профілювання
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages

# Альтернатива: повна editable-збірка через scikit-build-core
uv pip install --no-build-isolation --no-deps -e .
```

### Debug + AddressSanitizer / UBSan

`CMakeLists.txt` підтримує опцію `-DENABLE_ASAN=ON` (`-fsanitize=address,undefined -fno-omit-frame-pointer`):

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON
cmake --build build-asan -j
```

> **Нюанси запуску під ASan:**
> 1. Якщо `tracker_ops` встановлено у `.venv` через `scikit-build-core` editable install (`_editable_skbc_tracker_ops.pth`), `PYTHONPATH=build-asan` не перекриє `.venv/.../tracker_ops.so` — для реального прогону ASan-бінарника встановіть його у `.venv` (`cmake --install build-asan --prefix .venv/lib/python3.12/site-packages`) і поверніть Release після перевірки.
> 2. Під `LD_PRELOAD` разом із `libasan.so` потрібно підвантажувати `libstdc++.so.6` та вимикати LSAN для CPython (`ASAN_OPTIONS=detect_leaks=0`), а тести `tracker_ops` запускати напряму (без імпорту `Tracker` / OpenVINO):
> ```bash
> LD_PRELOAD="$(gcc -print-file-name=libasan.so):/usr/lib/x86_64-linux-gnu/libstdc++.so.6" \
>   ASAN_OPTIONS=detect_leaks=0 \
>   .venv/bin/python Tracker/tests/test_tracker_ops.py -v
> ```

### Тести та мікробенчмарк

```bash
# 45 тестів: CameraTracker, InteractiveTracker, PID, render_roi_zoom,
#            MotionRecorder, DroneController (mocks), tracker_ops
uv run --no-sync python -m unittest discover -s Tracker/tests -v

# 33 тести: model_benchmark (CLI, config, runner, VisDrone-DET, VisDrone-MOT)
uv run --no-sync python -m unittest discover -s model_benchmark/tests -v

# Мікробенчмарк p50/p95/p99 latency jitter для C++ tracker_ops
uv run --no-sync python bench_tracker_ops.py --width 640 --height 480 --warmup 50 --iterations 500
```

---

## 4. Відомі нюанси / Gotchas

1. **Віртуальне середовище обов'язково з `--system-site-packages` та системним Python (`uv`):**
   GStreamer-біндинги (`gi.repository.Gst`) ставляться через `apt` (`python3-gi`). У `pyproject.toml` зафіксовано `python-preference = "only-system"`. Для запуску команд використовуйте `uv run --no-sync python ...`, щоб `uv` не прибирав встановлені extras (`backends`, `gpu`).
2. **Версії стеку (перевірене середовище):**
   - C++23 (`CMAKE_CXX_STANDARD 23`), GCC 13.3.0, CMake `>= 3.18` (локально `3.28.3`), `scikit-build-core >= 0.8.0`.
   - Python `3.12.3`, `pybind11 3.1.0`, `numpy 2.5.x`.
   - System OpenCV (`libopencv-dev` `4.6.0`) лінкується у `tracker_ops.so`, тоді як у `.venv` стоїть `opencv-python 5.x`. На межі C++/Python це безпечно, бо передаються raw `uint8` NumPy-масиви, а не `cv::Mat` ABI.
3. **Критичний конфлікт `libunwind` між GStreamer та OpenVINO:**
   У `Tracker/controller.py` на початку файлу виконується preload `libgcc_s.so.1` (`RTLD_GLOBAL`), вимикається `openvino_telemetry` і викликається `ov.Core().available_devices` **до** імпорту `gi`/GStreamer. У скриптах на кшталт `main.py` імпортуйте `Tracker` **до** `from gi.repository import GLib`.
4. **3D 1-канальні масиви у `NumpyMat`:**
   Масив форми `(H, W, 1)` приймається `numpyToMat()` як `CV_8UC1`, а `matToNumpy()` повертає його як 2D `(H, W)`.
5. **Синхронізація `tracker_ops.pyi`:**
   Після змін сигнатур у `cpp/bindings/*.cpp` оновлюйте `tracker_ops.pyi` і перевстановлюйте `.so` у `.venv`.
