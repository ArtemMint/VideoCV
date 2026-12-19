# VideoCV Quickstart

Коротка шпаргалка для швидкого повернення в контекст проєкту `VideoCV`: архітектура, рух кадрів і володіння пам'яттю, команди білду/тестів та відомі підводні камені.

> Детальна документація бенчмарку YOLO-моделей (`model_benchmark`) знаходиться у [docs/MODEL_BENCHMARK.md](MODEL_BENCHMARK.md).

---

## 1. Архітектура проєкту

```text
[V4L2 / MP4 / GStreamer appsink]
        │  uint8 BGR frame (NumPy)
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Python: Tracker/controller.py (CameraTracker / Interactive) │
│   ├─ GStreamer capture/UDP H.264 send pipelines             │
│   ├─ YOLO + ByteTrack worker thread (OpenVINO / PyTorch)    │
│   └─ PID + MavLinkCTRL/controller.py (main.py)              │
└───────────────┬─────────────────────────────────────────────┘
                │  pybind11 (.noconvert(), zero-copy view)
                ▼
┌─────────────────────────────────────────────────────────────┐
│ C++23 extension: tracker_ops (cpp/)                         │
│   ├─ NumpyMat.hpp         : zero-copy NumPy ↔ cv::Mat       │
│   ├─ FrameRingBuffer      : thread-safe кільце + 2-slot pool│
│   └─ FramePipeline        : in-place Canny + контури        │
└─────────────────────────────────────────────────────────────┘
```

### Ключові модулі та файли

- **`cpp/include/NumpyMat.hpp`** — zero-copy конвертація `py::array_t<std::uint8_t>` ↔ `cv::Mat` із валідацією `ndim` (2/3), каналів (1/3/4), row-major strides та `PyBUF_WRITABLE`.
- **`cpp/include/FrameRingBuffer.hpp`, `cpp/src/FrameRingBuffer.cpp`** — потокобезпечний кільцевий буфер кадрів (`alignas(64) std::mutex`, `std::atomic<std::size_t> m_size`) із 2-слотовим пулом перевикористання (`m_pool`) для мінімізації алокацій у гарячому циклі `push()`.
- **`cpp/bindings/bind_frame_ring_buffer.cpp`** — `pybind11`-обгортка для `FrameRingBuffer` (`push` із `.noconvert()`, `get_as_batch`, `clear`, `get_size`, `get_capacity`).
- **`cpp/bindings/bind_frame_pipeline.cpp`** — клас `FramePipeline` і його `pybind11`-біндинг (`process(frame)` із `.noconvert()`): перевикористовує внутрішні `cv::Mat`/вектори (`m_gray`, `m_blurred`, `m_edges`, `m_contours`, `m_hierarchy`) і малює bounding boxes контурів in-place.
- **`cpp/bindings/main_bindings.cpp`** — точка входу `PYBIND11_MODULE(tracker_ops, m)`. Реєструє `FrameRingBuffer` і `FramePipeline`. Містить також реалізації `combine_and_annotate` та `render_roi_zoom`, але зараз вони **закоментовані** у `PYBIND11_MODULE`.
- **`tracker_ops.pyi`** — type stubs для IDE та статичної перевірки типів модуля `tracker_ops`.
- **`Tracker/controller.py`** — `CameraTracker` (GStreamer capture → UDP H.264 stream + потік `yolo_worker` із ByteTrack), `InteractiveTracker` (вибір цілі мишею + PiP ROI zoom), `PID` (із anti-windup), `render_roi_zoom` (викликає `tracker_ops.render_roi_zoom` якщо експортовано, інакше Python/OpenCV fallback).
- **`MavLinkCTRL/controller.py`** — `DroneController` поверх `pymavlink` (arm/takeoff, NED velocity, waypoint patrol, RTL, телеметрія).
- **`VideoRecorder/motion_recorder.py`** — `MotionRecorder` (асинхронний запис MP4-кліпів із черги кадрів).
- **`model_benchmark/`** — CLI-бенчмарк YOLO-моделей (`.pt`, `.onnx`, OpenVINO), детекція VisDrone/COCO8, MOT-метрики (MOTA/IDF1), телеметрія CPU/RAM/GPU та HTML/JSON звіти.
- **Root-скрипти:**
  - `frame_ring_buffer.py` — приклад роботи з `tracker_ops.FrameRingBuffer` + `tracker_ops.FramePipeline` на веб-камері (`cv2.VideoCapture(0)`).
  - `main.py` — повний цикл: `DroneController` + `CameraTracker` + PID-наведення по треках + телеметрія.
  - `video_stream.py` / `run_video_processing.py` — мінімальні запускні скрипти `CameraTracker` (UDP порти 5600 / 5000).
  - `video_monitor.sh` — GStreamer-приймач для перегляду UDP H.264 потоку на порту `5000`.
  - `yolo_drone_video.py`, `yolo_drone_segment_track.py`, `yolo_custom_trainer.py` — експериментальні скрипти інференсу/тренування YOLO.

---

## 2. Data Flow & Ownership

1. **Вхід у C++ (Zero-Copy View):** Python передає `np.ndarray` (`uint8`, row-major) у `tracker_ops` з аргументом `.noconvert()`, щоб `pybind11` не робив прихованих копій. `NumpyMat::numpyToMat()` під утриманим GIL створює non-owning `cv::Mat` напряму поверх `buffer.ptr` (`mat.u == nullptr`).
2. **Звільнення GIL:** Одразу після валідації буфера C++-методи викликають `py::gil_scoped_release`, виконуючи OpenCV-обробку, копіювання або захоплення м'ютексу без блокування інших Python-потоків.
3. **In-Place Pipeline (`FramePipeline::process`):** Вимагає `require_writeable=true` (`PyBUF_WRITABLE`), обробляє кадр через перевикористовувані внутрішні буфери (`m_gray`, `m_blurred`, `m_edges`) і малює прямокутники **in-place** прямо у пам'ять переданого NumPy-масиву (0 копій вхідного/вихідного кадру).
4. **Кільцевий буфер (`FrameRingBuffer::push` → `get_as_batch`):** `push()` робить одну явну копію (`input_frame.copyTo(slot)`) поза м'ютексом у перевикористовуваний буфер з `m_pool` (якщо `refcount > 1`, буфер не перезаписується, а звільняється для нової алокації, щоб не пошкодити кадри, які ще тримає Python). `get_as_batch()` під м'ютексом робить лише shallow copy (інкремент OpenCV `UMatData` refcount), а потім під GIL повертає `list[np.ndarray]` через `NumpyMat::matToNumpy()` — **zero-copy** із `py::capsule`, який володіє `cv::Mat`-заголовком до моменту GC у Python.
5. **GStreamer-потік (`CameraTracker`):** У `on_new_sample()` буфер GStreamer мапиться через `buf.map(READ)` і копіюється в `np.ndarray` (`copy()`), щоб безпечно відмапити `Gst.Buffer` до передачі в `yolo_worker` та анотації; перед відправкою в `appsrc` створюється обгортка через `stream_frame.tobytes()`.

---

## 3. Шпаргалка команд (Copy-Paste)

### Налаштування Python-середовища (`uv`)

```bash
# Створити .venv на системному Python 3.12 (для GStreamer / python3-gi) та встановити залежності з uv.lock
uv venv --system-site-packages --python /usr/bin/python3
uv sync --extra backends --extra gpu

# Якщо потрібні лише базові залежності без ONNX/OpenVINO/NVML:
uv sync
```

### Чистий білд C++-розширення (`tracker_ops`)

```bash
# Release (за замовчуванням у CMakeLists.txt: -O3 -Wall -Wextra)
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# RelWithDebInfo (-O2 -g) — для профілювання
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j

# Debug (-O0 -g) — для налагодження
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
```

> **TODO (Debug + AddressSanitizer / ASan):** У `CMakeLists.txt` наразі **немає** опції/пресету для ASan (наприклад, `-DENABLE_ASAN=ON` із `-fsanitize=address,undefined -fno-omit-frame-pointer`). Після додавання цієї опції запуск Python із ASan-розширенням потребуватиме `LD_PRELOAD=$(gcc -print-file-name=libasan.so) uv run --no-sync python ...`.

### Перезбірка та встановлення C++-розширення після правок

> **Важливо:** сама команда `cmake --build build` оновлює лише `build/tracker_ops*.so`, але `uv run` / `.venv/bin/python` імпортує модуль із `.venv/lib/python3.12/site-packages/`. Після правок у `cpp/` потрібно також встановити `.so`:

```bash
# Варіант А (швидкий інкрементальний ребілд + інсталяція у .venv)
cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages

# Варіант Б (повна збірка/інсталяція через scikit-build-core з pyproject.toml)
uv pip install --no-build-isolation --no-deps -e .
```

Швидка перевірка, що підхопився правильний `.so`:

```bash
uv run --no-sync python -c "import tracker_ops; print(tracker_ops.__file__, dir(tracker_ops))"
```

### Запуск тестів

```bash
# Тести Tracker (PID, render_roi_zoom, InteractiveTracker, CameraTracker) — 25 тестів
uv run --no-sync python -m unittest discover -s Tracker/tests -v

# Тести model_benchmark (config, runner, VisDrone, MOT) — 33 тести
uv run --no-sync python -m unittest discover -s model_benchmark/tests -v
```

> **TODO (Тести C++ / `tracker_ops`):** У репозиторії наразі відсутні окремі юніт-тести для `tracker_ops` (`FrameRingBuffer`, `FramePipeline`, `NumpyMat` — перевірка zero-copy, refcount safety, read-only масивів, багатопотоковості та `ctest`).

### Запуск прикладів та бенчмарків

```bash
# Демо C++ кільцевого буфера та пайплайна на веб-камері (/dev/video0)
uv run --no-sync python frame_ring_buffer.py

# Стрімінг камери/відео з YOLO ByteTrack по UDP (порт 5000)
uv run --no-sync python run_video_processing.py

# Перегляд UDP H.264 стріму (в окремому терміналі)
./video_monitor.sh

# Бенчмарк однієї моделі (VisDrone-DET)
uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.example.json \
  --output model_benchmark_results

# Бенчмарк детекції + трекінгу (VisDrone-MOT)
uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.visdrone-mot.example.json \
  --output model_benchmark_results
```

---

## 4. Відомі нюанси / Gotchas

1. **Системні залежності (Ubuntu / apt):**
   ```bash
   sudo apt install build-essential cmake libopencv-dev python3-dev \
     python3-gi python3-gst-1.0 gir1.2-gstreamer-1.0 \
     gstreamer1.0-tools gstreamer1.0-plugins-base \
     gstreamer1.0-plugins-good gstreamer1.0-plugins-ugly gstreamer1.0-libav
   ```
2. **Віртуальне середовище обов'язково з `--system-site-packages` та системним Python (`uv`):**
   GStreamer-біндинги (`gi.repository.Gst`) ставляться через `apt` (`python3-gi`). У `pyproject.toml` зафіксовано `python-preference = "only-system"`. Якщо перестворювати `.venv`, використовуйте:
   ```bash
   uv venv --system-site-packages --python /usr/bin/python3
   uv sync --extra backends --extra gpu
   ```
   Для запуску команд використовуйте `uv run --no-sync python ...`, щоб `uv` не прибирав встановлені optional extras (`backends`, `gpu`) при кожному виклику.
3. **Версії стеку (перевірене середовище):**
   - Стандарт у `CMakeLists.txt`: **C++23** (`CMAKE_CXX_STANDARD 23`), компілятор GCC 13.3+.
   - CMake `>= 3.18` (локально `3.28.3`), `scikit-build-core >= 0.8.0`.
   - Python `3.12.3`, `pybind11 3.1.0`, `numpy 2.5.5`.
   - System OpenCV (`libopencv-dev`) `4.6.0` використовується для лінкування `tracker_ops.so`, тоді як у `.venv` встановлено `opencv-python 5.1.0.95`. На межі C++/Python це безпечно, бо дані передаються як raw `uint8` NumPy-масиви, а не `cv::Mat` ABI.
4. **Шлях до Python у `CMakeLists.txt`:**
   Якщо не передати `-DPython3_EXECUTABLE=...`, CMake автоматично шукає `${CMAKE_SOURCE_DIR}/.venv/bin/python` і викликає `python -m pybind11 --cmakedir`. Переконайтеся, що `pybind11` встановлено саме в тому Python, яким ви збираєте.
5. **Критичний конфлікт `libunwind` між GStreamer та OpenVINO:**
   У `Tracker/controller.py` на початку файлу спеціально виконується preload `libgcc_s.so.1` із `RTLD_GLOBAL`, вимикається `openvino_telemetry` (щоб уникнути `fork()` у багатопотоковому процесі) і викликається `ov.Core().available_devices` **до** імпорту `gi`/GStreamer. Не переміщуйте ці блоки нижче імпортів `cv2`/`gi`.
6. **Закоментовані C++-функції у `main_bindings.cpp`:**
   `combine_and_annotate` та `render_roi_zoom` реалізовані в `cpp/bindings/main_bindings.cpp`, але закоментовані в `PYBIND11_MODULE`. Тому `Tracker.controller.render_roi_zoom()` зараз працює через Python/OpenCV fallback.
7. **Синхронізація `tracker_ops.pyi`:**
   Після додавання або зміни сигнатур у `cpp/bindings/*.cpp` оновлюйте `tracker_ops.pyi`, інакше підказки IDE та type-checker розійдуться з реальним `.so`.
