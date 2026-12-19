# VideoCV

Модульна платформа комп'ютерного зору та трекінгу для дронів/камер на базі **C++23 (`pybind11` + OpenCV)**, **Python 3.12 (`uv`)**, **GStreamer**, **Ultralytics YOLO / OpenVINO** та **MAVLink (`pymavlink`)**.

- Живий трекер стану та задач: [STATUS.md](STATUS.md)
- Деталі архітектури, ASan та підводні камені: [docs/QUICKSTART.md](docs/QUICKSTART.md)
- Бенчмарк YOLO-моделей (DET + MOT): [docs/MODEL_BENCHMARK.md](docs/MODEL_BENCHMARK.md)

---

## Модулі, що реально працюють

| Модуль | Призначення | Стан |
| --- | --- | --- |
| `cpp/` → `tracker_ops` | C++23 `pybind11`-розширення: `FrameRingBuffer`, `FramePipeline`, `render_roi_zoom`, `combine_and_annotate` | Працює, 10 тестів + micro-bench |
| `Tracker/` | `CameraTracker` (GStreamer capture → UDP H.264 + YOLO ByteTrack worker + HUD), `InteractiveTracker` (PiP ROI zoom), `PID` | Працює, 28 тестів |
| `VideoRecorder/` | `MotionRecorder` — асинхронний запис MP4 із pre-event кільцевим буфером (`FrameRingBuffer` або `deque` fallback) | Працює, 2 тести |
| `MavLinkCTRL/` | `DroneController` поверх `pymavlink` (arm/takeoff, NED velocity, waypoints, smart patrol, RTL, телеметрія) | Працює (unit-тести з моками, 5 тестів) |
| `model_benchmark/` | CLI для оцінки YOLO (`.pt`, `.onnx`, OpenVINO) на VisDrone-DET / VisDrone-MOT із CPU/RAM/GPU телеметрією та HTML/JSON звітами | Працює, 33 тести |
| `bench_tracker_ops.py` | Мікробенчмарк p50/p95/p99 latency jitter для C++ `tracker_ops` | Працює |
| `main.py`, `run_video_processing.py`, `frame_ring_buffer.py`, `video_monitor.sh` | Робочі точки входу для дрона/стрімінгу/демо буфера | Працюють (потрібна камера/відео або SITL) |

> Експериментальні скрипти `yolo_drone_video.py`, `yolo_drone_segment_track.py`, `yolo_custom_trainer.py` містять захардкоджені зовнішні URL або відсутні локальні ваги і не входять у стабільний пайплайн.

---

## Потік даних (C++ ↔ `pybind11` ↔ Python)

```text
[V4L2 / MP4 / GStreamer appsink]
        │  uint8 BGR np.ndarray (копія з Gst.Buffer до unmap)
        ▼
┌──────────────────────────────────────────────────────────────┐
│ Python: Tracker / VideoRecorder / scripts                    │
│   └─ передає np.ndarray (uint8, row-major) через .noconvert()│
└───────────────┬──────────────────────────────────────────────┘
                │  Zero-Copy View (GIL held): NumpyMat::numpyToMat()
                │  -> non-owning cv::Mat поверх buffer.ptr (mat.u == nullptr)
                ▼
┌──────────────────────────────────────────────────────────────┐
│ C++23: tracker_ops  [py::gil_scoped_release на час OpenCV/μ] │
│   ├─ FramePipeline::process()   : in-place Canny + контури   │
│   │    (require_writeable=true, 0 копій вхідного кадру)      │
│   ├─ FrameRingBuffer::push()    : 1 явна копія у слот з пулу │
│   │    поза mutex (перевірка refcount перед перезаписом)     │
│   ├─ FrameRingBuffer::get_as_batch(): shallow refcount copy  │
│   └─ render_roi_zoom / combine_and_annotate: новий cv::Mat   │
└───────────────┬──────────────────────────────────────────────┘
                │  Zero-Copy Return (GIL held): NumpyMat::matToNumpy()
                │  -> py::array_t + py::capsule (володіє cv::Mat до GC)
                ▼
         Python np.ndarray / list[np.ndarray]
```

---

## Швидкий старт (Copy-Paste)

### 1. Системні залежності та Python-середовище (`uv`)

```bash
sudo apt install build-essential cmake libopencv-dev python3-dev \
  python3-gi python3-gst-1.0 gir1.2-gstreamer-1.0 \
  gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-ugly gstreamer1.0-libav

# --system-site-packages обов'язково для apt-пакетів python3-gi / GStreamer
uv venv --system-site-packages --python /usr/bin/python3
uv sync --extra backends --extra gpu
```

> Для запуску команд використовуйте `uv run --no-sync python ...`, щоб `uv` не прибирав встановлені optional extras (`backends`, `gpu`).

### 2. Збірка та перезбірка C++-розширення (`tracker_ops`)

```bash
# Чистий Release-білд (-O3 -Wall -Wextra) + встановлення .so у .venv
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix .venv/lib/python3.12/site-packages

# Швидка перезбірка після правок у cpp/
cmake --build build -j && cmake --install build --prefix .venv/lib/python3.12/site-packages

# Перевірка імпорту та експортованого API
uv run --no-sync python -c "import tracker_ops; print(tracker_ops.__file__, dir(tracker_ops))"
```

Debug-збірка з AddressSanitizer/UBSan підтримується через `-DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON` (деталі запуску — у [docs/QUICKSTART.md](docs/QUICKSTART.md#debug--addresssanitizer--ubsan)).

### 3. Запуск тестів

```bash
# Tracker + tracker_ops + MotionRecorder + MavLinkCTRL (45 тестів)
uv run --no-sync python -m unittest discover -s Tracker/tests -v

# model_benchmark: config, runner, VisDrone-DET, VisDrone-MOT (33 тести)
uv run --no-sync python -m unittest discover -s model_benchmark/tests -v
```

### 4. Приклади та бенчмарки

```bash
# Мікробенчмарк p50/p95/p99 latency для C++ tracker_ops (без камери)
uv run --no-sync python bench_tracker_ops.py

# Демо FrameRingBuffer + FramePipeline на веб-камері (/dev/video0)
uv run --no-sync python frame_ring_buffer.py

# Стрімінг камери/відео з YOLO ByteTrack по UDP (порт 5000) + перегляд
uv run --no-sync python run_video_processing.py
./video_monitor.sh

# Бенчмарк YOLO-моделі на VisDrone-DET
uv run --no-sync python -m model_benchmark.cli run model_benchmark/config.example.json \
  --output model_benchmark_results
```

---

## Known Limitations / TODO

- **Race condition при in-place `frame_processor` у `CameraTracker`:** `on_new_sample()` зберігає `frame` у `self._latest_frame` і одразу передає той самий об'єкт у `frame_processor(frame)` без копіювання; якщо процесор змінює кадр in-place (наприклад, `FramePipeline.process`), `yolo_worker` може прочитати частково змінений кадр.
- **Невелика розбіжність C++ vs Python `render_roi_zoom`:** C++ версія використовує `cv::INTER_LINEAR`, а Python fallback — `cv2.INTER_CUBIC`; прямий виклик C++ `render_roi_zoom` приймає лише `list` (не `tuple`) і кидає `RuntimeError` на `None` у track ID.
- **`MavLinkCTRL` без глобальних таймаутів:** методи очікування (`wait_gps_fix`, `_wait_mode`, `_wait_altitude`, `_wait_location`, `smart_patrol`) не мають верхнього ліміту часу / cancellation-токена.
- **CI відсутній:** каталог `.github/workflows/` порожній — збірка `tracker_ops` та 78 unit-тестів наразі не ганяються автоматично на PR.
- **Експериментальні YOLO-скрипти в корені** (`yolo_drone_*.py`, `yolo_custom_trainer.py`) посилаються на відсутні локальні файли/зовнішні URL і потребують очищення або перенесення.
