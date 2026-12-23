# VideoCV — CV/ML Improvement & Hands-On Practice Roadmap

This backlog is grounded strictly in what exists in the repository today and is designed for **pair-programming practice** — each item focuses on a real gap in the code and a concrete CV/ML skill to sharpen.

---

## Current Pipeline & Gaps

```mermaid
flowchart LR
    Src["V4L2 / File / GStreamer appsink<br/>(Tracker/controller.py)"] -->|"BGR uint8 copy"| CB["CameraTracker.on_new_sample()"]
    CB -->|"shared _latest_frame"| Yolo["CameraTracker.yolo_worker()<br/>Ultralytics YOLO + ByteTrack"]
    CB -->|"optional frame_processor"| Proc["tracker_ops.FramePipeline<br/>(in-place Canny + contours)"]
    Yolo -->|"7-tuple tracks"| Annot["_annotate_tracks() + _render_hud()"]
    Yolo -->|"latest_tracks"| Ctrl["main.py control_loop() + PID<br/>-> MavLinkCTRL.DroneController"]
    Proc --> Annot
    Annot -->|"tobytes() -> appsrc"| Out["UDP H.264 Stream<br/>(video_monitor.sh)"]
    Src -.->|"manual call"| Rec["VideoRecorder.MotionRecorder<br/>+ tracker_ops.FrameRingBuffer"]
    Bench["model_benchmark CLI<br/>(runner.py / mot.py)"] -->|"DET + MOT eval"| Models["models/yolo26n_visdrone*<br/>(.pt / OpenVINO FP16)"]
```

### Top Weak Spots & Risks Spotted in the Code
1. **Geometry distortion before inference:** `CameraTracker._build_capture_pipeline_desc()` (`Tracker/controller.py:310-335`) defaults to `DEFAULT_FRAME_SIZE = (640, 640)` and scales via `videoscale` without `add-borders=true`, stretching 16:9 UAV/CCTV feeds into squares; `render_roi_zoom()` (`Tracker/controller.py:176`, `cpp/bindings/main_bindings.cpp:101`) also stretches arbitrary crops to square and mismatches `INTER_CUBIC` vs. `INTER_LINEAR`.
2. **Unsafe & misaligned preprocessing hook:** `on_new_sample()` (`Tracker/controller.py:657-679`) publishes `self._latest_frame = frame` *before* calling `frame_processor(frame)` — causing a data race with `yolo_worker()` for in-place processors (`FramePipeline.process`) and leaving no clean pre-inference preprocessing stage.
3. **Detection-only contract & broken segmentation path:** `yolo_worker()` (`Tracker/controller.py:582-607`) hardcodes 7-tuple boxes and drops frames when `boxes.id is None`; `model_benchmark/runner.py:631` hardcodes `task="detect"`; `yolo_drone_segment_track.py` references missing weights (`models/vis_epoch50.pt`) and an external URL.
4. **DET vs. MOT threshold & small-object collapse:** `model_benchmark_results/01-yolo26n_visdrone_openvino_model-openvino/report.json` shows strong `car` AP (`0.495`) but collapsed small-object AP (`bicycle: 0.035`, `awning-tricycle: 0.054`, `people: 0.097`) and `MOTA = 0.078` (`34,840` FPs) because `config.visdrone-mot.example.json` evaluates tracking at detection-eval `conf: 0.001`.
5. **No temporal compensation or event gating:** `on_new_sample()` overlays asynchronous, stale boxes onto newer frames without motion prediction; `main.py:29-65` resets PID and hovers on a single missed frame; `MotionRecorder.process_frame()` (`VideoRecorder/motion_recorder.py:176-186`) triggers recording on every frame instead of gating on motion/detections.
6. **Hidden copies & tail latency jitter:** Despite zero-copy `cpp/include/NumpyMat.hpp`, `on_new_sample()` + `yolo_worker()` perform up to 5 full-frame copies per frame (`copy()`, `_annotate_tracks`, `_render_hud`, `tobytes()`, `yolo_worker` copy), and `model_benchmark` shows `preprocess` p95 (`25.99 ms`) spiking 11× over p50 (`2.29 ms`) on a single probe image.

---

## Prioritized Practice Backlog

### Track 1: Classical CV & Preprocessing

#### 1. Aspect-Preserving Letterbox Capture & Consistent ROI Zoom
`P0` · Effort `S` · `Tracker/controller.py`, `cpp/bindings/main_bindings.cpp`, `Tracker/tests/test_tracker_ops.py`, `Tracker/tests/test_controller.py`
- **CV/ML concept practiced:** Image geometry, aspect-ratio distortion, letterboxing/padding (`scale`, `pad_x`, `pad_y`), and interpolation filter trade-offs (`INTER_LINEAR` vs. `INTER_CUBIC` vs. `INTER_AREA`).
- **Idea & Why it matters (UAV vs. CCTV):** Non-square 16:9 CCTV/UAV frames forced into `640x640` via `videoscale` squash pedestrians and vehicles horizontally, shifting bounding-box shapes away from training priors. Meanwhile, C++ `render_roi_zoom` stretches crops with `INTER_LINEAR` while Python fallback uses `INTER_CUBIC` and accepts `None` track IDs differently.
- **How to evaluate:** Unit test that a 16:9 synthetic circle/square remains circular after capture/zoom (aspect ratio preserved within 1 px), plus bit-level or PSNR parity check between C++ and Python `render_roi_zoom`.
- **First hint (no code):** Inspect `videoscale` properties in GStreamer (`add-borders`) and trace what happens to `(x1, y1, x2, y2)` when you map a box from letterboxed `640x640` back to the original 16:9 frame — which two scalars and two offsets do you need to store?
- **Open extension:** Expose a reusable `LetterboxTransform` helper shared by both GStreamer capture and direct ONNX/OpenVINO preprocessing (Item #10).

#### 2. Pre-Inference Preprocessing Stage with Low-Light Normalization (CLAHE / Gamma)
`P1` · Effort `M` · `Tracker/controller.py`, `cpp/bindings/bind_frame_pipeline.cpp`, `Tracker/tests/test_controller.py`
- **CV/ML concept practiced:** Color spaces (`BGR` → `LAB` / `YCrCb`), luminance-only histogram equalization (CLAHE), gamma correction, and avoiding hue/saturation shifts that hurt neural detectors.
- **Idea & Why it matters (UAV vs. CCTV):** First fix the `on_new_sample()` race by cleanly separating *pre-inference* preprocessing from *post-inference* visualization. Then add toggleable low-light enhancement: night CCTV under streetlights and high-altitude UAV shadows suffer crushed dark regions where YOLO misses pedestrians/bicycles. Running CLAHE on raw BGR distorts color; running it on the `L` (LAB) or `Y` (YCrCb) channel preserves chromaticity.
- **How to evaluate:** Measure recall/mAP delta on darkened/low-contrast VisDrone validation slices (e.g., synthetic gamma 2.2 + noise) and verify `FramePipeline` latency stays under 3 ms p95 in `bench_tracker_ops.py`.
- **First hint (no code):** Compare applying CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`) on BGR channels independently vs. only the `L` channel of `cv::COLOR_BGR2Lab` on 3 sample VisDrone frames — what happens to noise in uniform dark sky/asphalt regions if `clipLimit` is too high?
- **Open extension:** Implement luminance CLAHE as a reusable, scratch-buffer-backed stage inside C++ `FramePipeline` (zero extra allocations per frame) and benchmark C++ vs. Python p95 jitter.

#### 3. Frame-Health, Blur & CCTV Tampering / UAV Motion-Blur Gate
`P1` · Effort `M` · `cpp/bindings/bind_frame_pipeline.cpp`, `Tracker/controller.py`, `VideoRecorder/motion_recorder.py`
- **CV/ML concept practiced:** Frequency/gradient sharpness metrics (Laplacian variance, Tenengrad), temporal frame differencing / SSIM for freeze detection, and histogram entropy for lens occlusion/blackout.
- **Idea & Why it matters (UAV vs. CCTV):** CCTV cameras fail silently (frozen RTSP frame, spray-painted/covered lens, blown-out IR glare), while UAV feeds experience severe motion blur during fast yaw/wind gusts. Running YOLO on corrupted frames wastes compute and triggers false alarms or erratic MAVLink PID commands.
- **How to evaluate:** Build a synthetic fault test suite (black frame, frozen duplicate frames, Gaussian-blurred frame, overexposed frame) and verify deterministic health flags (`ok`, `blurred`, `frozen`, `occluded`) with < 1 ms overhead.
- **First hint (no code):** Compute `cv2.Laplacian(gray, cv2.CV_64F).var()` across frames of `media/drone.mp4` and on artificially blurred copies — why can Laplacian variance alone fool you on a sharp-but-blank sky or plain wall?
- **Open extension:** Use sparse optical flow (`image_processing_examples/lucas-kanade.py`) or phase correlation to separate global UAV camera shake from local object motion before triggering `MotionRecorder`.

---

### Track 2: Detection & Segmentation Mechanics

#### 4. Unified Detection & Instance-Segmentation Output Contract + Inverse Mask Mapping
`P0` · Effort `M` · `Tracker/controller.py`, `yolo_drone_segment_track.py`, `model_benchmark/runner.py`
- **CV/ML concept practiced:** Detection vs. instance-segmentation tensor outputs (boxes + class + score + optional track ID + prototype/polygon masks), mask thresholding, and inverse coordinate/mask projection from model input space back to native frame pixels.
- **Idea & Why it matters (UAV vs. CCTV):** Currently `CameraTracker.yolo_worker()` only handles tracked boxes (`results.boxes.id is not None`), silently dropping untracked detections and ignoring segmentation masks; `model_benchmark` only evaluates `task="detect"`. Supporting a clean typed `FramePrediction` contract (boxes + optional `masks` + optional `track_ids`) unlocks pluggable detect/segment models cleanly for both UAV area estimation (mask area beats loose rotated bbox area in `main.py`!) and CCTV intrusion zones.
- **How to evaluate:** Run both a detection model (`models/yolo26n_visdrone_openvino_model`) and a segmentation model (e.g., `yolo11n-seg` / `yolo26n-seg`) through the same contract, and verify mask-to-bbox IoU alignment visually on a non-square test frame (1280×720).
- **First hint (no code):** When a segmentation model outputs low-res prototype masks (e.g., `160×160` for `640×640` letterboxed input), what goes wrong if you resize the mask directly to `(H, W)` *before* cropping away the letterbox padding?
- **Open extension:** Add `task: "detect" | "segment"` support to `model_benchmark/config.py` and `extract_metrics()` (`validation_results.seg` mask mAP50/mAP50-95).

#### 5. DET vs. MOT Threshold Audit & End-to-End (NMS-Free) vs. Classic NMS Study
`P0` · Effort `S` · `model_benchmark/config.visdrone-mot.example.json`, `model_benchmark/mot.py`, `Tracker/controller.py`, `models/yolo26n_visdrone_openvino_model/metadata.yaml`
- **CV/ML concept practiced:** Precision–Recall operating points, why mAP evaluation uses `conf=0.001` while live tracking/CCTV requires calibrated operating thresholds, and how NMS-free `end2end` YOLO26 heads differ from classic IoU-NMS / Soft-NMS / class-agnostic NMS.
- **Idea & Why it matters (UAV vs. CCTV):** In `report.json`, VisDrone-MOT ran with `conf=0.001` (`MOTA = 0.078`, `34,840` false positives!). Meanwhile `metadata.yaml` shows `end2end: true, nms: false`, yet `Tracker/controller.py` and `model_benchmark` still tune `iou=0.5/0.7` as if standard NMS applies. Understanding when `iou` actually does anything — and sweeping `conf` (0.15–0.5) for MOT — will dramatically sharpen intuition for both crowded UAV streets and low-FP CCTV alerts.
- **How to evaluate:** Sweep `conf` (`0.05, 0.15, 0.25, 0.35, 0.45`) on `datasets/VisDrone-MOT` via `model_benchmark` and plot `MOTA`, `IDF1`, `FP`, `FN`, and `ID switches` vs. `conf`.
- **First hint (no code):** Before changing any code, inspect `model_benchmark/config.py` and `model_benchmark/runner.py` — why does using a single `conf` field for *both* `model.val()` (mAP) and `evaluate_mot_sequences()` (ByteTrack) create a structural conflict?
- **Open extension:** Implement standalone NumPy/OpenCV standard NMS, class-agnostic NMS, and Soft-NMS on raw detector outputs and compare crowded VisDrone pedestrian recall vs. duplicate-box FP rate.

#### 6. High-Resolution Tiled Inference (SAHI-Style) for Small UAV Objects
`P1` · Effort `L` · `Tracker/controller.py`, `model_benchmark/runner.py`
- **CV/ML concept practiced:** Receptive field vs. pixel resolution limits for tiny objects (< 16×16 px), overlapping sliding-window tiling, tile-to-global coordinate mapping, and cross-tile box merging (NMS / NMM / WBF).
- **Idea & Why it matters (UAV vs. CCTV):** On VisDrone-DET at `imgsz=640`, `yolo26n` gets `0.495` AP on `car` but only `0.035` on `bicycle` and `0.097` on `people` because high-altitude 1080p/4K UAV targets shrink to a few pixels. Wide-angle perimeter CCTV faces the exact same far-field shrinkage. Tiling trades latency for dramatic small-object recall — a core real-world CV trade-off.
- **How to evaluate:** Evaluate 2×2 overlapping tiles (e.g., 20% overlap) + full-frame pass on a VisDrone-val subset and measure small-class AP (`pedestrian`, `bicycle`, `people`) vs. end-to-end latency multiplier.
- **First hint (no code):** When a truck straddles the seam between two overlapping tiles, standard IoU-NMS often keeps both half-boxes — why does IoU fail there, and how does IOS (Intersection over Smaller area) or Weighted Boxes Fusion fix it?
- **Open extension:** Selective/adaptive tiling: run full-frame fast pass first, and only tile high-density or far-field horizon strips (or CCTV ROI zones) to stay within real-time frame budget.

---

### Track 3: Evaluation, Failure Modes & Temporal Logic

#### 7. Golden-Frame Visual & Numerical Regression Harness
`P0` · Effort `S` · `Tracker/tests/`, `model_benchmark/`
- **CV/ML concept practiced:** Deterministic CV testing, IoU/pixel-diff tolerances, catching silent preprocessing regressions (channel swaps, off-by-one strides, coordinate drift) before they reach deployment.
- **Idea & Why it matters (UAV vs. CCTV):** Today's 78 unit tests mostly mock YOLO (`test_controller.py`) or draw synthetic white squares (`test_tracker_ops.py`). A silent BGR↔RGB swap or letterbox shift would pass all 78 tests while tanking real mAP. A tiny set of 5–10 real VisDrone/drone frames with locked expected boxes/scores/visual overlays catches regressions immediately.
- **How to evaluate:** Automated test that runs real preprocessing + inference on fixed golden frames, asserts box IoU >= 0.95 and score delta <= 0.02 against baseline JSON, and saves side-by-side `combine_and_annotate` diffs on failure.
- **First hint (no code):** Intentionally swap BGR→RGB once on a single VisDrone image with `yolo26n_visdrone_openvino_model` and inspect the output boxes & confidences — how big is the drop, and would your current unit tests catch it?
- **Open extension:** Slice golden metrics by object pixel area (COCO-style small < 32², medium 32²–96², large > 96²) so improvements on tiny UAV objects aren't masked by large cars.

#### 8. Failure-Mode Slicing, Domain-Shift Stress Tests & CCTV False-Alarm Metrics
`P1` · Effort `M` · `model_benchmark/runner.py`, `model_benchmark/config.py`, `VideoRecorder/motion_recorder.py`
- **CV/ML concept practiced:** Domain shift (day→night, clear→fog/rain, UAV→CCTV viewpoint), calibration & operating-point selection (precision at fixed recall, false alarms per hour / per 1,000 frames), and hard-negative mining.
- **Idea & Why it matters (UAV vs. CCTV):** mAP50-95 is great for ranking UAV detectors offline, but a CCTV operator cares about *false alarms per hour* (wind-blown trees, headlights, shadows) and *miss rate on true intrusions*. Currently `model_benchmark` reports only VisDrone mAP/MOTA and has no per-corruption stress suite or negative-only (empty scene) FP rate.
- **How to evaluate:** Add a reproducible perturbation benchmark (low-light, motion blur, JPEG/H.264 compression artifacts, synthetic fog) plus a negative-frame FP-rate check, and log degradation curves per class in `report.json`.
- **First hint (no code):** Take 50 VisDrone-val images and measure mAP drop under increasing H.264-like JPEG compression (`quality=30`) vs. gamma darkening (`gamma=2.5`) — which failure mode hurts `yolo26n` more, and which classes fail first?
- **Open extension:** Revisit `yolo_custom_trainer.py`'s `WeightedDetectionLoss` to test whether class-reweighting or targeted augmentation actually improves the weakest classes (`bicycle`, `people`) without hurting `car` precision.

#### 9. Temporal Smoothing, Async Box Extrapolation & Motion-Gated Recording
`P1` · Effort `M` · `Tracker/controller.py`, `main.py`, `VideoRecorder/motion_recorder.py`
- **CV/ML concept practiced:** State estimation (constant-velocity Kalman filter / exponential smoothing), track lifecycle hysteresis (confirm after *N* hits, coast for *M* misses), and separating camera egomotion from foreground motion.
- **Idea & Why it matters (UAV vs. CCTV):** Three live temporal bugs exist right now:
  1. `on_new_sample()` (~30 FPS) draws boxes from `yolo_worker()` (~21 FPS CPU) with no temporal alignment or velocity extrapolation, causing visible box lag on moving UAV targets.
  2. `main.py:29-65` picks the *first* `'truck'` every tick and immediately calls `pid.reset()` + `drone.hover()` on a single missed frame.
  3. `MotionRecorder.process_frame()` starts recording on *every* frame instead of gating on real motion/confirmed tracks with pre-roll + cooldown hysteresis.
- **How to evaluate:** Feed a recorded video (`media/drone.mp4` or VisDrone-MOT sequence) through a scripted harness and measure: (a) box-to-frame temporal lag, (b) number of spurious PID resets/target jumps per minute, and (c) CCTV recording trigger precision on idle vs. active segments.
- **First hint (no code):** Tag each `_latest_frame` with a monotonic timestamp alongside `_frame_seq` (`Tracker/controller.py:265`) and log `now - inferred_frame_ts` inside `on_new_sample()` — how many milliseconds stale are the boxes you're currently drawing and steering with?
- **Open extension:** Compare Ultralytics `bytetrack.yaml` vs. `botsort.yaml` (with GMC — Global Motion Compensation) on `datasets/VisDrone-MOT` in `model_benchmark` to see how camera motion compensation impacts `ID switches` and `IDF1`.

---

### Track 4: Inference & Systems Trade-offs

#### 10. Pluggable Direct Inference Backend (ONNX Runtime / OpenVINO) with Explicit Pre/Post-Processing
`P1` · Effort `L` · `Tracker/controller.py`, `model_benchmark/runner.py`, `pyproject.toml`
- **CV/ML concept practiced:** End-to-end model I/O contracts without framework magic — manual BGR→RGB, letterbox, `HWC`→`CHW`, `float32/float16` normalization, raw output tensor decoding (`[1, 300, 6]` for end2end YOLO26 vs. `[1, 4+nc, N]` for classic YOLO), and backend execution providers.
- **Idea & Why it matters (UAV vs. CCTV):** Ultralytics `YOLO()` hides preprocessing, tensor layout, and postprocessing, and adds Python overhead (`preprocess` p95 hit `25.99 ms` in `report.json`!). Implementing a clean `DetectorBackend` protocol with an Ultralytics adapter *plus* a direct OpenVINO or ONNX Runtime backend lets you swap detection/segmentation models cleanly and truly understand every tensor op.
- **How to evaluate:** Numerical parity test against Ultralytics on 10 VisDrone images (max box error < 1 px, max confidence diff < 1e-3) + p50/p95 preprocess & total latency comparison in `model_benchmark`.
- **First hint (no code):** Inspect the input and output tensor shapes and dtypes of `models/yolo26n_visdrone_openvino_model/best.xml` using `openvino.Core().read_model(...)` — notice how `end2end: true` changes the output tensor layout compared to YOLOv8!
- **Open extension:** Support dynamic input shapes or batched multi-camera CCTV streams (`batch=4`) on the direct backend and measure throughput vs. per-stream latency.

#### 11. Resolution (`imgsz`) & Quantization (FP32 vs. FP16 vs. INT8 PTQ) Pareto Study
`P1` · Effort `M` · `model_benchmark/config.py`, `model_benchmark/runner.py`, `yolo_drone_segment_track.py`
- **CV/ML concept practiced:** Speed–accuracy Pareto frontiers, resolution scaling for small objects (`480` vs. `640` vs. `960` vs. `1280`), Post-Training Quantization (PTQ) calibration set design vs. Quantization-Aware Training (QAT) intuition, and per-layer quantization sensitivity.
- **Idea & Why it matters (UAV vs. CCTV):** Your benchmark machine (`i7-1165G7` CPU, AVX-512 VNNI) currently runs OpenVINO FP16 at `46.1 ms` p50 / `90.0 ms` p95 (~21 FPS) — too slow for 30 FPS real-time tracking — while `model_benchmark/config.py:114` doesn't even support `quantize=8` (INT8)! Meanwhile, raising `imgsz` to `960` with INT8 PTQ might beat `640` FP16 on *both* small-object mAP and latency.
- **How to evaluate:** Multi-run `model_benchmark` Pareto report comparing `.pt` FP32, OpenVINO FP16, and OpenVINO INT8 PTQ across `imgsz ∈ {480, 640, 960}` on VisDrone-val, tracking `mAP50-95`, small-class AP, p95 latency, and peak RAM.
- **First hint (no code):** Export `models/yolo26n_visdrone.pt` to OpenVINO INT8 using a small subset of VisDrone vs. COCO8 as the calibration dataset — why does calibrating on COCO8 degrade UAV VisDrone accuracy even when weights are identical?
- **Open extension:** Test hybrid/mixed precision (keeping detection head / box regression layers in FP16 while quantizing backbone convolutions to INT8) using OpenVINO NNCF and measure box-localization (`mAP75` / `mAP50-95`) recovery.

#### 12. End-to-End Copy Audit & p50/p95/p99 Latency Jitter Profiling
`P2` · Effort `M` · `Tracker/controller.py`, `bench_tracker_ops.py`, `cpp/src/FrameRingBuffer.cpp`, `model_benchmark/runner.py`
- **CV/ML concept practiced:** Real-time video systems profiling, memory bandwidth & page-fault effects, p95/p99 tail latency (vs. misleading mean FPS), CPU thread contention (OpenCV vs. OpenVINO vs. GStreamer `x264enc`), and zero-copy buffer ownership.
- **Idea & Why it matters (UAV vs. CCTV):** `cpp/` carefully avoids copies via `NumpyMat` and a 2-slot pool, yet `CameraTracker.on_new_sample()` copies the frame 3–4 times per tick (`copy()`, `_annotate_tracks`, `_render_hud`, `tobytes()`), `FrameRingBuffer::clear()` retains stale buffers in RAM, and `model_benchmark/runner.py` only times 1 image and stops at p95 (no p99) while CPU hit 93°C (`report.json`). Tail latency spikes directly destabilize UAV PID loops and cause CCTV frame drops.
- **How to evaluate:** Add stage-level `perf_counter_ns` timing (ingest, preprocess, infer, annotate, encode-push) + p99 reporting to `bench_tracker_ops.py` and `model_benchmark/runner.py`, and measure before/after copy reduction and OpenVINO thread pinning (`INFERENCE_NUM_THREADS`).
- **First hint (no code):** Count every `.copy()` and `.tobytes()` in `Tracker/controller.py:640-695` on a 1080p BGR frame (~6 MB per frame) — at 30 FPS, how many MB/s of memory bandwidth are those copies burning before YOLO even runs?
- **Open extension:** Explore C++ `FrameRingBuffer` with pre-allocated contiguous slab memory or move HUD/track overlay rendering into `tracker_ops` so `on_new_sample()` mutates one owned output buffer in-place.

---

## Suggested Starting Order

1. **Item #5 — DET vs. MOT Threshold Audit & End-to-End (NMS-Free) Check (`P0 · S`):** *Fastest high-signal win.* You already have `datasets/VisDrone-MOT` and `model_benchmark` working — separating DET `conf=0.001` from MOT `conf` and inspecting YOLO26's `end2end` behavior will immediately turn a puzzling `MOTA = 0.078` into real CV/ML intuition in one session.
2. **Item #1 — Aspect-Preserving Letterbox Capture & ROI Zoom (`P0 · S`):** *Core CV geometry intuition + fixes real bugs.* Hands-on practice with letterboxing, inverse coordinates, interpolation differences, and C++/Python parity with tight unit tests.
3. **Item #4 — Unified Detection & Segmentation Output Contract (`P0 · M`):** *Highest architectural leverage.* Once your output contract cleanly supports both boxes and masks (with inverse coordinate mapping), every later experiment — SAHI tiling (#6), direct ONNX/OpenVINO backend (#10), golden-frame tests (#7), and UAV/CCTV temporal logic (#9) — plugs in cleanly.

---

## Open Questions

Before we start on Item #1 (or whichever item you pick first), please clarify:
1. **Target deployment hardware:** Are we optimizing primarily for your Intel CPU laptop (`i7-1165G7` + OpenVINO CPU/iGPU), an NVIDIA Jetson / discrete GPU, or a Raspberry Pi / companion computer on a drone?
2. **Sample streams & datasets:** Do you have representative CCTV footage (day/night, fixed camera, RTSP/MP4) and additional UAV clips beyond `media/drone.mp4` and VisDrone?
3. **Segmentation model & classes:** Which segmentation model(s) and target classes do you want to practice with (e.g., COCO-pretrained `yolo26n-seg.pt` / `yolo11n-seg.pt`, or custom UAV/CCTV classes)?
4. **Target latency & accuracy SLA:** What real-time budget matters most for your use case (e.g., >= 30 FPS @ 640p for UAV PID tracking vs. 5–15 FPS @ 1080p with low false alarms for multi-stream CCTV)?
5. **Learning balance:** Do you want to lean heavier into *ML modeling & evaluation* (thresholds, tiling, quantization, backends) or *CV + C++23 systems* (preprocessing, geometry, zero-copy, tail latency) first?
