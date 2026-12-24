"""GStreamer capture/streaming pipeline with asynchronous YOLO ByteTrack inference."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .overlay import InteractiveTracker, Track, annotate_tracks, render_hud, render_roi_zoom
from .pid import PID

# Runtime MUST be imported before any other GStreamer consumers so OpenVINO
# initializes with libgcc_s unwinding prior to GStreamer loading libunwind.
from .runtime import GLib, Gst

logger = logging.getLogger(__name__)

DEFAULT_FRAME_SIZE: tuple[int, int] = (1920, 1080)
DEFAULT_FPS: int = 30
DEFAULT_IMGSZ: int = 480
DEFAULT_MODEL_PATH: str = "models/yolo26n_visdrone_openvino_model"
DEFAULT_VIDEO_PATH: str = "media/drone.mp4"
FALLBACK_VIDEO_PATH: str = "image_processing_examples/files/drone-video.mp4"


class CameraTracker:
    """GStreamer video capture & UDP H.264 streamer with background YOLO tracking.

    Threading & buffer ownership invariants:
    - ``on_new_sample()`` runs on GStreamer's streaming thread, copies raw bytes
      before ``Gst.Buffer.unmap()``, publishes an immutable snapshot to
      ``_latest_frame`` under ``frame_lock``, and renders overlays onto an
      isolated ``stream_frame`` so in-place ``frame_processor`` callbacks cannot
      race with ``yolo_worker()``.
    - ``yolo_worker()`` copies ``_latest_frame`` under ``frame_lock`` only when
      ``_frame_seq`` advances, then runs inference lock-free and publishes results
      under ``tracks_lock``.
    """

    def __init__(
        self,
        host: str,
        port: int = 5000,
        device: str | None = None,  # /dev/video0
        frame_size: tuple[int, int] = DEFAULT_FRAME_SIZE,
        fps: int = DEFAULT_FPS,
        model: Any = None,
        tracker_config: str = "bytetrack.yaml",
        conf: float = 0.1,
        iou: float = 0.5,
        imgsz: int = DEFAULT_IMGSZ,
        infer_device: str = "CPU",
        frame_processor: Callable[[np.ndarray], np.ndarray | None] | None = None,
        show_hud: bool = False,
        verbose: bool = False,
    ) -> None:
        """Configure capture/send GStreamer pipelines and YOLO tracking parameters."""
        self.host = host
        self.port = port
        self.device = device
        self.frame_size = frame_size
        self.fps = fps
        self.tracker_config = tracker_config
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.infer_device = infer_device
        self.frame_processor = frame_processor
        self.show_hud = show_hud
        self.verbose = verbose

        # Accept either a pre-loaded YOLO/mock instance or a model path string.
        self._model_instance = model if not isinstance(model, str) and model is not None else None
        self._model_path = model if isinstance(model, str) else DEFAULT_MODEL_PATH

        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._latest_tracks: list[Track] = []
        self._telemetry: dict[str, float | int | None] = {}
        self.running: bool = False

        # Runtime pipeline statistics guarded by _stats_lock.
        self._stats_lock = threading.Lock()
        self._frames_ingested: int = 0
        self._frames_inferred: int = 0
        self._ingest_fps: float = 0.0
        self._infer_fps: float = 0.0
        self._last_ingest_ts: float | None = None
        self._last_infer_ts: float | None = None

        # Fine-grained locks keep GStreamer ingest decoupled from YOLO latency.
        self.telemetry_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.tracks_lock = threading.Lock()

        self.capture_pipeline_desc = self._build_capture_pipeline_desc(self.device, self.frame_size)
        self.send_pipeline_desc = self._build_send_pipeline_desc(
            self.host, self.port, self.frame_size, self.fps
        )

        self.capture_pipeline: Gst.Element = Gst.parse_launch(self.capture_pipeline_desc)
        self.send_pipeline: Gst.Element = Gst.parse_launch(self.send_pipeline_desc)
        self.sink: Gst.Element | None = None
        self.src: Gst.Element | None = None
        self._new_sample_handler_id: int | None = None

    @staticmethod
    def _build_capture_pipeline_desc(device: str | None, frame_size: tuple[int, int]) -> str:
        """Build a GStreamer capture pipeline string for V4L2, video files, or custom pipelines."""
        width, height = frame_size

        if not device or (device == "/dev/video0" and not os.path.exists("/dev/video0")):
            if os.path.exists(DEFAULT_VIDEO_PATH):
                device = DEFAULT_VIDEO_PATH
            elif os.path.exists(FALLBACK_VIDEO_PATH):
                device = FALLBACK_VIDEO_PATH
            else:
                device = "/dev/video0"

        if "!" in device:
            return device

        if device.startswith("/dev/video"):
            return (
                f"v4l2src device={device} "
                f"! videoconvert "
                f"! videoscale add-borders=true "
                f"! video/x-raw,format=BGR,width={width},height={height},pixel-aspect-ratio=1/1 "
                f"! appsink name=sink emit-signals=true sync=false max-buffers=1 drop=true"
            )

        location = device
        if not os.path.exists(location):
            if os.path.exists(DEFAULT_VIDEO_PATH):
                location = DEFAULT_VIDEO_PATH
            elif os.path.exists(FALLBACK_VIDEO_PATH):
                location = FALLBACK_VIDEO_PATH

        return (
            f'filesrc location="{location}" '
            f"! decodebin "
            f"! videoconvert "
            f"! videoscale add-borders=true "
            f"! video/x-raw,format=BGR,width={width},height={height},pixel-aspect-ratio=1/1 "
            f"! appsink name=sink emit-signals=true sync=true max-buffers=1 drop=true"
        )

    @staticmethod
    def _build_send_pipeline_desc(
        host: str, port: int, frame_size: tuple[int, int], fps: int
    ) -> str:
        """Build a low-latency RTP/H.264 UDP transmit pipeline."""
        width, height = frame_size
        return (
            f"appsrc name=src format=time is-live=true max-bytes=0 block=false "
            f"caps=video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1 "
            f"! videoconvert "
            f"! video/x-raw,format=I420 "
            f"! x264enc tune=zerolatency speed-preset=veryfast bitrate=8000 "
            f"key-int-max={fps} vbv-buf-capacity=300 "
            f"! video/x-h264,profile=main "
            f"! rtph264pay config-interval=1 pt=96 mtu=1400 "
            f"! udpsink host={host} port={port} sync=false"
        )

    def get_model(self) -> Any:
        """Lazily load and cache the Ultralytics YOLO model instance."""
        if self._model_instance is None:
            from ultralytics import YOLO

            logger.info("Loading YOLO model from: %s", self._model_path)
            self._model_instance = YOLO(self._model_path)
        return self._model_instance

    @property
    def latest_tracks(self) -> list[Track]:
        """Return a thread-safe shallow copy of the most recent track list."""
        with self.tracks_lock:
            return list(self._latest_tracks)

    @latest_tracks.setter
    def latest_tracks(self, tracks: Sequence[Track]) -> None:
        with self.tracks_lock:
            self._latest_tracks = list(tracks)

    @property
    def latest_frame(self) -> np.ndarray | None:
        """Return an isolated copy of the most recently ingested BGR frame."""
        with self.frame_lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    @latest_frame.setter
    def latest_frame(self, frame: np.ndarray | None) -> None:
        with self.frame_lock:
            self._latest_frame = frame.copy() if frame is not None else None
            if frame is not None:
                self._frame_seq += 1

    @property
    def telemetry(self) -> dict[str, float | int | None]:
        """Return a thread-safe copy of the latest drone telemetry dictionary."""
        with self.telemetry_lock:
            return dict(self._telemetry)

    @telemetry.setter
    def telemetry(self, data: Mapping[str, float | int | None]) -> None:
        with self.telemetry_lock:
            self._telemetry = dict(data)

    def update_telemetry(self, telemetry: Mapping[str, float | int | None]) -> None:
        """Replace cached drone telemetry with an isolated copy."""
        with self.telemetry_lock:
            self._telemetry = dict(telemetry)

    def get_telemetry_snapshot(self) -> dict[str, float | int | None]:
        """Return an isolated snapshot of current telemetry for HUD/logging."""
        with self.telemetry_lock:
            return self._telemetry.copy()

    def get_stats(self) -> dict[str, float | int]:
        """Return a thread-safe snapshot of ingest/inference counts, EMA FPS, and active tracks."""
        with self._stats_lock:
            stats: dict[str, float | int] = {
                "frames_ingested": self._frames_ingested,
                "frames_inferred": self._frames_inferred,
                "ingest_fps": round(self._ingest_fps, 2),
                "infer_fps": round(self._infer_fps, 2),
            }
        with self.tracks_lock:
            stats["active_tracks"] = len(self._latest_tracks)
        return stats

    @staticmethod
    def _render_hud(
        frame: np.ndarray,
        stats: Mapping[str, float | int],
        telemetry: Mapping[str, float | int | None],
    ) -> np.ndarray:
        """Render the translucent top HUD bar (delegates to ``Tracker.overlay.render_hud``)."""
        return render_hud(frame, stats, telemetry)

    @staticmethod
    def _annotate_tracks(frame: np.ndarray, tracks: Sequence[Track]) -> np.ndarray:
        """Draw track overlays (delegates to ``Tracker.overlay.annotate_tracks``)."""
        return annotate_tracks(frame, tracks)

    @staticmethod
    def _update_ema_fps(current_fps: float, last_ts: float | None, now: float) -> float:
        """Compute exponentially smoothed FPS (alpha=0.2) from monotonic timestamps."""
        if last_ts is None:
            return current_fps
        dt = now - last_ts
        if dt <= 0:
            return current_fps
        inst_fps = 1.0 / dt
        return inst_fps if current_fps == 0.0 else 0.8 * current_fps + 0.2 * inst_fps

    @staticmethod
    def _extract_tracks(results: Any) -> list[Track]:
        """Convert Ultralytics tracking output into canonical ``Track`` tuples."""
        tracks: list[Track] = []
        if results.boxes is None or results.boxes.id is None:
            return tracks

        names = results.names
        for box, track_id in zip(results.boxes, results.boxes.id, strict=False):
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_idx = int(box.cls[0])
            if isinstance(names, dict):
                cls = names.get(cls_idx, str(cls_idx))
            elif isinstance(names, (list, tuple)) and 0 <= cls_idx < len(names):
                cls = names[cls_idx]
            else:
                cls = str(cls_idx)
            tracks.append((x1, y1, x2, y2, cls, conf, int(track_id)))
        return tracks

    def start(self) -> CameraTracker:
        """Connect the appsink callback and transition both GStreamer pipelines to PLAYING."""
        self.running = True
        self.sink = self.capture_pipeline.get_by_name("sink")
        self.src = self.send_pipeline.get_by_name("src")

        if self.sink is not None and self._new_sample_handler_id is None:
            self._new_sample_handler_id = self.sink.connect("new-sample", self.on_new_sample)

        self.capture_pipeline.set_state(Gst.State.PLAYING)
        self.send_pipeline.set_state(Gst.State.PLAYING)
        return self

    def stop(self) -> None:
        """Disconnect callbacks and transition both GStreamer pipelines to NULL."""
        self.running = False
        if self.sink is not None and self._new_sample_handler_id is not None:
            self.sink.disconnect(self._new_sample_handler_id)
            self._new_sample_handler_id = None
        if getattr(self, "capture_pipeline", None) is not None:
            self.capture_pipeline.set_state(Gst.State.NULL)
        if getattr(self, "send_pipeline", None) is not None:
            self.send_pipeline.set_state(Gst.State.NULL)

    def __enter__(self) -> CameraTracker:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def yolo_worker(self) -> None:
        """Background thread executing YOLO ByteTrack inference on the latest frame."""
        logger.info("YOLO worker thread started")
        try:
            model = self.get_model()
        except Exception as exc:
            logger.exception("Failed to initialize YOLO model: %s", exc)
            return

        last_processed_seq = -1
        while self.running:
            frame_to_process: np.ndarray | None = None
            with self.frame_lock:
                if self._latest_frame is not None and self._frame_seq != last_processed_seq:
                    # Copy under lock so inference runs lock-free without stalling ingest.
                    frame_to_process = self._latest_frame.copy()
                    last_processed_seq = self._frame_seq

            if frame_to_process is None:
                time.sleep(0.005)
                continue

            try:
                results = model.track(
                    frame_to_process,
                    persist=True,
                    verbose=self.verbose,
                    tracker=self.tracker_config,
                    conf=self.conf,
                    iou=self.iou,
                    imgsz=self.imgsz,
                    device=self.infer_device,
                )[0]
                tracks = self._extract_tracks(results)

                with self.tracks_lock:
                    self._latest_tracks = tracks

                now = time.monotonic()
                with self._stats_lock:
                    self._frames_inferred += 1
                    self._infer_fps = self._update_ema_fps(
                        self._infer_fps, self._last_infer_ts, now
                    )
                    self._last_infer_ts = now
            except Exception as err:
                logger.error("Error during YOLO tracking: %s", err)

            time.sleep(0.001)

        logger.info("YOLO worker thread finished")

    def _pull_bgr_frame(self, sample: Gst.Sample) -> tuple[np.ndarray | None, Gst.Buffer]:
        """Extract a tightly owned ``(H, W, 3)`` BGR ``uint8`` array from a GStreamer sample."""
        buf: Gst.Buffer = sample.get_buffer()
        structure = sample.get_caps().get_structure(0)
        width: int = structure.get_value("width")
        height: int = structure.get_value("height")
        expected_size = width * height * 3

        success, map_info = buf.map(Gst.MapFlags.READ)
        if not success:
            logger.error("Failed to map GStreamer input buffer")
            return None, buf

        try:
            if map_info.size < expected_size:
                logger.error(
                    "Invalid input buffer: got %d bytes, expected at least %d for %dx%d BGR",
                    map_info.size,
                    expected_size,
                    width,
                    height,
                )
                return None, buf
            # Copy before unmap(): GStreamer reclaims map_info.data immediately on unmap().
            raw = np.frombuffer(map_info.data[:expected_size], dtype=np.uint8)
            return raw.reshape((height, width, 3)).copy(), buf
        finally:
            buf.unmap(map_info)

    def _push_stream_frame(self, stream_frame: np.ndarray, src_buf: Gst.Buffer) -> Gst.FlowReturn:
        """Wrap ``stream_frame`` as a contiguous GStreamer buffer and push to ``appsrc``."""
        if self.src is None:
            return Gst.FlowReturn.OK

        if not stream_frame.flags["C_CONTIGUOUS"]:
            stream_frame = np.ascontiguousarray(stream_frame)
        out_buf = Gst.Buffer.new_wrapped(stream_frame.tobytes())
        out_buf.pts = src_buf.pts
        out_buf.dts = src_buf.dts
        out_buf.duration = src_buf.duration
        flow_return = self.src.emit("push-buffer", out_buf)
        if flow_return != Gst.FlowReturn.OK:
            logger.warning(
                "Output appsrc push failed: %s", getattr(flow_return, "value_nick", flow_return)
            )
        return flow_return

    def on_new_sample(self, sink: Gst.Element) -> Gst.FlowReturn:
        """GStreamer appsink callback: ingest frame, apply optional processor/overlays, push UDP."""
        sample: Gst.Sample | None = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK

        frame, buf = self._pull_bgr_frame(sample)
        if frame is None:
            return Gst.FlowReturn.ERROR

        with self.frame_lock:
            self._latest_frame = frame
            self._frame_seq += 1

        now = time.monotonic()
        with self._stats_lock:
            self._frames_ingested += 1
            self._ingest_fps = self._update_ema_fps(self._ingest_fps, self._last_ingest_ts, now)
            self._last_ingest_ts = now

        # Isolate stream_frame from self._latest_frame before calling frame_processor so
        # in-place processors (e.g. C++ FramePipeline.process) never race with yolo_worker.
        stream_frame = frame
        owns_stream_buffer = False
        if self.frame_processor is not None:
            work_frame = frame.copy()
            try:
                processed = self.frame_processor(work_frame)
                stream_frame = work_frame if processed is None else processed
                owns_stream_buffer = stream_frame is work_frame
            except Exception as exc:
                logger.error("frame_processor failed: %s", exc)
                stream_frame = frame

        tracks = self.latest_tracks
        if tracks:
            stream_frame = annotate_tracks(stream_frame, tracks, in_place=owns_stream_buffer)
            owns_stream_buffer = True

        if self.show_hud:
            stream_frame = render_hud(
                stream_frame,
                self.get_stats(),
                self.get_telemetry_snapshot(),
                in_place=owns_stream_buffer,
            )

        return self._push_stream_frame(stream_frame, buf)


__all__ = [
    "CameraTracker",
    "DEFAULT_FPS",
    "DEFAULT_FRAME_SIZE",
    "DEFAULT_IMGSZ",
    "DEFAULT_MODEL_PATH",
    "FALLBACK_VIDEO_PATH",
    "GLib",
    "Gst",
    "InteractiveTracker",
    "PID",
    "Track",
    "render_roi_zoom",
]


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    with CameraTracker(host="127.0.0.1", port=5000) as tracker:
        yolo_thread = threading.Thread(target=tracker.yolo_worker, daemon=True)
        yolo_thread.start()

        loop = GLib.MainLoop()
        try:
            loop.run()
        except KeyboardInterrupt:
            print("Stopping stream...")
            tracker.stop()
            loop.quit()
