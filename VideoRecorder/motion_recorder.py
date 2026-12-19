from __future__ import annotations

from collections import deque
import logging
import os
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np

try:
    import tracker_ops
except ImportError:
    tracker_ops = None

logger = logging.getLogger(__name__)


class MotionRecorder:
    """Asynchronous motion event video recorder with optional pre-event ring buffer."""

    def __init__(
        self,
        fps: float = 30.0,
        duration: int = 5,
        output_dir: str = "video_artifacts",
        pre_event_seconds: float = 0.0,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        if duration <= 0:
            raise ValueError("duration must be greater than zero")
        if pre_event_seconds < 0:
            raise ValueError("pre_event_seconds must be non-negative")

        self.fps = float(fps)
        self.recording_duration = duration
        self.output_dir = output_dir
        self.pre_event_seconds = float(pre_event_seconds)
        self.frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
        self.is_recording = False
        self.last_recording_path: str | None = None

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        pre_capacity = max(0, int(round(self.fps * self.pre_event_seconds)))
        self._pre_buffer: Any = None
        if pre_capacity > 0:
            if tracker_ops is not None and hasattr(tracker_ops, "FrameRingBuffer"):
                self._pre_buffer = tracker_ops.FrameRingBuffer(capacity=pre_capacity)
            else:
                self._pre_buffer = deque(maxlen=pre_capacity)

    def _get_pre_event_frames(self) -> list[np.ndarray]:
        if self._pre_buffer is None:
            return []
        if hasattr(self._pre_buffer, "get_as_batch"):
            frames = list(self._pre_buffer.get_as_batch())
            self._pre_buffer.clear()
            return frames
        frames = list(self._pre_buffer)
        self._pre_buffer.clear()
        return frames

    def _push_pre_event_frame(self, frame: np.ndarray) -> None:
        if self._pre_buffer is None:
            return
        if hasattr(self._pre_buffer, "push"):
            self._pre_buffer.push(frame)
        else:
            self._pre_buffer.append(frame.copy())

    def _record_worker(self, pre_frames: list[np.ndarray]) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        filename = os.path.join(self.output_dir, f"motion_{int(time.time() * 1000)}.mp4")
        fourcc: int = cv2.VideoWriter_fourcc(*"mp4v")

        first_frame: np.ndarray | None = None
        remaining_pre: list[np.ndarray] = []
        if pre_frames:
            first_frame = pre_frames[0]
            remaining_pre = pre_frames[1:]
        else:
            deadline = time.monotonic() + self.recording_duration
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                try:
                    first_frame = self.frame_queue.get(timeout=0.1)
                    break
                except queue.Empty:
                    continue

        if first_frame is None:
            with self._lock:
                self.is_recording = False
            logger.warning("Motion recording stopped before receiving any frames.")
            return

        h, w = first_frame.shape[:2]
        out = cv2.VideoWriter(filename, fourcc, self.fps, (w, h))
        if not out.isOpened():
            with self._lock:
                self.is_recording = False
            logger.error("Failed to open VideoWriter for %s", filename)
            return

        try:
            out.write(first_frame)
            for pre_frame in remaining_pre:
                if pre_frame.shape[:2] == (h, w):
                    out.write(pre_frame)

            frame_interval = 1.0 / self.fps
            start_time = time.monotonic()

            while not self._stop_event.is_set() and (time.monotonic() - start_time < self.recording_duration):
                frame_start = time.monotonic()
                try:
                    frame = self.frame_queue.get(timeout=min(0.1, frame_interval))
                    if frame.shape[:2] == (h, w):
                        out.write(frame)
                except queue.Empty:
                    continue

                elapsed = time.monotonic() - frame_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            out.release()
            with self._lock:
                self.last_recording_path = filename
                self.is_recording = False
            logger.info("Finished recording %s", filename)

    def start_recording(self) -> None:
        with self._lock:
            if self.is_recording:
                return
            self.is_recording = True
            self._stop_event.clear()

            while True:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    break

            # Snapshot and clear pre-event frames before starting the worker so history precedes live frames.
            pre_frames = self._get_pre_event_frames()
            self._worker_thread = threading.Thread(
                target=self._record_worker,
                args=(pre_frames,),
                daemon=True,
            )
            self._worker_thread.start()
            logger.info("Started recording motion event (%d pre-event frames).", len(pre_frames))

    def stop(self, timeout: float = 2.0) -> None:
        """Stop an active recording cleanly and wait for the writer thread to flush."""
        self._stop_event.set()
        worker = self._worker_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
        with self._lock:
            self.is_recording = False

    def buffer_frame(self, frame: np.ndarray) -> None:
        """Feed a frame into the pre-event ring buffer without triggering a recording."""
        if not self.is_recording:
            self._push_pre_event_frame(frame)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_recording:
            self.start_recording()
        if self.is_recording:
            try:
                # Copy before enqueuing so caller-side in-place mutations cannot corrupt queued frames.
                self.frame_queue.put_nowait(frame.copy())
            except queue.Full:
                logger.debug("MotionRecorder frame queue full; dropping frame.")
        return frame
