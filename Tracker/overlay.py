"""Visual overlays, ROI zoom rendering, and interactive target selection."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .runtime import tracker_ops

logger = logging.getLogger(__name__)

# Canonical tracked detection tuple: (x1, y1, x2, y2, class_name, confidence, track_id).
Track = tuple[int, int, int, int, str, float, int]


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Aspect-preserving resize + symmetric padding parameters between source and target frames."""

    src_w: int
    src_h: int
    dst_w: int
    dst_h: int
    scale: float
    new_w: int
    new_h: int
    pad_x: int
    pad_y: int

    @classmethod
    def from_sizes(cls, src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> LetterboxTransform:
        """Compute scale and integer symmetric padding to fit ``src_wh`` into ``dst_wh``."""
        src_w, src_h = src_wh
        dst_w, dst_h = dst_wh
        if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
            raise ValueError("Source and destination dimensions must be positive")

        scale = min(dst_w / src_w, dst_h / src_h)
        new_w = max(1, min(dst_w, int(math.floor(src_w * scale + 0.5))))
        new_h = max(1, min(dst_h, int(math.floor(src_h * scale + 0.5))))
        pad_x = (dst_w - new_w) // 2
        pad_y = (dst_h - new_h) // 2
        return cls(
            src_w=src_w,
            src_h=src_h,
            dst_w=dst_w,
            dst_h=dst_h,
            scale=scale,
            new_w=new_w,
            new_h=new_h,
            pad_x=pad_x,
            pad_y=pad_y,
        )

    def apply_image(
        self,
        image: np.ndarray,
        border_value: tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        """Resize ``image`` with aspect ratio preserved and center it on a padded canvas."""
        interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (self.new_w, self.new_h), interpolation=interp)
        if image.ndim == 2:
            canvas = np.full((self.dst_h, self.dst_w), border_value[0], dtype=image.dtype)
        else:
            canvas = np.full(
                (self.dst_h, self.dst_w, image.shape[2]),
                border_value[: image.shape[2]],
                dtype=image.dtype,
            )
        canvas[self.pad_y : self.pad_y + self.new_h, self.pad_x : self.pad_x + self.new_w] = resized
        return canvas

    def map_box_to_dst(
        self, box: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        """Project ``(x1, y1, x2, y2)`` from source pixels into letterboxed destination pixels."""
        x1, y1, x2, y2 = box
        return (
            x1 * self.scale + self.pad_x,
            y1 * self.scale + self.pad_y,
            x2 * self.scale + self.pad_x,
            y2 * self.scale + self.pad_y,
        )

    def map_box_to_src(
        self,
        box: tuple[float, float, float, float],
        *,
        clip: bool = True,
    ) -> tuple[float, float, float, float]:
        """Project ``(x1, y1, x2, y2)`` from letterboxed destination pixels back to source pixels."""
        x1, y1, x2, y2 = box
        sx1 = (x1 - self.pad_x) / self.scale
        sy1 = (y1 - self.pad_y) / self.scale
        sx2 = (x2 - self.pad_x) / self.scale
        sy2 = (y2 - self.pad_y) / self.scale
        if clip:
            sx1 = max(0.0, min(float(self.src_w), sx1))
            sy1 = max(0.0, min(float(self.src_h), sy1))
            sx2 = max(0.0, min(float(self.src_w), sx2))
            sy2 = max(0.0, min(float(self.src_h), sy2))
        return (sx1, sy1, sx2, sy2)


def render_roi_zoom(
    frame: np.ndarray,
    tracks: Sequence[tuple[int, int, int, int, str, float, int | None]],
    selected_track_id: int,
    zoom_size: int = 180,
) -> np.ndarray:
    """Render an aspect-preserving bottom-right PiP zoom of ``selected_track_id``.

    Delegates to C++ ``tracker_ops.render_roi_zoom`` when installed and falls
    back to an equivalent OpenCV implementation using ``LetterboxTransform``
    (``cv2.INTER_AREA`` when downscaling, ``cv2.INTER_LINEAR`` when upscaling).

    Args:
        frame: Input BGR ``uint8`` image.
        tracks: Track tuples ``(x1, y1, x2, y2, cls, conf, track_id)``.
        selected_track_id: Track ID to zoom into (``< 0`` disables PiP).
        zoom_size: Width and height in pixels of the square PiP inset.

    Returns:
        New BGR image containing the PiP overlay, or a copy of ``frame``.
    """
    if tracker_ops is not None and hasattr(tracker_ops, "render_roi_zoom"):
        try:
            return tracker_ops.render_roi_zoom(frame, tracks, selected_track_id, zoom_size)
        except Exception:
            pass

    return _render_roi_zoom_python(frame, tracks, selected_track_id, zoom_size)


def _render_roi_zoom_python(
    frame: np.ndarray,
    tracks: Sequence[tuple[int, int, int, int, str, float, int | None]],
    selected_track_id: int,
    zoom_size: int = 180,
) -> np.ndarray:
    """Pure-Python OpenCV fallback for ``render_roi_zoom`` matching C++ output."""
    output = frame.copy()
    if selected_track_id < 0 or zoom_size <= 0 or not tracks:
        return output

    crop_coords: tuple[int, int, int, int] | None = None
    for track in tracks:
        if len(track) >= 7 and track[6] is not None and track[6] == selected_track_id:
            crop_coords = (int(track[0]), int(track[1]), int(track[2]), int(track[3]))
            break

    if crop_coords is None:
        return output

    x1, y1, x2, y2 = crop_coords
    h, w = frame.shape[:2]
    cx1 = max(0, min(w, x1))
    cy1 = max(0, min(h, y1))
    cx2 = max(0, min(w, x2))
    cy2 = max(0, min(h, y2))

    if cx2 <= cx1 or cy2 <= cy1:
        return output

    cropped = frame[cy1:cy2, cx1:cx2]
    if cropped.size == 0:
        return output

    transform = LetterboxTransform.from_sizes((cx2 - cx1, cy2 - cy1), (zoom_size, zoom_size))
    resized_crop = transform.apply_image(cropped)
    cv2.rectangle(resized_crop, (0, 0), (zoom_size - 1, zoom_size - 1), (0, 255, 255), 3)

    px = w - zoom_size - 10
    py = h - zoom_size - 10
    if px >= 0 and py >= 0:
        output[py : py + zoom_size, px : px + zoom_size] = resized_crop
        cv2.putText(
            output,
            f"ZOOM #{selected_track_id}",
            (px + 5, max(15, py - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return output


def annotate_tracks(
    frame: np.ndarray,
    tracks: Sequence[Track],
    *,
    selected_track_id: int = -1,
    in_place: bool = False,
) -> np.ndarray:
    """Draw bounding boxes and ``class #id conf`` labels for all ``tracks``.

    Args:
        frame: Input BGR ``uint8`` image.
        tracks: Sequence of track tuples.
        selected_track_id: Optional track ID highlighted in yellow instead of green.
        in_place: When ``False`` (default), draws onto a copy so caller buffers stay intact.
    """
    if not tracks:
        return frame

    output = frame if in_place else frame.copy()
    for track in tracks:
        if len(track) < 7:
            continue
        x1, y1, x2, y2, cls, conf, tid = track[:7]
        color = (0, 255, 255) if tid == selected_track_id else (0, 255, 0)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            output,
            f"{cls} #{tid} {conf:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return output


def render_hud(
    frame: np.ndarray,
    stats: Mapping[str, float | int],
    telemetry: Mapping[str, float | int | None],
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Draw a compact translucent top HUD bar showing FPS, track count, and telemetry.

    Skips rendering on tiny frames (``h < 36`` or ``w < 120``) to avoid clipping.
    """
    h, w = frame.shape[:2]
    if h < 36 or w < 120:
        return frame

    output = frame if in_place else frame.copy()
    bar_h = 30
    overlay = output[:bar_h, :].copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, output[:bar_h, :], 0.4, 0, output[:bar_h, :])

    parts = [
        f"FPS:{stats.get('ingest_fps', 0.0):.1f}",
        f"INF:{stats.get('infer_fps', 0.0):.1f}",
        f"TRK:{stats.get('active_tracks', 0)}",
    ]
    alt = telemetry.get("altitude")
    if isinstance(alt, (int, float)):
        parts.append(f"ALT:{alt:.1f}m")
    bat = telemetry.get("battery")
    if bat is not None:
        parts.append(f"BAT:{bat}%")

    cv2.putText(
        output,
        " | ".join(parts),
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    return output


class InteractiveTracker:
    """OpenCV window wrapper allowing mouse click-to-lock ROI zoom on tracked objects."""

    def __init__(self, window_name: str | None = "Video Playback") -> None:
        """Create an interactive tracker; pass ``window_name=None`` for headless use."""
        self.selected_track_id: int = -1
        self.latest_tracks: list[Track] = []
        self.window_name = window_name

        if self.window_name:
            try:
                cv2.namedWindow(self.window_name)
                cv2.setMouseCallback(self.window_name, self.on_mouse_click)
            except cv2.error as err:
                logger.warning("Could not initialize OpenCV window '%s': %s", self.window_name, err)

    def on_mouse_click(self, event: int, x: int, y: int, flags: int, param: Any = None) -> None:
        """Lock onto a clicked track box on left-click, or unlock on right-click/miss."""
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_id = -1
            for track in self.latest_tracks:
                if len(track) >= 7:
                    x1, y1, x2, y2, _cls, _conf, tid = track[:7]
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        clicked_id = tid
                        break

            self.selected_track_id = clicked_id
            if clicked_id != -1:
                logger.info("[Target Locked] Selected Track ID: #%d", clicked_id)
            else:
                logger.info("[Target Unlocked] Zoom reset")

        elif event == cv2.EVENT_RBUTTONDOWN:
            self.selected_track_id = -1
            logger.info("[Target Unlocked] Zoom reset")

    def process_frame(self, frame: np.ndarray, zoom_size: int = 200) -> np.ndarray:
        """Render the PiP zoom inset and all bounding boxes onto a new output frame."""
        output_frame = render_roi_zoom(frame, self.latest_tracks, self.selected_track_id, zoom_size)
        return annotate_tracks(
            output_frame,
            self.latest_tracks,
            selected_track_id=self.selected_track_id,
            in_place=True,
        )
