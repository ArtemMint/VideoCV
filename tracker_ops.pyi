"""
High-performance C++ helper operations for CameraTracker
"""
from __future__ import annotations
import numpy
import numpy.typing
import typing

__all__: list[str] = [
    'FrameRingBuffer',
    'FramePipeline',
    'combine_and_annotate',
    'render_roi_zoom',
]


class FrameRingBuffer:
    def __init__(self, capacity: typing.SupportsInt | typing.SupportsIndex = 30) -> None:
        ...
    def clear(self) -> None:
        ...
    def get_as_batch(self) -> list[numpy.typing.NDArray[numpy.uint8]]:
        ...
    def get_capacity(self) -> int:
        ...
    def get_size(self) -> int:
        ...
    def push(self, frame: typing.Annotated[numpy.typing.ArrayLike, numpy.uint8]) -> None:
        ...


class FramePipeline:
    def __init__(
        self,
        low_threshold: float = 50.0,
        high_threshold: float = 150.0,
        min_contour_area: float = 100.0,
    ) -> None:
        ...
    def process(self, frame: typing.Annotated[numpy.typing.ArrayLike, numpy.uint8]) -> None:
        ...


def combine_and_annotate(
    frame1: typing.Annotated[numpy.typing.ArrayLike, numpy.uint8],
    frame2: typing.Annotated[numpy.typing.ArrayLike, numpy.uint8],
    fps: float,
) -> numpy.typing.NDArray[numpy.uint8]:
    ...


def render_roi_zoom(
    frame: typing.Annotated[numpy.typing.ArrayLike, numpy.uint8],
    tracks: list[typing.Any],
    selected_track_id: int,
    zoom_size: int = 180,
) -> numpy.typing.NDArray[numpy.uint8]:
    ...
