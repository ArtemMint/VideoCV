"""p50 / p95 / p99 latency jitter micro-benchmark for C++ tracker_ops hot paths."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import numpy as np

import tracker_ops


def bench(name: str, fn: Callable[[], object], warmup: int, iterations: int) -> None:
    for _ in range(warmup):
        fn()

    samples_ns = np.empty(iterations, dtype=np.int64)
    for i in range(iterations):
        t0 = time.perf_counter_ns()
        fn()
        samples_ns[i] = time.perf_counter_ns() - t0

    samples_us = samples_ns / 1_000.0
    p50, p95, p99 = np.percentile(samples_us, [50, 95, 99])
    mean = float(np.mean(samples_us))
    print(
        f"{name:<28} mean={mean:8.1f} us  p50={p50:8.1f} us  p95={p95:8.1f} us  p99={p99:8.1f} us"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark C++ tracker_ops latency jitter.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, size=(args.height, args.width, 3), dtype=np.uint8)
    frame2 = frame.copy()
    work_frame = frame.copy()

    ring = tracker_ops.FrameRingBuffer(capacity=30)
    pipeline = tracker_ops.FramePipeline()
    tracks = [(100, 100, 220, 220, "car", 0.92, 1)]

    print(
        f"Benchmarking tracker_ops on {args.width}x{args.height}x3 uint8 ({args.iterations} iters, {args.warmup} warmup)"
    )
    bench("FrameRingBuffer.push", lambda: ring.push(frame), args.warmup, args.iterations)
    bench("FrameRingBuffer.get_as_batch", lambda: ring.get_as_batch(), args.warmup, args.iterations)
    bench(
        "FramePipeline.process", lambda: pipeline.process(work_frame), args.warmup, args.iterations
    )
    bench(
        "render_roi_zoom",
        lambda: tracker_ops.render_roi_zoom(frame, tracks, 1, 180),
        args.warmup,
        args.iterations,
    )
    bench(
        "combine_and_annotate",
        lambda: tracker_ops.combine_and_annotate(frame, frame2, 30.0),
        args.warmup,
        args.iterations,
    )


if __name__ == "__main__":
    main()
