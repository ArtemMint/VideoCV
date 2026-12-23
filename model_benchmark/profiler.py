"""Background CPU utilization, process-tree RSS, and thermal sensor sampler."""

from __future__ import annotations

import statistics
import threading
import time
from typing import Any


class CpuResourceSampler:
    """Context manager sampling process-tree CPU usage, RSS RAM, and peak CPU temperature.

    Tracks per-PID user+system CPU deltas every 100 ms so short-lived child
    workers (e.g. DataLoader subprocesses) are neither dropped nor double-counted.
    """

    def __init__(self, interval_seconds: float = 0.1) -> None:
        """Initialize psutil handle and sample buffers."""
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("psutil is required for CPU and memory measurements") from exc

        self._psutil = psutil
        self._process = psutil.Process()
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._started_at = 0.0
        self._elapsed_seconds = 0.0
        self._tree_cpu_seconds = 0.0
        self._last_cpu_by_pid: dict[int, float] = {}
        self._rss_start = 0
        self._rss_samples: list[int] = []
        self._system_cpu_samples: list[float] = []
        self._temperature_samples: list[tuple[str, float]] = []
        self._temperature_error: str | None = None

    def _process_tree(self) -> list[Any]:
        """Return the current process together with all live child processes."""
        try:
            return [self._process] + self._process.children(recursive=True)
        except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
            return [self._process]

    def _sample(self) -> None:
        """Record one snapshot of process-tree CPU time, RSS, system CPU %, and temperature."""
        tree_rss = 0
        for proc in self._process_tree():
            try:
                cpu_seconds = sum(proc.cpu_times()[:2])
                previous = self._last_cpu_by_pid.get(
                    proc.pid,
                    0.0 if proc.pid != self._process.pid else cpu_seconds,
                )
                self._tree_cpu_seconds += max(0.0, cpu_seconds - previous)
                self._last_cpu_by_pid[proc.pid] = cpu_seconds
                tree_rss += proc.memory_info().rss
            except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                continue

        self._rss_samples.append(tree_rss)
        self._system_cpu_samples.append(self._psutil.cpu_percent(interval=None))

        try:
            sensors = self._psutil.sensors_temperatures()
            self._temperature_samples.extend(
                (label, reading.current)
                for label, entries in sensors.items()
                for reading in entries
                if reading.current is not None
            )
        except (AttributeError, NotImplementedError, OSError) as exc:
            self._temperature_error = f"{type(exc).__name__}: {exc}"

    def _poll_loop(self) -> None:
        """Background sampling loop terminated when ``self._stop`` is signaled."""
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self) -> CpuResourceSampler:
        self._started_at = time.perf_counter()
        for proc in self._process_tree():
            try:
                self._last_cpu_by_pid[proc.pid] = sum(proc.cpu_times()[:2])
            except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                continue
        self._sample()
        self._rss_start = self._rss_samples[-1]
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        self._elapsed_seconds = time.perf_counter() - self._started_at

    def as_dict(self) -> dict[str, Any]:
        """Return aggregated CPU %, peak RSS (MB), and thermal metrics."""
        peak_mb = max(self._rss_samples) / (1024 * 1024)
        baseline_mb = self._rss_start / (1024 * 1024)
        metrics: dict[str, Any] = {
            "process_cpu_percent_avg": (
                self._tree_cpu_seconds / self._elapsed_seconds * 100.0
                if self._elapsed_seconds
                else 0.0
            ),
            "process_cpu_seconds": self._tree_cpu_seconds,
            "system_cpu_percent_avg": (
                statistics.fmean(self._system_cpu_samples) if self._system_cpu_samples else 0.0
            ),
            "rss_baseline_mb": baseline_mb,
            "rss_peak_mb": peak_mb,
            "rss_peak_increase_mb": max(0.0, peak_mb - baseline_mb),
        }
        hottest = (
            max(self._temperature_samples, key=lambda item: item[1])
            if self._temperature_samples
            else None
        )
        metrics["system_temperature_peak_c"] = hottest[1] if hottest else None
        metrics["system_temperature_sensor"] = hottest[0] if hottest else None
        if self._temperature_error:
            metrics["cpu_temperature_unavailable_reason"] = self._temperature_error
        return metrics
