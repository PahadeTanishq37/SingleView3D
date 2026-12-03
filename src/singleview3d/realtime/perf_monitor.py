"""Performance instrumentation for Phase 8.7 real-time RGB-D pipeline."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any

import numpy as np
import psutil


class PerformanceMonitor:
    """Thread-safe stage latency, FPS, dropped-frame, CPU, and memory tracker."""

    def __init__(self, window_size: int = 300) -> None:
        self._lock = threading.Lock()
        self._window_size = window_size
        self._latencies_ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window_size))
        self._timestamps: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window_size))
        self._counters: dict[str, int] = defaultdict(int)
        self._process = psutil.Process()
        self._process.cpu_percent(interval=None)  # prime baseline

    def record_latency(self, stage: str, latency_ms: float) -> None:
        with self._lock:
            self._latencies_ms[stage].append(float(latency_ms))
            self._timestamps[stage].append(time.perf_counter())

    def increment(self, counter: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[counter] += delta

    def summary(self) -> dict[str, Any]:
        with self._lock:
            stages: dict[str, Any] = {}
            for name, vals in self._latencies_ms.items():
                arr = np.asarray(vals, dtype=np.float32)
                ts = list(self._timestamps[name])
                fps = 0.0
                if len(ts) >= 2 and (ts[-1] - ts[0]) > 1e-6:
                    fps = (len(ts) - 1) / (ts[-1] - ts[0])
                stages[name] = {
                    "count": int(arr.size),
                    "mean_ms": round(float(np.mean(arr)), 2) if arr.size else 0.0,
                    "median_ms": round(float(np.median(arr)), 2) if arr.size else 0.0,
                    "p95_ms": round(float(np.percentile(arr, 95)), 2) if arr.size else 0.0,
                    "hz": round(float(fps), 2),
                }
            counters = dict(self._counters)

        mem_mb = round(self._process.memory_info().rss / (1024.0 * 1024.0), 2)
        cpu_pct = round(float(self._process.cpu_percent(interval=None)), 1)
        return {
            "stages": stages,
            "counters": counters,
            "cpu_percent": cpu_pct,
            "memory_rss_mb": mem_mb,
        }
