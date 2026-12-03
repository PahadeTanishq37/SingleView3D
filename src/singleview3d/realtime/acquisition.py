"""Real-time Intel RealSense D455f acquisition thread & bounded latest-frame buffer."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from singleview3d.camera import RGBDFrame, build_rgbd_frame, load_calibration_json
from singleview3d.camera.exceptions import CameraNotFoundError, FrameAcquisitionError
from singleview3d.camera.realsense import RealSenseCamera
from singleview3d.realtime.perf_monitor import PerformanceMonitor
from singleview3d.utils.config import CameraConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("realtime.acquisition")


class LatestFrameBuffer:
    """Thread-safe size-1 slot ensuring newer frames overwrite stale ones without backlog."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: RGBDFrame | None = None
        self._seq: int = 0
        self._last_read_seq: int = 0
        self.pushed_count: int = 0
        self.dropped_count: int = 0

    def push(self, frame: RGBDFrame) -> None:
        with self._lock:
            if self._latest is not None and self._seq > self._last_read_seq:
                self.dropped_count += 1
            self._latest = frame
            self._seq += 1
            self.pushed_count += 1

    def get_latest(self) -> tuple[RGBDFrame | None, int]:
        with self._lock:
            self._last_read_seq = self._seq
            return self._latest, self._seq


class RealSenseAcquisitionThread:
    """Dedicated acquisition thread for Intel RealSense D455f with disconnect/reconnect recovery."""

    def __init__(
        self,
        camera_config: CameraConfig,
        perf: PerformanceMonitor | None = None,
        camera_factory: Any = None,
        reconnect_backoff_sec: float = 0.5,
    ) -> None:
        self._cfg = camera_config
        self._perf = perf
        self._camera_factory = camera_factory or (lambda: RealSenseCamera(camera_config))
        self._backoff = reconnect_backoff_sec
        self.buffer = LatestFrameBuffer()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self.reconnect_count: int = 0
        self.connected: bool = False
        self.last_fatal_error: Exception | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="RealSenseAcq", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        cam: Any = None
        while not self._stop_evt.is_set():
            if cam is None:
                try:
                    cam = self._camera_factory()
                    cam.start()
                    self.connected = True
                except (CameraNotFoundError, FrameAcquisitionError, RuntimeError, OSError) as exc:
                    self.connected = False
                    cam = None
                    logger.warning("RealSense connect failed (%s); retrying in %.2fs", exc, self._backoff)
                    time.sleep(self._backoff)
                    continue
                except Exception as exc:
                    self.connected = False
                    self.last_fatal_error = exc
                    logger.error("Fatal programming/config error in RealSenseAcquisitionThread: %s", exc)
                    break

            t0 = time.perf_counter()
            try:
                frame = cam.get_aligned_frame()
                acq_ms = (time.perf_counter() - t0) * 1000.0
                if self._perf is not None:
                    self._perf.record_latency("camera_acquisition", acq_ms)
                    self._perf.increment("frames_acquired")
                self.buffer.push(frame)
            except (FrameAcquisitionError, CameraNotFoundError, RuntimeError, OSError) as exc:
                self.connected = False
                self.reconnect_count += 1
                if self._perf is not None:
                    self._perf.increment("camera_disconnects")
                logger.warning("RealSense read error (%s); attempting reconnect #%d", exc, self.reconnect_count)
                try:
                    cam.stop()
                except Exception:
                    pass
                cam = None
                time.sleep(self._backoff)
            except Exception as exc:
                self.connected = False
                self.last_fatal_error = exc
                logger.error("Fatal non-hardware error during frame acquisition: %s", exc)
                break

        if cam is not None:
            try:
                cam.stop()
            except Exception:
                pass
        self.connected = False


class ReplayFrameSource:
    """Deterministic 848x480 D455f session replay source for offline benchmarking & tests."""

    def __init__(self, session_dir: Path, target_fps: float = 30.0) -> None:
        import cv2

        self._session_dir = session_dir
        calib = load_calibration_json(session_dir / "calibration.json")
        color_path = session_dir / "rgb.png"
        if not color_path.is_file():
            color_path = session_dir / "color.png"
        color_bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        self._color = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        self._depth_raw = np.load(session_dir / "depth_raw.npy")
        self._calib = calib
        self._period = 1.0 / max(target_fps, 1.0)
        self._frame_num = 0
        self.buffer = LatestFrameBuffer()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def read_next_frame(self, simulate_motion_dx_px: int = 0) -> RGBDFrame:
        self._frame_num += 1
        color = self._color
        depth = self._depth_raw
        if simulate_motion_dx_px != 0:
            color = np.roll(color, simulate_motion_dx_px, axis=1)
            depth = np.roll(depth, simulate_motion_dx_px, axis=1)
        return build_rgbd_frame(
            color=color,
            depth_raw=depth,
            depth_scale=self._calib.depth_scale,
            intrinsics=self._calib.intrinsics,
            timestamp=time.perf_counter(),
            frame_number=self._frame_num,
            camera_serial=self._calib.camera_serial,
        )

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="ReplayAcq", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            self.buffer.push(self.read_next_frame())
            dt = time.perf_counter() - t0
            if dt < self._period:
                time.sleep(self._period - dt)
