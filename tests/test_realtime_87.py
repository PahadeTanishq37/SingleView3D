"""Unit & integration tests for Phase 8.7 real-time RGB-D tracking & temporal filtering."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.realtime.acquisition import LatestFrameBuffer, RealSenseAcquisitionThread
from singleview3d.realtime.perf_monitor import PerformanceMonitor
from singleview3d.realtime.temporal_filter import (
    ConfidenceAwareLandmarkFilter,
    OneEuroFilter,
    TemporalMaskSmoother,
    compute_landmark_jitter_mm,
)
from singleview3d.utils.config import load_config


def _dummy_frame(seq: int) -> RGBDFrame:
    intr = CameraIntrinsics(
        fx=400.0, fy=400.0, cx=424.0, cy=240.0, width=848, height=480,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    d = np.full((480, 848), 1800, dtype=np.uint16)
    return RGBDFrame(
        color=np.zeros((480, 848, 3), dtype=np.uint8),
        depth_raw=d,
        depth_meters=d.astype(np.float32) * 0.001,
        depth_scale=0.001,
        intrinsics=intr,
        timestamp=float(seq) * 0.033,
        frame_number=seq,
        camera_serial="test_d455f",
    )


def test_one_euro_and_confidence_filter_reduces_jitter_and_handles_missing() -> None:
    rng = np.random.default_rng(7)
    raw = np.tile(np.array([[0.1, -0.2, 1.8]], dtype=np.float32), (20, 1))
    noisy = raw + rng.normal(0.0, 0.012, size=raw.shape).astype(np.float32)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.02)
    smoothed = np.stack([f(noisy[i], i * 0.033) for i in range(20)])
    assert compute_landmark_jitter_mm(smoothed) < compute_landmark_jitter_mm(noisy)

    cf = ConfidenceAwareLandmarkFilter(num_landmarks=2, dims=3, min_confidence=0.4, max_missing_frames=3)
    out0, v0 = cf.update(np.array([[0.1, 0.2, 1.8], [0.2, 0.2, 1.8]]), [0.9, 0.9], 0.0)
    assert np.all(v0)
    # Drop landmark 1 confidence -> should hold last valid for <=3 frames
    out1, v1 = cf.update(np.array([[0.1, 0.2, 1.8], [0.0, 0.0, 0.0]]), [0.9, 0.1], 0.033)
    assert v1[1] and np.allclose(out1[1], out0[1])


def test_temporal_mask_smoother_handles_brief_failure() -> None:
    sm = TemporalMaskSmoother(alpha=0.5, threshold=0.5)
    p0 = np.ones((16, 16), dtype=np.float32) * 0.9
    _, m0 = sm.update(p0)
    assert np.all(m0)
    # Brief segmentation failure (None) falls back to smoothed prior
    _, m_fail = sm.update(None)
    assert np.all(m_fail)


def test_latest_frame_buffer_prevents_unbounded_backlog() -> None:
    buf = LatestFrameBuffer()
    for i in range(1, 6):
        buf.push(_dummy_frame(i))
    latest, seq = buf.get_latest()
    assert latest is not None and latest.frame_number == 5 and seq == 5
    assert buf.dropped_count == 4


def test_realsense_acquisition_disconnect_reconnect() -> None:
    @dataclass
    class _FakeCam:
        calls: int = 0
        stopped: bool = False
        def start(self) -> None:
            return None
        def stop(self) -> None:
            self.stopped = True
        def get_aligned_frame(self) -> RGBDFrame:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("USB disconnect")
            return _dummy_frame(self.calls)

    cam_holder: list[_FakeCam] = []
    def _factory() -> _FakeCam:
        c = _FakeCam()
        cam_holder.append(c)
        return c

    perf = PerformanceMonitor()
    acq = RealSenseAcquisitionThread(
        load_config().camera, perf=perf, camera_factory=_factory, reconnect_backoff_sec=0.02
    )
    acq.start()
    time.sleep(0.15)
    acq.stop()
    assert acq.reconnect_count >= 1
    assert acq.buffer.pushed_count >= 2
    assert acq.last_fatal_error is None
    assert all(c.stopped for c in cam_holder)


def test_realsense_acquisition_does_not_mask_programming_errors() -> None:
    class _BrokenCam:
        def start(self) -> None:
            return None
        def stop(self) -> None:
            return None
        def get_aligned_frame(self) -> RGBDFrame:
            raise AttributeError("simulated API mismatch")

    acq = RealSenseAcquisitionThread(
        load_config().camera, camera_factory=lambda: _BrokenCam(), reconnect_backoff_sec=0.01
    )
    acq.start()
    time.sleep(0.08)
    acq.stop()
    assert isinstance(acq.last_fatal_error, AttributeError)
    assert acq.reconnect_count == 0


def test_live_viewer_framing_accepts_lists_and_arrays() -> None:
    from singleview3d.realtime.live_viewer import LiveOpen3DViewer
    from singleview3d.visualization.point_cloud_viewer import compute_full_body_framing

    pts = np.array([[-0.3, -0.8, -0.2], [0.3, 0.8, 0.2]], dtype=np.float64)
    framing_list = compute_full_body_framing(pts)
    assert isinstance(framing_list["lookat"], list)
    assert list(framing_list["lookat"]) == list(np.asarray(framing_list["lookat"]))
    v = LiveOpen3DViewer()
    assert v.state.mode == "combined"
