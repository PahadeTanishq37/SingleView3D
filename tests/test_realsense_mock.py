"""Unit tests for RealSenseCamera using mocked pyrealsense2 interfaces."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from singleview3d.camera.exceptions import (
    CameraNotFoundError,
    FrameAcquisitionError,
    UnsupportedStreamProfileError,
)
from singleview3d.camera.realsense import (
    RealSenseCamera,
    detect_realsense_devices,
    select_d455f_device,
)
from singleview3d.utils.config import CameraConfig


class _MockFrame:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def get_data(self) -> np.ndarray:
        return self._array


class _MockFrameset:
    def __init__(
        self,
        color_frame: _MockFrame | None,
        depth_frame: _MockFrame | None,
        timestamp: float = 1000.0,
        frame_number: int = 1,
    ) -> None:
        self._color = color_frame
        self._depth = depth_frame
        self._timestamp = timestamp
        self._frame_number = frame_number

    def get_color_frame(self) -> _MockFrame | None:
        return self._color

    def get_depth_frame(self) -> _MockFrame | None:
        return self._depth

    def get_timestamp(self) -> float:
        return self._timestamp

    def get_frame_number(self) -> int:
        return self._frame_number


class _MockDevice:
    def __init__(self, info_map: dict[str, str], depth_scale: float = 0.001) -> None:
        self._info = info_map
        self._depth_scale = depth_scale

    def supports(self, key: str) -> bool:
        return key in self._info

    def get_info(self, key: str) -> str:
        return self._info[key]

    def first_depth_sensor(self) -> SimpleNamespace:
        return SimpleNamespace(get_depth_scale=lambda: self._depth_scale)


def _make_mock_rs(
    devices: list[_MockDevice],
    framesets: list[_MockFrameset] | None = None,
    fail_start: bool = False,
    raise_on_wait: bool = False,
) -> SimpleNamespace:
    camera_info = SimpleNamespace(
        name="name",
        serial_number="serial_number",
        firmware_version="firmware_version",
        product_line="product_line",
        usb_type_descriptor="usb_type_descriptor",
    )
    stream = SimpleNamespace(color="color", depth="depth")
    fmt = SimpleNamespace(rgb8="rgb8", z16="z16")

    rs_intr = SimpleNamespace(
        width=848,
        height=480,
        fx=420.0,
        fy=420.0,
        ppx=424.0,
        ppy=240.0,
        model="distortion.brown_conrady",
        coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )

    class _MockConfig:
        def enable_device(self, serial: str) -> None:
            self.serial = serial

        def enable_stream(self, *args) -> None:
            pass

    class _MockPipeline:
        def __init__(self) -> None:
            self._idx = 0
            self.stopped = False

        def start(self, cfg: _MockConfig) -> SimpleNamespace:
            if fail_start:
                raise RuntimeError("No matching stream profile")
            dev = devices[0]
            color_stream = SimpleNamespace(
                as_video_stream_profile=lambda: SimpleNamespace(
                    get_intrinsics=lambda: rs_intr
                )
            )
            return SimpleNamespace(
                get_device=lambda: dev,
                get_stream=lambda s: color_stream,
            )

        def wait_for_frames(self, timeout_ms: int) -> _MockFrameset:
            if raise_on_wait:
                raise RuntimeError("Frame didn't arrive within 5000")
            assert framesets is not None
            fs = framesets[min(self._idx, len(framesets) - 1)]
            self._idx += 1
            return fs

        def stop(self) -> None:
            self.stopped = True

    class _MockAlign:
        def __init__(self, target) -> None:
            self.target = target

        def process(self, frames: _MockFrameset) -> _MockFrameset:
            return frames

    return SimpleNamespace(
        camera_info=camera_info,
        stream=stream,
        format=fmt,
        context=lambda: SimpleNamespace(query_devices=lambda: devices),
        config=_MockConfig,
        pipeline=_MockPipeline,
        align=_MockAlign,
    )


def _camera_config(warmup: int = 0) -> CameraConfig:
    return CameraConfig(
        model="Intel RealSense D455f",
        rgb_width=848,
        rgb_height=480,
        depth_width=848,
        depth_height=480,
        fps=30,
        depth_scale=0.001,
        frame_timeout_ms=1000,
        warmup_frames=warmup,
        align_to_color=True,
    )


def test_detect_and_select_d455f_raises_when_missing() -> None:
    """Missing camera raises CameraNotFoundError."""
    mock_rs = _make_mock_rs(devices=[])
    devices = detect_realsense_devices(mock_rs)
    assert devices == []
    with pytest.raises(CameraNotFoundError):
        select_d455f_device(devices)


def test_realsense_camera_reads_live_depth_scale_and_aligned_frame() -> None:
    """RealSenseCamera uses sensor depth_scale (not hardcoded) and returns RGBDFrame."""
    dev = _MockDevice(
        {
            "name": "Intel RealSense D455f",
            "serial_number": "SN-455F",
            "firmware_version": "5.15.1.0",
            "product_line": "D400",
            "usb_type_descriptor": "3.2",
        },
        depth_scale=0.0005,
    )
    color = np.full((480, 848, 3), 120, dtype=np.uint8)
    depth = np.full((480, 848), 2000, dtype=np.uint16)
    frameset = _MockFrameset(
        color_frame=_MockFrame(color),
        depth_frame=_MockFrame(depth),
        timestamp=555.0,
        frame_number=9,
    )
    mock_rs = _make_mock_rs(devices=[dev], framesets=[frameset])

    with RealSenseCamera(_camera_config(), rs_module=mock_rs) as cam:
        assert cam.depth_scale == 0.0005
        frame = cam.get_aligned_frame()
        assert frame.frame_number == 9
        assert frame.camera_serial == "SN-455F"
        assert np.isclose(frame.depth_meters[0, 0], 1.0)


def test_missing_frame_raises_frame_acquisition_error() -> None:
    """Incomplete frameset raises FrameAcquisitionError."""
    dev = _MockDevice({"name": "Intel RealSense D455f", "serial_number": "SN-1"})
    incomplete = _MockFrameset(color_frame=_MockFrame(np.zeros((4, 4, 3), np.uint8)), depth_frame=None)
    mock_rs = _make_mock_rs(devices=[dev], framesets=[incomplete])

    with RealSenseCamera(_camera_config(), rs_module=mock_rs) as cam:
        with pytest.raises(FrameAcquisitionError, match="Incomplete"):
            cam.get_aligned_frame()


def test_unsupported_profile_raises_error() -> None:
    """Unsupported stream profile raises UnsupportedStreamProfileError."""
    dev = _MockDevice({"name": "Intel RealSense D455f", "serial_number": "SN-1"})
    mock_rs = _make_mock_rs(devices=[dev], fail_start=True)

    cam = RealSenseCamera(_camera_config(), rs_module=mock_rs)
    with pytest.raises(UnsupportedStreamProfileError):
        cam.start()
