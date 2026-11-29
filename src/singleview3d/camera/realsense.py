"""Intel RealSense D455f device discovery, streaming, and aligned RGB-D capture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyrealsense2 as rs

from singleview3d.camera.calibration import (
    CalibrationData,
    CameraIntrinsics,
    intrinsics_from_rs,
)
from singleview3d.camera.exceptions import (
    CameraNotFoundError,
    FrameAcquisitionError,
    UnsupportedStreamProfileError,
)
from singleview3d.camera.frames import RGBDFrame, build_rgbd_frame
from singleview3d.utils.config import CameraConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("camera.realsense")


@dataclass(frozen=True)
class DeviceInfo:
    """Metadata for a connected Intel RealSense device."""

    name: str
    serial_number: str
    firmware_version: str
    product_line: str
    usb_type: str


@dataclass(frozen=True)
class StreamProfileInfo:
    """Supported stream profile descriptor."""

    stream_type: str
    width: int
    height: int
    fps: int
    format: str


def _safe_camera_info(device: Any, info_key: Any, default: str = "Unknown") -> str:
    try:
        if device.supports(info_key):
            return str(device.get_info(info_key))
    except RuntimeError:
        pass
    return default


def detect_realsense_devices(rs_module: Any = rs) -> list[DeviceInfo]:
    """Detect all connected Intel RealSense devices."""
    ctx = rs_module.context()
    raw_devices = ctx.query_devices()
    devices: list[DeviceInfo] = []
    for dev in raw_devices:
        devices.append(
            DeviceInfo(
                name=_safe_camera_info(dev, rs_module.camera_info.name),
                serial_number=_safe_camera_info(
                    dev, rs_module.camera_info.serial_number
                ),
                firmware_version=_safe_camera_info(
                    dev, rs_module.camera_info.firmware_version
                ),
                product_line=_safe_camera_info(
                    dev, rs_module.camera_info.product_line
                ),
                usb_type=_safe_camera_info(
                    dev, rs_module.camera_info.usb_type_descriptor
                ),
            )
        )
    return devices


def select_d455f_device(devices: list[DeviceInfo]) -> DeviceInfo:
    """Select the connected Intel RealSense D455f device."""
    if not devices:
        raise CameraNotFoundError(
            "No Intel RealSense device detected. Connect the D455f via USB 3.x and retry."
        )

    for dev in devices:
        if "D455" in dev.name.upper():
            return dev

    found_names = ", ".join(f"{d.name} (S/N {d.serial_number})" for d in devices)
    raise CameraNotFoundError(
        f"Intel RealSense D455f not found. Detected device(s): {found_names}"
    )


def list_supported_profiles(
    serial_number: str | None = None,
    rs_module: Any = rs,
) -> list[StreamProfileInfo]:
    """List supported color and depth video stream profiles for a device."""
    ctx = rs_module.context()
    profiles: list[StreamProfileInfo] = []
    seen: set[tuple[str, int, int, int, str]] = set()

    for dev in ctx.query_devices():
        dev_serial = _safe_camera_info(dev, rs_module.camera_info.serial_number)
        if serial_number and dev_serial != serial_number:
            continue
        for sensor in dev.query_sensors():
            for profile in sensor.get_stream_profiles():
                if not profile.is_video_stream_profile():
                    continue
                vsp = profile.as_video_stream_profile()
                stream_name = str(profile.stream_type()).replace("stream.", "")
                if stream_name not in {"color", "depth"}:
                    continue
                fmt_name = str(profile.format()).replace("format.", "")
                key = (stream_name, vsp.width(), vsp.height(), vsp.fps(), fmt_name)
                if key not in seen:
                    seen.add(key)
                    profiles.append(StreamProfileInfo(*key))
    return sorted(
        profiles,
        key=lambda p: (p.stream_type, p.width, p.height, p.fps, p.format),
    )


class RealSenseCamera:
    """Single-camera Intel RealSense D455f acquisition manager."""

    def __init__(self, config: CameraConfig, rs_module: Any = rs) -> None:
        self._config = config
        self._rs = rs_module
        self._pipeline: Any = None
        self._align: Any = None
        self._device_info: DeviceInfo | None = None
        self._depth_scale: float | None = None
        self._intrinsics: CameraIntrinsics | None = None
        self._is_running = False

    @property
    def device_info(self) -> DeviceInfo:
        if self._device_info is None:
            raise CameraNotFoundError("Camera has not been started.")
        return self._device_info

    @property
    def depth_scale(self) -> float:
        if self._depth_scale is None:
            raise CameraNotFoundError("Depth scale unavailable before camera start.")
        return self._depth_scale

    @property
    def intrinsics(self) -> CameraIntrinsics:
        if self._intrinsics is None:
            raise CameraNotFoundError("Intrinsics unavailable before camera start.")
        return self._intrinsics

    def start(self) -> None:
        """Detect the D455f, start RGB + Depth streams, and read live calibration."""
        if self._is_running:
            return

        devices = detect_realsense_devices(self._rs)
        device_info = select_d455f_device(devices)
        self._device_info = device_info
        logger.info(
            "Selected %s (S/N: %s, FW: %s, USB: %s)",
            device_info.name,
            device_info.serial_number,
            device_info.firmware_version,
            device_info.usb_type,
        )

        pipeline = self._rs.pipeline()
        rs_cfg = self._rs.config()
        rs_cfg.enable_device(device_info.serial_number)
        rs_cfg.enable_stream(
            self._rs.stream.color,
            self._config.rgb_width,
            self._config.rgb_height,
            self._rs.format.rgb8,
            self._config.fps,
        )
        rs_cfg.enable_stream(
            self._rs.stream.depth,
            self._config.depth_width,
            self._config.depth_height,
            self._rs.format.z16,
            self._config.fps,
        )

        try:
            profile = pipeline.start(rs_cfg)
        except RuntimeError as exc:
            raise UnsupportedStreamProfileError(
                f"Failed to start D455f streams (RGB {self._config.rgb_width}x"
                f"{self._config.rgb_height}, Depth {self._config.depth_width}x"
                f"{self._config.depth_height} @ {self._config.fps} FPS): {exc}"
            ) from exc

        self._pipeline = pipeline
        try:
            device = profile.get_device()
            depth_sensor = device.first_depth_sensor()
            self._depth_scale = float(depth_sensor.get_depth_scale())

            color_stream = profile.get_stream(self._rs.stream.color)
            rs_intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
            self._intrinsics = intrinsics_from_rs(rs_intrinsics)

            self._align = (
                self._rs.align(self._rs.stream.color)
                if self._config.align_to_color
                else None
            )
            self._is_running = True

            logger.info(
                "Pipeline started. Live depth_scale=%.6f m/unit, "
                "intrinsics=%dx%d fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
                self._depth_scale,
                self._intrinsics.width,
                self._intrinsics.height,
                self._intrinsics.fx,
                self._intrinsics.fy,
                self._intrinsics.cx,
                self._intrinsics.cy,
            )

            for _ in range(self._config.warmup_frames):
                try:
                    self._pipeline.wait_for_frames(self._config.frame_timeout_ms)
                except RuntimeError:
                    break
        except Exception:
            self.stop()
            raise

    def get_aligned_frame(self, timeout_ms: int | None = None) -> RGBDFrame:
        """Capture one synchronized RGB-D frame aligned to the color camera."""
        if not self._is_running or self._pipeline is None:
            raise FrameAcquisitionError("Camera pipeline is not running.")

        wait_ms = timeout_ms if timeout_ms is not None else self._config.frame_timeout_ms
        try:
            frames = self._pipeline.wait_for_frames(wait_ms)
        except RuntimeError as exc:
            raise FrameAcquisitionError(
                f"Timed out or camera disconnected while waiting for frames: {exc}"
            ) from exc

        if frames is None:
            raise FrameAcquisitionError("Received empty frameset from RealSense pipeline.")

        if self._align is not None:
            frames = self._align.process(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise FrameAcquisitionError(
                "Incomplete frameset: missing synchronized color or depth frame."
            )

        color_arr = np.asanyarray(color_frame.get_data()).copy()
        depth_arr = np.asanyarray(depth_frame.get_data()).copy()

        return build_rgbd_frame(
            color=color_arr,
            depth_raw=depth_arr,
            timestamp=float(frames.get_timestamp()),
            frame_number=int(frames.get_frame_number()),
            depth_scale=self.depth_scale,
            intrinsics=self.intrinsics,
            camera_serial=self.device_info.serial_number,
        )

    def get_calibration_data(self) -> CalibrationData:
        """Return live CalibrationData for the active camera session."""
        return CalibrationData(
            intrinsics=self.intrinsics,
            depth_scale=self.depth_scale,
            camera_serial=self.device_info.serial_number,
            camera_model=self.device_info.name,
            firmware_version=self.device_info.firmware_version,
        )

    def stop(self) -> None:
        """Stop the RealSense pipeline safely."""
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
                logger.info("RealSense pipeline stopped cleanly.")
            except RuntimeError as exc:
                logger.warning("Error while stopping RealSense pipeline: %s", exc)
            finally:
                self._pipeline = None
                self._is_running = False

    def __enter__(self) -> RealSenseCamera:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
