"""Typed RGB-D frame data structure and validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from singleview3d.camera.calibration import CameraIntrinsics


@dataclass(frozen=True)
class RGBDFrame:
    """Synchronized and aligned RGB-D frame."""

    color: np.ndarray
    depth_raw: np.ndarray
    depth_meters: np.ndarray
    timestamp: float
    frame_number: int
    depth_scale: float
    intrinsics: CameraIntrinsics
    camera_serial: str


def validate_rgbd_frame(frame: RGBDFrame) -> None:
    """Validate array shapes, dtypes, and scalar invariants of an RGBDFrame."""
    if frame.color.ndim != 3 or frame.color.shape[2] != 3:
        raise ValueError(
            f"color must have shape (H, W, 3), got {frame.color.shape}"
        )
    if frame.color.dtype != np.uint8:
        raise ValueError(f"color must be uint8, got {frame.color.dtype}")

    if frame.depth_raw.ndim != 2:
        raise ValueError(
            f"depth_raw must have shape (H, W), got {frame.depth_raw.shape}"
        )
    if frame.depth_raw.dtype != np.uint16:
        raise ValueError(f"depth_raw must be uint16, got {frame.depth_raw.dtype}")

    if frame.depth_raw.shape[:2] != frame.color.shape[:2]:
        raise ValueError(
            f"Aligned depth shape {frame.depth_raw.shape} does not match color shape {frame.color.shape[:2]}"
        )

    if frame.depth_meters.shape != frame.depth_raw.shape:
        raise ValueError(
            f"depth_meters shape {frame.depth_meters.shape} does not match depth_raw shape {frame.depth_raw.shape}"
        )

    if frame.depth_scale <= 0:
        raise ValueError(f"depth_scale must be positive, got {frame.depth_scale}")

    if not frame.camera_serial:
        raise ValueError("camera_serial must be non-empty")


def build_rgbd_frame(
    color: np.ndarray,
    depth_raw: np.ndarray,
    timestamp: float,
    frame_number: int,
    depth_scale: float,
    intrinsics: CameraIntrinsics,
    camera_serial: str,
) -> RGBDFrame:
    """Construct and validate an RGBDFrame, computing depth_meters from depth_raw."""
    if depth_raw.dtype != np.uint16:
        raise ValueError(f"depth_raw must be uint16, got {depth_raw.dtype}")
    if depth_scale <= 0:
        raise ValueError(f"depth_scale must be positive, got {depth_scale}")

    depth_meters = depth_raw.astype(np.float32) * np.float32(depth_scale)
    frame = RGBDFrame(
        color=color,
        depth_raw=depth_raw,
        depth_meters=depth_meters,
        timestamp=float(timestamp),
        frame_number=int(frame_number),
        depth_scale=float(depth_scale),
        intrinsics=intrinsics,
        camera_serial=camera_serial,
    )
    validate_rgbd_frame(frame)
    return frame
