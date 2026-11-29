"""Typed pose estimation and 3D landmark data structures."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Landmark2D:
    """Single 2D pose landmark in normalized and pixel coordinates."""

    index: int
    name: str
    x_norm: float
    y_norm: float
    z_norm: float
    u_px: float
    v_px: float
    u_int: int
    v_int: int
    in_image_bounds: bool
    visibility: float | None
    presence: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MediaPipeWorldLandmark:
    """MediaPipe model-relative 3D world landmark (separate from camera coordinates)."""

    index: int
    name: str
    x_m: float
    y_m: float
    z_m: float
    visibility: float | None
    presence: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RealSense3DLandmark:
    """3D landmark back-projected into RealSense camera coordinates (meters)."""

    index: int
    name: str
    valid: bool
    xyz_m: tuple[float, float, float] | None
    depth_sample_count: int
    median_depth_m: float | None
    depth_dispersion_m: float | None
    inside_segmentation_mask: bool | None
    near_mask_boundary: bool | None
    flags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "valid": self.valid,
            "xyz_m": [round(v, 5) for v in self.xyz_m]
            if self.xyz_m is not None
            else None,
            "depth_sample_count": int(self.depth_sample_count),
            "median_depth_m": round(self.median_depth_m, 5)
            if self.median_depth_m is not None
            else None,
            "depth_dispersion_m": round(self.depth_dispersion_m, 5)
            if self.depth_dispersion_m is not None
            else None,
            "inside_segmentation_mask": self.inside_segmentation_mask,
            "near_mask_boundary": self.near_mask_boundary,
            "flags": list(self.flags),
        }


@dataclass(frozen=True)
class PoseResult:
    """Complete pose estimation result separating 2D, MediaPipe world, and RealSense 3D."""

    detected: bool
    num_poses_detected: int
    landmarks_2d: list[Landmark2D]
    world_landmarks: list[MediaPipeWorldLandmark]
    realsense_3d_landmarks: list[RealSense3DLandmark]
    inference_time_ms: float
    quality_summary: dict[str, Any]
