"""Camera intrinsics extraction and JSON calibration serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics and distortion parameters."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str
    distortion_coeffs: list[float]


@dataclass(frozen=True)
class CalibrationData:
    """Full camera calibration payload including live depth scale."""

    intrinsics: CameraIntrinsics
    depth_scale: float
    camera_serial: str
    camera_model: str
    firmware_version: str


def intrinsics_from_rs(rs_intrinsics: Any) -> CameraIntrinsics:
    """Convert a pyrealsense2 intrinsics object to CameraIntrinsics."""
    return CameraIntrinsics(
        width=int(rs_intrinsics.width),
        height=int(rs_intrinsics.height),
        fx=float(rs_intrinsics.fx),
        fy=float(rs_intrinsics.fy),
        cx=float(rs_intrinsics.ppx),
        cy=float(rs_intrinsics.ppy),
        distortion_model=str(rs_intrinsics.model),
        distortion_coeffs=[float(c) for c in rs_intrinsics.coeffs],
    )


def save_calibration_json(calibration: CalibrationData, output_path: Path) -> Path:
    """Serialize CalibrationData to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(calibration)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return output_path


def load_calibration_json(input_path: Path) -> CalibrationData:
    """Load CalibrationData from a JSON file."""
    with input_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    intr_raw = data["intrinsics"]
    intrinsics = CameraIntrinsics(
        width=int(intr_raw["width"]),
        height=int(intr_raw["height"]),
        fx=float(intr_raw["fx"]),
        fy=float(intr_raw["fy"]),
        cx=float(intr_raw["cx"]),
        cy=float(intr_raw["cy"]),
        distortion_model=str(intr_raw["distortion_model"]),
        distortion_coeffs=[float(c) for c in intr_raw["distortion_coeffs"]],
    )
    return CalibrationData(
        intrinsics=intrinsics,
        depth_scale=float(data["depth_scale"]),
        camera_serial=str(data["camera_serial"]),
        camera_model=str(data["camera_model"]),
        firmware_version=str(data["firmware_version"]),
    )
