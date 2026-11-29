"""Unit tests for RGBDFrame validation, depth conversion, and calibration JSON."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from singleview3d.camera.calibration import (
    CalibrationData,
    CameraIntrinsics,
    intrinsics_from_rs,
    load_calibration_json,
    save_calibration_json,
)
from singleview3d.camera.frames import build_rgbd_frame


def _sample_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        width=848,
        height=480,
        fx=421.5,
        fy=421.2,
        cx=424.0,
        cy=240.0,
        distortion_model="distortion.brown_conrady",
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )


def test_build_rgbd_frame_depth_conversion() -> None:
    """depth_meters equals depth_raw * depth_scale while preserving uint16 depth_raw."""
    color = np.zeros((4, 6, 3), dtype=np.uint8)
    depth_raw = np.array(
        [
            [0, 500, 1000, 1500, 2000, 2500],
            [100, 200, 300, 400, 500, 600],
            [0, 0, 0, 0, 0, 0],
            [1234, 2345, 3456, 4567, 5678, 6789],
        ],
        dtype=np.uint16,
    )
    scale = 0.001
    frame = build_rgbd_frame(
        color=color,
        depth_raw=depth_raw,
        timestamp=12345.6,
        frame_number=42,
        depth_scale=scale,
        intrinsics=_sample_intrinsics(),
        camera_serial="123456789",
    )

    assert frame.depth_raw.dtype == np.uint16
    assert frame.depth_meters.dtype == np.float32
    np.testing.assert_allclose(
        frame.depth_meters, depth_raw.astype(np.float32) * scale, rtol=1e-6
    )


def test_build_rgbd_frame_rejects_non_uint16_depth() -> None:
    """Non-uint16 depth arrays are rejected."""
    color = np.zeros((4, 6, 3), dtype=np.uint8)
    depth_float = np.ones((4, 6), dtype=np.float32)
    with pytest.raises(ValueError, match="uint16"):
        build_rgbd_frame(
            color=color,
            depth_raw=depth_float,
            timestamp=0.0,
            frame_number=1,
            depth_scale=0.001,
            intrinsics=_sample_intrinsics(),
            camera_serial="123",
        )


def test_build_rgbd_frame_rejects_shape_mismatch() -> None:
    """Mismatched color and aligned depth dimensions raise ValueError."""
    color = np.zeros((4, 6, 3), dtype=np.uint8)
    depth_raw = np.ones((4, 8), dtype=np.uint16)
    with pytest.raises(ValueError, match="does not match"):
        build_rgbd_frame(
            color=color,
            depth_raw=depth_raw,
            timestamp=0.0,
            frame_number=1,
            depth_scale=0.001,
            intrinsics=_sample_intrinsics(),
            camera_serial="123",
        )


def test_calibration_json_roundtrip(tmp_path: Path) -> None:
    """CalibrationData serializes to JSON and loads back identically."""
    rs_mock = SimpleNamespace(
        width=848,
        height=480,
        fx=425.1,
        fy=425.3,
        ppx=423.8,
        ppy=239.4,
        model="distortion.inverse_brown_conrady",
        coeffs=[0.1, -0.2, 0.0, 0.0, 0.05],
    )
    intr = intrinsics_from_rs(rs_mock)
    cal = CalibrationData(
        intrinsics=intr,
        depth_scale=0.001,
        camera_serial="D455F-001",
        camera_model="Intel RealSense D455f",
        firmware_version="5.15.1.0",
    )

    out_path = tmp_path / "calibration.json"
    save_calibration_json(cal, out_path)
    loaded = load_calibration_json(out_path)
    assert loaded == cal
