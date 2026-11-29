"""Unit tests for depth preprocessing and session capture storage."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from singleview3d.camera.calibration import CalibrationData, CameraIntrinsics
from singleview3d.camera.frames import build_rgbd_frame
from singleview3d.camera.realsense import DeviceInfo
from singleview3d.preprocessing import preprocess_depth, save_rgbd_capture
from singleview3d.utils.config import PreprocessingConfig


def test_preprocess_depth_masks_zero_and_clips_without_mutating_raw() -> None:
    """Zero depth and out-of-range depths are masked while depth_raw stays untouched."""
    raw = np.array(
        [
            [0, 200, 1000],     # 0m (invalid), 0.2m (<0.3m), 1.0m (valid)
            [3500, 4500, 2500], # 3.5m (valid), 4.5m (>4.0m), 2.5m (valid)
        ],
        dtype=np.uint16,
    )
    raw_copy = raw.copy()

    result = preprocess_depth(
        depth_raw=raw,
        depth_scale=0.001,
        min_depth_m=0.3,
        max_depth_m=4.0,
        clip_depth=True,
        colormap="turbo",
    )

    np.testing.assert_array_equal(raw, raw_copy)
    expected_mask = np.array([[False, False, True], [True, False, True]])
    np.testing.assert_array_equal(result.valid_mask, expected_mask)
    assert result.clipped_depth_meters[0, 0] == 0.0
    assert result.clipped_depth_meters[0, 1] == 0.0
    assert result.clipped_depth_meters[1, 1] == 0.0
    assert np.isclose(result.clipped_depth_meters[0, 2], 1.0)
    assert result.visualization_bgr.shape == (2, 3, 3)
    assert result.visualization_bgr.dtype == np.uint8


def test_save_rgbd_capture_preserves_uint16_and_metadata(tmp_path: Path) -> None:
    """save_rgbd_capture writes all 6 files and preserves exact uint16 depth and RGB."""
    color_rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    color_rgb[:, :, 0] = 200  # Red channel in RGB
    color_rgb[:, :, 2] = 50   # Blue channel in RGB

    depth_raw = np.array(
        [
            [0, 500, 1000, 1500, 2000, 2500],
            [300, 600, 900, 1200, 1800, 2400],
            [400, 800, 1200, 1600, 2000, 3000],
            [500, 1000, 1500, 2000, 2500, 5000],
        ],
        dtype=np.uint16,
    )
    intrinsics = CameraIntrinsics(
        width=6,
        height=4,
        fx=400.0,
        fy=400.0,
        cx=3.0,
        cy=2.0,
        distortion_model="distortion.brown_conrady",
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )
    frame = build_rgbd_frame(
        color=color_rgb,
        depth_raw=depth_raw,
        timestamp=9876.5,
        frame_number=7,
        depth_scale=0.001,
        intrinsics=intrinsics,
        camera_serial="D455F-TEST",
    )
    prep_cfg = PreprocessingConfig(
        min_depth_m=0.3,
        max_depth_m=4.0,
        clip_depth=True,
        colormap="turbo",
    )
    preprocessed = preprocess_depth(
        depth_raw=frame.depth_raw,
        depth_scale=frame.depth_scale,
        min_depth_m=prep_cfg.min_depth_m,
        max_depth_m=prep_cfg.max_depth_m,
        clip_depth=prep_cfg.clip_depth,
        colormap=prep_cfg.colormap,
    )
    cal = CalibrationData(
        intrinsics=intrinsics,
        depth_scale=0.001,
        camera_serial="D455F-TEST",
        camera_model="Intel RealSense D455f",
        firmware_version="5.15.0.0",
    )
    device_info = DeviceInfo(
        name="Intel RealSense D455f",
        serial_number="D455F-TEST",
        firmware_version="5.15.0.0",
        product_line="D400",
        usb_type="3.2",
    )

    session_dir = save_rgbd_capture(
        frame=frame,
        preprocessed=preprocessed,
        calibration=cal,
        device_info=device_info,
        prep_config=prep_cfg,
        output_root=tmp_path,
        prefix="session_",
    )

    assert session_dir.name.startswith("session_")
    for fname in (
        "rgb.png",
        "depth_raw.png",
        "depth_raw.npy",
        "depth_visualization.png",
        "calibration.json",
        "metadata.json",
    ):
        assert (session_dir / fname).is_file()

    loaded_npy = np.load(session_dir / "depth_raw.npy")
    assert loaded_npy.dtype == np.uint16
    np.testing.assert_array_equal(loaded_npy, depth_raw)

    loaded_png = cv2.imread(str(session_dir / "depth_raw.png"), cv2.IMREAD_UNCHANGED)
    assert loaded_png.dtype == np.uint16
    np.testing.assert_array_equal(loaded_png, depth_raw)

    loaded_rgb_bgr = cv2.imread(str(session_dir / "rgb.png"), cv2.IMREAD_COLOR)
    loaded_rgb = cv2.cvtColor(loaded_rgb_bgr, cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(loaded_rgb, color_rgb)

    metadata = json.loads((session_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["camera_serial"] == "D455F-TEST"
    assert metadata["frame_number"] == 7
    assert metadata["depth_scale_m_per_unit"] == 0.001
    assert metadata["depth_stats"]["total_pixels"] == 24
