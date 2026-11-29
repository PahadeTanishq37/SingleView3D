"""Session-based storage for synchronized RGB-D captures."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from singleview3d.camera.calibration import CalibrationData, save_calibration_json
from singleview3d.camera.frames import RGBDFrame
from singleview3d.camera.realsense import DeviceInfo
from singleview3d.preprocessing.depth import PreprocessedDepth
from singleview3d.utils.config import PreprocessingConfig


def build_capture_metadata(
    frame: RGBDFrame,
    preprocessed: PreprocessedDepth,
    device_info: DeviceInfo,
    prep_config: PreprocessingConfig,
    captured_at_utc: str,
) -> dict[str, Any]:
    """Build structured metadata dictionary for a saved RGB-D capture."""
    total_pixels = int(frame.depth_raw.size)
    valid_pixels = int(np.count_nonzero(preprocessed.valid_mask))
    nonzero_raw_pixels = int(np.count_nonzero(frame.depth_raw > 0))
    valid_ratio = round(valid_pixels / total_pixels, 6) if total_pixels > 0 else 0.0

    return {
        "captured_at_utc": captured_at_utc,
        "camera_model": device_info.name,
        "camera_serial": device_info.serial_number,
        "firmware_version": device_info.firmware_version,
        "usb_type": device_info.usb_type,
        "frame_number": frame.frame_number,
        "device_timestamp_ms": frame.timestamp,
        "depth_scale_m_per_unit": frame.depth_scale,
        "resolution": {
            "width": int(frame.color.shape[1]),
            "height": int(frame.color.shape[0]),
        },
        "preprocessing": {
            "clip_depth": prep_config.clip_depth,
            "min_depth_m": prep_config.min_depth_m,
            "max_depth_m": prep_config.max_depth_m,
            "colormap": prep_config.colormap,
        },
        "depth_stats": {
            "total_pixels": total_pixels,
            "nonzero_raw_pixels": nonzero_raw_pixels,
            "valid_masked_pixels": valid_pixels,
            "valid_pixel_ratio": valid_ratio,
        },
        "files": [
            "rgb.png",
            "depth_raw.png",
            "depth_raw.npy",
            "depth_visualization.png",
            "calibration.json",
            "metadata.json",
        ],
    }


def save_rgbd_capture(
    frame: RGBDFrame,
    preprocessed: PreprocessedDepth,
    calibration: CalibrationData,
    device_info: DeviceInfo,
    prep_config: PreprocessingConfig,
    output_root: Path,
    prefix: str = "session_",
) -> Path:
    """Save RGB, uint16 depth, visualization, calibration, and metadata to a session directory."""
    now = datetime.now(timezone.utc)
    timestamp_slug = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
    session_dir = output_root / f"{prefix}{timestamp_slug}"
    session_dir.mkdir(parents=True, exist_ok=True)

    # Convert RGB -> BGR for OpenCV PNG encoding so saved image preserves true colors.
    rgb_bgr = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(session_dir / "rgb.png"), rgb_bgr):
        raise IOError(f"Failed to write {session_dir / 'rgb.png'}")

    # Preserve exact uint16 depth values in both 16-bit PNG and NumPy .npy formats.
    if not cv2.imwrite(str(session_dir / "depth_raw.png"), frame.depth_raw):
        raise IOError(f"Failed to write {session_dir / 'depth_raw.png'}")

    np.save(session_dir / "depth_raw.npy", frame.depth_raw)

    if not cv2.imwrite(
        str(session_dir / "depth_visualization.png"), preprocessed.visualization_bgr
    ):
        raise IOError(f"Failed to write {session_dir / 'depth_visualization.png'}")

    save_calibration_json(calibration, session_dir / "calibration.json")

    metadata = build_capture_metadata(
        frame=frame,
        preprocessed=preprocessed,
        device_info=device_info,
        prep_config=prep_config,
        captured_at_utc=now.isoformat(),
    )
    with (session_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return session_dir
