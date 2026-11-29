"""Diagnostic script for Intel RealSense D455f detection, profiles, and frames."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from singleview3d.camera import (  # noqa: E402
    CameraError,
    RealSenseCamera,
    detect_realsense_devices,
    list_supported_profiles,
    select_d455f_device,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def main() -> int:
    """Check connected D455f camera, profiles, intrinsics, depth scale, and frame flow."""
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.check_camera")

    logger.info("=== Intel RealSense D455f Camera Check ===")
    devices = detect_realsense_devices()
    if not devices:
        logger.error(
            "No Intel RealSense devices detected. Connect the D455f to a USB 3.x port and retry."
        )
        return 1

    for idx, dev in enumerate(devices, start=1):
        logger.info(
            "Detected Device #%d: %s | S/N: %s | FW: %s | Product Line: %s | USB: %s",
            idx,
            dev.name,
            dev.serial_number,
            dev.firmware_version,
            dev.product_line,
            dev.usb_type,
        )

    try:
        selected = select_d455f_device(devices)
        profiles = list_supported_profiles(selected.serial_number)
        logger.info("Supported color/depth stream profiles (%d total):", len(profiles))
        for prof in profiles:
            logger.info(
                "  %-5s | %4dx%-4d @ %2d FPS | %s",
                prof.stream_type,
                prof.width,
                prof.height,
                prof.fps,
                prof.format,
            )

        with RealSenseCamera(config.camera) as cam:
            intr = cam.intrinsics
            logger.info("Live Depth Scale: %.6f m/unit", cam.depth_scale)
            logger.info(
                "Aligned Color Intrinsics: %dx%d | fx=%.3f, fy=%.3f, cx=%.3f, cy=%.3f | model=%s",
                intr.width,
                intr.height,
                intr.fx,
                intr.fy,
                intr.cx,
                intr.cy,
                intr.distortion_model,
            )
            frame = cam.get_aligned_frame()
            logger.info(
                "Frame verified: #%d | RGB=%s (%s) | Depth=%s (%s) | timestamp=%.2f ms",
                frame.frame_number,
                frame.color.shape,
                frame.color.dtype,
                frame.depth_raw.shape,
                frame.depth_raw.dtype,
                frame.timestamp,
            )
    except CameraError as exc:
        logger.error("Camera check failed: %s", exc)
        return 1

    logger.info("Camera check completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
