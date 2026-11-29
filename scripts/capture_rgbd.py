"""Interactive live RGB-D preview and single-frame capture script."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from singleview3d.camera import CameraError, RealSenseCamera  # noqa: E402
from singleview3d.preprocessing import preprocess_depth, save_rgbd_capture  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402

WINDOW_NAME = "SingleView3D - Live RGB-D Preview (SPACE: Capture, Q/ESC: Exit)"


def main() -> int:
    """Display live RGB and depth preview; save synchronized capture on SPACE."""
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.capture_rgbd")

    output_root = Path(config.outputs.raw_dir)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    try:
        with RealSenseCamera(config.camera) as cam:
            calibration = cam.get_calibration_data()
            logger.info(
                "Live preview started. Press SPACE to capture, Q or ESC to exit."
            )

            prev_time = time.perf_counter()
            fps_display = 0.0

            try:
                while True:
                    frame = cam.get_aligned_frame()
                    preprocessed = preprocess_depth(
                        depth_raw=frame.depth_raw,
                        depth_scale=frame.depth_scale,
                        min_depth_m=config.preprocessing.min_depth_m,
                        max_depth_m=config.preprocessing.max_depth_m,
                        clip_depth=config.preprocessing.clip_depth,
                        colormap=config.preprocessing.colormap,
                    )

                    now = time.perf_counter()
                    dt = now - prev_time
                    prev_time = now
                    if dt > 0:
                        fps_display = 0.9 * fps_display + 0.1 * (1.0 / dt)

                    rgb_bgr = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
                    combined = np.hstack((rgb_bgr, preprocessed.visualization_bgr))
                    cv2.putText(
                        combined,
                        f"FPS: {fps_display:.1f} | SPACE: Capture | Q/ESC: Exit",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(WINDOW_NAME, combined)

                    key = cv2.waitKey(1) & 0xFF
                    if key == 32:  # SPACE
                        session_dir = save_rgbd_capture(
                            frame=frame,
                            preprocessed=preprocessed,
                            calibration=calibration,
                            device_info=cam.device_info,
                            prep_config=config.preprocessing,
                            output_root=output_root,
                            prefix=config.outputs.capture_prefix,
                        )
                        logger.info("Saved RGB-D capture to: %s", session_dir)
                        print(f"Capture saved: {session_dir}")
                    elif key in (27, ord("q"), ord("Q")):
                        logger.info("Exit requested by user.")
                        break
            finally:
                cv2.destroyAllWindows()
    except CameraError as exc:
        logger.error("Capture failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
