"""CLI entrypoint to detect and segment the human subject in a saved RGB-D capture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from singleview3d.camera import build_rgbd_frame, load_calibration_json  # noqa: E402
from singleview3d.preprocessing import (  # noqa: E402
    HumanSegmentation,
    create_segmentation_diagnostic_panel,
    save_segmentation_outputs,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def load_saved_rgbd_frame(session_dir: Path):
    """Load a saved Phase 2 capture session directory into an RGBDFrame."""
    if not session_dir.is_dir():
        raise FileNotFoundError(f"Capture directory not found: {session_dir}")

    rgb_path = session_dir / "rgb.png"
    depth_npy_path = session_dir / "depth_raw.npy"
    depth_png_path = session_dir / "depth_raw.png"
    cal_path = session_dir / "calibration.json"
    meta_path = session_dir / "metadata.json"

    if not rgb_path.is_file() or not cal_path.is_file():
        raise FileNotFoundError(
            f"Capture directory '{session_dir}' is missing rgb.png or calibration.json."
        )

    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise IOError(f"Failed to read RGB image: {rgb_path}")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    if depth_npy_path.is_file():
        depth_raw = np.load(depth_npy_path)
    elif depth_png_path.is_file():
        depth_raw = cv2.imread(str(depth_png_path), cv2.IMREAD_UNCHANGED)
    else:
        raise FileNotFoundError(
            f"Capture directory '{session_dir}' is missing depth_raw.npy and depth_raw.png."
        )

    calibration = load_calibration_json(cal_path)
    timestamp = 0.0
    frame_number = 0
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        timestamp = float(meta.get("device_timestamp_ms", 0.0))
        frame_number = int(meta.get("frame_number", 0))

    return build_rgbd_frame(
        color=rgb,
        depth_raw=depth_raw,
        timestamp=timestamp,
        frame_number=frame_number,
        depth_scale=calibration.depth_scale,
        intrinsics=calibration.intrinsics,
        camera_serial=calibration.camera_serial,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment primary human subject from a saved SingleView3D RGB-D capture."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to saved capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional probability threshold in (0, 1) overriding settings.yaml.",
    )
    parser.add_argument(
        "--person-index",
        type=int,
        default=0,
        help="Zero-based index of detected person sorted by area descending (default: 0).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display diagnostic visualization window after processing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.segment_human")

    input_dir = args.input if args.input.is_absolute() else (PROJECT_ROOT / args.input)
    processed_root = Path(config.outputs.processed_dir)
    if not processed_root.is_absolute():
        processed_root = PROJECT_ROOT / processed_root
    output_dir = processed_root / input_dir.name

    segmenter = HumanSegmentation(config.segmentation, project_root=PROJECT_ROOT)
    try:
        frame = load_saved_rgbd_frame(input_dir)
        result = segmenter.segment(
            frame=frame,
            threshold=args.threshold,
            person_index=args.person_index,
        )
        save_segmentation_outputs(
            frame=frame,
            result=result,
            prep_config=config.preprocessing,
            seg_config=config.segmentation,
            output_dir=output_dir,
        )

        logger.info("Segmentation saved to: %s", output_dir)
        logger.info(
            "Detection: detected=%s | area=%d px | valid_depth=%d px (%.1f%%)",
            result.detection.detected,
            result.detection.pixel_area,
            result.depth_stats["valid_depth_pixels"],
            result.depth_stats["valid_depth_percentage"],
        )
        print(f"Segmentation outputs saved: {output_dir}")

        if args.show:
            panel, _ = create_segmentation_diagnostic_panel(
                frame=frame,
                result=result,
                prep_config=config.preprocessing,
            )
            cv2.imshow("SingleView3D - Human Segmentation Diagnostic", panel)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    except (FileNotFoundError, IndexError, ValueError, RuntimeError) as exc:
        logger.error("Segmentation failed: %s", exc)
        return 1
    finally:
        segmenter.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
