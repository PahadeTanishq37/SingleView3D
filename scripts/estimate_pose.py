"""CLI entrypoint for Phase 4 pose estimation and RealSense 3D landmark extraction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.pose import PoseError, PoseEstimator, save_pose_outputs  # noqa: E402
from singleview3d.pose.skeleton import draw_2d_skeleton  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate 33 2D/3D human pose landmarks from a saved RGB-D capture."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to saved raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    parser.add_argument(
        "--seg-dir",
        type=Path,
        default=None,
        help="Optional segmentation directory containing human_mask.png (defaults to data/processed/<session>).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display 2D skeleton overlay window after estimation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.estimate_pose")

    input_dir = args.input if args.input.is_absolute() else (PROJECT_ROOT / args.input)
    processed_root = Path(config.outputs.processed_dir)
    if not processed_root.is_absolute():
        processed_root = PROJECT_ROOT / processed_root

    seg_dir = (
        (args.seg_dir if args.seg_dir.is_absolute() else (PROJECT_ROOT / args.seg_dir))
        if args.seg_dir is not None
        else (processed_root / input_dir.name)
    )
    pose_out_dir = processed_root / input_dir.name / "pose"

    estimator = PoseEstimator(config.pose, project_root=PROJECT_ROOT)
    try:
        frame = load_saved_rgbd_frame(input_dir)

        human_mask: np.ndarray | None = None
        mask_path = seg_dir / "human_mask.png"
        if mask_path.is_file():
            mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_img is not None:
                human_mask = mask_img > 0
                logger.info("Using segmentation mask: %s", mask_path)
        else:
            logger.warning(
                "Segmentation mask not found at %s; sampling depth without mask.",
                mask_path,
            )

        result = estimator.estimate_pose(
            rgb=frame.color,
            frame=frame,
            human_mask=human_mask,
        )
        save_pose_outputs(
            rgb=frame.color,
            pose_result=result,
            pose_config=config.pose,
            output_dir=pose_out_dir,
            camera_serial=frame.camera_serial,
            frame_number=frame.frame_number,
        )

        logger.info("Pose outputs saved to: %s", pose_out_dir)
        logger.info(
            "Pose detected=%s | inference=%.2f ms | valid 3D=%d/%d | invalid 3D=%d",
            result.detected,
            result.inference_time_ms,
            result.quality_summary.get("valid_3d_landmarks", 0),
            result.quality_summary.get("total_landmarks", 0),
            result.quality_summary.get("invalid_3d_landmarks", 0),
        )
        print(f"Pose outputs saved: {pose_out_dir}")

        if args.show:
            skel_2d = draw_2d_skeleton(
                rgb=frame.color,
                landmarks_2d=result.landmarks_2d,
                realsense_3d=result.realsense_3d_landmarks or None,
            )
            cv2.imshow("SingleView3D - 2D Pose Landmarks", skel_2d)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    except (FileNotFoundError, PoseError, ValueError, RuntimeError) as exc:
        logger.error("Pose estimation failed: %s", exc)
        return 1
    finally:
        estimator.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
