"""CLI entrypoint for Phase 8.1 full-body observed & reconstructed point cloud generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from optimize_depth import _load_realsense_3d_landmarks  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.reconstruction import load_obj_geometry  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization import (  # noqa: E402
    SUPPORTED_POINT_COUNTS,
    build_full_body_point_clouds,
    export_point_cloud_bundle,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Phase 8.1 observed and full-body reconstructed 3D point clouds."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=100_000,
        choices=SUPPORTED_POINT_COUNTS,
        help="Number of reconstructed surface points to sample (default: 100000).",
    )
    parser.add_argument(
        "--depth-tolerance",
        type=float,
        default=0.04,
        help="Depth tolerance in metres for observed-vs-inferred classification (default: 0.04).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic sampling seed (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.generate_point_cloud")

    input_dir = args.input if args.input.is_absolute() else (PROJECT_ROOT / args.input)
    session_name = input_dir.name

    processed_root = Path(config.outputs.processed_dir)
    if not processed_root.is_absolute():
        processed_root = PROJECT_ROOT / processed_root
    outputs_root = Path(config.outputs.outputs_dir)
    if not outputs_root.is_absolute():
        outputs_root = PROJECT_ROOT / outputs_root

    # Prefer Phase 6.3G full_body_63g outputs, fallback to Phase 6.3F + processed mask
    p63g_mesh = outputs_root / session_name / "full_body_63g" / "full_body_mesh_63g.obj"
    p63f_mesh = outputs_root / session_name / "personalized_mesh_refined_63f" / "refined_mesh_63f.obj"
    mesh_path = p63g_mesh if p63g_mesh.is_file() else p63f_mesh
    if not mesh_path.is_file():
        logger.error("Final personalized mesh not found at %s or %s", p63g_mesh, p63f_mesh)
        return 1

    p63g_mask = outputs_root / session_name / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"
    proc_mask = processed_root / session_name / "human_mask.png"
    mask_path = p63g_mask if p63g_mask.is_file() else proc_mask
    if not mask_path.is_file():
        logger.error("Human mask not found at %s or %s", p63g_mask, proc_mask)
        return 1

    pose_3d_path = processed_root / session_name / "pose" / "pose_landmarks_3d.json"
    frame = load_saved_rgbd_frame(input_dir)
    human_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    landmarks_3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None
    mesh = load_obj_geometry(mesh_path)

    res = build_full_body_point_clouds(
        frame=frame,
        human_mask=human_mask,
        mesh=mesh,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=landmarks_3d,
        num_points=args.num_points,
        depth_tolerance_m=args.depth_tolerance,
        seed=args.seed,
        session_id=session_name,
        source_mesh_path=str(mesh_path),
        source_rgb_path=str(input_dir / "rgb.png"),
        source_depth_path=str(input_dir / "depth_raw.npy"),
    )

    out_dir = outputs_root / session_name / "point_cloud_63h"
    export_point_cloud_bundle(res, out_dir)
    m = res.reconstructed.metadata
    logger.info(
        "Phase 8.1 exported to %s | observed=%d | reconstructed=%d | obs_supported=%d (%.1f%%) | inferred=%d (%.1f%%) | runtime=%.2fs",
        out_dir,
        m["observed_point_count"],
        m["reconstructed_point_count"],
        m["observed_supported_count"],
        m["observed_supported_pct"],
        m["inferred_count"],
        m["inferred_pct"],
        m["runtime_sec"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
