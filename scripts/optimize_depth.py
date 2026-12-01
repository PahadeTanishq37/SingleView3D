"""CLI entrypoint for Phase 6 depth-guided SMPL-X optimization."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_smplx import _load_saved_landmarks_2d  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.optimization import (  # noqa: E402
    DepthGuidedOptimizer,
    save_optimization_diagnostics,
    save_optimization_json_outputs,
    save_point_cloud_ply,
)
from singleview3d.pose import RealSense3DLandmark  # noqa: E402
from singleview3d.reconstruction import (  # noqa: E402
    SMPLXBodyParameters,
    SMPLXModel,
    save_parameters_json,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization import render_mesh_views, view_mesh_interactive  # noqa: E402


def _load_realsense_3d_landmarks(pose_3d_json: Path) -> list[RealSense3DLandmark]:
    if not pose_3d_json.is_file():
        return []
    data = json.loads(pose_3d_json.read_text(encoding="utf-8"))
    landmarks: list[RealSense3DLandmark] = []
    for item in data.get("realsense_3d_landmarks", []):
        xyz = item.get("xyz_m")
        landmarks.append(
            RealSense3DLandmark(
                index=int(item["index"]),
                name=str(item["name"]),
                valid=bool(item["valid"]),
                xyz_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])) if xyz else None,
                depth_sample_count=int(item["depth_sample_count"]),
                median_depth_m=item.get("median_depth_m"),
                depth_dispersion_m=item.get("depth_dispersion_m"),
                inside_segmentation_mask=item.get("inside_segmentation_mask"),
                near_mask_boundary=item.get("near_mask_boundary"),
                flags=list(item.get("flags", [])),
            )
        )
    return landmarks


def _load_smplx_parameters(params_json: Path) -> SMPLXBodyParameters:
    raw = json.loads(params_json.read_text(encoding="utf-8"))
    return SMPLXBodyParameters(
        gender=str(raw["gender"]),
        betas=np.array(raw["betas"], dtype=np.float32),
        global_orient=np.array(raw["global_orient"], dtype=np.float32),
        body_pose=np.array(raw["body_pose"], dtype=np.float32),
        transl=np.array(raw["transl"], dtype=np.float32),
        expression=np.array(raw["expression"], dtype=np.float32),
        jaw_pose=np.array(raw["jaw_pose"], dtype=np.float32),
        left_hand_pose=np.array(raw["left_hand_pose"], dtype=np.float32),
        right_hand_pose=np.array(raw["right_hand_pose"], dtype=np.float32),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6 staged depth-guided SMPL-X optimization on CPU."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    parser.add_argument(
        "--stage1-iters",
        type=int,
        default=None,
        help="Override Stage 1 (global) iterations.",
    )
    parser.add_argument(
        "--stage2-iters",
        type=int,
        default=None,
        help="Override Stage 2 (pose) iterations.",
    )
    parser.add_argument(
        "--stage3-iters",
        type=int,
        default=None,
        help="Override Stage 3 (shape) iterations.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive 3D viewer for the depth-optimized mesh.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.optimize_depth")

    opt_cfg = config.optimization
    if args.stage1_iters is not None:
        opt_cfg = replace(opt_cfg, stage1_iterations=args.stage1_iters)
    if args.stage2_iters is not None:
        opt_cfg = replace(opt_cfg, stage2_iterations=args.stage2_iters)
    if args.stage3_iters is not None:
        opt_cfg = replace(opt_cfg, stage3_iterations=args.stage3_iters)

    input_dir = args.input if args.input.is_absolute() else (PROJECT_ROOT / args.input)
    session_name = input_dir.name

    processed_root = Path(config.outputs.processed_dir)
    if not processed_root.is_absolute():
        processed_root = PROJECT_ROOT / processed_root
    outputs_root = Path(config.outputs.outputs_dir)
    if not outputs_root.is_absolute():
        outputs_root = PROJECT_ROOT / outputs_root

    mask_path = processed_root / session_name / "human_mask.png"
    pose_2d_path = processed_root / session_name / "pose" / "pose_landmarks.json"
    pose_3d_path = processed_root / session_name / "pose" / "pose_landmarks_3d.json"
    smplx_params_path = outputs_root / session_name / "smplx" / "smplx_parameters.json"
    out_dir = outputs_root / session_name / "depth_optimized"

    for req in (mask_path, pose_2d_path, smplx_params_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    mask_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_u8 is None:
        logger.error("Failed to read mask: %s", mask_path)
        return 1
    human_mask = mask_u8 > 0

    landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    realsense_3d = _load_realsense_3d_landmarks(pose_3d_path)
    init_params = _load_smplx_parameters(smplx_params_path)

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=init_params.gender)

    optimizer = DepthGuidedOptimizer(opt_cfg)
    result = optimizer.optimize(
        smplx_model=model,
        frame=frame,
        human_mask=human_mask,
        landmarks_2d=landmarks_2d,
        initial_params=init_params,
        realsense_3d_landmarks=realsense_3d,
    )

    model.export_mesh(
        result.optimized_mesh, output_dir=out_dir, stem="depth_optimized_mesh"
    )
    save_parameters_json(
        result.optimized_params, out_dir / "depth_optimized_parameters.json"
    )
    save_optimization_json_outputs(result, out_dir)
    save_point_cloud_ply(
        result.point_cloud,
        ply_path=out_dir / "human_point_cloud.ply",
        metadata_path=out_dir / "human_point_cloud_metadata.json",
    )
    save_optimization_diagnostics(
        frame=frame,
        human_mask=human_mask,
        result=result,
        output_dir=out_dir,
    )
    render_mesh_views(
        result.optimized_mesh,
        output_path=out_dir / "depth_optimized_views.png",
        title="SMPL-X Depth-Optimized Mesh (Camera Frame)",
        y_down=True,
    )

    logger.info("Phase 6 outputs saved to: %s", out_dir)
    print(f"Depth-optimized outputs saved: {out_dir}")

    if args.show:
        view_mesh_interactive(result.optimized_mesh, y_down=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
