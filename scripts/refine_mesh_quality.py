"""CLI entrypoint for Phase 6.3C personalized mesh quality refinement."""

from __future__ import annotations

import argparse
import json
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

from generate_smplx import _load_saved_landmarks_2d  # noqa: E402
from optimize_depth import (  # noqa: E402
    _load_realsense_3d_landmarks,
    _load_smplx_parameters,
)
from optimize_shape import _load_face_detection  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.optimization import refine_personalized_mesh_quality  # noqa: E402
from singleview3d.optimization.refinement_diagnostics import (  # noqa: E402
    save_mesh_quality_visualization,
    save_refined_diagnostics,
    save_refined_overlay,
    save_refined_views,
)
from singleview3d.reconstruction import (  # noqa: E402
    MeshData,
    SMPLXModel,
    export_mesh_obj,
    export_mesh_ply,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.3C geometry-preserving refinement and held-out validation."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=75,
        help="Refinement iterations (default: 75).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.refine_mesh_quality")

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
    face_2d_path = outputs_root / session_name / "face_refined" / "face_landmarks_2d.json"
    p63a_params_path = (
        outputs_root / session_name / "geometry_refined" / "personalized_shape_parameters.json"
    )
    disp_path = (
        outputs_root / session_name / "personalized_mesh" / "displacement_field.npy"
    )
    out_dir = outputs_root / session_name / "personalized_mesh_refined"

    for req in (mask_path, pose_2d_path, p63a_params_path, disp_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    human_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    pose_landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    realsense_3d = _load_realsense_3d_landmarks(pose_3d_path)
    face_result = _load_face_detection(face_2d_path)

    p63a_params = _load_smplx_parameters(p63a_params_path)
    init_disp = np.load(disp_path).astype(np.float32)

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=p63a_params.gender)
    shape_base_mesh = model.generate_mesh(p63a_params)
    part_b_mesh = MeshData(
        vertices=(shape_base_mesh.vertices + init_disp).astype(np.float32),
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )

    res = refine_personalized_mesh_quality(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=part_b_mesh,
        initial_displacement=init_disp,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_landmarks_2d,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=realsense_3d,
        face_result=face_result,
        iterations=args.iterations,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res.refined_mesh, out_dir / "refined_personalized_mesh.obj")
    export_mesh_ply(res.refined_mesh, out_dir / "refined_personalized_mesh.ply")
    np.save(out_dir / "refined_displacement_field.npy", res.refined_displacement)

    with (out_dir / "mesh_quality_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(res.mesh_quality_metrics, h, indent=2)
    with (out_dir / "heldout_validation_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(res.heldout_validation_metrics, h, indent=2)
    with (out_dir / "regional_validation_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(res.regional_validation_metrics, h, indent=2)
    with (out_dir / "refinement_loss_history.json").open("w", encoding="utf-8") as h:
        json.dump(res.loss_history, h, indent=2)

    save_refined_views(res, out_dir / "refined_views.png")
    save_refined_overlay(frame.color, res, frame, out_dir / "refined_overlay.png")
    save_mesh_quality_visualization(res, out_dir / "mesh_quality_visualization.png")
    save_refined_diagnostics(res, out_dir / "refined_diagnostics.png")

    logger.info("Phase 6.3C outputs saved to: %s", out_dir)
    print(f"Refined personalized mesh outputs saved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
