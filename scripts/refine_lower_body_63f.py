"""CLI entrypoint for Phase 6.3F lower-body geometry recovery & coverage optimization."""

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
from optimize_depth import _load_realsense_3d_landmarks, _load_smplx_parameters  # noqa: E402
from optimize_shape import _load_face_detection  # noqa: E402
from refine_region_aware import _load_obj_vertices  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.optimization.diagnostics_63f import (  # noqa: E402
    save_63f_depth_coverage_visualization,
    save_63f_knee_feet_comparison,
    save_63f_lower_body_comparison,
    save_63f_overlay,
    save_63f_thigh_closeups,
    save_63f_views,
    write_refinement_report_63f,
)
from singleview3d.optimization.lower_body_refinement_63f import refine_lower_body_63f  # noqa: E402
from singleview3d.reconstruction import MeshData, SMPLXModel, export_mesh_obj, export_mesh_ply  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.3F lower-body geometry recovery & coverage optimization."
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
        default=110,
        help="Optimization iterations (default: 110).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.refine_lower_body_63f")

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
    p63a_params_path = outputs_root / session_name / "geometry_refined" / "personalized_shape_parameters.json"
    p63e_obj_path = outputs_root / session_name / "personalized_mesh_refined_63e" / "refined_mesh_63e.obj"
    p63e_disp_path = outputs_root / session_name / "personalized_mesh_refined_63e" / "displacement_field_63e.npy"
    out_dir = outputs_root / session_name / "personalized_mesh_refined_63f"

    for req in (mask_path, pose_2d_path, p63a_params_path, p63e_obj_path, p63e_disp_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    human_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    pose_landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    realsense_3d = _load_realsense_3d_landmarks(pose_3d_path)
    face_result = _load_face_detection(face_2d_path)

    p63a_params = _load_smplx_parameters(p63a_params_path)
    disp_63e = np.load(p63e_disp_path).astype(np.float32)

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=p63a_params.gender)
    shape_base_mesh = model.generate_mesh(p63a_params)

    refined_63e_mesh = MeshData(
        vertices=_load_obj_vertices(p63e_obj_path),
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )

    res = refine_lower_body_63f(
        shape_base_mesh=shape_base_mesh,
        refined_63e_mesh=refined_63e_mesh,
        displacement_63e=disp_63e,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_landmarks_2d,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=realsense_3d,
        face_result=face_result,
        iterations=args.iterations,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res.refined_63f_mesh, out_dir / "refined_mesh_63f.obj")
    export_mesh_ply(res.refined_63f_mesh, out_dir / "refined_mesh_63f.ply")
    np.save(str(out_dir / "displacement_field_63f.npy"), res.displacement_63f)

    (out_dir / "refinement_metrics.json").write_text(
        json.dumps(res.refinement_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "regional_metrics.json").write_text(
        json.dumps(res.regional_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "depth_coverage_metrics.json").write_text(
        json.dumps(res.depth_coverage_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "correspondence_diagnostics.json").write_text(
        json.dumps(res.correspondence_diagnostics, indent=2), encoding="utf-8"
    )
    (out_dir / "loss_history.json").write_text(
        json.dumps(res.loss_history, indent=2), encoding="utf-8"
    )

    save_63f_lower_body_comparison(res, out_dir / "lower_body_comparison.png")
    save_63f_thigh_closeups(res, out_dir / "thigh_closeups.png")
    save_63f_knee_feet_comparison(res, out_dir / "knee_feet_comparison.png")
    save_63f_depth_coverage_visualization(frame.color, res, frame, out_dir / "depth_coverage_visualization.png")
    save_63f_overlay(frame.color, res, frame, out_dir / "refined_overlay.png")
    save_63f_views(res, out_dir / "refined_views.png")
    write_refinement_report_63f(res, out_dir / "refinement_report.md")

    logger.info("Phase 6.3F outputs saved to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
