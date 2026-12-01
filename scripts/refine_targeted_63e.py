"""CLI entrypoint for Phase 6.3E targeted surface & clothing contour refinement."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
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
from singleview3d.optimization.diagnostics_63e import (  # noqa: E402
    save_63e_depth_residual_heatmap,
    save_63e_mesh_quality_diagnostics,
    save_63e_overlay,
    save_63e_regional_comparison,
    save_63e_views,
    write_refinement_report_63e,
)
from singleview3d.optimization.targeted_refinement_63e import refine_targeted_surface_63e  # noqa: E402
from singleview3d.reconstruction import MeshData, SMPLXModel, export_mesh_obj, export_mesh_ply  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.3E targeted surface & clothing contour refinement."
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
        default=90,
        help="Optimization iterations (default: 90).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.refine_targeted_63e")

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
    p63b_obj_path = outputs_root / session_name / "personalized_mesh" / "personalized_mesh.obj"
    p63c_obj_path = outputs_root / session_name / "personalized_mesh_refined" / "refined_personalized_mesh.obj"
    p63d_obj_path = outputs_root / session_name / "personalized_mesh_refined_63d" / "refined_mesh_63d.obj"
    p63d_disp_path = outputs_root / session_name / "personalized_mesh_refined_63d" / "deformation_field.npy"
    out_dir = outputs_root / session_name / "personalized_mesh_refined_63e"

    for req in (mask_path, pose_2d_path, p63a_params_path, p63b_obj_path, p63c_obj_path, p63d_obj_path, p63d_disp_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    human_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    pose_landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    realsense_3d = _load_realsense_3d_landmarks(pose_3d_path)
    face_result = _load_face_detection(face_2d_path)

    p63a_params = _load_smplx_parameters(p63a_params_path)
    disp_63d = np.load(p63d_disp_path).astype(np.float32)

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=p63a_params.gender)
    shape_base_mesh = model.generate_mesh(p63a_params)

    def _mesh(verts: np.ndarray) -> MeshData:
        return MeshData(
            vertices=verts,
            faces=shape_base_mesh.faces.copy(),
            joints=shape_base_mesh.joints.copy(),
            joint_names=shape_base_mesh.joint_names,
        )

    res = refine_targeted_surface_63e(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=_mesh(_load_obj_vertices(p63b_obj_path)),
        refined_63c_mesh=_mesh(_load_obj_vertices(p63c_obj_path)),
        refined_63d_mesh=_mesh(_load_obj_vertices(p63d_obj_path)),
        displacement_63d=disp_63d,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_landmarks_2d,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=realsense_3d,
        face_result=face_result,
        iterations=args.iterations,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res.refined_63e_mesh, out_dir / "refined_mesh_63e.obj")
    export_mesh_ply(res.refined_63e_mesh, out_dir / "refined_mesh_63e.ply")
    np.save(str(out_dir / "displacement_field_63e.npy"), res.displacement_63e)

    (out_dir / "refinement_parameters.json").write_text(
        json.dumps(res.refinement_parameters, indent=2), encoding="utf-8"
    )
    (out_dir / "refinement_metrics.json").write_text(
        json.dumps(res.refinement_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "regional_validation_metrics.json").write_text(
        json.dumps(res.regional_validation_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "correspondence_diagnostics.json").write_text(
        json.dumps(asdict(res.correspondence_diagnostics), indent=2), encoding="utf-8"
    )
    (out_dir / "loss_history.json").write_text(
        json.dumps(res.loss_history, indent=2), encoding="utf-8"
    )

    save_63e_overlay(frame.color, res, frame, out_dir / "refined_overlay.png")
    save_63e_views(res, out_dir / "refined_views.png")
    save_63e_regional_comparison(res, out_dir / "regional_comparison.png")
    save_63e_depth_residual_heatmap(frame.color, res, frame, out_dir / "depth_residual_heatmap.png")
    save_63e_mesh_quality_diagnostics(res, out_dir / "mesh_quality_diagnostics.png")
    write_refinement_report_63e(res, out_dir / "refinement_report.md")

    logger.info("Phase 6.3E outputs saved to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
