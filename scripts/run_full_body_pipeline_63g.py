"""Phase 6.3G: Full-body SMPL-X initialization + checkpoint + surface refinement runner."""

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
from optimize_depth import _load_realsense_3d_landmarks  # noqa: E402
from optimize_shape import _load_face_detection  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.optimization import (  # noqa: E402
    PersonalizedSurfaceDeformer,
    refine_head_and_face,
    refine_personalized_mesh_quality,
    refine_region_aware_mesh,
)
from singleview3d.optimization.diagnostics_63f import (  # noqa: E402
    save_63f_overlay,
    save_63f_views,
    write_refinement_report_63f,
)
from singleview3d.optimization.lower_body_refinement_63f import refine_lower_body_63f  # noqa: E402
from singleview3d.optimization.targeted_refinement_63e import refine_targeted_surface_63e  # noqa: E402
from singleview3d.reconstruction import SMPLXModel, export_mesh_obj, export_mesh_ply, save_parameters_json  # noqa: E402
from singleview3d.reconstruction.full_body_initializer import FullBodySMPLXInitializer  # noqa: E402
from singleview3d.reconstruction.initial_fit_diagnostics import save_initial_fit_diagnostics  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.3G full-body initialization, checkpoint, and surface refinement."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_full_body_pipeline_63g")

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
    out_dir = outputs_root / session_name / "full_body_63g"
    ckpt_dir = out_dir / "initial_fit_63g"

    for req in (mask_path, pose_2d_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    landmarks_3d = _load_realsense_3d_landmarks(pose_3d_path)
    face_path = outputs_root / session_name / "face_refined" / "face_landmarks_2d.json"
    face_result = _load_face_detection(face_path) if face_path.is_file() else None

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=config.smplx.gender)

    initializer = FullBodySMPLXInitializer(config.optimization_refined)
    init_res = initializer.fit_and_validate(
        smplx_model=model,
        frame=frame,
        raw_human_mask=raw_mask,
        landmarks_2d=landmarks_2d,
        realsense_3d_landmarks=landmarks_3d,
        face_result=face_result,
        strict_checkpoint=False,
    )

    save_initial_fit_diagnostics(
        frame, raw_mask, landmarks_2d, landmarks_3d, init_res, ckpt_dir
    )
    export_mesh_obj(init_res.mesh, ckpt_dir / "initial_fit_mesh.obj")
    save_parameters_json(init_res.params, ckpt_dir / "initial_fit_parameters.json")
    cv2.imwrite(str(ckpt_dir / "completed_human_mask.png"), (init_res.completed_mask.astype(np.uint8) * 255))

    if not init_res.passed:
        logger.error("Initial fit validation checkpoint FAILED: %s", init_res.failure_reasons)
        return 2

    # Checkpoint PASSED: proceed cleanly with face (if detected) + surface refinement using completed_mask
    full_mask = init_res.completed_mask
    if face_result is not None and face_result.detected:
        face_res = refine_head_and_face(
            smplx_model=model,
            frame=frame,
            human_mask=full_mask,
            face_result=face_result,
            pose_landmarks_2d=landmarks_2d,
            base_params=init_res.params,
            iterations=60,
        )
        shape_base_mesh = face_res.refined_mesh
    else:
        shape_base_mesh = init_res.mesh

    deformer = PersonalizedSurfaceDeformer(config.surface_deformation, config.optimization_refined)
    res_b = deformer.deform(
        base_mesh=shape_base_mesh,
        frame=frame,
        human_mask=full_mask,
        pose_landmarks_2d=landmarks_2d,
        realsense_3d_landmarks=landmarks_3d,
        face_result=face_result,
    )
    res_c = refine_personalized_mesh_quality(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=res_b.deformed_mesh,
        initial_displacement=res_b.displacement_field,
        frame=frame,
        human_mask=full_mask,
        pose_landmarks_2d=landmarks_2d,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=landmarks_3d,
        face_result=face_result,
        iterations=65,
    )
    res_d = refine_region_aware_mesh(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=res_b.deformed_mesh,
        refined_63c_mesh=res_c.refined_mesh,
        displacement_63c=res_c.refined_displacement,
        frame=frame,
        human_mask=full_mask,
        pose_landmarks_2d=landmarks_2d,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=landmarks_3d,
        face_result=face_result,
        iterations=75,
    )
    res_e = refine_targeted_surface_63e(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=res_b.deformed_mesh,
        refined_63c_mesh=res_c.refined_mesh,
        refined_63d_mesh=res_d.refined_63d_mesh,
        displacement_63d=res_d.displacement_63d,
        frame=frame,
        human_mask=full_mask,
        pose_landmarks_2d=landmarks_2d,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=landmarks_3d,
        face_result=face_result,
        iterations=85,
    )
    res_f = refine_lower_body_63f(
        shape_base_mesh=shape_base_mesh,
        refined_63e_mesh=res_e.refined_63e_mesh,
        displacement_63e=res_e.displacement_63e,
        frame=frame,
        human_mask=full_mask,
        pose_landmarks_2d=landmarks_2d,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=landmarks_3d,
        face_result=face_result,
        iterations=95,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res_f.refined_63f_mesh, out_dir / "full_body_mesh_63g.obj")
    export_mesh_ply(res_f.refined_63f_mesh, out_dir / "full_body_mesh_63g.ply")
    (out_dir / "refinement_metrics_63g.json").write_text(
        json.dumps(res_f.refinement_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "regional_metrics_63g.json").write_text(
        json.dumps(res_f.regional_metrics, indent=2), encoding="utf-8"
    )
    save_63f_overlay(frame.color, res_f, frame, out_dir / "full_body_overlay_63g.png")
    save_63f_views(res_f, out_dir / "full_body_views_63g.png")
    write_refinement_report_63f(res_f, out_dir / "full_body_report_63g.md")

    logger.info("Phase 6.3G full-body pipeline saved to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
