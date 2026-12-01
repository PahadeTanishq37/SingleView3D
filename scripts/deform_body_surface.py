"""CLI entrypoint for Phase 6.3 Part B non-rigid human surface deformation."""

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
from singleview3d.optimization import PersonalizedSurfaceDeformer  # noqa: E402
from singleview3d.optimization.deformation_diagnostics import (  # noqa: E402
    save_personalized_diagnostics,
)
from singleview3d.reconstruction import (  # noqa: E402
    SMPLXModel,
    export_mesh_obj,
    export_mesh_ply,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.3 Part B RGB-D guided non-rigid surface deformation."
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
    logger = get_logger("scripts.deform_body_surface")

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
    p62_params_path = (
        outputs_root / session_name / "face_refined" / "face_refined_parameters.json"
    )
    face_2d_path = (
        outputs_root / session_name / "face_refined" / "face_landmarks_2d.json"
    )
    p63a_params_path = (
        outputs_root / session_name / "geometry_refined" / "personalized_shape_parameters.json"
    )
    out_dir = outputs_root / session_name / "personalized_mesh"

    for req in (mask_path, pose_2d_path, p62_params_path, p63a_params_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    human_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    pose_landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    realsense_3d = _load_realsense_3d_landmarks(pose_3d_path)
    face_result = _load_face_detection(face_2d_path)

    p62_params = _load_smplx_parameters(p62_params_path)
    p63a_params = _load_smplx_parameters(p63a_params_path)

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=p63a_params.gender)
    p62_mesh = model.generate_mesh(p62_params)
    base_mesh = model.generate_mesh(p63a_params)

    deformer = PersonalizedSurfaceDeformer(
        config=config.surface_deformation,
        opt_config=config.optimization_refined,
    )
    res = deformer.deform(
        base_mesh=base_mesh,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_landmarks_2d,
        realsense_3d_landmarks=realsense_3d,
        face_result=face_result,
        phase62_mesh=p62_mesh,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res.deformed_mesh, out_dir / "personalized_mesh.obj")
    export_mesh_ply(res.deformed_mesh, out_dir / "personalized_mesh.ply")
    np.save(out_dir / "displacement_field.npy", res.displacement_field)

    with (out_dir / "deformation_parameters.json").open("w", encoding="utf-8") as h:
        json.dump(
            {
                "base_parameters_path": str(p63a_params_path),
                "stage_a_iterations": config.surface_deformation.stage_a_iterations,
                "stage_b_iterations": config.surface_deformation.stage_b_iterations,
                "stage_c_iterations": config.surface_deformation.stage_c_iterations,
                "max_displacement_m": config.surface_deformation.max_displacement_m,
                "face_anchor_weight": config.surface_deformation.face_anchor_weight,
                "hidden_anchor_weight": config.surface_deformation.hidden_anchor_weight,
            },
            h,
            indent=2,
        )
    with (out_dir / "deformation_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(res.metrics, h, indent=2)
    with (out_dir / "deformation_loss_history.json").open("w", encoding="utf-8") as h:
        json.dump(res.loss_history, h, indent=2)

    save_personalized_diagnostics(
        rgb=frame.color,
        result=res,
        frame=frame,
        output_dir=out_dir,
    )

    logger.info("Phase 6.3 Part B outputs saved to: %s", out_dir)
    print(f"Personalized mesh outputs saved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
