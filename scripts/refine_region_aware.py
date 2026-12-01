"""CLI entrypoint for Phase 6.3D region-aware personalized mesh refinement."""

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
from singleview3d.optimization import refine_region_aware_mesh  # noqa: E402
from singleview3d.optimization.region_aware_diagnostics import (  # noqa: E402
    save_63d_diagnostics,
    save_63d_regional_comparison,
    save_63d_rgb_overlay,
    save_63d_views,
)
from singleview3d.reconstruction import (  # noqa: E402
    MeshData,
    SMPLXModel,
    export_mesh_obj,
    export_mesh_ply,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def _load_obj_vertices(obj_path: Path) -> np.ndarray:
    """Load vertex coordinates from a Wavefront OBJ file."""
    verts: list[list[float]] = []
    with obj_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.strip().split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(verts, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.3D region-aware personalized mesh refinement."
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
        default=85,
        help="Optimization iterations (default: 85).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.refine_region_aware")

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
    p63b_obj_path = outputs_root / session_name / "personalized_mesh" / "personalized_mesh.obj"
    p63c_obj_path = (
        outputs_root / session_name / "personalized_mesh_refined" / "refined_personalized_mesh.obj"
    )
    p63c_disp_path = (
        outputs_root / session_name / "personalized_mesh_refined" / "refined_displacement_field.npy"
    )
    out_dir = outputs_root / session_name / "personalized_mesh_refined_63d"

    for req in (
        mask_path,
        pose_2d_path,
        p63a_params_path,
        p63b_obj_path,
        p63c_obj_path,
        p63c_disp_path,
    ):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    human_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    pose_landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    realsense_3d = _load_realsense_3d_landmarks(pose_3d_path)
    face_result = _load_face_detection(face_2d_path)

    p63a_params = _load_smplx_parameters(p63a_params_path)
    disp_63c = np.load(p63c_disp_path).astype(np.float32)

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=p63a_params.gender)
    shape_base_mesh = model.generate_mesh(p63a_params)

    v_63b = _load_obj_vertices(p63b_obj_path)
    v_63c = _load_obj_vertices(p63c_obj_path)
    part_b_mesh = MeshData(
        vertices=v_63b,
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )
    refined_63c_mesh = MeshData(
        vertices=v_63c,
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )

    res = refine_region_aware_mesh(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=part_b_mesh,
        refined_63c_mesh=refined_63c_mesh,
        displacement_63c=disp_63c,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_landmarks_2d,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=realsense_3d,
        face_result=face_result,
        iterations=args.iterations,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res.refined_63d_mesh, out_dir / "refined_mesh_63d.obj")
    export_mesh_ply(res.refined_63d_mesh, out_dir / "refined_mesh_63d.ply")
    np.save(str(out_dir / "deformation_field.npy"), res.displacement_63d)

    (out_dir / "mesh_quality_metrics.json").write_text(
        json.dumps(res.mesh_quality_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "heldout_validation_metrics.json").write_text(
        json.dumps(res.heldout_validation_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "regional_deformation_metrics.json").write_text(
        json.dumps(res.regional_deformation_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "refinement_loss_history.json").write_text(
        json.dumps(res.loss_history, indent=2), encoding="utf-8"
    )

    save_63d_views(res, out_dir / "refined_views.png")
    save_63d_rgb_overlay(frame.color, res, frame, out_dir / "refined_rgb_overlay.png")
    save_63d_regional_comparison(res, out_dir / "regional_comparison.png")
    save_63d_diagnostics(res, out_dir / "refined_diagnostics.png")

    logger.info("Phase 6.3D outputs saved to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
