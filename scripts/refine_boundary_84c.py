"""CLI entrypoint for Phase 8.4C anatomical boundary, hand, and waist refinement."""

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
from refine_region_aware import _load_obj_vertices  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.optimization.boundary_refinement_84c import refine_silhouette_boundary_84c  # noqa: E402
from singleview3d.optimization.diagnostics_84c import save_all_84c_visualizations  # noqa: E402
from singleview3d.pose.hand_estimator import HandEstimator  # noqa: E402
from singleview3d.reconstruction import MeshData, SMPLXModel, export_mesh_obj, export_mesh_ply  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 8.4C anatomical boundary, hand detail, and waist refinement."
    )
    parser.add_argument("--session-id", type=str, required=True, help="Session ID (e.g. session_20261130_103027_156).")
    parser.add_argument("--iterations", type=int, default=80, help="Optimization iterations (default: 80).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.refine_boundary_84c")

    session_name = args.session_id
    raw_dir = Path(config.outputs.raw_dir)
    raw_dir = raw_dir if raw_dir.is_absolute() else (PROJECT_ROOT / raw_dir)
    processed_root = Path(config.outputs.processed_dir)
    processed_root = processed_root if processed_root.is_absolute() else (PROJECT_ROOT / processed_root)
    outputs_root = Path(config.outputs.outputs_dir)
    outputs_root = outputs_root if outputs_root.is_absolute() else (PROJECT_ROOT / outputs_root)

    input_dir = raw_dir / session_name
    prob_path = processed_root / session_name / "human_probability.png"
    pose_2d_path = processed_root / session_name / "pose" / "pose_landmarks.json"
    pose_3d_path = processed_root / session_name / "pose" / "pose_landmarks_3d.json"
    comp_mask_path = outputs_root / session_name / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"
    init_params_path = outputs_root / session_name / "full_body_63g" / "initial_fit_63g" / "initial_fit_parameters.json"
    base_obj_path = outputs_root / session_name / "full_body_63g" / "full_body_mesh_63g.obj"
    obj_84b_path = outputs_root / session_name / "boundary_refined_84b" / "refined_mesh_84b.obj"
    out_dir = outputs_root / session_name / "boundary_refined_84c"

    for req in (input_dir, pose_2d_path, comp_mask_path, init_params_path, base_obj_path):
        if not req.exists():
            logger.error("Required input missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    completed_mask = cv2.imread(str(comp_mask_path), cv2.IMREAD_GRAYSCALE) > 0
    prob_map = (
        cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        if prob_path.is_file() else None
    )
    landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    landmarks_3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None

    init_params = _load_smplx_parameters(init_params_path)
    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=init_params.gender)
    shape_base_mesh = model.generate_mesh(init_params)

    baseline_mesh = MeshData(
        vertices=_load_obj_vertices(base_obj_path),
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )
    mesh_84b = (
        MeshData(
            vertices=_load_obj_vertices(obj_84b_path),
            faces=shape_base_mesh.faces.copy(),
            joints=shape_base_mesh.joints.copy(),
            joint_names=shape_base_mesh.joint_names,
        )
        if obj_84b_path.is_file() else None
    )

    res = refine_silhouette_boundary_84c(
        shape_base_mesh=shape_base_mesh,
        baseline_mesh=baseline_mesh,
        frame=frame,
        completed_mask=completed_mask,
        prob_map=prob_map,
        pose_landmarks_2d=landmarks_2d,
        opt_config=config.optimization,
        realsense_3d_landmarks=landmarks_3d,
        hand_estimator=HandEstimator(project_root=PROJECT_ROOT),
        mesh_84b=mesh_84b,
        iterations=args.iterations,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res.refined_mesh, out_dir / "refined_mesh_84c.obj")
    export_mesh_ply(res.refined_mesh, out_dir / "refined_mesh_84c.ply")
    if res.subdivided_mesh is not None:
        export_mesh_obj(res.subdivided_mesh, out_dir / "refined_mesh_84c_subdivided.obj")
    np.save(out_dir / "displacement_field_84c.npy", res.displacement_field)
    (out_dir / "boundary_metrics_84c.json").write_text(json.dumps(res.metrics, indent=2), encoding="utf-8")
    (out_dir / "loss_history_84c.json").write_text(json.dumps(res.loss_history, indent=2), encoding="utf-8")
    save_all_84c_visualizations(frame, res, out_dir, mesh_84b=mesh_84b)
    logger.info("Saved Phase 8.4C outputs to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
