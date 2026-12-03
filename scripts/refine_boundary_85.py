"""CLI entrypoint for Phase 8.5 anatomically constrained boundary optimization."""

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
from singleview3d.optimization.boundary_refinement_85 import refine_silhouette_boundary_85  # noqa: E402
from singleview3d.optimization.diagnostics_85 import save_all_85_visualizations  # noqa: E402
from singleview3d.pose.hand_estimator import HandEstimator  # noqa: E402
from singleview3d.reconstruction import MeshData, SMPLXModel, export_mesh_obj, export_mesh_ply  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 8.5 anatomically constrained boundary optimization."
    )
    parser.add_argument("--session-id", type=str, required=True, help="Session ID.")
    parser.add_argument("--iterations", type=int, default=60, help="Optimization iterations (default: 60).")
    return parser.parse_args()


def _write_session_report(session_id: str, metrics: dict, out_dir: Path) -> None:
    b, c, r85 = metrics["baseline"], metrics["refined_84c"], metrics["refined_85"]
    t = metrics["timing"]
    lines = [
        f"# Phase 8.5 Validation Report — `{session_id}`",
        "",
        f"- Runtime: `{t['total_sec']} s` (obs `{t['observation_extraction_sec']} s`, hand `{t['hand_inference_ms']} ms`, opt `{t['optimization_sec']} s`, peak mem `{t['peak_memory_mb']} MB`)",
        f"- Global Silhouette (Base -> 8.4C -> 8.5): Recall `{b['silhouette_recall']} -> {c['silhouette_recall']} -> {r85['silhouette_recall']}`, Precision `{b['silhouette_precision']} -> {c['silhouette_precision']} -> {r85['silhouette_precision']}`, IoU `{b['silhouette_iou']} -> {c['silhouette_iou']} -> {r85['silhouette_iou']}`",
        f"- Boundary 3 px Prec / Rec: `{b['boundary_precision_3px']}/{b['boundary_recall_3px']} -> {c['boundary_precision_3px']}/{c['boundary_recall_3px']} -> {r85['boundary_precision_3px']}/{r85['boundary_recall_3px']}`",
        f"- Depth MAE / RMSE: `{b['depth_mae_m']} / {b['depth_rmse_m']} m -> {c['depth_mae_m']} / {c['depth_rmse_m']} m -> {r85['depth_mae_m']} / {r85['depth_rmse_m']} m`",
        f"- Max Neighbor Jump: `8.4C {c['nbr_jump_max_mm']} mm -> 8.5 {r85['nbr_jump_max_mm']} mm` (`self_fold_count: {r85['self_fold_count']}`)",
        "",
        "## Waist & Hip Torso-Only Comparison",
    ]
    for band, vals in r85["waist_hips"].items():
        lines.append(
            f"- `{band}`: obs_w=`{vals['obs_width_m']}` m, 8.5_w=`{vals['mesh_width_m']}` m | obs_front_z=`{vals['obs_front_z_m']}` m, 8.5_front_z=`{vals['mesh_front_z_m']}` m"
        )
    lines.append("")
    lines.append("## Per-Hand Summary")
    for side, hv in r85["hands"].items():
        lines.append(
            f"- `{side}`: valid_depth=`{hv['valid_depth_count']}/21 ({hv['valid_depth_pct']}%)`, 2D_err=`{hv['reproj_2d_mean_px']} px`, 3D_err=`{hv['err_3d_mean_mm']} mm`, sil_rec=`{hv['silhouette_recall']}`"
        )
    (out_dir / "phase_85_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.refine_boundary_85")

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
    obj_84c_path = outputs_root / session_name / "boundary_refined_84c" / "refined_mesh_84c.obj"
    out_dir = outputs_root / session_name / "boundary_refined_85"

    for req in (input_dir, pose_2d_path, comp_mask_path, init_params_path, base_obj_path, obj_84c_path):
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
    input_84c_mesh = MeshData(
        vertices=_load_obj_vertices(obj_84c_path),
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

    res = refine_silhouette_boundary_85(
        shape_base_mesh=shape_base_mesh,
        baseline_mesh=baseline_mesh,
        input_84c_mesh=input_84c_mesh,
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
    export_mesh_obj(res.refined_mesh, out_dir / "refined_mesh_85.obj")
    export_mesh_ply(res.refined_mesh, out_dir / "refined_mesh_85.ply")
    if res.subdivided_mesh is not None:
        export_mesh_obj(res.subdivided_mesh, out_dir / "refined_mesh_85_subdivided.obj")
    np.save(out_dir / "displacement_field_85.npy", res.displacement_field)

    (out_dir / "boundary_metrics_85.json").write_text(json.dumps(res.metrics, indent=2), encoding="utf-8")
    (out_dir / "regional_metrics_85.json").write_text(
        json.dumps({k: res.metrics[k]["regional"] for k in ("baseline", "refined_84b", "refined_84c", "refined_85") if res.metrics[k]}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "waist_hip_metrics_85.json").write_text(
        json.dumps({k: res.metrics[k]["waist_hips"] for k in ("baseline", "refined_84b", "refined_84c", "refined_85") if res.metrics[k]}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "hand_metrics_85.json").write_text(
        json.dumps({k: res.metrics[k]["hands"] for k in ("baseline", "refined_84b", "refined_84c", "refined_85") if res.metrics[k]}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "mesh_quality_85.json").write_text(
        json.dumps({"mesh_quality_85": res.metrics["mesh_quality_85"], "mesh_resolution_audit": res.metrics["mesh_resolution_audit"], "subdivided_topology": res.metrics["subdivided_topology"]}, indent=2),
        encoding="utf-8",
    )
    _write_session_report(session_name, res.metrics, out_dir)
    save_all_85_visualizations(frame, res, out_dir, mesh_84b=mesh_84b)
    logger.info("Saved Phase 8.5 outputs to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
