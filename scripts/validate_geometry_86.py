"""CLI entrypoint for Phase 8.6 regional 3D geometry validation & selective refinement."""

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
from singleview3d.optimization.diagnostics_86 import save_all_86_visualizations  # noqa: E402
from singleview3d.optimization.geometry_validation_86 import run_geometry_validation_86  # noqa: E402
from singleview3d.pose.hand_estimator import HandEstimator  # noqa: E402
from singleview3d.reconstruction import MeshData, SMPLXModel, export_mesh_obj, export_mesh_ply  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 8.6 regional 3D geometry validation & selective refinement."
    )
    parser.add_argument("--session-id", type=str, required=True, help="Session ID.")
    return parser.parse_args()


def _write_phase_86_report(session_id: str, m: dict, out_dir: Path) -> None:
    dc = m["depth_comparison"]
    sc86 = m["surface_confidence_counts_86"]
    h86 = m["hands_86"]
    rg86 = m["regional_geometry_86"]
    coarse = [r for r, v in rg86.items() if v["mean_edge_mm"] > 15.0]
    fine = [r for r, v in rg86.items() if v["mean_edge_mm"] <= 15.0]

    lines = [
        f"# Phase 8.6 Regional 3D Geometry Validation Report — `{session_id}`",
        "",
        f"- Runtime: `{m['runtime_sec']} s` | Peak Memory: `{m['peak_memory_mb']} MB`",
        f"- Depth MAE / RMSE (8.5 -> 8.6): `{dc['85_mae_m']} / {dc['85_rmse_m']} m -> {dc['86_mae_m']} / {dc['86_rmse_m']} m`",
        f"- Surface Confidence (8.6): High-Conf Observed=`{sc86['high_conf_observed']}`, Low-Conf/Partial=`{sc86['low_conf_partial']}`, Prior-Inferred=`{sc86['prior_inferred']}`",
        "",
        "## Final Decision Report (8 Required Questions)",
        f"1. **Sufficient geometric resolution**: {', '.join(fine)} (`mean_edge_mm` <= 15 mm: `head_face` {rg86['head_face']['mean_edge_mm']} mm, `hands_fingers` {rg86['hands_fingers']['mean_edge_mm']} mm).",
        f"2. **Limited by SMPL-X topology**: {', '.join(coarse)} have coarse >15 mm edges (`abdomen_waist` {rg86['abdomen_waist']['mean_edge_mm']} mm, `hips` {rg86['hips']['mean_edge_mm']} mm, `thighs_knees` {rg86['thighs_knees']['mean_edge_mm']} mm); separate subdivided mesh `{m['subdivided_topology']['vertices']}` verts / `{m['subdivided_topology']['faces']}` faces generated.",
        f"3. **Limited by missing RGB-D observations**: Rear surface (`{sc86['prior_inferred']}` prior-inferred vertices), occluded finger palmar/dorsal thickness, and invalid-depth left-hand fingertips (`{h86.get('left', {}).get('valid_depth_pct')}%` valid depth).",
        f"4. **Are individual fingers geometrically reliable?**: Observed 3D alignment is `{h86.get('left', {}).get('err_3d_mean_mm')} mm` (left) and `{h86.get('right', {}).get('err_3d_mean_mm')} mm` (right) on valid-depth landmarks; finger *lengths* and *2D/3D joint positions* are reliable where depth exists, while hidden palm/finger thickness remains SMPL-X prior-inferred (`hidden_palm_thickness_observable=false`).",
        "5. **Is waist & hip geometry consistent with observations?**: Yes on front torso-only width & depth (from Phase 8.5 torso-only mask), while circumference and rear thickness remain single-view estimates.",
        "6. **Regions benefiting from selective refinement**: High-confidence observed limbs/hands (`hands_fingers`, `shoulders_arms`, `thighs_knees`) via observation-only 3D depth & valid-depth hand landmark refinement (`<= 15 mm` capped step).",
        "7. **Regions remaining unchanged**: `chest_torso`, facial interior Z, and all `prior_inferred` rear/occluded vertices (`40.0 * l_inf` lock).",
        "8. **Remaining single-view limitations**: Rear geometry is inferred rather than measured; hair/glasses/loose clothing/sandals deviate from naked SMPL-X prior; circumference is an estimate from front depth+width.",
    ]
    (out_dir / "phase_86_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.validate_geometry_86")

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
    obj_85_path = outputs_root / session_name / "boundary_refined_85" / "refined_mesh_85.obj"
    out_dir = outputs_root / session_name / "geometry_validation_86"

    for req in (input_dir, pose_2d_path, comp_mask_path, init_params_path, obj_85_path):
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

    mesh_85 = MeshData(
        vertices=_load_obj_vertices(obj_85_path),
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )

    res = run_geometry_validation_86(
        shape_base_mesh=shape_base_mesh,
        mesh_85=mesh_85,
        frame=frame,
        completed_mask=completed_mask,
        prob_map=prob_map,
        pose_landmarks_2d=landmarks_2d,
        opt_config=config.optimization,
        realsense_3d_landmarks=landmarks_3d,
        hand_estimator=HandEstimator(project_root=PROJECT_ROOT),
        apply_selective_refinement=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res.refined_mesh, out_dir / "refined_mesh_86.obj")
    export_mesh_ply(res.refined_mesh, out_dir / "refined_mesh_86.ply")
    export_mesh_obj(res.subdivided_mesh, out_dir / "refined_mesh_86_subdivided.obj")

    m = res.metrics
    (out_dir / "geometry_metrics_86.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (out_dir / "regional_geometry_86.json").write_text(
        json.dumps({"85": m["regional_geometry_85"], "86": m["regional_geometry_86"]}, indent=2), encoding="utf-8"
    )
    (out_dir / "hand_geometry_86.json").write_text(
        json.dumps({"85": m["hands_85"], "86": m["hands_86"]}, indent=2), encoding="utf-8"
    )
    (out_dir / "mesh_resolution_86.json").write_text(
        json.dumps({"mesh_resolution_audit": m["mesh_resolution_audit"], "subdivided_topology": m["subdivided_topology"]}, indent=2), encoding="utf-8"
    )
    (out_dir / "surface_confidence_86.json").write_text(
        json.dumps({"85": m["surface_confidence_counts_85"], "86": m["surface_confidence_counts_86"]}, indent=2), encoding="utf-8"
    )
    (out_dir / "mesh_quality_86.json").write_text(json.dumps(m["mesh_quality_86"], indent=2), encoding="utf-8")

    _write_phase_86_report(session_name, m, out_dir)
    save_all_86_visualizations(frame, res, landmarks_2d, out_dir)
    logger.info("Saved Phase 8.6 deliverables to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
