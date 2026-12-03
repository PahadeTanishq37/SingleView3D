"""CLI runner for Phase 8.9 identity-preserving RGB-textured reconstruction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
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
from singleview3d.geometry.face_recovery_89 import recover_facial_detail_89  # noqa: E402
from singleview3d.geometry.mesh_quality_88 import evaluate_mesh_quality_88  # noqa: E402
from singleview3d.geometry.mesh_smoothing_88 import compare_smoothing_methods_88  # noqa: E402
from singleview3d.geometry.point_cloud_enhance_89 import (  # noqa: E402
    EnhancedPointCloud89,
    enhance_observed_point_cloud_89,
    save_enhanced_point_cloud_ply,
)
from singleview3d.geometry.texture_projection_89 import (  # noqa: E402
    TexturedMeshResult89,
    export_textured_mesh_obj,
    export_textured_mesh_ply,
    project_rgb_texture_to_mesh,
)
from singleview3d.optimization.boundary_refinement_84b import build_boundary_confidence_map  # noqa: E402
from singleview3d.optimization.geometry_validation_86 import classify_surface_observation_confidence  # noqa: E402
from singleview3d.optimization.region_aware_refinement import partition_13_anatomical_regions  # noqa: E402
from singleview3d.pose.face_estimator import FaceEstimator  # noqa: E402
from singleview3d.reconstruction import MeshData, SMPLXModel  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization.reconstruction_ui_89 import (  # noqa: E402
    SplitViewReconstructionUI89,
    SplitViewUI89State,
    render_split_view_89_screenshot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 8.9 RGB-textured reconstruction & facial recovery.")
    parser.add_argument("--session-id", type=str, required=True, help="Session ID.")
    parser.add_argument("--launch-ui", action="store_true", help="Open two-panel interactive Open3D UI.")
    return parser.parse_args()


def _save_89_visuals(
    frame: Any,
    tex_res: TexturedMeshResult89,
    pcd_res: EnhancedPointCloud89,
    surf_conf: np.ndarray,
    roi_bbox: tuple[int, int, int, int],
    face_prot: np.ndarray,
    sid: str,
    out_dir: Path,
) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    verts = tex_res.mesh.vertices
    cols = tex_res.vertex_colors_rgb.astype(np.float32) / 255.0

    # 1. Full-body textured reconstruction
    fig = plt.figure(figsize=(7, 7), dpi=130)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.scatter(verts[:, 0], verts[:, 2], -verts[:, 1], c=cols, s=3.2)
    ax.view_init(elev=6, azim=-90)
    ax.set_title(f"Full-Body RGB-Textured Mesh ({tex_res.stats['visible_rgb_coverage_pct']}% visible RGB)")
    fig.tight_layout(); fig.savefig(str(out_dir / "01_full_body_textured_89.png"), dpi=130); plt.close(fig)

    # 2. Facial close-up (RGB crop vs Textured 3D Face)
    x0, y0, x1, y1 = roi_bbox
    fv = verts[face_prot]
    fc = cols[face_prot]
    fig = plt.figure(figsize=(12, 5), dpi=130)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(frame.color[max(0, y0):y1, max(0, x0):x1])
    ax1.set_title(f"Original Face Crop ({x1 - x0}x{y1 - y0} px)"); ax1.axis("off")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.scatter(fv[:, 0], fv[:, 2], -fv[:, 1], c=fc, s=14.0)
    ax2.view_init(elev=6, azim=-90); ax2.set_title("Textured 3D Facial Region (8.9)")
    fig.tight_layout(); fig.savefig(str(out_dir / "02_facial_closeup_89.png"), dpi=130); plt.close(fig)

    # 3. Original RGB versus reconstructed appearance (Split View)
    h, w = frame.color.shape[:2]
    st = SplitViewUI89State(sid, f"{w} x {h}", "Loaded (D455f Aligned RGB-D)", render_mode="textured")
    render_split_view_89_screenshot(frame.color, tex_res, roi_bbox, st, out_dir / "03_rgb_vs_reconstructed_split_89.png")

    # 4. RGB point cloud before and after filtering
    fig = plt.figure(figsize=(12, 5), dpi=130)
    for idx, (pts, pcols, lbl) in enumerate((
        (pcd_res.raw_points, pcd_res.raw_colors, f"Before Filtering ({pcd_res.stats['raw_points']} pts)"),
        (pcd_res.points, pcd_res.colors, f"After Edge+SOR ({pcd_res.stats['filtered_points']} pts, -{pcd_res.stats['rejected_pct']}%)"),
    ), 1):
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        if pts.shape[0] > 0:
            ax.scatter(pts[::2, 0], pts[::2, 2], -pts[::2, 1], c=pcols[::2].astype(np.float32) / 255.0, s=1.5)
        ax.view_init(elev=6, azim=-90); ax.set_title(lbl)
    fig.tight_layout(); fig.savefig(str(out_dir / "04_point_cloud_before_after_89.png"), dpi=130); plt.close(fig)

    # 5. Confidence map
    fig = plt.figure(figsize=(7, 6), dpi=130)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    for cid, col, lbl in ((0, "#8d99ae", "Prior-Inferred"), (1, "#f4a261", "Partial"), (2, "#2a9d8f", "High-Conf Observed")):
        m = surf_conf == cid
        if np.any(m):
            ax.scatter(verts[m][::2, 0], verts[m][::2, 2], -verts[m][::2, 1], c=col, s=2.2, label=f"{lbl} ({np.sum(m)})")
    ax.view_init(elev=6, azim=-70); ax.legend(); ax.set_title("Observed vs Inferred Confidence (8.9)")
    fig.tight_layout(); fig.savefig(str(out_dir / "05_confidence_map_89.png"), dpi=130); plt.close(fig)

    # 6. Front, side and rear textured mesh views
    fig = plt.figure(figsize=(15, 5), dpi=130)
    for idx, (az, lbl) in enumerate(((-90, "Front (Textured)"), (0, "Side"), (90, "Rear (Prior-Inferred Neutral)")), 1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        ax.scatter(verts[::2, 0], verts[::2, 2], -verts[::2, 1], c=cols[::2], s=2.2)
        ax.view_init(elev=6, azim=az); ax.set_title(lbl)
    fig.tight_layout(); fig.savefig(str(out_dir / "06_front_side_rear_89.png"), dpi=130); plt.close(fig)


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_phase_89")

    sid = args.session_id
    raw_dir = PROJECT_ROOT / "data" / "raw" / sid
    proc_dir = PROJECT_ROOT / "data" / "processed" / sid
    out_root = PROJECT_ROOT / "data" / "outputs" / sid
    out_dir = out_root / "phase_89"
    out_dir.mkdir(parents=True, exist_ok=True)

    obj_88_path = out_root / "phase_88" / "smoothed_mesh_88.obj"
    init_p_path = out_root / "full_body_63g" / "initial_fit_63g" / "initial_fit_parameters.json"
    comp_mask_path = out_root / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"
    prob_path = proc_dir / "human_probability.png"
    pose_2d_path = proc_dir / "pose" / "pose_landmarks.json"
    pose_3d_path = proc_dir / "pose" / "pose_landmarks_3d.json"

    frame = load_saved_rgbd_frame(raw_dir)
    comp_mask = cv2.imread(str(comp_mask_path), cv2.IMREAD_GRAYSCALE) > 0
    prob_map = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 if prob_path.is_file() else None
    lm2d = _load_saved_landmarks_2d(pose_2d_path)
    lm3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None

    init_p = _load_smplx_parameters(init_p_path)
    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=init_p.gender)
    shape_base = model.generate_mesh(init_p)
    mesh_88 = MeshData(
        vertices=_load_obj_vertices(obj_88_path),
        faces=shape_base.faces.copy(),
        joints=shape_base.joints.copy(),
        joint_names=shape_base.joint_names,
    )

    # Part B: Facial detail recovery
    face_res = recover_facial_detail_89(
        shape_base, mesh_88, frame, comp_mask, lm2d,
        face_estimator=FaceEstimator(project_root=PROJECT_ROOT),
    )

    # Part C: Enhanced RGB point cloud
    pcd_res = enhance_observed_point_cloud_89(frame, comp_mask, face_res.mesh, config.optimization, lm3d)
    save_enhanced_point_cloud_ply(pcd_res, out_dir / "enhanced_observed_cloud_89.ply")

    # Part D: Confidence-aware smoothing check preserving face/hands
    regions_13 = partition_13_anatomical_regions(shape_base)
    sup = build_boundary_confidence_map(
        prob_map, comp_mask, frame.depth_raw, frame.depth_scale,
        frame.depth_raw > 0, frame.depth_meters, lm2d,
    )
    clean_d = frame.depth_meters.copy()
    valid_d = (frame.depth_raw > 0) & np.isfinite(clean_d)
    surf_conf, _ = classify_surface_observation_confidence(
        face_res.mesh, sup, clean_d, valid_d, frame.intrinsics, config.optimization.occlusion_tolerance_m
    )

    # Part A: RGB Texture projection
    tex_res = project_rgb_texture_to_mesh(face_res.mesh, frame, sup.clean_silhouette, clean_d, valid_d)
    export_textured_mesh_ply(tex_res, out_dir / "textured_mesh_89.ply")
    export_textured_mesh_obj(tex_res, out_dir / "textured_mesh_89.obj")

    q_89 = evaluate_mesh_quality_88(
        face_res.mesh, mesh_88, shape_base, sup.clean_silhouette, clean_d, valid_d, frame.intrinsics
    )

    metrics = {
        "session_id": sid,
        "facial_recovery": face_res.metrics,
        "texture_projection": tex_res.stats,
        "point_cloud": pcd_res.stats,
        "mesh_quality_89": q_89,
    }
    (out_dir / "phase_89_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    _save_89_visuals(
        frame, tex_res, pcd_res, surf_conf, face_res.roi_bbox, face_res.face_protection_mask, sid, out_dir
    )

    fm = face_res.metrics
    ts = tex_res.stats
    ps = pcd_res.stats
    report = [
        f"# Phase 8.9 Identity-Preserving Reconstruction Report — `{sid}`",
        "",
        f"- **RGB Texture Coverage**: `{ts['textured_vertices']}/{ts['visible_vertices']}` visible vertices (`{ts['visible_rgb_coverage_pct']}%` visible, `{ts['total_rgb_coverage_pct']}%` total); `{ts['inferred_untextured_vertices']}` rear/occluded vertices marked neutral inferred.",
        f"- **Facial ROI & Landmarks**: `{fm['roi_size_px'][0]}x{fm['roi_size_px'][1]} px` ROI, `478` MediaPipe landmarks detected (`{fm['semantic_landmarks_count']}` semantic), valid facial depth `{fm['valid_facial_depth_pixels']}` px (`{fm['valid_facial_depth_pct']}%`), facial depth MAE `{fm['facial_depth_mae_before_m']} -> {fm['facial_depth_mae_after_m']} m`.",
        f"- **Full-Body Mesh Quality**: Depth MAE `{q_89['depth_mae_m']} m`, Silhouette IoU `{q_89['silhouette_iou']}`, Normal Consistency `{q_89['normal_consistency']}`, Surface Smoothness `{q_89['surface_smoothness_lap_mm']} mm`, Degenerate Tris `{q_89['degenerate_triangles']}`.",
        f"- **Enhanced RGB Point Cloud**: `{ps['raw_points']} -> {ps['filtered_points']}` points (`{ps['rejected_pct']}%` flying-edge/SOR outliers rejected).",
    ]
    (out_dir / "phase_89_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    logger.info("Saved Phase 8.9 deliverables to %s", out_dir)

    if args.launch_ui:
        ui = SplitViewReconstructionUI89(
            rgb_image=frame.color,
            tex_res=tex_res,
            surface_confidence=surf_conf,
            roi_bbox=face_res.roi_bbox,
            session_id=sid,
            out_dir=out_dir,
            obs_points_cam=pcd_res.points,
            obs_colors_rgb=pcd_res.colors,
        )
        ui.launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
