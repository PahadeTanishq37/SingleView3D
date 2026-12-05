"""CLI runner for Phase 8.9.1: Framing fix, auto-fit, ground-plane removal, and region diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from optimize_depth import _load_realsense_3d_landmarks, _load_smplx_parameters  # noqa: E402
from refine_region_aware import _load_obj_vertices  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.geometry.rgbd_point_cloud_89 import (  # noqa: E402
    PointCloudPipelineConfig89,
    RGBDPointCloudResult89,
    export_rgbd_point_cloud_ply,
    extract_rgbd_human_point_cloud_89,
)
from singleview3d.reconstruction import MeshData, SMPLXModel  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization.point_cloud_viewer import to_open3d_display_coords  # noqa: E402
from singleview3d.visualization.reconstruction_ui_88 import SplitViewReconstructionUI  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 8.9.1 RGB-D point cloud refinement.")
    parser.add_argument("--session-id", type=str, required=True, help="Recorded RealSense session ID.")
    parser.add_argument("--launch-ui", action="store_true", help="Open SplitViewReconstructionUI in RGB Point Cloud mode.")
    parser.add_argument("--disable-ground-removal", action="store_true", help="Disable horizontal ground-plane removal.")
    return parser.parse_args()


def _plot_pcd_3d(
    ax: Any,
    pts_cam: np.ndarray,
    cols_rgb: np.ndarray,
    title: str,
    azim: float = -90.0,
    pt_size: float = 2.0,
    y_band: tuple[float, float] | None = None,
) -> None:
    ax.set_facecolor((0.03, 0.03, 0.04))
    if pts_cam.shape[0] == 0:
        ax.set_title(f"{title} (0 pts)", color="white")
        return
    pts_d, _ = to_open3d_display_coords(pts_cam)
    if y_band is not None:
        m = (pts_d[:, 1] >= y_band[0]) & (pts_d[:, 1] <= y_band[1])
        if np.any(m):
            pts_d = pts_d[m]
            cols_rgb = cols_rgb[m]
    order = np.argsort(pts_d[:, 2])
    pts_s = pts_d[order]
    cols_s = np.clip(cols_rgb[order].astype(np.float32) / 255.0, 0.0, 1.0)
    ax.scatter(pts_s[:, 0], pts_s[:, 2], pts_s[:, 1], c=cols_s, s=pt_size, depthshade=False, linewidths=0)
    max_range = max(float(np.max(np.ptp(pts_s, axis=0))) * 0.54, 0.12)
    mid = np.mean(pts_s, axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[2] - max_range, mid[2] + max_range)
    ax.set_zlim(mid[1] - max_range, mid[1] + max_range)
    ax.view_init(elev=5, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, color="white", fontsize=10)


def _save_visuals_891(
    frame: Any,
    res_base: RGBDPointCloudResult89,
    res_ref: RGBDPointCloudResult89,
    session_id: str,
    out_dir: Path,
) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Before (8.9) vs After (8.9.1) Front + Side
    fig = plt.figure(figsize=(15, 5.8), dpi=140, facecolor=(0.03, 0.03, 0.04))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    _plot_pcd_3d(ax1, res_base.points, res_base.colors, f"Phase 8.9 Baseline ({res_base.points.shape[0]:,} pts)", azim=-90.0, pt_size=2.2)
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    _plot_pcd_3d(ax2, res_ref.points, res_ref.colors, f"Phase 8.9.1 Refined Front ({res_ref.points.shape[0]:,} pts)", azim=-90.0, pt_size=2.4)
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    _plot_pcd_3d(ax3, res_ref.points, res_ref.colors, f"Phase 8.9.1 Refined Side ({res_ref.points.shape[0]:,} pts)", azim=-35.0, pt_size=2.4)
    fig.tight_layout()
    fig.savefig(str(out_dir / "rgbd_before_after_891.png"), dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Auto-fitted Split-View RGB vs Refined Point Cloud
    fig2 = plt.figure(figsize=(13, 6), dpi=140, facecolor=(0.04, 0.04, 0.05))
    ax_rgb = fig2.add_subplot(1, 2, 1)
    ax_rgb.imshow(frame.color)
    ax_rgb.set_axis_off()
    h, w = frame.color.shape[:2]
    ax_rgb.set_title(f"Captured RGB | {session_id} ({w}x{h})", color="white", fontsize=10)

    ax_pc = fig2.add_subplot(1, 2, 2, projection="3d")
    _plot_pcd_3d(
        ax_pc,
        res_ref.points,
        res_ref.colors,
        f"Auto-Fit RGB-D Cloud ({res_ref.points.shape[0]:,} pts | {res_ref.diagnostics['retained_fg_pct']}% kept)",
        azim=-90.0,
        pt_size=2.6,
    )
    fig2.tight_layout()
    fig2.savefig(str(out_dir / "rgbd_split_view_891.png"), dpi=140, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    # 3. Close-up Head & Feet Before vs After (ground-plane verification)
    pts_d, _ = to_open3d_display_coords(res_ref.points)
    if pts_d.shape[0] > 0:
        ymin, ymax = float(np.min(pts_d[:, 1])), float(np.max(pts_d[:, 1]))
        h_m = ymax - ymin
        fig3 = plt.figure(figsize=(13, 5.2), dpi=140, facecolor=(0.03, 0.03, 0.04))
        a1 = fig3.add_subplot(1, 3, 1, projection="3d")
        _plot_pcd_3d(a1, res_ref.points, res_ref.colors, "Head Region (8.9.1)", azim=-90.0, pt_size=4.5, y_band=(ymax - 0.18 * h_m, ymax))
        a2 = fig3.add_subplot(1, 3, 2, projection="3d")
        _plot_pcd_3d(a2, res_base.points, res_base.colors, "Feet Before (8.9)", azim=-90.0, pt_size=4.0, y_band=(ymin, ymin + 0.16 * h_m))
        a3 = fig3.add_subplot(1, 3, 3, projection="3d")
        _plot_pcd_3d(a3, res_ref.points, res_ref.colors, "Feet After Ground Removal (8.9.1)", azim=-90.0, pt_size=4.0, y_band=(ymin, ymin + 0.16 * h_m))
        fig3.tight_layout()
        fig3.savefig(str(out_dir / "rgbd_region_views_891.png"), dpi=140, facecolor=fig3.get_facecolor())
        plt.close(fig3)


def _load_mesh_for_ui(out_root: Path, config: Any) -> tuple[MeshData, np.ndarray]:
    init_p_path = out_root / "full_body_63g" / "initial_fit_63g" / "initial_fit_parameters.json"
    sm_path = out_root / "phase_88" / "smoothed_mesh_88.obj"
    obj_86_path = out_root / "geometry_validation_86" / "refined_mesh_86.obj"
    if init_p_path.is_file():
        init_p = _load_smplx_parameters(init_p_path)
        model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
        model.load_model(gender=init_p.gender)
        shape_base = model.generate_mesh(init_p)
        mesh_path = sm_path if sm_path.is_file() else obj_86_path
        verts = _load_obj_vertices(mesh_path) if mesh_path.is_file() else shape_base.vertices
        mesh = MeshData(
            vertices=verts,
            faces=shape_base.faces.copy(),
            joints=shape_base.joints.copy(),
            joint_names=shape_base.joint_names,
        )
        return mesh, np.ones(verts.shape[0], dtype=np.float32)
    dummy_v = np.zeros((3, 3), dtype=np.float32)
    dummy_f = np.array([[0, 1, 2]], dtype=np.int32)
    return MeshData(vertices=dummy_v, faces=dummy_f, joints=np.zeros((1, 3), dtype=np.float32), joint_names=[]), np.ones(3, dtype=np.float32)


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_rgbd_point_cloud_891")

    sid = args.session_id
    raw_dir = PROJECT_ROOT / "data" / "raw" / sid
    proc_dir = PROJECT_ROOT / "data" / "processed" / sid
    out_root = PROJECT_ROOT / "data" / "outputs" / sid
    out_dir = out_root / "phase_891"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_saved_rgbd_frame(raw_dir)
    comp_mask_path = out_root / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"
    fallback_mask_path = proc_dir / "human_mask.png"
    if comp_mask_path.is_file():
        human_mask = cv2.imread(str(comp_mask_path), cv2.IMREAD_GRAYSCALE) > 0
    elif fallback_mask_path.is_file():
        human_mask = cv2.imread(str(fallback_mask_path), cv2.IMREAD_GRAYSCALE) > 0
    else:
        human_mask = frame.depth_raw > 0

    prob_path = proc_dir / "human_probability.png"
    prob_map = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 if prob_path.is_file() else None
    pose_3d_path = proc_dir / "pose" / "pose_landmarks_3d.json"
    lm3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None

    # Baseline 8.9 (in-memory, preserving original data/outputs/<sid>/phase_89/)
    cfg_base = PointCloudPipelineConfig89(enable_ground_plane_removal=False)
    res_base = extract_rgbd_human_point_cloud_89(frame, human_mask, prob_map, config.optimization, cfg_base, lm3d)

    # Refined 8.9.1
    cfg_ref = PointCloudPipelineConfig89(enable_ground_plane_removal=not args.disable_ground_removal)
    res_ref = extract_rgbd_human_point_cloud_89(frame, human_mask, prob_map, config.optimization, cfg_ref, lm3d)

    ply_path = out_dir / "rgbd_point_cloud_891.ply"
    export_rgbd_point_cloud_ply(res_ref.points, res_ref.colors, ply_path, normals=res_ref.normals)
    reloaded = o3d.io.read_point_cloud(str(ply_path))

    diag = dict(res_ref.diagnostics)
    diag["baseline_89_summary"] = {
        "final_points": res_base.diagnostics["final_points"],
        "retained_fg_pct": res_base.diagnostics["retained_fg_pct"],
    }
    diag["ply_export_check"] = {
        "path": str(ply_path),
        "saved_points": int(res_ref.points.shape[0]),
        "reloaded_points": int(len(reloaded.points)),
        "has_colors": bool(reloaded.has_colors()),
        "has_normals": bool(reloaded.has_normals()),
    }
    (out_dir / "rgbd_point_cloud_diagnostics_891.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    _save_visuals_891(frame, res_base, res_ref, sid, out_dir)
    logger.info("Saved Phase 8.9.1 outputs to %s", out_dir)

    if args.launch_ui:
        mesh, surf_conf = _load_mesh_for_ui(out_root, config)
        ui = SplitViewReconstructionUI(
            rgb_image=frame.color,
            mesh=mesh,
            surface_confidence=surf_conf,
            session_id=sid,
            out_dir=out_dir,
            obs_points_cam=res_ref.points,
            obs_colors_rgb=res_ref.colors,
            raw_points_cam=res_ref.raw_points,
            raw_colors_rgb=res_ref.raw_colors,
            foreground_mask=res_ref.foreground_mask,
            default_mode="point_cloud",
        )
        ui.launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
