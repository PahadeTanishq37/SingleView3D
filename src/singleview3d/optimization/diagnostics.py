"""Phase 6 depth validation visualizations (8-panel diagnostic, overlays, residuals)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.optimization_result import DepthOptimizationResult
from singleview3d.preprocessing.depth import create_depth_visualization


def render_mesh_rgb_overlay(
    rgb: np.ndarray,
    result: DepthOptimizationResult,
    frame: RGBDFrame,
    output_path: Path,
) -> Path:
    """Project visible SMPL-X mesh vertices onto the original RGB image."""
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    verts = result.optimized_mesh.vertices
    vis_verts = verts[result.visible_vertex_mask]
    intr = frame.intrinsics

    if vis_verts.shape[0] > 0:
        z_safe = np.maximum(vis_verts[:, 2], 0.1)
        u = np.rint(intr.fx * (vis_verts[:, 0] / z_safe) + intr.cx).astype(np.int32)
        v = np.rint(intr.fy * (vis_verts[:, 1] / z_safe) + intr.cy).astype(np.int32)
        valid = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
        for px, py in zip(u[valid], v[valid]):
            canvas[py, px] = (0, 255, 180)

    contours, _ = cv2.findContours(
        result.predicted_silhouette.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(canvas, contours, -1, (0, 165, 255), 2)

    p6 = result.metrics["phase6_optimized"]
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"Optimized SMPL-X Overlay | IoU={p6['silhouette_iou']} | Depth MAE={p6['depth_mae_m']}m | 2D={p6['mean_2d_error_px']}px",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def render_depth_residual_map(
    residual_map: np.ndarray,
    valid_mask: np.ndarray,
    output_path: Path,
    max_abs_m: float = 0.25,
) -> np.ndarray:
    """Render signed depth residual (Pred - Obs) with consistent color scale."""
    norm = np.clip((residual_map + max_abs_m) / (2.0 * max_abs_m), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    vis[~valid_mask] = 0

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        vis,
        f"Depth Residual (Pred - Obs) [-{max_abs_m:.2f}m blue .. +{max_abs_m:.2f}m red]",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis)
    return vis


def save_optimization_diagnostics(
    frame: RGBDFrame,
    human_mask: np.ndarray,
    result: DepthOptimizationResult,
    output_dir: Path,
) -> Path:
    """Generate predicted_depth.png, depth_residual.png, mesh_rgb_overlay.png, and 8-panel diagnostics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    obs_depth = result.point_cloud.clean_depth_map
    pred_depth = result.predicted_depth_map
    both_valid = result.point_cloud.valid_mask & (pred_depth > 0.0)

    z_vals = obs_depth[result.point_cloud.valid_mask]
    d_min = float(np.min(z_vals)) if z_vals.size > 0 else 0.5
    d_max = float(np.max(z_vals)) if z_vals.size > 0 else 3.5

    obs_vis = create_depth_visualization(
        obs_depth, result.point_cloud.valid_mask, d_min, d_max, "turbo"
    )
    pred_vis = create_depth_visualization(
        pred_depth, pred_depth > 0.0, d_min, d_max, "turbo"
    )
    cv2.imwrite(str(output_dir / "predicted_depth.png"), pred_vis)

    res_vis = render_depth_residual_map(
        result.depth_residual_map,
        both_valid,
        output_dir / "depth_residual.png",
    )
    overlay_path = render_mesh_rgb_overlay(
        frame.color, result, frame, output_dir / "mesh_rgb_overlay.png"
    )
    overlay_bgr = cv2.imread(str(overlay_path), cv2.IMREAD_COLOR)

    # 8-panel diagnostic figure via Matplotlib (handles both 2D panels and 3D point cloud + mesh).
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18, 9), dpi=130)
    fig.suptitle("Phase 6: Depth-Guided SMPL-X Optimization Diagnostics", fontsize=14)

    def _show_bgr(idx: int, img_bgr: np.ndarray, title: str) -> None:
        ax = fig.add_subplot(2, 4, idx)
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    _show_bgr(1, cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR), "1. Original RGB")
    _show_bgr(
        2,
        cv2.cvtColor((human_mask.astype(np.uint8)) * 255, cv2.COLOR_GRAY2BGR),
        "2. Human Segmentation Mask",
    )
    _show_bgr(3, obs_vis, "3. Observed Clean Depth")
    _show_bgr(4, pred_vis, "4. Predicted SMPL-X Depth")
    _show_bgr(5, res_vis, "5. Depth Residual Map")
    _show_bgr(6, overlay_bgr, "6. SMPL-X Mesh on RGB")

    # Subsample point cloud for responsive 3D plotting on CPU.
    pts = result.point_cloud.points
    cols = result.point_cloud.colors.astype(np.float32) / 255.0
    step = max(1, pts.shape[0] // 2500)
    pts_sub = pts[::step]
    cols_sub = cols[::step]

    ax7 = fig.add_subplot(2, 4, 7, projection="3d")
    ax7.scatter(pts_sub[:, 0], pts_sub[:, 2], -pts_sub[:, 1], c=cols_sub, s=1.5)
    ax7.view_init(elev=10.0, azim=-90.0)
    ax7.set_title("7. Observed Human Point Cloud", fontsize=10)
    ax7.set_xlabel("X (m)")
    ax7.set_ylabel("Z (m)")
    ax7.set_zlabel("-Y (m)")

    ax8 = fig.add_subplot(2, 4, 8, projection="3d")
    mv = result.optimized_mesh.vertices
    ax8.plot_trisurf(
        mv[:, 0],
        mv[:, 2],
        -mv[:, 1],
        triangles=result.optimized_mesh.faces,
        color="#8ab8d8",
        alpha=0.55,
        edgecolor="none",
        shade=True,
    )
    ax8.scatter(pts_sub[:, 0], pts_sub[:, 2], -pts_sub[:, 1], c="red", s=1.2, alpha=0.6)
    ax8.view_init(elev=10.0, azim=-90.0)
    ax8.set_title("8. Optimized Mesh + Point Cloud", fontsize=10)
    ax8.set_xlabel("X (m)")
    ax8.set_ylabel("Z (m)")
    ax8.set_zlabel("-Y (m)")

    diag_path = output_dir / "optimization_diagnostics.png"
    fig.tight_layout()
    fig.savefig(str(diag_path), dpi=130)
    plt.close(fig)
    return diag_path
