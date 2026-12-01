"""Visualizations for Phase 6.3C mesh quality refinement and validation."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.mesh_quality_refinement import MeshQualityRefinementResult
from singleview3d.optimization.visibility import rasterize_mesh_depth_and_silhouette
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel


def save_refined_views(result: MeshQualityRefinementResult, output_path: Path) -> Path:
    """Render Front, Side, and Rear Solid + Wireframe views of the refined mesh."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 10), dpi=130)
    fig.suptitle("Phase 6.3C: Refined Personalized Mesh (Front, Side, Rear)", fontsize=14)
    panels = [
        (1, False, 10.0, -90.0, "Front (Solid)"),
        (2, False, 10.0, 0.0, "Side (Solid)"),
        (3, False, 10.0, 90.0, "Rear Prior (Solid)"),
        (4, True, 10.0, -90.0, "Front (Wireframe)"),
        (5, True, 10.0, 0.0, "Side (Wireframe)"),
        (6, True, 10.0, 90.0, "Rear Prior (Wireframe)"),
    ]
    for idx, wire, elev, azim, title in panels:
        ax = fig.add_subplot(2, 3, idx, projection="3d")
        _plot_mesh_panel(
            ax,
            result.refined_mesh.vertices,
            result.refined_mesh.faces,
            wireframe=wire,
            elev=elev,
            azim=azim,
            title=title,
            y_down=True,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def save_refined_overlay(
    rgb: np.ndarray,
    result: MeshQualityRefinementResult,
    frame: RGBDFrame,
    output_path: Path,
) -> Path:
    """Overlay refined visible mesh vertices and silhouette onto original RGB."""
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis_v = result.refined_mesh.vertices[result.visible_vertex_mask]
    intr = frame.intrinsics
    if vis_v.shape[0] > 0:
        z_s = np.maximum(vis_v[:, 2], 0.1)
        u = np.rint(intr.fx * (vis_v[:, 0] / z_s) + intr.cx).astype(np.int32)
        v = np.rint(intr.fy * (vis_v[:, 1] / z_s) + intr.cy).astype(np.int32)
        ok = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
        for px, py in zip(u[ok], v[ok]):
            canvas[py, px] = (0, 255, 180)

    _, sil = rasterize_mesh_depth_and_silhouette(
        result.refined_mesh.vertices, result.refined_mesh.faces, intr
    )
    contours, _ = cv2.findContours(
        sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, contours, -1, (0, 165, 255), 2)

    hv = result.heldout_validation_metrics["refined_6_3c"]
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"Phase 6.3C Refined | Held-Out MAE={hv['heldout_depth']['mae_m']}m | IoU={hv['silhouette_iou_depth_consistent']} | Body={hv['body_2d_mean_error_px']}px",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def save_mesh_quality_visualization(
    result: MeshQualityRefinementResult,
    output_path: Path,
) -> Path:
    """Render edge distortion, triangle quality, point cloud overlay, and displacement heatmap."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 10), dpi=130)
    fig.suptitle("Phase 6.3C: Mesh Quality & Point-Cloud Validation", fontsize=13)

    # 1. Point cloud + Refined Mesh
    pts = result.point_cloud.points
    step = max(1, pts.shape[0] // 2500)
    pts_sub = pts[::step]
    rv = result.refined_mesh.vertices

    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.plot_trisurf(
        rv[:, 0], rv[:, 2], -rv[:, 1], triangles=result.refined_mesh.faces,
        color="#8ab8d8", alpha=0.55, edgecolor="none", shade=True,
    )
    ax1.scatter(pts_sub[:, 0], pts_sub[:, 2], -pts_sub[:, 1], c="red", s=1.2, alpha=0.6)
    ax1.view_init(elev=10.0, azim=-90.0)
    ax1.set_title("Refined Mesh + RealSense Point Cloud", fontsize=10)

    # 2. Displacement heatmap
    disp_mm = np.linalg.norm(result.refined_displacement, axis=1) * 1000.0
    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    sc = ax2.scatter(
        rv[::2, 0], rv[::2, 2], -rv[::2, 1],
        c=disp_mm[::2], cmap="inferno", s=2.5, vmin=0.0, vmax=max(float(np.percentile(disp_mm, 99)), 10.0),
    )
    fig.colorbar(sc, ax=ax2, shrink=0.65, label="Displacement (mm)")
    ax2.view_init(elev=10.0, azim=-90.0)
    ax2.set_title("Refined Vertex Displacement Heatmap (mm)", fontsize=10)

    # 3. Quality metrics comparison bar
    qb = result.mesh_quality_metrics["part_b"]
    qc = result.mesh_quality_metrics["refined_6_3c"]
    ax3 = fig.add_subplot(2, 2, 3)
    labels = ["Mean Edge (%)", "Median Edge (%)", "P95 Aspect", "Near-Degen (/10)"]
    vb = [qb["rel_edge_distortion_mean_pct"], qb["rel_edge_distortion_median_pct"], qb["p95_aspect_ratio"], qb["near_degenerate_triangles_1e7"] / 10.0]
    vc = [qc["rel_edge_distortion_mean_pct"], qc["rel_edge_distortion_median_pct"], qc["p95_aspect_ratio"], qc["near_degenerate_triangles_1e7"] / 10.0]
    x = np.arange(len(labels))
    ax3.bar(x - 0.18, vb, 0.35, label="Part B (6.3B)")
    ax3.bar(x + 0.18, vc, 0.35, label="Refined (6.3C)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=9)
    ax3.set_title("Triangle & Edge Quality Comparison", fontsize=10)
    ax3.legend(fontsize=8)

    # 4. Held-out Regional Depth MAE
    reg_b = result.regional_validation_metrics["heldout_regional_depth_mae_m"]["part_b"]
    reg_c = result.regional_validation_metrics["heldout_regional_depth_mae_m"]["refined_6_3c"]
    r_keys = list(reg_b.keys())
    rb = [reg_b[k] if reg_b[k] is not None else 0.0 for k in r_keys]
    rc = [reg_c[k] if reg_c[k] is not None else 0.0 for k in r_keys]
    ax4 = fig.add_subplot(2, 2, 4)
    xr = np.arange(len(r_keys))
    ax4.bar(xr - 0.18, rb, 0.35, label="Part B (6.3B)")
    ax4.bar(xr + 0.18, rc, 0.35, label="Refined (6.3C)")
    ax4.set_xticks(xr)
    ax4.set_xticklabels(r_keys, rotation=30, ha="right", fontsize=7)
    ax4.set_ylabel("Held-Out Depth MAE (m)")
    ax4.set_title("12-Region Held-Out Depth Error", fontsize=10)
    ax4.legend(fontsize=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def save_refined_diagnostics(
    result: MeshQualityRefinementResult,
    output_path: Path,
) -> Path:
    """Compare Part B vs Refined 6.3C (front, wireframe, and close-up body regions)."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 10), dpi=130)
    fig.suptitle("Phase 6.3C: Part B vs. Refined Mesh & Regional Close-Ups", fontsize=14)

    # Top row: Part B vs Refined Front Wireframe & Solid
    ax1 = fig.add_subplot(2, 4, 1, projection="3d")
    _plot_mesh_panel(ax1, result.part_b_mesh.vertices, result.part_b_mesh.faces, True, 10.0, -90.0, "Part B Wireframe", y_down=True)

    ax2 = fig.add_subplot(2, 4, 2, projection="3d")
    _plot_mesh_panel(ax2, result.refined_mesh.vertices, result.refined_mesh.faces, True, 10.0, -90.0, "Refined 6.3C Wireframe", y_down=True)

    ax3 = fig.add_subplot(2, 4, 3, projection="3d")
    _plot_mesh_panel(ax3, result.part_b_mesh.vertices, result.part_b_mesh.faces, False, 10.0, 0.0, "Part B Side", y_down=True)

    ax4 = fig.add_subplot(2, 4, 4, projection="3d")
    _plot_mesh_panel(ax4, result.refined_mesh.vertices, result.refined_mesh.faces, False, 10.0, 0.0, "Refined 6.3C Side", y_down=True)

    # Bottom row: Close-up regional wireframe crops of Refined 6.3C
    rv = result.refined_mesh.vertices
    closeups = [
        (5, "Torso & Chest", (-0.28, 0.22), (-0.45, 0.05)),
        (6, "Shoulders & Arms", (-0.55, 0.45), (-0.55, -0.05)),
        (7, "Waist & Hips", (-0.28, 0.22), (-0.20, 0.20)),
        (8, "Legs & Trousers", (-0.35, 0.28), (0.10, 0.85)),
    ]
    for idx, title, xlim, y_cam_range in closeups:
        ax = fig.add_subplot(2, 4, idx, projection="3d")
        _plot_mesh_panel(ax, rv, result.refined_mesh.faces, True, 10.0, -90.0, title, y_down=True)
        ax.set_xlim(xlim[0], xlim[1])
        ax.set_zlim(-y_cam_range[1], -y_cam_range[0])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path
