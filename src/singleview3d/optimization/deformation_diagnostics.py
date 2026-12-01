"""Visualizations for Phase 6.3 Part B personalized non-rigid surface deformation."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.surface_deformation import SurfaceDeformationResult
from singleview3d.optimization.visibility import rasterize_mesh_depth_and_silhouette
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel, render_mesh_views


def save_personalized_overlay(
    rgb: np.ndarray,
    result: SurfaceDeformationResult,
    frame: RGBDFrame,
    output_path: Path,
) -> Path:
    """Overlay deformed visible mesh vertices and silhouette onto original RGB."""
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis_verts = result.deformed_mesh.vertices[result.visible_vertex_mask]
    intr = frame.intrinsics

    if vis_verts.shape[0] > 0:
        z_s = np.maximum(vis_verts[:, 2], 0.1)
        u = np.rint(intr.fx * (vis_verts[:, 0] / z_s) + intr.cx).astype(np.int32)
        v = np.rint(intr.fy * (vis_verts[:, 1] / z_s) + intr.cy).astype(np.int32)
        ok = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
        for px, py in zip(u[ok], v[ok]):
            canvas[py, px] = (0, 255, 180)

    _, sil = rasterize_mesh_depth_and_silhouette(
        result.deformed_mesh.vertices, result.deformed_mesh.faces, intr
    )
    contours, _ = cv2.findContours(
        sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, contours, -1, (0, 165, 255), 2)

    m63b = result.metrics["fixed_evaluation"]["models"]["phase6_3b_deformed"]
    mq = result.metrics["mesh_quality"]
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"Phase 6.3B Personalized | MAE={m63b['shared_intersection_depth']['mae_m']}m | IoU={m63b['silhouette_iou_depth_consistent']} | MeanDisp={mq['mean_displacement_m']}m",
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


def save_pointcloud_and_heatmap(
    result: SurfaceDeformationResult,
    output_path: Path,
) -> Path:
    """Render observed point cloud + deformed mesh and vertex displacement heatmap."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 6), dpi=130)
    fig.suptitle("Phase 6.3 Part B: Point Cloud Alignment & Displacement Heatmap", fontsize=13)

    pts = result.point_cloud.points
    step = max(1, pts.shape[0] // 2500)
    pts_sub = pts[::step]
    dv = result.deformed_mesh.vertices
    disp_mm = np.linalg.norm(result.displacement_field, axis=1) * 1000.0

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_trisurf(
        dv[:, 0],
        dv[:, 2],
        -dv[:, 1],
        triangles=result.deformed_mesh.faces,
        color="#8ab8d8",
        alpha=0.55,
        edgecolor="none",
        shade=True,
    )
    ax1.scatter(pts_sub[:, 0], pts_sub[:, 2], -pts_sub[:, 1], c="red", s=1.2, alpha=0.65)
    ax1.view_init(elev=10.0, azim=-90.0)
    ax1.set_title("Deformed Mesh + RealSense Point Cloud", fontsize=10)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Z (m)")
    ax1.set_zlabel("-Y (m)")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    sc = ax2.scatter(
        dv[::2, 0],
        dv[::2, 2],
        -dv[::2, 1],
        c=disp_mm[::2],
        cmap="inferno",
        s=2.5,
        vmin=0.0,
        vmax=max(float(np.percentile(disp_mm, 99)), 10.0),
    )
    fig.colorbar(sc, ax=ax2, shrink=0.65, label="Displacement (mm)")
    ax2.view_init(elev=10.0, azim=-90.0)
    ax2.set_title("Vertex Displacement Heatmap (mm)", fontsize=10)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Z (m)")
    ax2.set_zlabel("-Y (m)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def save_personalized_diagnostics(
    rgb: np.ndarray,
    result: SurfaceDeformationResult,
    frame: RGBDFrame,
    output_dir: Path,
) -> Path:
    """Save personalized_views.png, personalized_overlay.png, pointcloud_mesh_comparison.png, and personalized_diagnostics.png."""
    output_dir.mkdir(parents=True, exist_ok=True)

    views_path = render_mesh_views(
        result.deformed_mesh,
        output_path=output_dir / "personalized_views.png",
        title="Phase 6.3 Part B: Personalized Deformed Mesh (Camera Frame)",
        y_down=True,
    )
    overlay_path = save_personalized_overlay(
        rgb, result, frame, output_dir / "personalized_overlay.png"
    )
    pc_comp_path = save_pointcloud_and_heatmap(
        result, output_dir / "pointcloud_mesh_comparison.png"
    )

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 10), dpi=130)
    fig.suptitle("Phase 6.3 Part B: Original vs. Deformed Diagnostics", fontsize=14)

    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    _plot_mesh_panel(
        ax1, result.base_mesh.vertices, result.base_mesh.faces, False, 10.0, -90.0, "Original 6.3A Front (Solid)", y_down=True
    )
    ax2 = fig.add_subplot(2, 3, 2, projection="3d")
    _plot_mesh_panel(
        ax2, result.deformed_mesh.vertices, result.deformed_mesh.faces, False, 10.0, -90.0, "Deformed 6.3B Front (Solid)", y_down=True
    )
    ax3 = fig.add_subplot(2, 3, 3, projection="3d")
    _plot_mesh_panel(
        ax3, result.deformed_mesh.vertices, result.deformed_mesh.faces, True, 10.0, -90.0, "Deformed 6.3B Front (Wireframe)", y_down=True
    )
    ax4 = fig.add_subplot(2, 3, 4, projection="3d")
    _plot_mesh_panel(
        ax4, result.base_mesh.vertices, result.base_mesh.faces, False, 10.0, 0.0, "Original 6.3A Side (Solid)", y_down=True
    )
    ax5 = fig.add_subplot(2, 3, 5, projection="3d")
    _plot_mesh_panel(
        ax5, result.deformed_mesh.vertices, result.deformed_mesh.faces, False, 10.0, 0.0, "Deformed 6.3B Side (Solid)", y_down=True
    )

    # Panel 6: Regional depth MAE bar chart
    ax6 = fig.add_subplot(2, 3, 6)
    reg_b = result.metrics["regional_depth_mae_m"]["before_6_3a"]
    reg_a = result.metrics["regional_depth_mae_m"]["after_6_3b"]
    labels = list(reg_b.keys())
    vals_b = [reg_b[k] if reg_b[k] is not None else 0.0 for k in labels]
    vals_a = [reg_a[k] if reg_a[k] is not None else 0.0 for k in labels]
    x = np.arange(len(labels))
    ax6.bar(x - 0.18, vals_b, 0.35, label="Before (6.3A)")
    ax6.bar(x + 0.18, vals_a, 0.35, label="After (6.3B)")
    ax6.set_xticks(x)
    ax6.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax6.set_ylabel("Depth MAE (m)")
    ax6.set_title("Regional Visible Depth MAE", fontsize=10)
    ax6.legend(fontsize=8)

    diag_path = output_dir / "personalized_diagnostics.png"
    fig.tight_layout()
    fig.savefig(str(diag_path), dpi=130)
    plt.close(fig)
    return diag_path
