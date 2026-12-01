"""Visualizations for Phase 6.3D region-aware personalized mesh refinement."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.region_aware_refinement import RegionAwareRefinementResult
from singleview3d.optimization.visibility import rasterize_mesh_depth_and_silhouette
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel


def save_63d_views(result: RegionAwareRefinementResult, output_path: Path) -> Path:
    """Render Front, Side, and Rear Solid + Wireframe views of the Phase 6.3D mesh."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 10), dpi=130)
    fig.suptitle("Phase 6.3D: Region-Aware Refined Mesh (Front, Side, Rear)", fontsize=14)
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
            result.refined_63d_mesh.vertices,
            result.refined_63d_mesh.faces,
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


def save_63d_rgb_overlay(
    rgb: np.ndarray,
    result: RegionAwareRefinementResult,
    frame: RGBDFrame,
    output_path: Path,
) -> Path:
    """Overlay Phase 6.3D visible vertices and silhouette onto original RGB."""
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis_v = result.refined_63d_mesh.vertices[result.visible_vertex_mask]
    intr = frame.intrinsics
    if vis_v.shape[0] > 0:
        z_s = np.maximum(vis_v[:, 2], 0.1)
        u = np.rint(intr.fx * (vis_v[:, 0] / z_s) + intr.cx).astype(np.int32)
        v = np.rint(intr.fy * (vis_v[:, 1] / z_s) + intr.cy).astype(np.int32)
        ok = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
        for px, py in zip(u[ok], v[ok]):
            canvas[py, px] = (0, 255, 180)

    _, sil = rasterize_mesh_depth_and_silhouette(
        result.refined_63d_mesh.vertices, result.refined_63d_mesh.faces, intr
    )
    contours, _ = cv2.findContours(
        sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, contours, -1, (0, 165, 255), 2)

    hv = result.heldout_validation_metrics["phase_6_3d"]
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"Phase 6.3D | Blocked Held-Out MAE={hv['heldout_depth']['mae_m']}m | IoU={hv['silhouette_iou_depth_consistent']} | Body={hv['body_2d_mean_error_px']}px",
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


def save_63d_regional_comparison(
    result: RegionAwareRefinementResult,
    output_path: Path,
) -> Path:
    """Plot 13-region held-out depth MAE comparison (6.3B vs 6.3C vs 6.3D) and blocked split."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reg = result.regional_deformation_metrics["heldout_regional_depth"]
    names = list(reg["phase_6_3d"].keys())
    vals_b = [reg["phase_6_3b"][n]["mae_m"] or 0.0 for n in names]
    vals_c = [reg["phase_6_3c"][n]["mae_m"] or 0.0 for n in names]
    vals_d = [reg["phase_6_3d"][n]["mae_m"] or 0.0 for n in names]

    fig = plt.figure(figsize=(16, 6.5), dpi=130)
    fig.suptitle("Phase 6.3D: Spatially Blocked Held-Out Regional Depth Comparison", fontsize=13)

    ax1 = fig.add_subplot(1, 2, 1)
    x = np.arange(len(names))
    w = 0.26
    ax1.bar(x - w, vals_b, width=w, label="Phase 6.3B", color="#d97757")
    ax1.bar(x, vals_c, width=w, label="Phase 6.3C", color="#7c9eb2")
    ax1.bar(x + w, vals_d, width=w, label="Phase 6.3D", color="#2a9d8f")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=38, ha="right", fontsize=8)
    ax1.set_ylabel("Held-Out Depth MAE (m)")
    ax1.set_title("13-Region Held-Out Depth MAE (Identical Blocked Pixels)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=9)

    ax2 = fig.add_subplot(1, 2, 2)
    split_vis = np.zeros((*result.train_mask.shape, 3), dtype=np.uint8)
    split_vis[result.train_mask] = (60, 140, 220)
    split_vis[result.heldout_mask] = (240, 90, 60)
    ax2.imshow(split_vis)
    ax2.set_title("Spatially Blocked 80/20 Split (Blue=Train, Red=Held-Out)", fontsize=10)
    ax2.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def save_63d_diagnostics(
    result: RegionAwareRefinementResult,
    output_path: Path,
) -> Path:
    """Render wireframe comparison (6.3C vs 6.3D), region close-ups, and loss curve."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 10), dpi=130)
    fig.suptitle("Phase 6.3D: Wireframe Quality & Optimization Diagnostics", fontsize=13)

    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    _plot_mesh_panel(
        ax1,
        result.refined_63c_mesh.vertices,
        result.refined_63c_mesh.faces,
        wireframe=True,
        elev=10.0,
        azim=-90.0,
        title="Phase 6.3C Front (Wireframe)",
        y_down=True,
    )

    ax2 = fig.add_subplot(2, 3, 2, projection="3d")
    _plot_mesh_panel(
        ax2,
        result.refined_63d_mesh.vertices,
        result.refined_63d_mesh.faces,
        wireframe=True,
        elev=10.0,
        azim=-90.0,
        title="Phase 6.3D Front (Wireframe)",
        y_down=True,
    )

    ax3 = fig.add_subplot(2, 3, 3)
    steps = [h["step"] for h in result.loss_history]
    maes = [h["train_depth_mae_m"] for h in result.loss_history]
    ax3.plot(steps, maes, color="#2a9d8f", linewidth=2)
    ax3.set_title("Train Blocked Depth MAE vs Iteration", fontsize=10)
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("MAE (m)")
    ax3.grid(alpha=0.3)

    # Close-up crops on key improved regions
    vc = result.refined_63c_mesh.vertices
    vd = result.refined_63d_mesh.vertices
    y_min, y_max = float(np.min(-vd[:, 1])), float(np.max(-vd[:, 1]))
    h_span = y_max - y_min
    crops = [
        ("Torso & Shoulders (6.3D)", y_min + 0.52 * h_span, y_min + 0.80 * h_span),
        ("Hips & Waist (6.3D)", y_min + 0.36 * h_span, y_min + 0.58 * h_span),
        ("Thighs & Trousers (6.3D)", y_min + 0.14 * h_span, y_min + 0.42 * h_span),
    ]
    for idx, (title, z_lo, z_hi) in enumerate(crops, start=4):
        ax = fig.add_subplot(2, 3, idx, projection="3d")
        _plot_mesh_panel(
            ax,
            vd,
            result.refined_63d_mesh.faces,
            wireframe=True,
            elev=10.0,
            azim=-90.0,
            title=title,
            y_down=True,
        )
        ax.set_zlim(z_lo, z_hi)
        ax.set_xlim(float(np.min(vc[:, 0])) * 0.7, float(np.max(vc[:, 0])) * 0.7)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path
