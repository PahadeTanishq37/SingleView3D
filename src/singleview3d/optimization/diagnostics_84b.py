"""Visualizations for Phase 8.4B confidence-weighted silhouette boundary refinement."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.boundary_refinement_84b import (
    SEVEN_REGIONS_MAP,
    BoundaryRefinement84BResult,
)
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer


def _draw_silhouette_overlay(
    rgb: np.ndarray,
    sil_base: np.ndarray,
    sil_ref: np.ndarray,
    crop_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    canvas = rgb.copy()
    c_base, _ = cv2.findContours(sil_base.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_ref, _ = cv2.findContours(sil_ref.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, c_base, -1, (60, 140, 255), 2)   # Blue: Baseline 6.3G
    cv2.drawContours(canvas, c_ref, -1, (255, 140, 0), 2)     # Orange: Refined 8.4B
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        canvas = canvas[max(0, y0) : min(canvas.shape[0], y1), max(0, x0) : min(canvas.shape[1], x1)]
    return canvas


def _region_bbox(
    verts: np.ndarray,
    mask_v: np.ndarray,
    frame: RGBDFrame,
    pad: int = 35,
) -> tuple[int, int, int, int]:
    sel = verts[mask_v]
    intr = frame.intrinsics
    if sel.shape[0] == 0:
        return (0, 0, intr.width, intr.height)
    zs = np.maximum(sel[:, 2], 0.1)
    u = intr.fx * (sel[:, 0] / zs) + intr.cx
    v = intr.fy * (sel[:, 1] / zs) + intr.cy
    return (
        max(0, int(np.min(u)) - pad),
        max(0, int(np.min(v)) - pad),
        min(intr.width, int(np.max(u)) + pad),
        min(intr.height, int(np.max(v)) + pad),
    )


def save_all_84b_visualizations(
    frame: RGBDFrame,
    result: BoundaryRefinement84BResult,
    out_dir: Path,
) -> dict[str, Path]:
    """Generate all 10 required Phase 8.4B before-vs-after visualizations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    intr = frame.intrinsics
    sil_b = rasterize_exact_depth_buffer(result.baseline_mesh.vertices, result.baseline_mesh.faces, intr) > 0.1
    sil_r = rasterize_exact_depth_buffer(result.refined_mesh.vertices, result.refined_mesh.faces, intr) > 0.1
    paths: dict[str, Path] = {}

    # 1. overlay_comparison.png
    over = _draw_silhouette_overlay(frame.color, sil_b, sil_r)
    fig = plt.figure(figsize=(10, 6), dpi=130)
    plt.imshow(over)
    mb, mr = result.metrics["baseline"], result.metrics["refined_84b"]
    plt.title(
        f"Blue=Baseline (Recall={mb['silhouette_recall']}, Dist={mb['median_mask_to_mesh_dist_px']}px) | "
        f"Orange=8.4B (Recall={mr['silhouette_recall']}, Dist={mr['median_mask_to_mesh_dist_px']}px)",
        fontsize=9,
    )
    plt.axis("off")
    p = out_dir / "overlay_comparison.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["overlay_comparison"] = p

    # 2. full_body_front_comparison.png
    fig = plt.figure(figsize=(12, 6), dpi=130)
    for idx, (msh, title) in enumerate([(result.baseline_mesh, "Baseline (6.3G)"), (result.refined_mesh, "Refined (8.4B)")], 1):
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        _plot_mesh_panel(ax, msh.vertices, msh.faces, wireframe=False, elev=10.0, azim=-90.0, title=title, y_down=True)
    p = out_dir / "full_body_front_comparison.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["full_body_front_comparison"] = p

    # 3-7. Regional close-ups
    r13 = result.regions_13
    closeup_specs = [
        ("closeup_head_face.png", "Head & Face", r13["face_head"] | r13["neck"]),
        ("closeup_hands_fingers.png", "Hands & Fingers", r13["hands"]),
        ("closeup_shoulders_arms.png", "Shoulders & Arms", r13["shoulders"] | r13["left_arm"] | r13["right_arm"]),
        ("closeup_thighs_knees.png", "Thighs & Knees", r13["left_thigh"] | r13["right_thigh"] | r13["knees"]),
        ("closeup_lower_legs_feet.png", "Lower Legs & Feet", r13["legs_feet"]),
    ]
    for fname, title, vmask in closeup_specs:
        box = _region_bbox(result.refined_mesh.vertices, vmask, frame, pad=35)
        crop_b = _draw_silhouette_overlay(frame.color, sil_b, np.zeros_like(sil_b), box)
        crop_r = _draw_silhouette_overlay(frame.color, np.zeros_like(sil_r), sil_r, box)
        fig = plt.figure(figsize=(10, 4.8), dpi=130)
        fig.suptitle(f"Phase 8.4B Close-Up: {title}", fontsize=11)
        ax1 = fig.add_subplot(1, 2, 1); ax1.imshow(crop_b); ax1.set_title("Baseline (Blue)"); ax1.axis("off")
        ax2 = fig.add_subplot(1, 2, 2); ax2.imshow(crop_r); ax2.set_title("Refined 8.4B (Orange)"); ax2.axis("off")
        p = out_dir / fname
        fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
        paths[fname.replace(".png", "")] = p

    # 8. boundary_confidence_heatmap.png
    fig = plt.figure(figsize=(10, 6), dpi=130)
    conf_vis = np.where(result.supervision.boundary_mask, result.supervision.confidence_map, np.nan)
    plt.imshow(frame.color, alpha=0.45)
    im = plt.imshow(conf_vis, cmap="jet", vmin=0.0, vmax=1.0)
    plt.title("Phase 8.4B Boundary Confidence Map (0=Low/Invalid Depth, 1=High)")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.axis("off")
    p = out_dir / "boundary_confidence_heatmap.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["boundary_confidence_heatmap"] = p

    # 9. regional_displacement.png
    fig = plt.figure(figsize=(10, 5), dpi=130)
    names = list(SEVEN_REGIONS_MAP.keys())
    vals = [result.metrics["regional_mean_delta_m"][n] * 1000.0 for n in names]
    plt.bar(names, vals, color="#2a9d8f")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Mean Vertex Change vs. Baseline (mm)")
    plt.title("Phase 8.4B Regional Boundary Deformation (Chest/Torso Protected)")
    plt.grid(axis="y", alpha=0.3)
    p = out_dir / "regional_displacement.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["regional_displacement"] = p

    # 10. refined_views_84b.png
    fig = plt.figure(figsize=(15, 5.5), dpi=130)
    fig.suptitle("Phase 8.4B Refined Mesh (Front, Side, Rear)", fontsize=13)
    for idx, azim, title in [(1, -90.0, "Front"), (2, 0.0, "Side"), (3, 90.0, "Rear Prior")]:
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        _plot_mesh_panel(ax, result.refined_mesh.vertices, result.refined_mesh.faces, wireframe=False, elev=10.0, azim=azim, title=title, y_down=True)
    p = out_dir / "refined_views_84b.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["refined_views_84b"] = p

    return paths
