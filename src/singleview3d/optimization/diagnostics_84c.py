"""Visualizations for Phase 8.4C anatomical boundary, hand, and waist refinement."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.boundary_refinement_84c import BoundaryRefinement84CResult
from singleview3d.pose.hand_estimator import FINGER_CHAINS
from singleview3d.reconstruction import MeshData
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer


def _draw_three_contours(
    rgb: np.ndarray,
    sil_base: np.ndarray,
    sil_84b: np.ndarray | None,
    sil_84c: np.ndarray,
    crop_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    canvas = rgb.copy()
    c_base, _ = cv2.findContours(sil_base.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, c_base, -1, (60, 140, 255), 2)  # Blue: Baseline
    if sil_84b is not None:
        c_b, _ = cv2.findContours(sil_84b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, c_b, -1, (255, 140, 0), 2)   # Orange: 8.4B
    c_c, _ = cv2.findContours(sil_84c.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, c_c, -1, (0, 220, 120), 2)       # Green: 8.4C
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


def save_all_84c_visualizations(
    frame: RGBDFrame,
    result: BoundaryRefinement84CResult,
    out_dir: Path,
    mesh_84b: MeshData | None = None,
) -> dict[str, Path]:
    """Generate all 12 required Phase 8.4C diagnostic visualizations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    intr = frame.intrinsics
    sil_b = rasterize_exact_depth_buffer(result.baseline_mesh.vertices, result.baseline_mesh.faces, intr) > 0.1
    sil_84b = (
        rasterize_exact_depth_buffer(mesh_84b.vertices, mesh_84b.faces, intr) > 0.1
        if mesh_84b is not None else None
    )
    sil_c = rasterize_exact_depth_buffer(result.refined_mesh.vertices, result.refined_mesh.faces, intr) > 0.1
    paths: dict[str, Path] = {}

    # 1. Full-body RGB overlay: baseline vs 8.4B vs 8.4C
    fig = plt.figure(figsize=(10, 6), dpi=130)
    plt.imshow(_draw_three_contours(frame.color, sil_b, sil_84b, sil_c))
    mb, mc = result.metrics["baseline"], result.metrics["refined_84c"]
    plt.title(
        f"Blue=Baseline(Rec={mb['silhouette_recall']}) | Orange=8.4B | "
        f"Green=8.4C(Rec={mc['silhouette_recall']}, Prec3px={mc['boundary_precision_3px']}, MAE={mc['depth_mae_m']}m)",
        fontsize=8.5,
    )
    plt.axis("off")
    p = out_dir / "overlay_comparison_84c.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["overlay_comparison_84c"] = p

    # 2. Full-body front, side, and rear views
    fig = plt.figure(figsize=(15, 6), dpi=130)
    all_v = np.vstack([result.refined_mesh.vertices, result.baseline_mesh.vertices])
    for idx, (azim, title) in enumerate([(-90, "Front (8.4C)"), (0, "Side (8.4C)"), (90, "Rear (8.4C)")], 1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        _plot_mesh_panel(ax, result.refined_mesh.vertices, result.refined_mesh.faces, False, 6, azim, title, y_down=True)
    p = out_dir / "full_body_views_84c.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["full_body_views_84c"] = p

    # 3-4, 7-9: Regional contour closeups (identical scale/crop across Baseline, 8.4B, 8.4C)
    regs = result.regions_13
    closeup_specs = [
        ("closeup_waist_hips", regs["abdomen_waist"] | regs["hips"], "Waist & Hips: Blue=Base, Orange=8.4B, Green=8.4C"),
        ("closeup_abdomen_waist", regs["abdomen_waist"] | regs["chest_torso"], "Abdomen-to-Waist Transition"),
        ("closeup_arms_elbows", regs["shoulders"] | regs["left_arm"] | regs["right_arm"], "Arms & Elbows Boundary"),
        ("closeup_thighs_knees", regs["left_thigh"] | regs["right_thigh"] | regs["knees"], "Thighs & Knees Boundary"),
        ("closeup_ankles_footwear", regs["legs_feet"], "Ankles & Footwear Boundary"),
    ]
    for key, rmask, title in closeup_specs:
        box = _region_bbox(result.refined_mesh.vertices, rmask, frame, pad=40)
        fig = plt.figure(figsize=(12, 5), dpi=130)
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.imshow(_draw_three_contours(frame.color, sil_b, sil_84b, sil_c, crop_box=box))
        ax1.set_title(title, fontsize=9); ax1.axis("off")
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        _plot_mesh_panel(ax2, result.refined_mesh.vertices, result.refined_mesh.faces, False, 6, -90, f"{title} (3D 8.4C)", y_down=True)
        p = out_dir / f"{key}.png"
        fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
        paths[key] = p

    # 5. Left and right hand close-ups
    fig = plt.figure(figsize=(12, 5), dpi=130)
    for idx, hand_res in enumerate((result.hand_detection.left, result.hand_detection.right), 1):
        ax = fig.add_subplot(1, 2, idx)
        if hand_res is not None:
            crop_img = _draw_three_contours(frame.color, sil_b, sil_84b, sil_c, crop_box=hand_res.roi_bbox)
            ax.imshow(crop_img)
            ax.set_title(f"{hand_res.side.title()} Hand (det={hand_res.detected}, valid_d={hand_res.valid_depth_count})", fontsize=9)
        ax.axis("off")
    p = out_dir / "closeup_hands_left_right.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["closeup_hands_left_right"] = p

    # 6. Finger landmark and geometry visualization
    fig = plt.figure(figsize=(12, 5), dpi=130)
    for idx, hand_res in enumerate((result.hand_detection.left, result.hand_detection.right), 1):
        ax = fig.add_subplot(1, 2, idx)
        if hand_res is not None:
            x0, y0, x1, y1 = hand_res.roi_bbox
            ax.imshow(frame.color[y0:y1, x0:x1])
            if hand_res.detected and hand_res.landmarks:
                for chain in FINGER_CHAINS.values():
                    xs = [hand_res.landmarks[k].u_px - x0 for k in chain]
                    ys = [hand_res.landmarks[k].v_px - y0 for k in chain]
                    ax.plot(xs, ys, "-o", linewidth=1.8, markersize=3.5)
            ax.set_title(f"{hand_res.side.title()} 21 Hand Landmarks", fontsize=9)
        ax.axis("off")
    p = out_dir / "hand_landmarks_geometry.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["hand_landmarks_geometry"] = p

    # 10. Boundary confidence heatmap + Part A vertex classification
    fig = plt.figure(figsize=(12, 5), dpi=130)
    ax1 = fig.add_subplot(1, 2, 1)
    vis_conf = cv2.dilate(result.supervision.confidence_map, np.ones((3, 3), np.float32))
    im1 = ax1.imshow(vis_conf, cmap="inferno", vmin=0.0, vmax=1.0)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    ax1.set_title("Boundary Confidence Heatmap", fontsize=9); ax1.axis("off")
    ax2 = fig.add_subplot(1, 2, 2)
    cls_84b = result.metrics.get("vertex_classification_counts_84b") or {}
    cls_84c = result.metrics["vertex_classification_counts_84c"]
    cats = ["stable", "uncertain", "excessively_displaced", "unsupported"]
    x = np.arange(len(cats))
    ax2.bar(x - 0.18, [cls_84b.get(c, 0) for c in cats], 0.35, label="8.4B", color="#ff8c00")
    ax2.bar(x + 0.18, [cls_84c.get(c, 0) for c in cats], 0.35, label="8.4C", color="#00dc78")
    ax2.set_xticks(x); ax2.set_xticklabels(["Stable", "Uncertain", "Excessive", "Unsupported"], fontsize=8)
    ax2.set_title("Rim Vertex Classification (8.4B vs 8.4C)", fontsize=9); ax2.legend()
    p = out_dir / "boundary_confidence_heatmap.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["boundary_confidence_heatmap"] = p

    # 11. Vertex displacement heatmap (8.4B vs 8.4C)
    fig = plt.figure(figsize=(10, 5), dpi=130)
    names = list(result.metrics["regional_mean_delta_m"].keys())
    vals_c = [result.metrics["regional_mean_delta_m"][k] * 1000.0 for k in names]
    plt.bar(names, vals_c, color="#2a9d8f")
    plt.ylabel("Mean Vertex Delta vs Baseline (mm)")
    plt.title(f"Phase 8.4C Regional Displacement (Max Nbr Jump={result.metrics['refined_84c']['nbr_jump_max_mm']} mm)")
    plt.xticks(rotation=25, ha="right", fontsize=8); plt.grid(axis="y", alpha=0.3)
    p = out_dir / "vertex_displacement_heatmap.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["vertex_displacement_heatmap"] = p

    # 12. Mesh quality and topology visualization
    fig = plt.figure(figsize=(10, 5), dpi=130)
    qb, qc = result.metrics["mesh_quality_baseline"], result.metrics["mesh_quality_refined_84c"]
    m_names = ["median_aspect_ratio", "p95_aspect_ratio", "rel_edge_distortion_median_pct", "near_degenerate_triangles_1e7"]
    x = np.arange(len(m_names))
    plt.bar(x - 0.18, [qb[k] for k in m_names], 0.35, label="Baseline", color="#3c8cff")
    plt.bar(x + 0.18, [qc[k] for k in m_names], 0.35, label="Refined 8.4C", color="#00dc78")
    plt.xticks(x, ["Med Aspect", "P95 Aspect", "Med Edge Dist %", "Near-Degen Tris"], fontsize=8.5)
    plt.title("Mesh Quality & Topology Preservation (10,475 verts / 20,908 faces)")
    plt.legend(); plt.grid(axis="y", alpha=0.3)
    p = out_dir / "mesh_quality_topology.png"
    fig.tight_layout(); fig.savefig(str(p), dpi=130); plt.close(fig)
    paths["mesh_quality_topology"] = p

    return paths
