"""Visualizations for Phase 8.6 regional 3D geometry validation & selective refinement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.geometry_validation_86 import GeometryValidation86Result
from singleview3d.pose.face_landmarks import extract_head_roi_from_pose
from singleview3d.pose.hand_estimator import FINGER_CHAINS
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer


def _region_bbox(verts: np.ndarray, mask_v: np.ndarray, frame: RGBDFrame, pad: int = 35) -> tuple[int, int, int, int]:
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


def _draw_85_86_overlay(
    rgb: np.ndarray,
    sil_85: np.ndarray,
    sil_86: np.ndarray,
    crop_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    canvas = rgb.copy()
    c85, _ = cv2.findContours(sil_85.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c86, _ = cv2.findContours(sil_86.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, c85, -1, (180, 90, 255), 2)
    cv2.drawContours(canvas, c86, -1, (0, 230, 120), 2)
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        canvas = canvas[max(0, y0) : min(canvas.shape[0], y1), max(0, x0) : min(canvas.shape[1], x1)]
    return canvas


def save_all_86_visualizations(
    frame: RGBDFrame,
    result: GeometryValidation86Result,
    pose_landmarks_2d: list[Any],
    out_dir: Path,
) -> dict[str, Path]:
    """Generate all 16 required Phase 8.6 diagnostic visualizations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    intr = frame.intrinsics
    v86 = result.refined_mesh.vertices
    f86 = result.refined_mesh.faces
    sil_85 = rasterize_exact_depth_buffer(result.mesh_85.vertices, result.mesh_85.faces, intr) > 0.1
    sil_86 = rasterize_exact_depth_buffer(v86, f86, intr) > 0.1
    paths: dict[str, Path] = {}

    def _save(fig: Any, name: str) -> None:
        p = out_dir / name
        fig.tight_layout()
        fig.savefig(str(p), dpi=130)
        plt.close(fig)
        paths[name] = p

    # 1-3. Full-body front, side, rear 3D views
    for fname, az, lbl in (
        ("01_full_body_front_3d.png", -90, "Full-Body Front (8.6)"),
        ("02_full_body_side_3d.png", 0, "Full-Body Side (8.6)"),
        ("03_full_body_rear_3d.png", 90, "Full-Body Rear (8.6)"),
    ):
        fig = plt.figure(figsize=(6, 6), dpi=130)
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        _plot_mesh_panel(ax, v86, f86, False, 6, az, lbl, y_down=True)
        _save(fig, fname)

    # 4-5. Left & right hand close-ups
    for fname, h_res in (("04_left_hand_closeup.png", result.hand_detection.left), ("05_right_hand_closeup.png", result.hand_detection.right)):
        fig = plt.figure(figsize=(6, 5), dpi=130)
        if h_res is not None:
            plt.imshow(_draw_85_86_overlay(frame.color, sil_85, sil_86, crop_box=h_res.roi_bbox))
            plt.title(f"{h_res.side.title()} Hand: Purple=8.5, Green=8.6 (valid_d={h_res.valid_depth_count}/21)")
        plt.axis("off")
        _save(fig, fname)

    # 6. Individual finger geometry visualization
    fig = plt.figure(figsize=(12, 5), dpi=130)
    for idx, h_res in enumerate((result.hand_detection.left, result.hand_detection.right), 1):
        ax = fig.add_subplot(1, 2, idx)
        if h_res is not None:
            x0, y0, x1, y1 = h_res.roi_bbox
            ax.imshow(frame.color[y0:y1, x0:x1])
            if h_res.detected:
                for ch in FINGER_CHAINS.values():
                    ax.plot([h_res.landmarks[k].u_px - x0 for k in ch], [h_res.landmarks[k].v_px - y0 for k in ch], "-o", linewidth=1.5, markersize=3)
            h_ev = result.metrics["hands_86"].get(h_res.side, {})
            ax.set_title(f"{h_res.side.title()} Fingers (3D={h_ev.get('err_3d_mean_mm')}mm, tip_sep={h_ev.get('min_fingertip_separation_mm')}mm)")
        ax.axis("off")
    _save(fig, "06_individual_finger_geometry.png")

    # 7-10. Regional close-ups
    head_box = extract_head_roi_from_pose(pose_landmarks_2d, intr.width, intr.height)
    regs = result.regions_13
    closeups = [
        ("07_facial_geometry_closeup.png", head_box, "Facial & Head Geometry (Purple=8.5, Green=8.6)"),
        ("08_shoulder_elbow_closeup.png", _region_bbox(v86, regs["shoulders"] | regs["left_arm"] | regs["right_arm"], frame, 30), "Shoulders & Elbows (Purple=8.5, Green=8.6)"),
        ("09_waist_pelvis_closeup.png", _region_bbox(v86, regs["abdomen_waist"] | regs["hips"], frame, 35), "Waist & Pelvis (Purple=8.5, Green=8.6)"),
        ("10_knee_ankle_foot_closeup.png", _region_bbox(v86, regs["knees"] | regs["legs_feet"], frame, 35), "Knee, Ankle & Foot (Purple=8.5, Green=8.6)"),
    ]
    for fname, box, title in closeups:
        fig = plt.figure(figsize=(6, 5), dpi=130)
        plt.imshow(_draw_85_86_overlay(frame.color, sil_85, sil_86, crop_box=box))
        plt.title(title, fontsize=9); plt.axis("off")
        _save(fig, fname)

    # 11. Mesh wireframe and topology visualization
    fig = plt.figure(figsize=(6, 6), dpi=130)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    _plot_mesh_panel(ax, v86, f86, True, 6, -90, f"Wireframe ({v86.shape[0]} verts / {f86.shape[0]} faces)", y_down=True)
    _save(fig, "11_mesh_wireframe_topology.png")

    # 12. Local edge-length heatmap
    fig = plt.figure(figsize=(10, 5), dpi=130)
    reg_names = list(result.metrics["regional_geometry_86"].keys())
    mean_edges = [result.metrics["regional_geometry_86"][r]["mean_edge_mm"] for r in reg_names]
    plt.barh(reg_names, mean_edges, color="#e76f51")
    plt.axvline(15.0, color="k", linestyle="--", label="15 mm Coarse Threshold")
    plt.xlabel("Mean Edge Length (mm)"); plt.title("Local Edge-Length Resolution by Region"); plt.legend()
    _save(fig, "12_local_edge_length_heatmap.png")

    # 13. Surface curvature visualization
    fig = plt.figure(figsize=(7, 6), dpi=130)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    curv_mm = np.clip(result.vertex_curvature * 1000.0, 0.0, 8.0)
    sc = ax.scatter(v86[::2, 0], v86[::2, 2], -v86[::2, 1], c=curv_mm[::2], cmap="plasma", s=2.0)
    plt.colorbar(sc, ax=ax, fraction=0.03, label="Discrete Curvature (mm)")
    ax.view_init(elev=6, azim=-90); ax.set_title("Surface Curvature Visualization (8.6)")
    _save(fig, "13_surface_curvature_viz.png")

    # 14. Observed-versus-inferred surface visualization
    fig = plt.figure(figsize=(7, 6), dpi=130)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    cls = result.surface_confidence
    for cid, col, lbl in ((0, "#8d99ae", "Prior-Inferred"), (1, "#f4a261", "Low-Conf/Partial"), (2, "#2a9d8f", "High-Conf Observed")):
        m = cls == cid
        if np.any(m):
            ax.scatter(v86[m][::2, 0], v86[m][::2, 2], -v86[m][::2, 1], c=col, s=2.0, label=f"{lbl} ({np.sum(m)})")
    ax.view_init(elev=6, azim=-70); ax.legend(fontsize=8); ax.set_title("3-Category Surface Confidence (8.6)")
    _save(fig, "14_observed_vs_inferred_surface.png")

    # 15. Regional geometry confidence map
    fig = plt.figure(figsize=(10, 5), dpi=130)
    x = np.arange(len(reg_names))
    hi = [result.metrics["regional_geometry_86"][r]["high_conf_observed_pct"] for r in reg_names]
    pa = [result.metrics["regional_geometry_86"][r]["partial_observed_pct"] for r in reg_names]
    inf = [result.metrics["regional_geometry_86"][r]["prior_inferred_pct"] for r in reg_names]
    plt.bar(x, hi, label="High-Conf Obs %", color="#2a9d8f")
    plt.bar(x, pa, bottom=hi, label="Partial Obs %", color="#f4a261")
    plt.bar(x, inf, bottom=np.array(hi) + np.array(pa), label="Prior-Inferred %", color="#8d99ae")
    plt.xticks(x, reg_names, rotation=25, ha="right"); plt.ylabel("% of Vertices"); plt.title("Regional Observation Confidence"); plt.legend()
    _save(fig, "15_regional_geometry_confidence_map.png")

    # 16. Phase 8.5 versus Phase 8.6 comparison
    fig = plt.figure(figsize=(10, 6), dpi=130)
    plt.imshow(_draw_85_86_overlay(frame.color, sil_85, sil_86))
    dc = result.metrics["depth_comparison"]
    plt.title(f"Purple=8.5 (MAE={dc['85_mae_m']}m) | Green=8.6 (MAE={dc['86_mae_m']}m)")
    plt.axis("off")
    _save(fig, "16_phase_85_vs_86_comparison.png")

    return paths
