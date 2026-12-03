"""Visualizations for Phase 8.5 anatomically constrained boundary optimization."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.boundary_refinement_85 import BoundaryRefinement85Result
from singleview3d.pose.hand_estimator import FINGER_CHAINS
from singleview3d.reconstruction import MeshData
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer


def _draw_four_contours(
    rgb: np.ndarray,
    sil_base: np.ndarray,
    sil_84b: np.ndarray | None,
    sil_84c: np.ndarray,
    sil_85: np.ndarray,
    crop_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    canvas = rgb.copy()
    specs = [
        (sil_base, (60, 140, 255)),  # Blue: Baseline 6.3G
        (sil_84b, (255, 140, 0)),    # Orange: 8.4B
        (sil_84c, (180, 90, 255)),   # Purple: 8.4C
        (sil_85, (0, 230, 120)),     # Green: 8.5
    ]
    for sil, col in specs:
        if sil is None:
            continue
        cs, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cs, -1, col, 2)
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        canvas = canvas[max(0, y0) : min(canvas.shape[0], y1), max(0, x0) : min(canvas.shape[1], x1)]
    return canvas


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


def save_all_85_visualizations(
    frame: RGBDFrame,
    result: BoundaryRefinement85Result,
    out_dir: Path,
    mesh_84b: MeshData | None = None,
) -> dict[str, Path]:
    """Generate all 14 required Phase 8.5 diagnostic visualizations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    intr = frame.intrinsics
    zb = rasterize_exact_depth_buffer(result.baseline_mesh.vertices, result.baseline_mesh.faces, intr)
    sil_b = zb > 0.1
    z84b = rasterize_exact_depth_buffer(mesh_84b.vertices, mesh_84b.faces, intr) if mesh_84b is not None else None
    sil_84b = (z84b > 0.1) if z84b is not None else None
    z84c = rasterize_exact_depth_buffer(result.input_84c_mesh.vertices, result.input_84c_mesh.faces, intr)
    sil_84c = z84c > 0.1
    z85 = rasterize_exact_depth_buffer(result.refined_mesh.vertices, result.refined_mesh.faces, intr)
    sil_85 = z85 > 0.1

    paths: dict[str, Path] = {}

    def _save(fig: Any, name: str) -> None:
        p = out_dir / name
        fig.tight_layout()
        fig.savefig(str(p), dpi=130)
        plt.close(fig)
        paths[name] = p

    # 1. Baseline 6.3G vs 8.4B vs 8.4C vs 8.5 full-body overlay
    fig = plt.figure(figsize=(10, 6), dpi=130)
    plt.imshow(_draw_four_contours(frame.color, sil_b, sil_84b, sil_84c, sil_85))
    m85 = result.metrics["refined_85"]
    plt.title(
        f"Blue=6.3G | Orange=8.4B | Purple=8.4C | Green=8.5 "
        f"(Rec={m85['silhouette_recall']}, MAE={m85['depth_mae_m']}m)",
        fontsize=8.5,
    )
    plt.axis("off")
    _save(fig, "01_overlay_4way_comparison.png")

    # 2. Anatomical torso polygon overlay
    poly_vis = frame.color.copy()
    poly_vis[result.torso_masks.torso_polygon_mask] = (
        0.55 * poly_vis[result.torso_masks.torso_polygon_mask] + 0.45 * np.array([0, 220, 120])
    ).astype(np.uint8)
    fig = plt.figure(figsize=(10, 6), dpi=130)
    plt.imshow(poly_vis); plt.title("Anatomical Torso Polygon (Shoulders -> Hips)"); plt.axis("off")
    _save(fig, "02_anatomical_torso_polygon.png")

    # 3. Arm-exclusion mask visualization
    arm_vis = frame.color.copy()
    arm_vis[result.torso_masks.torso_only_mask] = [50, 210, 110]
    arm_vis[result.torso_masks.arm_exclusion_mask] = [235, 65, 65]
    fig = plt.figure(figsize=(10, 6), dpi=130)
    plt.imshow(arm_vis); plt.title("Green=Torso-Only Mask | Red=Arm & Underarm Exclusion Capsules"); plt.axis("off")
    _save(fig, "03_arm_exclusion_mask.png")

    # 4. Upper abdomen, waist, pelvis and hip observation masks
    sub_vis = frame.color.copy()
    palette = {
        "upper_abdomen": [255, 200, 50],
        "natural_waist": [50, 230, 120],
        "pelvis": [70, 160, 255],
        "max_hip_width": [210, 90, 255],
    }
    for k, col in palette.items():
        sub_vis[result.torso_masks.sub_region_masks[k]] = col
    fig = plt.figure(figsize=(10, 6), dpi=130)
    plt.imshow(sub_vis); plt.title("Yellow=UpperAbd | Green=NaturalWaist | Blue=Pelvis | Purple=MaxHip"); plt.axis("off")
    _save(fig, "04_waist_hip_observation_masks.png")

    # 5. Waist measurement comparison
    fig = plt.figure(figsize=(10, 5), dpi=130)
    cats = ["upper_abdomen", "natural_waist", "pelvis", "max_hip_width"]
    x = np.arange(len(cats))
    w_obs = [result.metrics["refined_85"]["waist_hips"][c]["obs_width_m"] or 0 for c in cats]
    w_b = [result.metrics["baseline"]["waist_hips"][c]["mesh_width_m"] or 0 for c in cats]
    w_c = [result.metrics["refined_84c"]["waist_hips"][c]["mesh_width_m"] or 0 for c in cats]
    w_85 = [result.metrics["refined_85"]["waist_hips"][c]["mesh_width_m"] or 0 for c in cats]
    plt.bar(x - 0.27, w_obs, 0.18, label="Obs Torso-Only", color="#333333")
    plt.bar(x - 0.09, w_b, 0.18, label="6.3G Base", color="#3c8cff")
    plt.bar(x + 0.09, w_c, 0.18, label="8.4C", color="#b45aff")
    plt.bar(x + 0.27, w_85, 0.18, label="8.5", color="#00e678")
    plt.xticks(x, cats); plt.ylabel("Width (m)"); plt.title("Torso-Only Waist & Hip Width Comparison"); plt.legend()
    _save(fig, "05_waist_measurement_comparison.png")

    # 6. Head boundary close-up
    fig = plt.figure(figsize=(7, 6), dpi=130)
    plt.imshow(_draw_four_contours(frame.color, sil_b, sil_84b, sil_84c, sil_85, crop_box=result.head_roi_bbox))
    plt.title("Head Boundary: Blue=6.3G | Orange=8.4B | Purple=8.4C | Green=8.5"); plt.axis("off")
    _save(fig, "06_head_boundary_closeup.png")

    # 7 & 8. Left & Right hand close-ups
    for fname, h_res in (("07_left_hand_closeup.png", result.hand_detection.left), ("08_right_hand_closeup.png", result.hand_detection.right)):
        fig = plt.figure(figsize=(7, 6), dpi=130)
        if h_res is not None:
            plt.imshow(_draw_four_contours(frame.color, sil_b, sil_84b, sil_84c, sil_85, crop_box=h_res.roi_bbox))
            plt.title(f"{h_res.side.title()} Hand (Blue=Base, Orange=8.4B, Purple=8.4C, Green=8.5)")
        plt.axis("off")
        _save(fig, fname)

    # 9. Finger landmark and mesh alignment
    fig = plt.figure(figsize=(12, 5), dpi=130)
    for idx, h_res in enumerate((result.hand_detection.left, result.hand_detection.right), 1):
        ax = fig.add_subplot(1, 2, idx)
        if h_res is not None:
            x0, y0, x1, y1 = h_res.roi_bbox
            ax.imshow(_draw_four_contours(frame.color, sil_b, sil_84b, sil_84c, sil_85, crop_box=h_res.roi_bbox))
            if h_res.detected:
                for ch in FINGER_CHAINS.values():
                    ax.plot([h_res.landmarks[k].u_px - x0 for k in ch], [h_res.landmarks[k].v_px - y0 for k in ch], "y.-", linewidth=1.3)
            ev = m85["hands"].get(h_res.side, {})
            ax.set_title(f"{h_res.side.title()} (2D={ev.get('reproj_2d_mean_px')}px, 3D={ev.get('err_3d_mean_mm')}mm)")
        ax.axis("off")
    _save(fig, "09_finger_landmark_alignment.png")

    # 10. Lower-leg and footwear boundary comparison
    leg_box = _region_bbox(result.refined_mesh.vertices, result.regions_13["legs_feet"], frame, pad=35)
    fig = plt.figure(figsize=(8, 6), dpi=130)
    plt.imshow(_draw_four_contours(frame.color, sil_b, sil_84b, sil_84c, sil_85, crop_box=leg_box))
    plt.title("Lower-Leg & Footwear: Blue=Base | Orange=8.4B | Purple=8.4C | Green=8.5"); plt.axis("off")
    _save(fig, "10_lower_leg_footwear_comparison.png")

    # 11. Regional vertex displacement heatmap (vs 6.3G baseline)
    dv_mm = np.linalg.norm(result.refined_mesh.vertices - result.baseline_mesh.vertices, axis=1) * 1000.0
    reg_vals = {
        g: round(float(np.mean(dv_mm[np.logical_or.reduce([result.regions_13[sk] for sk in sks])])), 2)
        for g, sks in {
            "head_face": ("face_head", "neck"),
            "hands": ("hands",),
            "shoulders_arms": ("shoulders", "left_arm", "right_arm"),
            "chest_torso": ("chest_torso",),
            "abdomen_waist": ("abdomen_waist",),
            "hips": ("hips",),
            "thighs_knees": ("left_thigh", "right_thigh", "knees"),
            "legs_feet": ("legs_feet",),
        }.items()
    }
    fig = plt.figure(figsize=(10, 5), dpi=130)
    plt.bar(list(reg_vals.keys()), list(reg_vals.values()), color="#2a9d8f")
    plt.ylabel("Mean Delta vs Baseline (mm)"); plt.xticks(rotation=25, ha="right"); plt.title("Phase 8.5 Regional Displacement")
    _save(fig, "11_regional_displacement_heatmap.png")

    # 12. Depth residual heatmap (identical 0..0.04 m scale)
    fig = plt.figure(figsize=(15, 5), dpi=130)
    panels = [("6.3G Base", zb, sil_b), ("8.4C", z84c, sil_84c), ("8.5", z85, sil_85)]
    for idx, (lbl, zm, silm) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 3, idx)
        res_m = np.where(result.point_cloud.valid_mask & silm & (result.point_cloud.clean_depth_map > 0.1), np.abs(zm - result.point_cloud.clean_depth_map), 0.0)
        im = ax.imshow(res_m, cmap="hot", vmin=0.0, vmax=0.04)
        ax.set_title(f"{lbl} Depth Residual (m)"); ax.axis("off")
    plt.colorbar(im, ax=fig.axes, fraction=0.02, pad=0.02)
    p12 = out_dir / "12_depth_residual_heatmap.png"
    fig.savefig(str(p12), dpi=130); plt.close(fig); paths["12_depth_residual_heatmap.png"] = p12

    # 13. Front, side, and rear 3D mesh comparison (8.5)
    fig = plt.figure(figsize=(15, 6), dpi=130)
    for idx, (az, lbl) in enumerate(((-90, "Front (8.5)"), (0, "Side (8.5)"), (90, "Rear (8.5)")), 1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        _plot_mesh_panel(ax, result.refined_mesh.vertices, result.refined_mesh.faces, False, 6, az, lbl, y_down=True)
    _save(fig, "13_front_side_rear_views.png")

    # 14. Observed-supported versus inferred geometry visualization
    vis_v = result.refined_mesh.vertices[result.visible_vertex_mask]
    inf_v = result.refined_mesh.vertices[~result.visible_vertex_mask]
    fig = plt.figure(figsize=(8, 6), dpi=130)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.scatter(inf_v[::4, 0], inf_v[::4, 2], -inf_v[::4, 1], s=1.5, c="#9ba5b2", alpha=0.5, label="Inferred")
    ax.scatter(vis_v[::4, 0], vis_v[::4, 2], -vis_v[::4, 1], s=1.5, c="#2a9d8f", alpha=0.8, label="Observed-Supported")
    ax.view_init(elev=6, azim=-70); ax.legend(); ax.set_title("Observed-Supported vs Inferred Vertices (8.5)")
    _save(fig, "14_observed_vs_inferred_geometry.png")

    return paths
