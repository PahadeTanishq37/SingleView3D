"""Visualizations and markdown report generation for Phase 6.3F."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.lower_body_refinement_63f import LowerBodyRefinement63FResult
from singleview3d.optimization.targeted_refinement_63e import REGION_NAMES_13
from singleview3d.optimization.visibility import rasterize_mesh_depth_and_silhouette
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel


def save_63f_views(result: LowerBodyRefinement63FResult, output_path: Path) -> Path:
    """Render Front, Side, and Rear Solid + Wireframe views of the Phase 6.3F mesh."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 10), dpi=130)
    fig.suptitle("Phase 6.3F: Lower-Body Geometry Recovery (Front, Side, Rear)", fontsize=14)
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
            result.refined_63f_mesh.vertices,
            result.refined_63f_mesh.faces,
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


def save_63f_overlay(
    rgb: np.ndarray,
    result: LowerBodyRefinement63FResult,
    frame: RGBDFrame,
    output_path: Path,
) -> Path:
    """Overlay Phase 6.3F visible vertices and silhouette onto original RGB."""
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis_v = result.refined_63f_mesh.vertices[result.visible_vertex_mask]
    intr = frame.intrinsics
    if vis_v.shape[0] > 0:
        z_s = np.maximum(vis_v[:, 2], 0.1)
        u = np.rint(intr.fx * (vis_v[:, 0] / z_s) + intr.cx).astype(np.int32)
        v = np.rint(intr.fy * (vis_v[:, 1] / z_s) + intr.cy).astype(np.int32)
        ok = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
        for px, py in zip(u[ok], v[ok]):
            canvas[py, px] = (0, 255, 180)

    _, sil = rasterize_mesh_depth_and_silhouette(
        result.refined_63f_mesh.vertices, result.refined_63f_mesh.faces, intr
    )
    contours, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (0, 165, 255), 2)

    m = result.refinement_metrics["phase_6_3f"]
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"Phase 6.3F | Blocked MAE={m['heldout_depth']['mae_m']}m | IoU={m['silhouette_iou']} | Body={m['body_2d_mean_error_px']}px",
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


def save_63f_lower_body_comparison(
    result: LowerBodyRefinement63FResult,
    output_path: Path,
) -> Path:
    """Compare Phase 6.3E vs 6.3F lower-body regional MAE and coverage."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reg = result.regional_metrics["heldout_regional_depth"]
    cov = result.depth_coverage_metrics
    target = ["hips", "left_thigh", "right_thigh", "knees", "legs_feet", "hands"]

    mae_e = [reg["phase_6_3e"][r]["mae_m"] or 0.0 for r in target]
    mae_f = [reg["phase_6_3f"][r]["mae_m"] or 0.0 for r in target]
    cov_e = [cov["phase_6_3e"][r]["heldout_coverage_body_pct"] for r in target]
    cov_f = [cov["phase_6_3f"][r]["heldout_coverage_body_pct"] for r in target]

    fig = plt.figure(figsize=(14, 5.5), dpi=130)
    fig.suptitle("Phase 6.3F: Lower-Body & Hands Accuracy vs. Body Coverage (6.3E vs 6.3F)", fontsize=13)

    x = np.arange(len(target))
    w = 0.34
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.bar(x - w / 2, mae_e, width=w, label="Phase 6.3E", color="#7c9eb2")
    ax1.bar(x + w / 2, mae_f, width=w, label="Phase 6.3F", color="#2a9d8f")
    ax1.set_xticks(x)
    ax1.set_xticklabels(target, rotation=25, ha="right")
    ax1.set_ylabel("Blocked Held-Out Depth MAE (m)")
    ax1.set_title("Regional Held-Out MAE")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.bar(x - w / 2, cov_e, width=w, label="Phase 6.3E", color="#7c9eb2")
    ax2.bar(x + w / 2, cov_f, width=w, label="Phase 6.3F", color="#e76f51")
    ax2.set_xticks(x)
    ax2.set_xticklabels(target, rotation=25, ha="right")
    ax2.set_ylabel("Floor-Free Body Coverage (%)")
    ax2.set_title("Regional Held-Out Body Coverage (%)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def save_63f_thigh_closeups(
    result: LowerBodyRefinement63FResult,
    output_path: Path,
) -> Path:
    """Render side-by-side 6.3E vs 6.3F close-ups of right and left thighs."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ve = result.refined_63e_mesh.vertices
    vf = result.refined_63f_mesh.vertices
    y_min, y_max = float(np.min(-vf[:, 1])), float(np.max(-vf[:, 1]))
    h_span = y_max - y_min
    z_lo, z_hi = y_min + 0.22 * h_span, y_min + 0.49 * h_span

    fig = plt.figure(figsize=(14, 6.5), dpi=130)
    fig.suptitle("Phase 6.3F: Thigh Geometry Close-Up (6.3E vs 6.3F)", fontsize=13)

    for idx, (verts, wire, title) in enumerate(
        [
            (ve, False, "Phase 6.3E Thighs (Solid)"),
            (vf, False, "Phase 6.3F Thighs (Solid)"),
            (vf, True, "Phase 6.3F Thighs (Wireframe)"),
        ],
        start=1,
    ):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        _plot_mesh_panel(
            ax, verts, result.refined_63f_mesh.faces, wireframe=wire, elev=10.0, azim=-90.0, title=title, y_down=True
        )
        ax.set_zlim(z_lo, z_hi)
        ax.set_xlim(float(np.min(vf[:, 0])) * 0.45, float(np.max(vf[:, 0])) * 0.45)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def save_63f_knee_feet_comparison(
    result: LowerBodyRefinement63FResult,
    output_path: Path,
) -> Path:
    """Render side-by-side 6.3E vs 6.3F close-ups of knees, lower legs, and feet."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ve = result.refined_63e_mesh.vertices
    vf = result.refined_63f_mesh.vertices
    y_min, y_max = float(np.min(-vf[:, 1])), float(np.max(-vf[:, 1]))
    h_span = y_max - y_min
    z_lo, z_hi = y_min, y_min + 0.30 * h_span

    fig = plt.figure(figsize=(14, 6.5), dpi=130)
    fig.suptitle("Phase 6.3F: Knees, Lower Legs & Footwear Close-Up (6.3E vs 6.3F)", fontsize=13)

    for idx, (verts, wire, title) in enumerate(
        [
            (ve, False, "Phase 6.3E Knees & Feet (Solid)"),
            (vf, False, "Phase 6.3F Knees & Feet (Solid)"),
            (vf, True, "Phase 6.3F Knees & Feet (Wireframe)"),
        ],
        start=1,
    ):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        _plot_mesh_panel(
            ax, verts, result.refined_63f_mesh.faces, wireframe=wire, elev=10.0, azim=-90.0, title=title, y_down=True
        )
        ax.set_zlim(z_lo, z_hi)
        ax.set_xlim(float(np.min(vf[:, 0])) * 0.50, float(np.max(vf[:, 0])) * 0.50)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def save_63f_depth_coverage_visualization(
    rgb: np.ndarray,
    result: LowerBodyRefinement63FResult,
    frame: RGBDFrame,
    output_path: Path,
) -> Path:
    """Visualize floor rejection, matched vs unmatched body pixels, and residual heatmap."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pd_f, _ = rasterize_mesh_depth_and_silhouette(
        result.refined_63f_mesh.vertices, result.refined_63f_mesh.faces, frame.intrinsics
    )
    h, w = frame.depth_raw.shape
    cov_vis = np.zeros((h, w, 3), dtype=np.uint8)
    raw_v = result.point_cloud.valid_mask
    body_v = result.body_valid_mask
    floor_v = raw_v & (~body_v)
    matched = body_v & (pd_f > 0.1)
    unmatched_body = body_v & (pd_f <= 0.1)

    cov_vis[matched] = (50, 190, 140)       # Green: matched body pixels
    cov_vis[unmatched_body] = (240, 180, 50)  # Amber: unmatched body/clothing/footwear
    cov_vis[floor_v] = (220, 60, 60)          # Red: rejected floor leakage

    res_map = np.full((h, w), np.nan, dtype=np.float32)
    res_map[matched] = (pd_f[matched] - result.point_cloud.clean_depth_map[matched]) * 1000.0

    fig = plt.figure(figsize=(15, 6), dpi=130)
    fr = result.depth_coverage_metrics["floor_rejection"]
    fig.suptitle(
        f"Phase 6.3F: Lower-Body Coverage Audit (Floor Rejected={fr['total_floor_rejected']} px)",
        fontsize=13,
    )

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(rgb)
    ax1.set_title("Original RGB", fontsize=10)
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(cov_vis)
    ax2.set_title("Green=Matched | Amber=Unmatched Body | Red=Floor", fontsize=10)
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 3, 3)
    im = ax3.imshow(res_map, cmap="coolwarm", vmin=-60.0, vmax=60.0)
    ax3.set_title("Phase 6.3F Signed Depth Residual (mm)", fontsize=10)
    ax3.axis("off")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def write_refinement_report_63f(
    result: LowerBodyRefinement63FResult,
    output_path: Path,
) -> Path:
    """Write detailed Phase 6.3F audit & comparison report."""
    fr = result.depth_coverage_metrics["floor_rejection"]
    me = result.refinement_metrics["phase_6_3e"]
    mf = result.refinement_metrics["phase_6_3f"]
    reg = result.regional_metrics["heldout_regional_depth"]
    disp = result.regional_metrics["regional_displacement"]
    cov_e = result.depth_coverage_metrics["phase_6_3e"]
    cov_f = result.depth_coverage_metrics["phase_6_3f"]

    lines = [
        "# Phase 6.3F — Lower-Body Geometry Recovery & Surface Coverage Report",
        "",
        "## 1. Part A — Lower-Body Coverage & Floor Contamination Audit",
        f"- **Floor Contamination Rejected**: `{fr['total_floor_rejected']}` pixels out of `{fr['total_clean_pixels']}` (`{fr['y_floor_rejected']}` below `Y_cam > {fr['floor_y_threshold_m']} m` + `{fr['legs_feet_3d_floor_rejected']}` `legs_feet` floor-carpet pixels > 10 cm from mesh).",
        "- **Right Thigh & Knees**: Unmatched pixels in 6.3E were within ~24 mm laterally (trouser width) with remaining -36.1 mm depth lag on `right_thigh` and -23.7 mm on `knees`.",
        "- **Footwear Limitation (Part C)**: SMPL-X uses a fixed bare-foot topology (10,475 vertices). Smooth deformation approximates trouser cuffs and overall sandal envelope where depth is reliable, while sharp sandal straps and sole-to-floor gaps require a separate footwear geometry component.",
        "",
        "## 2. Global Validation Comparison (`8x8` Spatially Blocked Split)",
        "| Metric | Phase 6.3E | Phase 6.3F |",
        "|---|---:|---:|",
        f"| Train Depth MAE (m) / Count | {me['train_depth']['mae_m']} ({me['train_depth']['count']}) | {mf['train_depth']['mae_m']} ({mf['train_depth']['count']}) |",
        f"| Held-Out Depth MAE (m) / Count | {me['heldout_depth']['mae_m']} ({me['heldout_depth']['count']}) | {mf['heldout_depth']['mae_m']} ({mf['heldout_depth']['count']}) |",
        f"| Held-Out Median AE (m) | {me['heldout_depth']['median_ae_m']} | {mf['heldout_depth']['median_ae_m']} |",
        f"| Held-Out RMSE (m) | {me['heldout_depth']['rmse_m']} | {mf['heldout_depth']['rmse_m']} |",
        f"| Silhouette IoU | {me['silhouette_iou']} | {mf['silhouette_iou']} |",
        f"| Near-Degenerate Triangles | {me['mesh_quality']['near_degenerate_triangles_1e7']} | {mf['mesh_quality']['near_degenerate_triangles_1e7']} |",
        f"| Mean Rel Edge Distortion | {me['mesh_quality']['rel_edge_distortion_mean_pct']}% | {mf['mesh_quality']['rel_edge_distortion_mean_pct']}% |",
        f"| Body / Facial 2D Error (px) | — | {mf['body_2d_mean_error_px']} / {mf['facial_2d_mean_error_px']} |",
        "",
        "## 3. Regional Held-Out MAE, Body Coverage & Displacement",
        "| Region | 6.3E MAE (n) | 6.3F MAE (n) | Raw Cov 6.3E -> 6.3F | Body Cov 6.3E -> 6.3F | Mean Disp 6.3E -> 6.3F (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in REGION_NAMES_13:
        re_r, rf_r = reg["phase_6_3e"][r], reg["phase_6_3f"][r]
        ce, cf = cov_e[r], cov_f[r]
        dr = disp[r]
        lines.append(
            f"| {r} | {re_r['mae_m']} ({re_r['count']}) | {rf_r['mae_m']} ({rf_r['count']}) | {ce['heldout_coverage_raw_pct']}% -> {cf['heldout_coverage_raw_pct']}% | {ce['heldout_coverage_body_pct']}% -> {cf['heldout_coverage_body_pct']}% | {dr['mean_disp_63e_m']} -> {dr['mean_disp_63f_m']} |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
