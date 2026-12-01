"""Diagnostic visualizations for the Phase 6.3G initial-fit validation checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.pose import Landmark2D, RealSense3DLandmark
from singleview3d.reconstruction.full_body_initializer import InitialFitResult
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel


def save_initial_fit_diagnostics(
    frame: RGBDFrame,
    raw_human_mask: np.ndarray,
    landmarks_2d: list[Landmark2D],
    realsense_3d_landmarks: list[RealSense3DLandmark] | None,
    result: InitialFitResult,
    out_dir: Path,
) -> dict[str, Path]:
    """Save all 6 mandatory initial-fit checkpoint outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    intr = frame.intrinsics
    m = result.metrics

    # 1. initial_fit_rgb_overlay.png
    overlay = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
    vis_v = result.mesh.vertices[result.visible_vertex_mask]
    if vis_v.shape[0] > 0:
        zs = np.maximum(vis_v[:, 2], 0.1)
        u = np.rint(intr.fx * (vis_v[:, 0] / zs) + intr.cx).astype(np.int32)
        v = np.rint(intr.fy * (vis_v[:, 1] / zs) + intr.cy).astype(np.int32)
        ok = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
        for px, py in zip(u[ok], v[ok]):
            overlay[py, px] = (0, 255, 180)
    contours, _ = cv2.findContours(
        result.pred_silhouette.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (0, 165, 255), 2)
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        overlay,
        f"6.3G Init ({'PASS' if result.passed else 'FAIL'}) | 2D={m['body_2d_mean_error_px']}px | IoU={m['silhouette_iou']} | MAE={m['visible_depth_mae_m']}m",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    p_overlay = out_dir / "initial_fit_rgb_overlay.png"
    cv2.imwrite(str(p_overlay), overlay)

    # 2. initial_fit_pose_landmarks.png (RGB + completed mask + 33 landmarks + conf + bbox)
    fig = plt.figure(figsize=(14, 6), dpi=130)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(frame.color)
    valid_pts = [(lm.u_px, lm.v_px) for lm in landmarks_2d if lm.in_image_bounds]
    if valid_pts:
        xs, ys = zip(*valid_pts)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        ax1.add_patch(
            plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="cyan", linewidth=1.8)
        )
    lm3_map = {l.index: l.valid for l in (realsense_3d_landmarks or [])}
    for lm in landmarks_2d:
        if not lm.in_image_bounds:
            continue
        col = "#00e676" if lm3_map.get(lm.index, False) else "#ff9100"
        ax1.scatter([lm.u_px], [lm.v_px], c=col, s=24)
        if lm.index in (0, 11, 12, 23, 24, 27, 28):
            conf = lm.visibility if lm.visibility is not None else 1.0
            ax1.text(lm.u_px + 4, lm.v_px, f"{conf:.2f}", color="yellow", fontsize=7)
    ax1.set_title("RGB + Head-to-Foot BBox + Landmarks (Green=3D, Orange=2D)", fontsize=9)
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 2, 2)
    mask_vis = np.zeros((*raw_human_mask.shape, 3), dtype=np.uint8)
    mask_vis[raw_human_mask] = (80, 160, 230)
    recovered = result.completed_mask & (~raw_human_mask)
    mask_vis[recovered] = (60, 230, 140)
    ax2.imshow(mask_vis)
    ax2.set_title(
        f"Completed Mask (Blue=Raw, Green=Recovered Lower Body +{int(np.count_nonzero(recovered))}px)",
        fontsize=9,
    )
    ax2.axis("off")
    p_pose = out_dir / "initial_fit_pose_landmarks.png"
    fig.tight_layout()
    fig.savefig(str(p_pose), dpi=130)
    plt.close(fig)

    # 3. initial_fit_silhouette_comparison.png
    fig = plt.figure(figsize=(10, 5), dpi=130)
    ax = fig.add_subplot(1, 1, 1)
    sil_comp = np.zeros((*raw_human_mask.shape, 3), dtype=np.uint8)
    sil_comp[result.completed_mask] = (60, 130, 220)
    sil_comp[result.pred_silhouette] = (230, 140, 50)
    sil_comp[result.completed_mask & result.pred_silhouette] = (60, 210, 130)
    ax.imshow(sil_comp)
    ax.set_title(
        f"Silhouette Comparison (Green=Overlap, Blue=Mask Only, Orange=Mesh Only) | IoU={m['silhouette_iou']}",
        fontsize=10,
    )
    ax.axis("off")
    p_sil = out_dir / "initial_fit_silhouette_comparison.png"
    fig.tight_layout()
    fig.savefig(str(p_sil), dpi=130)
    plt.close(fig)

    # 4. initial_fit_depth_comparison.png
    depth_m = frame.depth_raw.astype(np.float32) * np.float32(frame.depth_scale)
    obs_vis = np.where(result.completed_mask & (depth_m > 0.1), depth_m, np.nan)
    pred_vis = np.where(result.pred_silhouette, result.pred_depth, np.nan)
    fig = plt.figure(figsize=(12, 5), dpi=130)
    ax1 = fig.add_subplot(1, 2, 1)
    im1 = ax1.imshow(obs_vis, cmap="turbo", vmin=1.2, vmax=2.6)
    ax1.set_title("Observed RealSense Depth (m)", fontsize=10)
    ax1.axis("off")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(1, 2, 2)
    im2 = ax2.imshow(pred_vis, cmap="turbo", vmin=1.2, vmax=2.6)
    ax2.set_title(f"Initial SMPL-X Depth (MAE={m['visible_depth_mae_m']}m)", fontsize=10)
    ax2.axis("off")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    p_depth = out_dir / "initial_fit_depth_comparison.png"
    fig.tight_layout()
    fig.savefig(str(p_depth), dpi=130)
    plt.close(fig)

    # 5. initial_fit_front_side_views.png
    fig = plt.figure(figsize=(15, 5.5), dpi=130)
    fig.suptitle("Phase 6.3G Initial SMPL-X Fit (Front, Side, Rear)", fontsize=13)
    for idx, azim, title in [(1, -90.0, "Front"), (2, 0.0, "Side"), (3, 90.0, "Rear")]:
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        _plot_mesh_panel(
            ax,
            result.mesh.vertices,
            result.mesh.faces,
            wireframe=False,
            elev=10.0,
            azim=azim,
            title=title,
            y_down=True,
        )
    p_views = out_dir / "initial_fit_front_side_views.png"
    fig.tight_layout()
    fig.savefig(str(p_views), dpi=130)
    plt.close(fig)

    # 6. initial_fit_metrics.json
    p_json = out_dir / "initial_fit_metrics.json"
    p_json.write_text(json.dumps(m, indent=2), encoding="utf-8")

    return {
        "overlay": p_overlay,
        "pose_landmarks": p_pose,
        "silhouette_comparison": p_sil,
        "depth_comparison": p_depth,
        "front_side_views": p_views,
        "metrics_json": p_json,
    }
