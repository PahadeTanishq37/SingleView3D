"""CLI runner for Phase 8.10: 5-variant ablation, boundary diagnostics, and 9-view visual QA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import singleview3d.pose  # noqa: E402, F401
from optimize_depth import _load_realsense_3d_landmarks  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.geometry.rgbd_point_cloud_89 import export_rgbd_point_cloud_ply  # noqa: E402
from singleview3d.geometry.rgbd_point_cloud_810 import (  # noqa: E402
    PointCloudConfig810,
    extract_rgbd_human_point_cloud_810,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization.point_cloud_viewer import to_open3d_display_coords  # noqa: E402


ABLATION_VARIANTS: tuple[PointCloudConfig810, ...] = (
    PointCloudConfig810(
        variant_name="A_baseline_891",
        use_improved_boundary=False,
        use_improved_depth_filter=False,
        use_region_specific_filter=False,
    ),
    PointCloudConfig810(
        variant_name="B_boundary_only",
        use_improved_boundary=True,
        use_improved_depth_filter=False,
        use_region_specific_filter=False,
    ),
    PointCloudConfig810(
        variant_name="C_depth_filter_only",
        use_improved_boundary=False,
        use_improved_depth_filter=True,
        use_region_specific_filter=False,
    ),
    PointCloudConfig810(
        variant_name="D_boundary_and_depth",
        use_improved_boundary=True,
        use_improved_depth_filter=True,
        use_region_specific_filter=False,
    ),
    PointCloudConfig810(
        variant_name="E_region_specific",
        use_improved_boundary=True,
        use_improved_depth_filter=True,
        use_region_specific_filter=True,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 8.10 RGB-D point cloud ablation.")
    parser.add_argument("--session-id", type=str, required=True, help="Session ID.")
    return parser.parse_args()


def _render_o3d_view(
    pts_cam: np.ndarray,
    cols_rgb: np.ndarray,
    lookat: list[float],
    eye: list[float],
    up: list[float],
    out_png: Path,
    vw: int = 720,
    vh: int = 720,
    point_size: float = 4.2,
    center_ref: np.ndarray | None = None,
) -> None:
    disp_pts, _ = to_open3d_display_coords(pts_cam, center=center_ref)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(disp_pts)
    pcd.colors = o3d.utility.Vector3dVector(cols_rgb.astype(np.float64) / 255.0)
    r = o3d.visualization.rendering.OffscreenRenderer(vw, vh)
    r.scene.set_background([0.03, 0.03, 0.04, 1.0])
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = point_size
    r.scene.add_geometry("pcd", pcd, mat)
    r.setup_camera(60.0, lookat, eye, up)
    o3d.io.write_image(str(out_png), r.render_to_image())


def _save_boundary_diagnostics(frame: Any, masks: Any, out_dir: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, m in (
        ("original_human_mask.png", masks.original_human_mask),
        ("completed_mask.png", masks.completed_mask),
        ("high_confidence_mask.png", masks.high_confidence_mask),
        ("uncertain_boundary_mask.png", masks.uncertain_boundary_mask),
        ("final_selected_mask.png", masks.final_selected_mask),
    ):
        cv2.imwrite(str(out_dir / name), (m.astype(np.uint8) * 255))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=130, facecolor=(0.05, 0.05, 0.06))
    panels = (
        ("Captured RGB", frame.color, None),
        ("Original Human Mask", masks.original_human_mask, "gray"),
        ("Completed Mask", masks.completed_mask, "gray"),
        ("High Confidence (>=0.45)", masks.high_confidence_mask, "gray"),
        ("Uncertain Boundary Kept", masks.uncertain_boundary_mask, "hot"),
        ("Final Selected Mask", masks.final_selected_mask, "gray"),
    )
    for ax, (title, img, cmap) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, color="white", fontsize=10)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(str(out_dir / "boundary_comparison_810.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_9_visual_views(
    res_a: Any,
    res_e: Any,
    lm3d: list[Any] | None,
    out_dir: Path,
) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts_d_e, center = to_open3d_display_coords(res_e.points)
    # 1-3: Full-body Front, Side, Rear (identical camera & point size)
    for name, eye in (
        ("view_front_810.png", [0.0, 0.0, 1.82]),
        ("view_side_810.png", [1.82, 0.0, 0.0]),
        ("view_rear_810.png", [0.0, 0.0, -1.82]),
    ):
        _render_o3d_view(res_e.points, res_e.colors, [0.0, 0.0, 0.0], eye, [0.0, 1.0, 0.0], out_dir / name, center_ref=center)

    # 4-7: Head, Left Hand, Right Hand, Feet close-ups (same camera for A vs E)
    lm_map: dict[int, np.ndarray] = {}
    if lm3d:
        for lm in lm3d:
            if lm.valid and lm.xyz_m is not None:
                lm_map[int(lm.index)] = np.asarray(lm.xyz_m, dtype=np.float32)

    def _roi_center_disp(indices: tuple[int, ...], fallback_y_frac: float) -> list[float]:
        pts_lm = [lm_map[i] for i in indices if i in lm_map]
        if pts_lm:
            c_cam = np.mean(pts_lm, axis=0)[None, :]
            c_d, _ = to_open3d_display_coords(c_cam, center=center)
            return c_d[0].tolist()
        ymin, ymax = float(np.min(pts_d_e[:, 1])), float(np.max(pts_d_e[:, 1]))
        return [0.0, ymin + fallback_y_frac * (ymax - ymin), 0.0]

    for fname, idxs, yf, dist in (
        ("view_head_810.png", (0, 1, 2, 3, 4, 5, 6), 0.90, 0.42),
        ("view_left_hand_810.png", (15, 17, 19, 21), 0.50, 0.38),
        ("view_right_hand_810.png", (16, 18, 20, 22), 0.50, 0.38),
        ("view_feet_810.png", (27, 28, 29, 30, 31, 32), 0.07, 0.55),
    ):
        c_roi = _roi_center_disp(idxs, yf)
        eye_roi = [c_roi[0], c_roi[1], c_roi[2] + dist]
        _render_o3d_view(res_e.points, res_e.colors, c_roi, eye_roi, [0.0, 1.0, 0.0], out_dir / fname, vw=540, vh=540, point_size=5.0, center_ref=center)

    # 9: Before (A) vs After (E) side-by-side in identical Open3D camera
    p_a_tmp = out_dir / "_tmp_a.png"
    p_e_tmp = out_dir / "_tmp_e.png"
    _render_o3d_view(res_a.points, res_a.colors, [0.0, 0.0, 0.0], [0.0, 0.0, 1.82], [0.0, 1.0, 0.0], p_a_tmp, vw=640, vh=640, center_ref=center)
    _render_o3d_view(res_e.points, res_e.colors, [0.0, 0.0, 0.0], [0.0, 0.0, 1.82], [0.0, 1.0, 0.0], p_e_tmp, vw=640, vh=640, center_ref=center)
    img_a = cv2.cvtColor(cv2.imread(str(p_a_tmp)), cv2.COLOR_BGR2RGB)
    img_e = cv2.cvtColor(cv2.imread(str(p_e_tmp)), cv2.COLOR_BGR2RGB)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), dpi=130, facecolor=(0.04, 0.04, 0.05))
    ax1.imshow(img_a); ax1.set_axis_off(); ax1.set_title(f"Baseline A (8.9.1): {res_a.points.shape[0]:,} pts", color="white")
    ax2.imshow(img_e); ax2.set_axis_off(); ax2.set_title(f"Recommended E (8.10): {res_e.points.shape[0]:,} pts", color="white")
    fig.tight_layout()
    fig.savefig(str(out_dir / "before_after_ablation_810.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    p_a_tmp.unlink(missing_ok=True)
    p_e_tmp.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_rgbd_point_cloud_810")

    sid = args.session_id
    raw_dir = PROJECT_ROOT / "data" / "raw" / sid
    proc_dir = PROJECT_ROOT / "data" / "processed" / sid
    out_root = PROJECT_ROOT / "data" / "outputs" / sid
    out_dir = out_root / "phase_810"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_saved_rgbd_frame(raw_dir)
    hmask_path = proc_dir / "human_mask.png"
    cmask_path = out_root / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"
    original_human_mask = cv2.imread(str(hmask_path), cv2.IMREAD_GRAYSCALE) > 0 if hmask_path.is_file() else (frame.depth_raw > 0)
    completed_mask = cv2.imread(str(cmask_path), cv2.IMREAD_GRAYSCALE) > 0 if cmask_path.is_file() else original_human_mask
    prob_path = proc_dir / "human_probability.png"
    prob_map = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 if prob_path.is_file() else None
    pose_3d_path = proc_dir / "pose" / "pose_landmarks_3d.json"
    lm3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None

    ablation_results: dict[str, Any] = {}
    outputs: dict[str, Any] = {}
    for v_cfg in ABLATION_VARIANTS:
        out = extract_rgbd_human_point_cloud_810(
            frame, original_human_mask, completed_mask, prob_map, config.optimization, v_cfg, lm3d
        )
        outputs[v_cfg.variant_name] = out
        ablation_results[v_cfg.variant_name] = out["diagnostics"]

    res_a = outputs["A_baseline_891"]["result"]
    res_e = outputs["E_region_specific"]["result"]
    masks_e = outputs["E_region_specific"]["masks"]

    ply_path = out_dir / "rgbd_point_cloud_810.ply"
    export_rgbd_point_cloud_ply(res_e.points, res_e.colors, ply_path, normals=res_e.normals)
    reloaded = o3d.io.read_point_cloud(str(ply_path))

    summary = {
        "session_id": sid,
        "ablation": ablation_results,
        "ply_export_check": {
            "path": str(ply_path),
            "saved_points": int(res_e.points.shape[0]),
            "reloaded_points": int(len(reloaded.points)),
            "has_colors": bool(reloaded.has_colors()),
            "has_normals": bool(reloaded.has_normals()),
        },
    }
    (out_dir / "ablation_summary_810.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if masks_e is not None:
        _save_boundary_diagnostics(frame, masks_e, out_dir)
    _save_9_visual_views(res_a, res_e, lm3d, out_dir)
    logger.info("Saved Phase 8.10 ablation & visuals to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
