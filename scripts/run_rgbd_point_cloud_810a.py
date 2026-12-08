"""CLI runner for Phase 8.10A independent verification, profiling, and preset comparison."""

from __future__ import annotations

import argparse
import json
import sys
import tracemalloc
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
from singleview3d.geometry.rgbd_point_cloud_810 import PointCloudConfig810  # noqa: E402
from singleview3d.geometry.rgbd_point_cloud_810a import (  # noqa: E402
    PRESET_BALANCED,
    PRESET_FAST_CPU,
    PRESET_OFFLINE_QUALITY,
    profile_and_evaluate_variant_810a,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization.point_cloud_viewer import to_open3d_display_coords  # noqa: E402


VARIANTS_810A: tuple[PointCloudConfig810, ...] = (
    PointCloudConfig810("A_baseline_891", False, False, False),
    PRESET_FAST_CPU,
    PointCloudConfig810("C_depth_filter_only", False, True, False),
    PRESET_BALANCED,
    PRESET_OFFLINE_QUALITY,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 8.10A independent QA & profiling.")
    parser.add_argument("--session-id", type=str, required=True, help="Session ID.")
    return parser.parse_args()


def _render_o3d(
    pts_cam: np.ndarray,
    cols_rgb: np.ndarray,
    lookat: list[float],
    eye: list[float],
    up: list[float],
    out_png: Path,
    vw: int = 640,
    vh: int = 640,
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


def _save_boundary_overlay(masks: dict[str, np.ndarray], out_dir: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = masks["ref"].shape
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    overlay[masks["tp"]] = [70, 210, 90]   # Green = TP
    overlay[masks["fp"]] = [235, 75, 75]   # Red = FP
    overlay[masks["fn"]] = [75, 140, 245]  # Blue = FN

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=130, facecolor=(0.05, 0.05, 0.06))
    for ax, (title, img, cmap) in zip(
        axes.ravel(),
        (
            ("Reference (Depth-Plausible human_mask)", masks["ref"], "gray"),
            ("Predicted (Final Selected Mask)", masks["pred"], "gray"),
            ("True Positives (TP)", masks["tp"], "gray"),
            ("False Positives (FP)", masks["fp"], "hot"),
            ("False Negatives (FN)", masks["fn"], "hot"),
            ("Agreement Overlay (G=TP, R=FP, B=FN)", overlay, None),
        ),
    ):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, color="white", fontsize=10)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(str(out_dir / "boundary_error_overlay_810a.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_visuals_810a(out_b: dict[str, Any], out_e: dict[str, Any], lm3d: list[Any] | None, out_dir: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts_e, cols_e = out_e["points"], out_e["colors"]
    pts_b, cols_b = out_b["points"], out_b["colors"]
    pts_d_e, center = to_open3d_display_coords(pts_e)

    # Identical camera & point size for Front, Side, Head, Left/Right Hand, Feet
    _render_o3d(pts_e, cols_e, [0.0, 0.0, 0.0], [0.0, 0.0, 1.82], [0.0, 1.0, 0.0], out_dir / "view_front_810a.png", center_ref=center)
    _render_o3d(pts_e, cols_e, [0.0, 0.0, 0.0], [1.82, 0.0, 0.0], [0.0, 1.0, 0.0], out_dir / "view_side_810a.png", center_ref=center)

    lm_map = {int(lm.index): np.asarray(lm.xyz_m, dtype=np.float32) for lm in (lm3d or []) if lm.valid and lm.xyz_m is not None}

    def _roi_c(idxs: tuple[int, ...], yf: float) -> list[float]:
        pts_lm = [lm_map[i] for i in idxs if i in lm_map]
        if pts_lm:
            return to_open3d_display_coords(np.mean(pts_lm, axis=0)[None, :], center=center)[0][0].tolist()
        ymin, ymax = float(np.min(pts_d_e[:, 1])), float(np.max(pts_d_e[:, 1]))
        return [0.0, ymin + yf * (ymax - ymin), 0.0]

    for fname, idxs, yf, dist in (
        ("view_head_810a.png", (0, 1, 2, 3, 4, 5, 6), 0.90, 0.42),
        ("view_left_hand_810a.png", (15, 17, 19, 21), 0.50, 0.38),
        ("view_right_hand_810a.png", (16, 18, 20, 22), 0.50, 0.38),
        ("view_feet_810a.png", (27, 28, 29, 30, 31, 32), 0.07, 0.55),
    ):
        c_roi = _roi_c(idxs, yf)
        _render_o3d(pts_e, cols_e, c_roi, [c_roi[0], c_roi[1], c_roi[2] + dist], [0.0, 1.0, 0.0], out_dir / fname, vw=540, vh=540, point_size=5.0, center_ref=center)

    # Variant B vs Variant E under IDENTICAL camera, point size, and lighting
    pb, pe = out_dir / "_tmp_b.png", out_dir / "_tmp_e.png"
    _render_o3d(pts_b, cols_b, [0.0, 0.0, 0.0], [0.0, 0.0, 1.82], [0.0, 1.0, 0.0], pb, vw=640, vh=640, point_size=4.2, center_ref=center)
    _render_o3d(pts_e, cols_e, [0.0, 0.0, 0.0], [0.0, 0.0, 1.82], [0.0, 1.0, 0.0], pe, vw=640, vh=640, point_size=4.2, center_ref=center)
    ib = cv2.cvtColor(cv2.imread(str(pb)), cv2.COLOR_BGR2RGB)
    ie = cv2.cvtColor(cv2.imread(str(pe)), cv2.COLOR_BGR2RGB)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6), dpi=130, facecolor=(0.04, 0.04, 0.05))
    a1.imshow(ib); a1.set_axis_off(); a1.set_title(f"Variant B (Fast CPU): {pts_b.shape[0]:,} pts", color="white")
    a2.imshow(ie); a2.set_axis_off(); a2.set_title(f"Variant E (Offline Quality): {pts_e.shape[0]:,} pts", color="white")
    fig.tight_layout()
    fig.savefig(str(out_dir / "variant_b_vs_e_810a.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    pb.unlink(missing_ok=True)
    pe.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_rgbd_point_cloud_810a")

    sid = args.session_id
    raw_dir = PROJECT_ROOT / "data" / "raw" / sid
    proc_dir = PROJECT_ROOT / "data" / "processed" / sid
    out_root = PROJECT_ROOT / "data" / "outputs" / sid
    out_dir = out_root / "phase_810a"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_saved_rgbd_frame(raw_dir)
    hmask_path = proc_dir / "human_mask.png"
    cmask_path = out_root / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"
    hmask = cv2.imread(str(hmask_path), cv2.IMREAD_GRAYSCALE) > 0 if hmask_path.is_file() else (frame.depth_raw > 0)
    cmask = cv2.imread(str(cmask_path), cv2.IMREAD_GRAYSCALE) > 0 if cmask_path.is_file() else hmask
    prob_path = proc_dir / "human_probability.png"
    prob_map = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 if prob_path.is_file() else None
    pose_3d_path = proc_dir / "pose" / "pose_landmarks_3d.json"
    lm3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None

    results: dict[str, Any] = {}
    metrics_summary: dict[str, Any] = {}
    for v_cfg in VARIANTS_810A:
        ply_p = out_dir / "rgbd_point_cloud_810a.ply" if v_cfg.variant_name == PRESET_OFFLINE_QUALITY.variant_name else None
        out = profile_and_evaluate_variant_810a(frame, hmask, cmask, prob_map, config.optimization, v_cfg, lm3d, ply_out_path=ply_p)
        # Measure peak memory in a quick isolated tracemalloc check without distorting runtime
        tracemalloc.start()
        _ = profile_and_evaluate_variant_810a(frame, hmask, cmask, prob_map, config.optimization, v_cfg, lm3d)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out["metrics"]["peak_memory_mb"] = round(peak_b / (1024.0 * 1024.0), 2)
        results[v_cfg.variant_name] = out
        metrics_summary[v_cfg.variant_name] = out["metrics"]

    ply_path = out_dir / "rgbd_point_cloud_810a.ply"
    reloaded = o3d.io.read_point_cloud(str(ply_path))
    summary = {
        "session_id": sid,
        "variants": metrics_summary,
        "ply_export_check": {
            "path": str(ply_path),
            "saved_points": int(results[PRESET_OFFLINE_QUALITY.variant_name]["points"].shape[0]),
            "reloaded_points": int(len(reloaded.points)),
            "has_colors": bool(reloaded.has_colors()),
            "has_normals": bool(reloaded.has_normals()),
        },
    }
    (out_dir / "qa_810a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_boundary_overlay(results[PRESET_OFFLINE_QUALITY.variant_name]["agreement_masks"], out_dir)
    _save_visuals_810a(results[PRESET_FAST_CPU.variant_name], results[PRESET_OFFLINE_QUALITY.variant_name], lm3d, out_dir)
    logger.info("Saved Phase 8.10A outputs to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
