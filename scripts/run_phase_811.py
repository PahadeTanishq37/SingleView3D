"""CLI runner for Phase 8.11 foot-floor separation, 5-variant ablation & 3D/GT QA."""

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
from singleview3d.geometry.boundary_annotation_810b import LABEL_FOREGROUND, LABEL_IGNORE, load_annotation_bundle  # noqa: E402
from singleview3d.geometry.rgbd_point_cloud_89 import export_rgbd_point_cloud_ply  # noqa: E402
from singleview3d.geometry.rgbd_point_cloud_811 import FootFloorConfig811, evaluate_811_variant  # noqa: E402
from singleview3d.reconstruction import MeshData  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization.point_cloud_viewer import to_open3d_display_coords  # noqa: E402
from singleview3d.visualization.reconstruction_ui_88 import SplitViewReconstructionUI  # noqa: E402


VARIANTS_811: tuple[FootFloorConfig811, ...] = (
    FootFloorConfig811("A_baseline_810a", use_810_boundary=True, enable_foot_floor_separation=False, enable_lower_leg_refinement=False),
    FootFloorConfig811("B_no_foot_floor_raw_comp", use_810_boundary=False, enable_foot_floor_separation=False, enable_lower_leg_refinement=False),
    FootFloorConfig811("C_foot_floor_only", use_810_boundary=True, enable_foot_floor_separation=True, enable_lower_leg_refinement=False),
    FootFloorConfig811("D_foot_floor_and_lower_leg", use_810_boundary=False, enable_foot_floor_separation=True, enable_lower_leg_refinement=True),
    FootFloorConfig811("E_combined_811", use_810_boundary=True, enable_foot_floor_separation=True, enable_lower_leg_refinement=True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 8.11 foot-floor separation ablation.")
    parser.add_argument("--session-id", type=str, required=True, help="Session ID.")
    parser.add_argument("--launch-ui", action="store_true", help="Open SplitViewReconstructionUI in 3D RGB Point Cloud mode.")
    return parser.parse_args()


def _render_o3d(
    pts_cam: np.ndarray,
    cols_rgb: np.ndarray,
    lookat: list[float],
    eye: list[float],
    up: list[float],
    out_png: Path,
    vw: int = 600,
    vh: int = 600,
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


def _save_811_visuals(
    frame: Any,
    orig_mask: np.ndarray,
    bundle: Any,
    out_a: dict[str, Any],
    out_e: dict[str, Any],
    lm3d: list[Any] | None,
    out_dir: Path,
) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = frame.color
    mask_a = out_a["refined_mask"]
    mask_e = out_e["refined_mask"]
    gt_fg = bundle.label_mask == LABEL_FOREGROUND
    gt_bg = (bundle.label_mask != LABEL_FOREGROUND) & (bundle.label_mask != LABEL_IGNORE)

    # 1. 2D Boundary & FP/FN comparison grid
    def _fp_fn_img(pred_m: np.ndarray) -> np.ndarray:
        vis = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
        vis[pred_m & gt_fg] = [60, 200, 90]
        vis[pred_m & gt_bg] = [235, 65, 65]
        vis[(~pred_m) & gt_fg] = [70, 140, 245]
        return vis

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=130, facecolor=(0.05, 0.05, 0.06))
    panels = (
        ("Captured RGB", rgb, None),
        ("Original Human Mask", orig_mask, "gray"),
        ("Phase 8.10A Baseline Mask (A)", mask_a, "gray"),
        ("Phase 8.11 Refined Mask (E)", mask_e, "gray"),
        ("Manual Ground Truth (FG)", gt_fg, "gray"),
        ("Baseline A FP(Red)/FN(Blue)", _fp_fn_img(mask_a), None),
        ("Refined E FP(Red)/FN(Blue)", _fp_fn_img(mask_e), None),
        ("Removed Floor (Red) / Leg (Cyan)", np.where(out_e["refinement_details"]["floor_rejected_mask"][..., None], [235, 65, 65], np.where(out_e["refinement_details"]["lower_leg_rejected_mask"][..., None], [60, 220, 240], (rgb * 0.35).astype(np.uint8))), None),
    )
    for ax, (title, img, cmap) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, color="white", fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(str(out_dir / "boundary_comparison_811.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Identical-camera 3D renders: full body before/after + feet/lower-leg + left/right foot close-ups
    pts_a, cols_a = out_a["cloud_3d"]["points"], out_a["cloud_3d"]["colors"]
    pts_e, cols_e = out_e["cloud_3d"]["points"], out_e["cloud_3d"]["colors"]
    pts_d_e, center = to_open3d_display_coords(pts_e)

    pa, pe = out_dir / "_tmp_a.png", out_dir / "_tmp_e.png"
    _render_o3d(pts_a, cols_a, [0.0, 0.0, 0.0], [0.0, 0.0, 1.82], [0.0, 1.0, 0.0], pa, center_ref=center)
    _render_o3d(pts_e, cols_e, [0.0, 0.0, 0.0], [0.0, 0.0, 1.82], [0.0, 1.0, 0.0], pe, center_ref=center)
    ia = cv2.cvtColor(cv2.imread(str(pa)), cv2.COLOR_BGR2RGB)
    ie = cv2.cvtColor(cv2.imread(str(pe)), cv2.COLOR_BGR2RGB)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6), dpi=130, facecolor=(0.04, 0.04, 0.05))
    a1.imshow(ia); a1.set_axis_off(); a1.set_title(f"Before 8.11 (A): {pts_a.shape[0]:,} pts", color="white")
    a2.imshow(ie); a2.set_axis_off(); a2.set_title(f"After 8.11 (E): {pts_e.shape[0]:,} pts", color="white")
    fig.tight_layout(); fig.savefig(str(out_dir / "before_after_point_cloud_811.png"), dpi=130, facecolor=fig.get_facecolor()); plt.close(fig)
    pa.unlink(missing_ok=True); pe.unlink(missing_ok=True)

    # Feet & Left/Right Foot Close-Ups
    lm_map = {int(lm.index): np.asarray(lm.xyz_m, dtype=np.float32) for lm in (lm3d or []) if lm.valid and lm.xyz_m is not None}

    def _roi_c(idxs: tuple[int, ...], fallback_y: float) -> list[float]:
        pl = [lm_map[i] for i in idxs if i in lm_map]
        if pl:
            return to_open3d_display_coords(np.mean(pl, axis=0)[None, :], center=center)[0][0].tolist()
        ymin, ymax = float(np.min(pts_d_e[:, 1])), float(np.max(pts_d_e[:, 1]))
        return [0.0, ymin + fallback_y * (ymax - ymin), 0.0]

    for fname, idxs, yf, dist in (
        ("view_feet_and_legs_811.png", (27, 28, 29, 30, 31, 32), 0.10, 0.65),
        ("view_left_foot_811.png", (27, 29, 31), 0.06, 0.38),
        ("view_right_foot_811.png", (28, 30, 32), 0.06, 0.38),
    ):
        c_roi = _roi_c(idxs, yf)
        _render_o3d(pts_e, cols_e, c_roi, [c_roi[0], c_roi[1], c_roi[2] + dist], [0.0, 1.0, 0.0], out_dir / fname, vw=540, vh=540, point_size=5.0, center_ref=center)


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_phase_811")

    sid = args.session_id
    raw_dir = PROJECT_ROOT / "data" / "raw" / sid
    proc_dir = PROJECT_ROOT / "data" / "processed" / sid
    out_root = PROJECT_ROOT / "data" / "outputs" / sid
    out_dir = out_root / "phase_811"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_saved_rgbd_frame(raw_dir)
    h, w = frame.color.shape[:2]
    orig_mask = cv2.imread(str(proc_dir / "human_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    comp_mask = cv2.imread(str(out_root / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    prob_path = proc_dir / "human_probability.png"
    prob_map = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 if prob_path.is_file() else None
    pose_3d_path = proc_dir / "pose" / "pose_landmarks_3d.json"
    lm3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None
    bundle = load_annotation_bundle(out_root / "phase_810b", sid, h, w)

    ablation: dict[str, Any] = {}
    outputs: dict[str, Any] = {}
    for v_cfg in VARIANTS_811:
        out = evaluate_811_variant(frame, orig_mask, comp_mask, prob_map, config.optimization, v_cfg, bundle, lm3d)
        tracemalloc.start()
        _ = evaluate_811_variant(frame, orig_mask, comp_mask, prob_map, config.optimization, v_cfg, bundle, lm3d)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        c3d = out["cloud_3d"]["metrics"]
        ablation[v_cfg.variant_name] = {
            "refinement_2d": out["refinement_details"]["diagnostics"],
            "manual_gt_full": out["gt_eval_full"],
            "manual_gt_regions": out["gt_eval_regions"],
            "cloud_3d": {
                "raw_fg_points": c3d["raw_fg_points"],
                "final_points": c3d["final_points"],
                "foreground_depth_retention_pct": c3d["foreground_depth_retention_pct"],
                "foreground_depth_coverage_pct": c3d["foreground_depth_coverage_pct"],
                "ground_plane_removed": c3d["ground_plane_removed"],
                "regions_10": c3d["region_audit"]["mutually_exclusive_10_regions"],
                "independent_geometric_quality": c3d["independent_geometric_quality"],
                "total_pipeline_ms": c3d["profiling_ms"]["total_pipeline_ms"],
                "peak_memory_mb": round(peak_b / (1024.0 * 1024.0), 2),
            },
        }
        outputs[v_cfg.variant_name] = out

    out_a = outputs["A_baseline_810a"]
    out_e = outputs["E_combined_811"]
    ply_path = out_dir / "rgbd_point_cloud_811.ply"
    export_rgbd_point_cloud_ply(out_e["cloud_3d"]["points"], out_e["cloud_3d"]["colors"], ply_path, normals=out_e["cloud_3d"]["normals"])
    reloaded = o3d.io.read_point_cloud(str(ply_path))

    summary = {
        "session_id": sid,
        "ablation": ablation,
        "ply_export_check": {
            "path": str(ply_path),
            "saved_points": int(out_e["cloud_3d"]["points"].shape[0]),
            "reloaded_points": int(len(reloaded.points)),
            "has_colors": bool(reloaded.has_colors()),
            "has_normals": bool(reloaded.has_normals()),
        },
    }
    (out_dir / "qa_811_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_811_visuals(frame, orig_mask, bundle, out_a, out_e, lm3d, out_dir)
    logger.info("Saved Phase 8.11 outputs to %s", out_dir)

    if args.launch_ui:
        dummy_mesh = MeshData(
            vertices=np.array([[0.0, -0.9, 1.8], [0.2, 0.9, 1.8], [-0.2, 0.0, 1.8]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
            joints=np.zeros((1, 3), dtype=np.float32),
            joint_names=[],
        )
        ui = SplitViewReconstructionUI(
            rgb_image=frame.color,
            mesh=dummy_mesh,
            surface_confidence=np.ones(3, dtype=np.float32),
            session_id=sid,
            out_dir=out_dir,
            obs_points_cam=out_e["cloud_3d"]["points"],
            obs_colors_rgb=out_e["cloud_3d"]["colors"],
            raw_points_cam=out_a["cloud_3d"]["points"],
            raw_colors_rgb=out_a["cloud_3d"]["colors"],
            foreground_mask=out_e["refined_mask"],
            default_mode="point_cloud",
        )
        ui.launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
