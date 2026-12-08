"""Phase 8.9.1A QA Audit Runner: Dual retention, actual GUI framing measurement, feet/floor & halo audit."""

from __future__ import annotations

import argparse
import json
import os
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
from singleview3d.geometry.rgbd_point_cloud_89 import (  # noqa: E402
    PointCloudPipelineConfig89,
    export_rgbd_point_cloud_ply,
    extract_rgbd_human_point_cloud_89,
)
from singleview3d.reconstruction import MeshData  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization.point_cloud_viewer import to_open3d_display_coords  # noqa: E402
from singleview3d.visualization.reconstruction_ui_88 import SplitViewReconstructionUI  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 8.9.1A QA audit for a session.")
    parser.add_argument("--session-id", type=str, required=True, help="Session ID.")
    parser.add_argument("--measure-gui", action="store_true", help="Measure live Open3D SceneWidget layout & rendered fill.")
    return parser.parse_args()


def _measure_rendered_viewport(
    pts: np.ndarray,
    cols: np.ndarray,
    ui: SplitViewReconstructionUI,
    vw: int,
    vh: int,
    out_png: Path,
) -> dict[str, Any]:
    fr = ui.compute_camera_framing(preset="front", viewport_width=vw, viewport_height=vh)
    disp_pts, _ = to_open3d_display_coords(pts)
    o3d_disp = o3d.geometry.PointCloud()
    o3d_disp.points = o3d.utility.Vector3dVector(disp_pts)
    o3d_disp.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)

    renderer = o3d.visualization.rendering.OffscreenRenderer(vw, vh)
    renderer.scene.set_background([0.03, 0.03, 0.04, 1.0])
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = float(ui.state.point_size)
    renderer.scene.add_geometry("pcd", o3d_disp, mat)
    renderer.setup_camera(60.0, fr["lookat"], fr["eye"], fr["up"])
    img_o3d = renderer.render_to_image()
    o3d.io.write_image(str(out_png), img_o3d)

    img = np.asarray(img_o3d)
    bg = img[0, 0]
    fg_px = np.any(np.abs(img.astype(np.int32) - bg.astype(np.int32)) > 4, axis=-1)
    ys, xs = np.nonzero(fg_px)
    if ys.size == 0:
        return {"viewport_w": vw, "viewport_h": vh, "empty": True}

    h_px = int(ys.max() - ys.min() + 1)
    w_px = int(xs.max() - xs.min() + 1)
    return {
        "viewport_width_px": int(vw),
        "viewport_height_px": int(vh),
        "rendered_bbox_px": {
            "x_min": int(xs.min()),
            "x_max": int(xs.max()),
            "y_min": int(ys.min()),
            "y_max": int(ys.max()),
            "width_px": w_px,
            "height_px": h_px,
        },
        "viewport_height_pct": round(100.0 * h_px / max(vh, 1), 2),
        "viewport_width_pct": round(100.0 * w_px / max(vw, 1), 2),
        "edge_margins_px": {
            "top": int(ys.min()),
            "bottom": int(vh - 1 - ys.max()),
            "left": int(xs.min()),
            "right": int(vw - 1 - xs.max()),
        },
        "camera": {"lookat": fr["lookat"], "eye": [round(float(v), 4) for v in fr["eye"]], "up": fr["up"]},
    }


def _audit_halo_and_feet(
    frame: Any,
    comp_mask: np.ndarray,
    human_mask: np.ndarray,
    prob_map: np.ndarray | None,
    res_base: Any,
    res_ref: Any,
) -> dict[str, Any]:
    # Silhouette halo audit: extra pixels in comp_mask beyond human_mask, plus bright border pixels
    extra_comp = comp_mask & (~human_mask)
    extra_valid = extra_comp & (frame.depth_raw > 0)
    extra_rgb = frame.color[extra_valid] if np.any(extra_valid) else np.empty((0, 3), dtype=np.uint8)
    bright_extra = int(np.count_nonzero(np.mean(extra_rgb, axis=1) > 160.0)) if extra_rgb.shape[0] > 0 else 0
    extra_probs = prob_map[extra_valid] if (prob_map is not None and np.any(extra_valid)) else np.empty((0,), dtype=np.float32)

    # Upper-body halo (excluding bottom 20% feet/carpet)
    h, _ = comp_mask.shape
    upper_extra = extra_valid.copy()
    upper_extra[int(h * 0.80):, :] = False
    upper_rgb = frame.color[upper_extra] if np.any(upper_extra) else np.empty((0, 3), dtype=np.uint8)
    upper_bright = int(np.count_nonzero(np.mean(upper_rgb, axis=1) > 160.0)) if upper_rgb.shape[0] > 0 else 0

    # Feet & floor audit
    y_max = float(np.max(res_base.points[:, 1])) if res_base.points.shape[0] > 0 else 0.0
    y_min = float(np.min(res_base.points[:, 1])) if res_base.points.shape[0] > 0 else 0.0
    height = max(y_max - y_min, 1e-3)
    band_y = y_max - 0.16 * height

    base_bot = res_base.points[:, 1] >= band_y
    ref_bot = res_ref.points[:, 1] >= band_y
    base_bot_cols = res_base.colors[base_bot]
    ref_bot_cols = res_ref.colors[ref_bot]
    base_red_carpet = int(np.count_nonzero((base_bot_cols[:, 0].astype(int) - base_bot_cols[:, 2].astype(int)) > 35))
    ref_red_carpet = int(np.count_nonzero((ref_bot_cols[:, 0].astype(int) - ref_bot_cols[:, 2].astype(int)) > 35))

    return {
        "silhouette_halo": {
            "completed_mask_pixels": int(np.count_nonzero(comp_mask)),
            "human_mask_pixels": int(np.count_nonzero(human_mask)),
            "extra_completed_pixels": int(np.count_nonzero(extra_comp)),
            "extra_completed_valid_depth_pixels": int(np.count_nonzero(extra_valid)),
            "extra_bright_wall_floor_pixels_luma_gt_160": bright_extra,
            "upper_body_extra_pixels": int(np.count_nonzero(upper_extra)),
            "upper_body_extra_bright_pixels": upper_bright,
            "extra_pixels_median_seg_prob": round(float(np.median(extra_probs)), 4) if extra_probs.size > 0 else None,
        },
        "feet_and_floor": {
            "floor_points_removed": int(res_ref.diagnostics["ground_plane_removal"]["removed_points"]),
            "protected_foot_points": int(res_ref.diagnostics["ground_plane_removal"]["protected_foot_points"]),
            "foot_landmark_points_retained": res_ref.diagnostics["region_stats"]["feet"],
            "bottom_band_points_before": int(np.count_nonzero(base_bot)),
            "bottom_band_points_after": int(np.count_nonzero(ref_bot)),
            "red_carpet_like_pixels_before": base_red_carpet,
            "red_carpet_like_pixels_after": ref_red_carpet,
        },
    }


def _save_split_composite(rgb_img: np.ndarray, o3d_front_png: Path, session_id: str, vw: int, vh: int, out_png: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    right_img = cv2.cvtColor(cv2.imread(str(o3d_front_png)), cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(13, 5.8), dpi=140, facecolor=(0.06, 0.06, 0.08))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(rgb_img)
    ax1.set_axis_off()
    ax1.set_title(f"Left Panel: Captured RGB ({rgb_img.shape[1]}x{rgb_img.shape[0]})", color="white", fontsize=10)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(right_img)
    ax2.set_axis_off()
    ax2.set_title(f"Right Panel: Open3D Viewport ({vw}x{vh}) | {session_id}", color="white", fontsize=10)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_rgbd_point_cloud_891a")

    sid = args.session_id
    raw_dir = PROJECT_ROOT / "data" / "raw" / sid
    proc_dir = PROJECT_ROOT / "data" / "processed" / sid
    out_root = PROJECT_ROOT / "data" / "outputs" / sid
    out_dir = out_root / "phase_891a"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_saved_rgbd_frame(raw_dir)
    comp_mask_path = out_root / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"
    human_mask_path = proc_dir / "human_mask.png"
    comp_mask = cv2.imread(str(comp_mask_path), cv2.IMREAD_GRAYSCALE) > 0 if comp_mask_path.is_file() else (frame.depth_raw > 0)
    human_mask = cv2.imread(str(human_mask_path), cv2.IMREAD_GRAYSCALE) > 0 if human_mask_path.is_file() else comp_mask
    prob_path = proc_dir / "human_probability.png"
    prob_map = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 if prob_path.is_file() else None
    pose_3d_path = proc_dir / "pose" / "pose_landmarks_3d.json"
    lm3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None

    res_base = extract_rgbd_human_point_cloud_89(
        frame, comp_mask, prob_map, config.optimization, PointCloudPipelineConfig89(enable_ground_plane_removal=False), lm3d
    )
    res_ref = extract_rgbd_human_point_cloud_89(
        frame, comp_mask, prob_map, config.optimization, PointCloudPipelineConfig89(enable_ground_plane_removal=True), lm3d
    )

    ply_path = out_dir / "rgbd_point_cloud_891a.ply"
    export_rgbd_point_cloud_ply(res_ref.points, res_ref.colors, ply_path, normals=res_ref.normals)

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
        obs_points_cam=res_ref.points,
        obs_colors_rgb=res_ref.colors,
        raw_points_cam=res_ref.raw_points,
        raw_colors_rgb=res_ref.raw_colors,
        foreground_mask=res_ref.foreground_mask,
        default_mode="point_cloud",
    )

    # Default actual SplitView SceneWidget size from 1440x820 layout (~860x625)
    vw, vh = 860, 625
    if args.measure_gui:
        import subprocess
        probe = "\n".join([
            "import os, sys",
            "sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')",
            "import numpy as np, open3d as o3d, singleview3d.pose",
            "from pathlib import Path",
            "from singleview3d.reconstruction import MeshData",
            "from segment_human import load_saved_rgbd_frame",
            "from singleview3d.visualization.reconstruction_ui_88 import SplitViewReconstructionUI",
            f"sid = '{sid}'",
            "frame = load_saved_rgbd_frame(Path('data/raw') / sid)",
            f"pcd = o3d.io.read_point_cloud(str(Path('{ply_path.as_posix()}')))",
            "pts = np.asarray(pcd.points, dtype=np.float32)",
            "cols = np.clip(np.rint(np.asarray(pcd.colors) * 255), 0, 255).astype(np.uint8)",
            "dm = MeshData(vertices=np.array([[0,-0.9,1.8],[0.2,0.9,1.8],[-0.2,0,1.8]],dtype=np.float32), faces=np.array([[0,1,2]],dtype=np.int32), joints=np.zeros((1,3),dtype=np.float32), joint_names=[])",
            "gui = o3d.visualization.gui",
            "def _tr(s):",
            "    for _ in range(15):",
            "        s.run_one_tick()",
            "    print(f'SCENE_DIMS={ui._scene.frame.width}x{ui._scene.frame.height}', flush=True)",
            "    os._exit(0)",
            "gui.Application.run = _tr",
            "ui = SplitViewReconstructionUI(rgb_image=frame.color, mesh=dm, surface_confidence=np.ones(3,dtype=np.float32), session_id=sid, out_dir=Path('.'), obs_points_cam=pts, obs_colors_rgb=cols, default_mode='point_cloud')",
            "ui.launch()",
        ])
        out_txt = subprocess.check_output([sys.executable, "-c", probe], cwd=str(PROJECT_ROOT), text=True, stderr=subprocess.STDOUT)
        for line in out_txt.splitlines():
            if line.startswith("SCENE_DIMS="):
                w_s, h_s = line.split("=", 1)[1].split("x")
                vw, vh = int(w_s), int(h_s)

    o3d_front_png = out_dir / "o3d_split_viewport_front_891a.png"
    framing_meas = _measure_rendered_viewport(res_ref.points, res_ref.colors, ui, vw, vh, o3d_front_png)
    _save_split_composite(frame.color, o3d_front_png, sid, vw, vh, out_dir / "split_view_actual_891a.png")
    qa_audit = _audit_halo_and_feet(frame, comp_mask, human_mask, prob_map, res_base, res_ref)

    report = {
        "session_id": sid,
        "retention_and_coverage": {
            "foreground_mask_pixels": res_ref.diagnostics["foreground_points"],
            "raw_valid_foreground_depth_points": res_ref.diagnostics["raw_fg_points"],
            "final_retained_points": res_ref.diagnostics["final_points"],
            "foreground_depth_retention_pct": res_ref.diagnostics["foreground_depth_retention_pct"],
            "foreground_depth_coverage_pct": res_ref.diagnostics["foreground_depth_coverage_pct"],
        },
        "framing_measurement": framing_meas,
        "qa_audit": qa_audit,
        "diagnostics": res_ref.diagnostics,
    }
    (out_dir / "qa_audit_891a.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved Phase 8.9.1A QA outputs to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
