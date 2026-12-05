"""Unit tests for Phase 8.9 direct RGB-D human point-cloud extraction, filtering, and PLY export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from singleview3d.camera.calibration import CameraIntrinsics
from singleview3d.camera.frames import RGBDFrame
from singleview3d.geometry.rgbd_point_cloud_89 import (
    PointCloudPipelineConfig89,
    export_rgbd_point_cloud_ply,
    extract_rgbd_human_point_cloud_89,
)
from singleview3d.reconstruction.smplx_model import MeshData
from singleview3d.utils.config import OptimizationConfig
from singleview3d.visualization.reconstruction_ui_88 import SplitViewReconstructionUI


def _make_synthetic_frame(h: int = 80, w: int = 80, depth_m_val: float = 2.0) -> RGBDFrame:
    intr = CameraIntrinsics(
        width=w,
        height=h,
        fx=400.0,
        fy=400.0,
        cx=w / 2.0,
        cy=h / 2.0,
        distortion_model="none",
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )
    color = np.zeros((h, w, 3), dtype=np.uint8)
    color[:, :] = [120, 45, 200]
    depth_scale = 0.001
    depth_raw = np.zeros((h, w), dtype=np.uint16)
    depth_raw[20:60, 25:55] = int(round(depth_m_val / depth_scale))
    depth_meters = depth_raw.astype(np.float32) * depth_scale
    return RGBDFrame(
        color=color,
        depth_raw=depth_raw,
        depth_meters=depth_meters,
        timestamp=0.0,
        frame_number=1,
        depth_scale=depth_scale,
        intrinsics=intr,
        camera_serial="test_d455f",
    )


def test_rgbd_deprojection_and_color_alignment() -> None:
    frame = _make_synthetic_frame()
    mask = np.zeros((80, 80), dtype=bool)
    mask[25:55, 30:50] = True
    prob = mask.astype(np.float32) * 0.9
    cfg = PointCloudPipelineConfig89(enable_spatial_filter=False, enable_radius_filter=False, sor_neighbors=6, sor_std_ratio=4.0)
    res = extract_rgbd_human_point_cloud_89(frame, mask, prob, OptimizationConfig(), cfg)

    assert res.points.shape[0] > 400
    assert res.colors.shape == (res.points.shape[0], 3)
    assert np.allclose(np.median(res.points[:, 2]), 2.0, atol=0.01)
    assert np.allclose(np.mean(res.colors, axis=0), [120, 45, 200], atol=1.0)
    assert res.diagnostics["final_points"] == res.points.shape[0]


def test_invalid_depth_and_empty_mask_handled() -> None:
    frame = _make_synthetic_frame()
    frame.depth_raw[:] = 0
    frame.depth_meters[:] = 0.0
    empty_mask = np.zeros((80, 80), dtype=bool)
    res = extract_rgbd_human_point_cloud_89(frame, empty_mask, None, OptimizationConfig())

    assert res.points.shape == (0, 3)
    assert res.colors.shape == (0, 3)
    assert res.diagnostics["final_points"] == 0
    assert res.diagnostics["retained_fg_pct"] == 0.0


def test_missing_segmentation_fallback() -> None:
    frame = _make_synthetic_frame()
    mask = np.zeros((80, 80), dtype=bool)
    mask[25:55, 30:50] = True
    res = extract_rgbd_human_point_cloud_89(frame, mask, None, OptimizationConfig())
    assert res.points.shape[0] > 0
    assert np.allclose(np.median(res.points[:, 2]), 2.0, atol=0.02)


def test_depth_discontinuity_rejection() -> None:
    frame = _make_synthetic_frame()
    # Inject isolated background spike inside the mask at 4.5m
    frame.depth_raw[40, 40] = 4500
    frame.depth_meters[40, 40] = 4.5
    mask = np.zeros((80, 80), dtype=bool)
    mask[25:55, 30:50] = True
    prob = mask.astype(np.float32) * 0.95
    res = extract_rgbd_human_point_cloud_89(frame, mask, prob, OptimizationConfig())
    assert res.points.shape[0] > 0
    assert float(np.max(res.points[:, 2])) < 2.2


def test_ply_export_roundtrip(tmp_path: Path) -> None:
    pts = np.array([[0.1, 0.2, 2.0], [-0.1, 0.0, 1.8], [0.0, -0.2, 2.1]], dtype=np.float32)
    cols = np.array([[255, 10, 20], [30, 200, 40], [50, 60, 240]], dtype=np.uint8)
    out_ply = tmp_path / "cloud.ply"
    export_rgbd_point_cloud_ply(pts, cols, out_ply)

    assert out_ply.is_file()
    reloaded = o3d.io.read_point_cloud(str(out_ply))
    assert len(reloaded.points) == 3
    assert reloaded.has_colors()
    assert np.allclose(np.asarray(reloaded.points), pts, atol=1e-4)
    assert np.allclose(np.asarray(reloaded.colors) * 255.0, cols, atol=1.5)


def test_ui_state_point_cloud_defaults_and_export(tmp_path: Path) -> None:
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    verts = np.array([[0.0, 0.0, 2.0], [0.1, 0.0, 2.0], [0.0, 0.1, 2.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    mesh = MeshData(vertices=verts, faces=faces, joints=np.zeros((1, 3), dtype=np.float32), joint_names=[])
    pts = np.array([[0.0, 0.0, 2.0], [0.1, 0.1, 2.1]], dtype=np.float32)
    cols = np.array([[200, 150, 100], [100, 150, 200]], dtype=np.uint8)

    ui = SplitViewReconstructionUI(
        rgb_image=rgb,
        mesh=mesh,
        surface_confidence=np.ones(3, dtype=np.float32),
        session_id="test_sess",
        out_dir=tmp_path,
        obs_points_cam=pts,
        obs_colors_rgb=cols,
        default_mode="point_cloud",
    )
    assert ui.state.render_mode == "point_cloud"
    assert ui.state.show_diagnostic_pcd is False
    exported = ui.export_point_cloud_ply("test_cloud.ply")
    assert exported.is_file()
