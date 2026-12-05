"""Unit tests for Phase 8.9.1 camera framing validation, auto-fit, ground-plane removal, and region stats."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from singleview3d.camera.calibration import CameraIntrinsics
from singleview3d.camera.frames import RGBDFrame
from singleview3d.geometry.rgbd_point_cloud_89 import (
    PointCloudPipelineConfig89,
    extract_rgbd_human_point_cloud_89,
    remove_ground_plane_points,
)
from singleview3d.reconstruction.smplx_model import MeshData
from singleview3d.utils.config import OptimizationConfig
from singleview3d.visualization.point_cloud_viewer import compute_full_body_framing
from singleview3d.visualization.reconstruction_ui_88 import (
    SplitViewReconstructionUI,
    validate_camera_framing,
)


def _dummy_ui(pts: np.ndarray, tmp_path: Path) -> SplitViewReconstructionUI:
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    verts = np.array([[0.0, -0.9, 2.0], [0.2, 0.9, 2.0], [-0.2, 0.0, 2.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    mesh = MeshData(vertices=verts, faces=faces, joints=np.zeros((1, 3), dtype=np.float32), joint_names=[])
    cols = np.full((pts.shape[0], 3), 180, dtype=np.uint8)
    return SplitViewReconstructionUI(
        rgb_image=rgb,
        mesh=mesh,
        surface_confidence=np.ones(3, dtype=np.float32),
        session_id="test_891",
        out_dir=tmp_path,
        obs_points_cam=pts,
        obs_colors_rgb=cols,
        default_mode="point_cloud",
    )


def test_validate_camera_framing_missing_eye_lookat_up(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.WARNING)
    # Missing eye
    f_no_eye = validate_camera_framing({"lookat": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "front": [0.0, 0.0, 1.0], "optimal_distance_m": 2.0})
    assert np.allclose(f_no_eye["eye"], [0.0, 0.0, 2.0])
    # Missing lookat
    f_no_la = validate_camera_framing({"eye": [0.0, 0.0, 2.0], "up": [0.0, 1.0, 0.0]})
    assert f_no_la["lookat"] == [0.0, 0.0, 0.0]
    # Missing up
    f_no_up = validate_camera_framing({"lookat": [0.0, 0.0, 0.0], "eye": [0.0, 0.0, 2.0]})
    assert f_no_up["up"] == [0.0, 1.0, 0.0]
    captured = capsys.readouterr()
    assert "missing" in (caplog.text + captured.err + captured.out).lower()


def test_validate_camera_framing_rejects_invalid_config() -> None:
    with pytest.raises(ValueError):
        validate_camera_framing({"lookat": [0.0, 0.0, 0.0], "eye": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]})
    with pytest.raises(ValueError):
        validate_camera_framing({"lookat": [np.nan, 0.0, 0.0], "eye": [0.0, 0.0, 2.0], "up": [0.0, 1.0, 0.0]})


def test_front_side_rear_presets_and_reset_view(tmp_path: Path) -> None:
    pts = np.array([[-0.3, -0.9, 1.8], [0.3, 0.9, 2.1], [0.0, 0.0, 1.9]], dtype=np.float32)
    ui = _dummy_ui(pts, tmp_path)

    for preset, sign_idx, expected_sign in (("front", 2, 1.0), ("side", 0, 1.0), ("rear", 2, -1.0)):
        fr = ui.compute_camera_framing(preset=preset, viewport_width=840, viewport_height=720)
        for k in ("lookat", "eye", "up"):
            assert k in fr and len(fr[k]) == 3
        assert np.allclose(fr["up"], [0.0, 1.0, 0.0])
        delta = np.asarray(fr["eye"]) - np.asarray(fr["lookat"])
        assert np.sign(delta[sign_idx]) == expected_sign

    fr_reset = ui.reset_camera_view(viewport_width=840, viewport_height=720)
    assert ui.state.camera_preset == "front"
    assert np.asarray(fr_reset["eye"])[2] > np.asarray(fr_reset["lookat"])[2]


def test_auto_fit_scales_with_body_size() -> None:
    small_body = np.array([[-0.2, -0.5, 0.0], [0.2, 0.5, 0.1]], dtype=np.float64)
    tall_body = np.array([[-0.35, -0.95, 0.0], [0.35, 0.95, 0.15]], dtype=np.float64)
    fr_small = compute_full_body_framing(small_body, preset="front", viewport_width=840, viewport_height=720, target_fill=0.86)
    fr_tall = compute_full_body_framing(tall_body, preset="front", viewport_width=840, viewport_height=720, target_fill=0.86)
    assert "eye" in fr_small and "eye" in fr_tall
    assert fr_tall["optimal_distance_m"] > fr_small["optimal_distance_m"]


def test_ground_plane_removal_removes_floor_protects_feet() -> None:
    rng = np.random.default_rng(7)
    # Upright body from y=-0.90 to y=+0.80, feet at y=0.72..0.82
    body_pts = np.column_stack((
        rng.uniform(-0.2, 0.2, 400),
        rng.uniform(-0.9, 0.80, 400),
        rng.uniform(1.85, 1.95, 400),
    )).astype(np.float32)
    # Horizontal floor plane at y=0.85 across z=1.7..2.3
    floor_pts = np.column_stack((
        rng.uniform(-0.4, 0.4, 260),
        np.full(260, 0.85, dtype=np.float32) + rng.normal(0.0, 0.003, 260).astype(np.float32),
        rng.uniform(1.7, 2.3, 260),
    )).astype(np.float32)
    pts = np.vstack((body_pts, floor_pts))
    cols = np.full((pts.shape[0], 3), 150, dtype=np.uint8)

    cfg = PointCloudPipelineConfig89(enable_ground_plane_removal=True)
    kept_pts, _, info = remove_ground_plane_points(pts, cols, cfg)
    assert info["applied"] is True
    assert info["removed_points"] >= 200
    assert info["protected_foot_points"] > 0
    # Feet at y <= 0.80 remain intact
    assert np.count_nonzero(kept_pts[:, 1] <= 0.80) == 400


def test_region_and_stage_diagnostics_populated() -> None:
    h, w = 80, 80
    intr = CameraIntrinsics(width=w, height=h, fx=400.0, fy=400.0, cx=40.0, cy=40.0, distortion_model="none", distortion_coeffs=[0.0]*5)
    color = np.full((h, w, 3), 140, dtype=np.uint8)
    depth_raw = np.zeros((h, w), dtype=np.uint16)
    depth_raw[15:65, 25:55] = 2000
    frame = RGBDFrame(color=color, depth_raw=depth_raw, depth_meters=depth_raw.astype(np.float32) * 0.001, timestamp=0.0, frame_number=1, depth_scale=0.001, intrinsics=intr, camera_serial="test")
    mask = np.zeros((h, w), dtype=bool)
    mask[15:65, 25:55] = True
    res = extract_rgbd_human_point_cloud_89(frame, mask, mask.astype(np.float32) * 0.9, OptimizationConfig(), PointCloudPipelineConfig89(enable_ground_plane_removal=True))
    assert "stage_removals" in res.diagnostics
    assert "ground_plane_removal" in res.diagnostics
    assert "region_stats" in res.diagnostics
    assert res.diagnostics["region_stats"]["head"]["retained_points"] > 0
