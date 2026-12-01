"""Regression tests for Phase 6.3G full-body SMPL-X initialization and checkpoint."""

from __future__ import annotations

import numpy as np
import pytest

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData, create_neutral_parameters
from singleview3d.reconstruction.full_body_initializer import (
    assert_realsense_camera_consistency,
    complete_full_body_mask,
    validate_initial_fit,
)


def _make_upright_mesh(y_down_upright: bool = True, z_offset: float = 2.0) -> MeshData:
    verts = np.array(
        [
            [-0.2, -0.8 if y_down_upright else 0.8, z_offset],
            [0.2, -0.8 if y_down_upright else 0.8, z_offset],
            [0.2, 0.8 if y_down_upright else -0.8, z_offset],
            [-0.2, 0.8 if y_down_upright else -0.8, z_offset],
            [0.0, 0.0, z_offset],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 3, 4], [4, 2, 1], [4, 3, 2], [0, 1, 4]], dtype=np.int64)
    joints = np.zeros((127, 3), dtype=np.float32)
    joints[:, 2] = z_offset
    joints[SMPLX_JOINT_NAME_TO_INDEX["head"], 1] = -0.75 if y_down_upright else 0.75
    joints[SMPLX_JOINT_NAME_TO_INDEX["pelvis"], 1] = 0.0
    joints[SMPLX_JOINT_NAME_TO_INDEX["left_ankle"], 1] = 0.75 if y_down_upright else -0.75
    joints[SMPLX_JOINT_NAME_TO_INDEX["right_ankle"], 1] = 0.75 if y_down_upright else -0.75
    return MeshData(verts, faces, joints, tuple(f"j_{i}" for i in range(127)))


def test_camera_consistency_assertions() -> None:
    """Rejects mismatched RGB/depth/mask dimensions or invalid intrinsics."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth = np.zeros((480, 848), dtype=np.uint16)
    frame = build_rgbd_frame(rgb, depth, 0.0, 1, 0.001, intr, "SN")
    assert_realsense_camera_consistency(frame, np.zeros((480, 848), dtype=bool))
    with pytest.raises(ValueError):
        assert_realsense_camera_consistency(frame, np.zeros((100, 100), dtype=bool))


def test_complete_full_body_mask_recovers_lower_legs_without_floor() -> None:
    """Recovers missing shin/ankle pixels along pose corridors within body depth band."""
    raw_mask = np.zeros((480, 848), dtype=bool)
    raw_mask[60:330, 380:460] = True
    depth_m = np.zeros((480, 848), dtype=np.float32)
    depth_m[60:445, 380:460] = 1.85
    # Floor below foot_index (v > 455) should NOT be added
    depth_m[460:480, 380:460] = 1.85

    lms = [
        Landmark2D(25, "left_knee", 0.5, 0.68, 0.0, 424.0, 326.0, 424, 326, True, 0.99, 0.99),
        Landmark2D(27, "left_ankle", 0.5, 0.85, 0.0, 424.0, 408.0, 424, 408, True, 0.99, 0.99),
        Landmark2D(31, "left_foot_index", 0.5, 0.92, 0.0, 424.0, 442.0, 424, 442, True, 0.99, 0.99),
    ]
    completed = complete_full_body_mask(raw_mask, depth_m, lms)
    assert completed[408, 424]  # Ankle recovered
    assert not completed[470, 424]  # Floor excluded


def test_validate_initial_fit_rejects_upside_down_or_behind_camera() -> None:
    """Checkpoint rejects non-upright, low-IoU, or behind-camera initial fits."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    params = create_neutral_parameters()
    mask = np.zeros((480, 848), dtype=bool)
    mask[100:380, 380:468] = True
    depth_map = np.where(mask, 2.0, 0.0).astype(np.float32)
    lms = [
        Landmark2D(0, "nose", 0.5, 0.2, 0.0, 424.0, 82.0, 424, 82, True, 1.0, 1.0),
    ]

    bad_mesh = _make_upright_mesh(y_down_upright=False, z_offset=2.0)
    metrics, passed, reasons = validate_initial_fit(
        bad_mesh, params, mask, depth_map, mask, lms, intr
    )
    assert passed is False
    assert metrics["upright_check"] is False
    assert any("not upright" in r for r in reasons)

    behind_mesh = _make_upright_mesh(y_down_upright=True, z_offset=0.05)
    _, passed_b, _ = validate_initial_fit(
        behind_mesh, params, mask, depth_map, mask, lms, intr
    )
    assert passed_b is False
