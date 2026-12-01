"""Regression tests for Phase 6.3F lower-body recovery and coverage optimization."""

from __future__ import annotations

import numpy as np

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization.lower_body_refinement_63f import (
    refine_lower_body_63f,
    reject_lower_body_floor_leakage,
)
from singleview3d.optimization.region_aware_refinement import (
    partition_13_anatomical_regions,
    split_depth_spatially_blocked,
)
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.utils.config import OptimizationConfig, OptimizationWeightsConfig


def _make_toy_mesh() -> MeshData:
    verts = np.array(
        [
            [-0.2, -0.4, 2.05],
            [0.2, -0.4, 2.05],
            [0.2, 0.4, 2.05],
            [-0.2, 0.4, 2.05],
            [0.0, -0.4, 2.05],
            [0.0, 0.0, 2.25],  # Hidden rear vertex
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 3, 4],
            [4, 2, 1],
            [4, 3, 2],
            [0, 1, 5],
            [1, 2, 5],
            [2, 3, 5],
            [3, 0, 5],
        ],
        dtype=np.int64,
    )
    joints = np.zeros((127, 3), dtype=np.float32)
    joints[:, 2] = 2.05
    joints[SMPLX_JOINT_NAME_TO_INDEX["nose"]] = np.array([0.0, -0.4, 2.05], dtype=np.float32)
    joints[SMPLX_JOINT_NAME_TO_INDEX["head"]] = np.array([0.0, -0.4, 2.05], dtype=np.float32)
    joints[SMPLX_JOINT_NAME_TO_INDEX["left_ankle"]] = np.array([-0.15, 0.38, 2.05], dtype=np.float32)
    joints[SMPLX_JOINT_NAME_TO_INDEX["right_ankle"]] = np.array([0.15, 0.38, 2.05], dtype=np.float32)
    return MeshData(verts, faces, joints, tuple(f"j_{i}" for i in range(127)))


def test_lower_body_floor_leakage_rejection() -> None:
    """Rejects both below-foot floor pixels and 3D-distant floor-carpet blobs in legs_feet."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    mesh = _make_toy_mesh()
    regions = partition_13_anatomical_regions(mesh)

    valid_mask = np.zeros((480, 848), dtype=bool)
    depth_map = np.zeros((480, 848), dtype=np.float32)
    # Valid leg pixel near ankle
    valid_mask[315, 450] = True
    depth_map[315, 450] = 2.05
    # Distant floor-carpet pixel at Z=2.55 (within Y_cam <= 0.415 but > 0.10m away in 3D!)
    valid_mask[300, 460] = True
    depth_map[300, 460] = 2.55

    kept, stats = reject_lower_body_floor_leakage(valid_mask, depth_map, mesh, regions, intr)
    assert kept[315, 450]
    assert not kept[300, 460]
    assert stats["legs_feet_3d_floor_rejected"] >= 1


def test_lower_body_63f_preserves_topology_face_hidden_and_excludes_heldout() -> None:
    """Phase 6.3F preserves topology, protects face/hidden, and excludes held-out pixels."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    base_mesh = _make_toy_mesh()
    disp_0 = np.zeros_like(base_mesh.vertices)

    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    human_mask[140:340, 360:490] = True
    depth_raw[140:340, 360:490] = 2030

    valid_raw = human_mask & (depth_raw > 0)
    _, heldout_mask = split_depth_spatially_blocked(valid_raw, block_size_px=8, heldout_fraction=0.20, seed=42)
    assert np.any(heldout_mask)

    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    pose_lms = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.5, 0.0, 424.0, 240.0, 424, 240, True, 1.0, 1.0)
        for i in range(33)
    ]

    res = refine_lower_body_63f(
        shape_base_mesh=base_mesh,
        refined_63e_mesh=base_mesh,
        displacement_63e=disp_0,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_lms,
        opt_config=OptimizationConfig(weights=OptimizationWeightsConfig()),
        iterations=12,
    )

    np.testing.assert_array_equal(res.refined_63f_mesh.faces, base_mesh.faces)
    assert not np.any(res.body_train_mask & res.heldout_mask)
    qf = res.refinement_metrics["phase_6_3f"]["mesh_quality"]
    assert qf["finite_vertices"] is True
    assert qf["degenerate_triangles"] == 0
    # Hidden rear vertex (index 5) remains strongly anchored
    assert np.linalg.norm(res.displacement_63f[5]) < 0.02
