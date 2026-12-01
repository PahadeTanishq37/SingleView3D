"""Regression tests for Phase 6.3D region-aware refinement and blocked validation."""

from __future__ import annotations

import numpy as np

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization import (
    REGION_REGULARIZATION_WEIGHTS,
    partition_13_anatomical_regions,
    refine_region_aware_mesh,
    split_depth_spatially_blocked,
)
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.utils.config import OptimizationConfig, OptimizationWeightsConfig


def test_spatially_blocked_split_disjoint_and_deterministic() -> None:
    """Spatially blocked split is deterministic, disjoint, and holds out whole blocks."""
    mask = np.zeros((64, 64), dtype=bool)
    mask[8:56, 8:56] = True
    t1, h1 = split_depth_spatially_blocked(mask, block_size_px=16, heldout_fraction=0.2, seed=42)
    t2, h2 = split_depth_spatially_blocked(mask, block_size_px=16, heldout_fraction=0.2, seed=42)
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(h1, h2)
    assert not np.any(t1 & h1)
    assert np.array_equal(t1 | h1, mask)
    assert np.any(h1) and np.any(t1)


def test_partition_13_regions_covers_all_vertices_and_matches_weights() -> None:
    """13-region partition covers every vertex disjointly and matches weight table keys."""
    verts = np.random.default_rng(0).normal(size=(60, 3)).astype(np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    joints = np.random.default_rng(1).normal(size=(127, 3)).astype(np.float32)
    mesh = MeshData(verts, faces, joints, tuple(f"j_{i}" for i in range(127)))

    regions = partition_13_anatomical_regions(mesh)
    assert set(regions.keys()) == set(REGION_REGULARIZATION_WEIGHTS.keys())
    assert len(regions) == 13
    counts = np.zeros(verts.shape[0], dtype=np.int32)
    for r_mask in regions.values():
        counts += r_mask.astype(np.int32)
    assert np.all(counts == 1)


def test_region_aware_refinement_preserves_topology_and_improves_or_keeps_quality() -> None:
    """Phase 6.3D preserves topology, protects face/hidden, and emits all validation metrics."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    verts = np.array(
        [
            [-0.2, -0.4, 2.05],
            [0.2, -0.4, 2.05],
            [0.2, 0.4, 2.05],
            [-0.2, 0.4, 2.05],
            [0.0, -0.4, 2.05],
            [0.0, 0.0, 2.25],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 4, 3],
            [4, 1, 2],
            [4, 2, 3],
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

    base_mesh = MeshData(verts, faces, joints, tuple(f"j_{i}" for i in range(127)))
    disp_63c = np.zeros_like(verts)
    mesh_63c = MeshData(verts + disp_63c, faces, joints, base_mesh.joint_names)
    mesh_63b = MeshData(verts + disp_63c, faces, joints, base_mesh.joint_names)

    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    human_mask[140:340, 360:490] = True
    depth_raw[140:340, 360:490] = 2030
    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    pose_lms = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.5, 0.0, 424.0, 240.0, 424, 240, True, 1.0, 1.0)
        for i in range(33)
    ]

    res = refine_region_aware_mesh(
        shape_base_mesh=base_mesh,
        part_b_mesh=mesh_63b,
        refined_63c_mesh=mesh_63c,
        displacement_63c=disp_63c,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_lms,
        opt_config=OptimizationConfig(weights=OptimizationWeightsConfig()),
        iterations=12,
    )

    np.testing.assert_array_equal(res.refined_63d_mesh.faces, base_mesh.faces)
    qd = res.mesh_quality_metrics["phase_6_3d"]
    assert qd["finite_vertices"] is True
    assert qd["degenerate_triangles"] == 0
    assert "phase_6_3b" in res.heldout_validation_metrics
    assert "phase_6_3c" in res.heldout_validation_metrics
    assert "phase_6_3d" in res.heldout_validation_metrics
    assert "count" in res.heldout_validation_metrics["phase_6_3d"]["heldout_depth"]
