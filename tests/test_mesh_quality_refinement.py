"""Regression tests for Phase 6.3C mesh quality refinement and held-out validation."""

from __future__ import annotations

import numpy as np

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization import (
    audit_mesh_geometry,
    partition_12_anatomical_regions,
    refine_personalized_mesh_quality,
    split_depth_train_heldout,
)
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.utils.config import OptimizationConfig, OptimizationWeightsConfig


def test_heldout_split_reproducibility_and_disjoint() -> None:
    """Held-out split is deterministic and strictly disjoint from training pixels."""
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:18, 2:18] = True
    t1, h1 = split_depth_train_heldout(mask, heldout_fraction=0.2, seed=42)
    t2, h2 = split_depth_train_heldout(mask, heldout_fraction=0.2, seed=42)
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(h1, h2)
    assert not np.any(t1 & h1)
    assert np.array_equal(t1 | h1, mask)


def test_mesh_quality_refinement_improves_edge_regularity_and_preserves_topology() -> None:
    """Refinement preserves topology, reduces extreme edge distortion, and keeps finite vertices."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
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
    regions = partition_12_anatomical_regions(base_mesh)
    assert len(regions) == 12

    # Inject a local spike into Part B displacement
    init_disp = np.zeros_like(verts)
    init_disp[1] = np.array([0.08, 0.0, -0.05], dtype=np.float32)
    part_b_mesh = MeshData(verts + init_disp, faces, joints, base_mesh.joint_names)

    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    human_mask[140:340, 360:490] = True
    depth_raw[140:340, 360:490] = 2050
    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    pose_lms = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.5, 0.0, 424.0, 240.0, 424, 240, True, 1.0, 1.0)
        for i in range(33)
    ]

    res = refine_personalized_mesh_quality(
        shape_base_mesh=base_mesh,
        part_b_mesh=part_b_mesh,
        initial_displacement=init_disp,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_lms,
        opt_config=OptimizationConfig(weights=OptimizationWeightsConfig()),
        iterations=15,
    )

    np.testing.assert_array_equal(res.refined_mesh.faces, base_mesh.faces)
    qc = res.mesh_quality_metrics["refined_6_3c"]
    qb = res.mesh_quality_metrics["part_b"]
    assert qc["finite_vertices"] is True
    assert qc["degenerate_triangles"] == 0
    assert qc["abs_edge_diff_max_m"] <= qb["abs_edge_diff_max_m"]
    audit = audit_mesh_geometry(base_mesh, res.refined_mesh, res.refined_displacement, 0.0)
    assert audit["num_faces"] == faces.shape[0]
