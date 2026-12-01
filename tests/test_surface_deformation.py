"""Unit tests for Phase 6.3 Part B non-rigid surface deformation."""

from __future__ import annotations

import numpy as np

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization import (
    PersonalizedSurfaceDeformer,
    compute_mesh_quality_metrics,
    identify_face_protection_mask,
)
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.utils.config import (
    OptimizationConfig,
    OptimizationWeightsConfig,
    SurfaceDeformationConfig,
    SurfaceDeformationWeightsConfig,
)


def test_surface_deformation_reduces_error_and_protects_hidden_face() -> None:
    """Deformer preserves topology, bounds displacement, protects hidden/face vertices, and reduces depth error."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)

    # Create a closed 2-layer box mesh (front Z=2.15m, rear Z=2.35m)
    verts = np.array(
        [
            [-0.25, -0.45, 2.15],
            [0.25, -0.45, 2.15],
            [0.25, 0.45, 2.15],
            [-0.25, 0.45, 2.15],
            [0.0, 0.0, 2.35],  # Hidden rear vertex
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ],
        dtype=np.int64,
    )
    joints = np.zeros((127, 3), dtype=np.float32)
    joints[:, 2] = 2.15
    joints[SMPLX_JOINT_NAME_TO_INDEX["nose"]] = np.array([0.0, -0.45, 2.15], dtype=np.float32)
    joints[SMPLX_JOINT_NAME_TO_INDEX["head"]] = np.array([0.0, -0.45, 2.15], dtype=np.float32)

    base_mesh = MeshData(
        vertices=verts,
        faces=faces,
        joints=joints,
        joint_names=tuple(f"j_{i}" for i in range(127)),
    )

    face_mask = identify_face_protection_mask(base_mesh, radius_m=0.30)
    assert face_mask[0] or face_mask[1]

    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    human_mask[140:340, 360:490] = True
    depth_raw[140:340, 360:490] = 2050  # True front depth = 2.05m (10 cm closer than base 2.15m)

    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    pose_lms = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.5, 0.0, 424.0, 240.0, 424, 240, True, 1.0, 1.0)
        for i in range(33)
    ]

    sd_cfg = SurfaceDeformationConfig(
        stage_a_iterations=8,
        stage_b_iterations=8,
        stage_c_iterations=4,
        stage_a_lr=0.01,
        stage_b_lr=0.005,
        stage_c_lr=0.002,
        max_displacement_m=0.15,
        weights=SurfaceDeformationWeightsConfig(),
    )
    opt_cfg = OptimizationConfig(weights=OptimizationWeightsConfig())

    deformer = PersonalizedSurfaceDeformer(sd_cfg, opt_cfg)
    res = deformer.deform(base_mesh, frame, human_mask, pose_lms)

    np.testing.assert_array_equal(res.deformed_mesh.faces, base_mesh.faces)
    assert res.metrics["mesh_quality"]["finite_vertices"] is True
    assert res.metrics["mesh_quality"]["degenerate_triangles"] == 0
    assert res.metrics["mesh_quality"]["max_displacement_m"] <= 0.15 + 1e-5
    # Hidden rear vertex (index 4) moves less than the visible front vertices
    front_disp = float(np.mean(np.linalg.norm(res.displacement_field[:4], axis=1)))
    rear_disp = float(np.linalg.norm(res.displacement_field[4]))
    assert rear_disp < front_disp

    m_before = res.metrics["fixed_evaluation"]["models"]["phase6_3a_shape"]["shared_intersection_depth"]["mae_m"]
    m_after = res.metrics["fixed_evaluation"]["models"]["phase6_3b_deformed"]["shared_intersection_depth"]["mae_m"]
    assert m_after < m_before


def test_mesh_quality_detects_degenerate_triangles() -> None:
    """compute_mesh_quality_metrics flags collapsed zero-area triangles."""
    verts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    edges = np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int64)
    q = compute_mesh_quality_metrics(
        verts, verts, faces, edges, np.ones(3, np.float32), np.zeros_like(verts), 0.0
    )
    assert q["degenerate_triangles"] == 1
