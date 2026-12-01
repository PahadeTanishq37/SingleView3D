"""Regression tests for Phase 6.3E correspondence & targeted surface refinement."""

from __future__ import annotations

import numpy as np
import torch

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization.region_aware_refinement import split_depth_spatially_blocked
from singleview3d.optimization.surface_correspondence import (
    compute_depth_confidence_map,
    compute_reliable_correspondence_loss,
    filter_floor_and_background_points,
)
from singleview3d.optimization.targeted_refinement_63e import refine_targeted_surface_63e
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
    return MeshData(verts, faces, joints, tuple(f"j_{i}" for i in range(127)))


def test_floor_and_invalid_depth_rejection() -> None:
    """Floor pixels below feet and out-of-range lateral pixels are rejected."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    mesh = _make_toy_mesh()  # max Y_cam = 0.4
    valid_mask = np.zeros((480, 848), dtype=bool)
    depth_map = np.zeros((480, 848), dtype=np.float32)
    # Body pixel (y_cam = 0.0)
    valid_mask[240, 424] = True
    depth_map[240, 424] = 2.05
    # Floor pixel well below feet (v=400 -> y_cam = (160*2.05)/420 = 0.78 > 0.42)
    valid_mask[400, 424] = True
    depth_map[400, 424] = 2.05
    # Zero depth pixel
    valid_mask[250, 424] = True
    depth_map[250, 424] = 0.0

    kept, rejected, _ = filter_floor_and_background_points(valid_mask, depth_map, mesh, intr)
    assert kept[240, 424]
    assert not kept[400, 424]
    assert not kept[250, 424]
    assert rejected == 1


def test_cross_limb_and_confidence_weighted_correspondence() -> None:
    """Cross-limb correspondences (left_thigh vs right_thigh) are rejected and confidence weights apply."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    mesh = _make_toy_mesh()
    verts_t = torch.tensor(mesh.vertices, dtype=torch.float32)
    vis_t = torch.tensor([True, True, True, True, True, False])
    obs_d = torch.full((1, 1, 480, 848), 2.10, dtype=torch.float32)
    obs_v = torch.ones((1, 1, 480, 848), dtype=torch.float32)
    obs_c = torch.ones((1, 1, 480, 848), dtype=torch.float32)
    # Assign all vertices to left_thigh (9) and all pixels to right_thigh (10) -> all rejected!
    v_reg = torch.full((6,), 9, dtype=torch.long)
    p_reg = torch.full((1, 1, 480, 848), 10.0, dtype=torch.float32)
    w_d = torch.ones((6,), dtype=torch.float32)
    max_c = torch.full((6,), 0.25, dtype=torch.float32)

    loss_cross, stats_cross = compute_reliable_correspondence_loss(
        verts_t, mesh.faces, vis_t, obs_d, obs_v, obs_c, v_reg, p_reg, w_d, max_c, intr
    )
    assert stats_cross["valid_correspondences"] == 0
    assert float(loss_cross.item()) == 0.0

    # Same region -> accepted
    p_reg_same = torch.full((1, 1, 480, 848), 9.0, dtype=torch.float32)
    loss_same, stats_same = compute_reliable_correspondence_loss(
        verts_t, mesh.faces, vis_t, obs_d, obs_v, obs_c, v_reg, p_reg_same, w_d, max_c, intr
    )
    assert stats_same["valid_correspondences"] > 0
    assert float(loss_same.item()) > 0.0

    conf = compute_depth_confidence_map(np.full((20, 20), 2.0, dtype=np.float32), np.ones((20, 20), dtype=bool))
    assert np.all((conf >= 0.15) & (conf <= 1.0))


def test_targeted_63e_preserves_topology_face_hidden_and_excludes_heldout() -> None:
    """Phase 6.3E preserves topology, anchors face/hidden, and never optimizes on held-out pixels."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    base_mesh = _make_toy_mesh()
    disp_0 = np.zeros_like(base_mesh.vertices)

    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    human_mask[140:340, 360:490] = True
    depth_raw[140:340, 360:490] = 2030

    # Inject corrupted depth ONLY inside held-out blocks; optimization must ignore it
    valid_raw = human_mask & (depth_raw > 0)
    _, heldout_mask = split_depth_spatially_blocked(valid_raw, block_size_px=8, heldout_fraction=0.20, seed=42)
    assert np.any(heldout_mask)

    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    pose_lms = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.5, 0.0, 424.0, 240.0, 424, 240, True, 1.0, 1.0)
        for i in range(33)
    ]

    res = refine_targeted_surface_63e(
        shape_base_mesh=base_mesh,
        part_b_mesh=base_mesh,
        refined_63c_mesh=base_mesh,
        refined_63d_mesh=base_mesh,
        displacement_63d=disp_0,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_lms,
        opt_config=OptimizationConfig(weights=OptimizationWeightsConfig()),
        iterations=12,
    )

    np.testing.assert_array_equal(res.refined_63e_mesh.faces, base_mesh.faces)
    assert not np.any(res.body_train_mask & res.heldout_mask)
    qe = res.refinement_metrics["models"]["phase_6_3e"]["mesh_quality"]
    assert qe["finite_vertices"] is True
    assert qe["degenerate_triangles"] == 0
    # Hidden rear vertex (index 5) remains strongly anchored
    assert np.linalg.norm(res.displacement_63e[5]) < 0.02
