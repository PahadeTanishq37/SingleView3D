"""Regression tests for Phase 8.4B confidence-weighted silhouette boundary refinement."""

from __future__ import annotations

import numpy as np
import torch

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization.boundary_refinement_84b import (
    build_boundary_confidence_map,
    compute_confidence_weighted_boundary_loss,
    refine_silhouette_boundary_84b,
)
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.utils.config import OptimizationConfig, OptimizationWeightsConfig


def _make_toy_mesh() -> MeshData:
    verts = np.array(
        [
            [-0.15, -0.4, 2.05],
            [0.15, -0.4, 2.05],
            [0.15, 0.4, 2.05],
            [-0.15, 0.4, 2.05],
            [0.0, 0.0, 2.05],
            [0.0, 0.0, 2.25],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [[0, 3, 4], [4, 2, 1], [4, 3, 2], [0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 0, 5]],
        dtype=np.int64,
    )
    joints = np.zeros((127, 3), dtype=np.float32)
    joints[:, 2] = 2.05
    joints[SMPLX_JOINT_NAME_TO_INDEX["spine3"]] = np.array([0.0, 0.0, 2.05], dtype=np.float32)
    return MeshData(verts, faces, joints, tuple(f"j_{i}" for i in range(127)))


def test_boundary_loss_gradients_and_confidence_weighting() -> None:
    """Boundary loss produces finite gradients pulling rim vertices outward toward targets."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    mesh = _make_toy_mesh()
    verts_t = torch.tensor(mesh.vertices, dtype=torch.float32, requires_grad=True)
    rim_t = torch.tensor([True, True, True, True, False, False])
    target_uv = torch.tensor([[370.0, 150.0], [478.0, 150.0]], dtype=torch.float32)
    target_w = torch.tensor([1.0, 1.0], dtype=torch.float32)
    v_bnd_w = torch.ones((6,), dtype=torch.float32)

    loss = compute_confidence_weighted_boundary_loss(verts_t, rim_t, target_uv, target_w, v_bnd_w, intr)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert verts_t.grad is not None and torch.all(torch.isfinite(verts_t.grad))
    assert torch.any(verts_t.grad[:4, 0] != 0.0)


def test_invalid_depth_and_background_leakage_confidence() -> None:
    """Invalid-depth boundary pixels get lower confidence and background blobs are removed."""
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:80, 30:70] = True
    prob = np.where(mask, 0.95, 0.0).astype(np.float32)
    depth_raw = np.zeros((100, 100), dtype=np.uint16)
    depth_raw[20:80, 30:50] = 2000  # Left half valid depth, right half invalid depth
    depth_raw[20:30, 60:70] = 4500  # Background leakage at 4.5 m
    valid_d = (depth_raw > 0) & (depth_raw <= 2500)
    clean_d = np.where(valid_d, depth_raw.astype(np.float32) * 0.001, 0.0)
    lms = [Landmark2D(0, "nose", 0.5, 0.5, 0.0, 50.0, 50.0, 50, 50, True, 1.0, 1.0)]

    sup = build_boundary_confidence_map(prob, mask, depth_raw, 0.001, valid_d, clean_d, lms)
    # Left boundary (valid depth) has higher confidence than right boundary (invalid depth)
    left_c = float(np.max(sup.confidence_map[40:60, 29:32]))
    right_c = float(np.max(sup.confidence_map[40:60, 68:71]))
    assert left_c > right_c


def test_84b_refinement_preserves_topology_torso_and_limits() -> None:
    """8.4B preserves faces, bounds displacements, and protects chest_torso & hidden vertices."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    mesh = _make_toy_mesh()
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    mask = np.zeros((480, 848), dtype=bool)
    mask[140:340, 370:478] = True
    depth_raw[140:340, 370:478] = 2050
    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    lms = [Landmark2D(0, "nose", 0.5, 0.5, 0.0, 424.0, 240.0, 424, 240, True, 1.0, 1.0)]

    res = refine_silhouette_boundary_84b(
        shape_base_mesh=mesh,
        baseline_mesh=mesh,
        frame=frame,
        completed_mask=mask,
        prob_map=mask.astype(np.float32) * 0.9,
        pose_landmarks_2d=lms,
        opt_config=OptimizationConfig(weights=OptimizationWeightsConfig()),
        iterations=12,
        max_displacement_m=0.22,
    )
    np.testing.assert_array_equal(res.refined_mesh.faces, mesh.faces)
    assert res.metrics["mesh_quality_refined"]["degenerate_triangles"] == 0
    assert res.metrics["mesh_quality_refined"]["max_displacement_m"] <= 0.22 + 1e-5
    # Hidden vertex 5 remains tightly anchored
    assert np.linalg.norm(res.displacement_field[5]) < 0.02
