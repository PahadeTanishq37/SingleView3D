"""Regression tests for Phase 8.4C anatomical boundary, hand, and waist refinement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.boundary_refinement_84b import BoundarySupervision
from singleview3d.optimization.boundary_refinement_84c import (
    build_hand_joint_vertex_associations,
    classify_boundary_vertices,
    compute_coherent_boundary_loss_84c,
    compute_hand_landmark_loss,
    refine_silhouette_boundary_84c,
    subdivide_coarse_regions,
)
from singleview3d.pose import Landmark2D
from singleview3d.pose.hand_estimator import (
    HAND_LANDMARK_NAMES,
    HandDetectionResult,
    HandEstimator,
    HandLandmark2D,
    SingleHandResult,
)
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.utils.config import OptimizationConfig

SMPLX_JOINT_NAMES = tuple(SMPLX_JOINT_NAME_TO_INDEX.keys())


def _dummy_frame(h: int = 120, w: int = 160, z_val: float = 2.0) -> RGBDFrame:
    intr = CameraIntrinsics(
        fx=180.0, fy=180.0, cx=w / 2.0, cy=h / 2.0, width=w, height=h,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    depth_raw = np.zeros((h, w), dtype=np.uint16)
    depth_raw[20:100, 50:110] = int(round(z_val * 1000.0))
    return RGBDFrame(
        color=np.zeros((h, w, 3), dtype=np.uint8),
        depth_raw=depth_raw,
        depth_meters=depth_raw.astype(np.float32) * 0.001,
        depth_scale=0.001,
        intrinsics=intr,
        timestamp=0.0,
        frame_number=1,
        camera_serial="test",
    )


def _toy_mesh() -> MeshData:
    verts = np.array(
        [
            [-0.12, -0.25, 2.0], [0.12, -0.25, 2.0], [-0.14, 0.0, 2.0],
            [0.14, 0.0, 2.0], [-0.10, 0.25, 2.0], [0.10, 0.25, 2.0],
            [0.0, 0.0, 1.94],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 6], [1, 3, 6], [3, 5, 6], [5, 4, 6], [4, 2, 6], [2, 0, 6]], dtype=np.int64)
    joints = np.zeros((len(SMPLX_JOINT_NAMES), 3), dtype=np.float32)
    joints[:, 2] = 2.0
    joints[SMPLX_JOINT_NAME_TO_INDEX["spine3"]] = [0.0, -0.20, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["spine1"]] = [0.0, 0.0, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["pelvis"]] = [0.0, 0.05, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["left_hip"]] = [-0.08, 0.12, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["right_hip"]] = [0.08, 0.12, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["left_wrist"]] = [-0.14, 0.0, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["left_index1"]] = [-0.15, 0.02, 2.0]
    return MeshData(vertices=verts, faces=faces, joints=joints, joint_names=SMPLX_JOINT_NAMES)


def test_coherent_boundary_loss_damps_collisions_and_rejects_outliers() -> None:
    intr = CameraIntrinsics(
        fx=200.0, fy=200.0, cx=80.0, cy=60.0, width=160, height=120,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    verts = torch.tensor([[-0.1, 0.0, 2.0], [0.1, 0.0, 2.0]], dtype=torch.float32, requires_grad=True)
    rim = torch.tensor([True, True])
    # 12 contour targets clustered near vertex 0, plus 1 far outlier > max_pull_px
    u0 = float(intr.fx * (-0.1 / 2.0) + intr.cx)
    targets = [[u0 + 6.0, 60.0 + k * 0.2] for k in range(12)] + [[u0 + 80.0, 60.0]]
    tgt_uv = torch.tensor(targets, dtype=torch.float32)
    tgt_w = torch.ones(len(targets), dtype=torch.float32)
    bnd_w = torch.ones(2, dtype=torch.float32)
    dt_px = torch.zeros((1, 1, 120, 160), dtype=torch.float32)

    loss = compute_coherent_boundary_loss_84c(verts, rim, tgt_uv, tgt_w, bnd_w, dt_px, intr, max_pull_px=26.0)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert verts.grad is not None and torch.all(torch.isfinite(verts.grad))
    # Outlier at +80 px must be rejected (vertex 1 is far from cluster so zero grad)
    assert float(torch.norm(verts.grad[1]).item()) == 0.0


def test_classify_boundary_vertices_detects_spikes_and_unsupported() -> None:
    intr = CameraIntrinsics(
        fx=180.0, fy=180.0, cx=80.0, cy=60.0, width=160, height=120,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    base = np.array([[0.0, 0.0, 2.0], [0.05, 0.0, 2.0], [-0.05, 0.0, 2.0], [0.08, 0.0, 2.0]], dtype=np.float32)
    ref = base.copy()
    ref[0, 0] += 0.04  # 40 mm spike -> excessively displaced (3)
    rim = np.array([True, True, True, True])
    edges = np.array([[0, 1], [1, 3], [2, 3]], dtype=np.int64)
    sup = BoundarySupervision(
        clean_silhouette=np.ones((120, 160), dtype=bool),
        boundary_mask=np.zeros((120, 160), dtype=bool),
        confidence_map=np.ones((120, 160), dtype=np.float32),
        dt_outside_norm=np.zeros((120, 160), dtype=np.float32),
    )
    valid_d = np.ones((120, 160), dtype=bool)
    valid_d[:, :78] = False  # vertex 2 projects to invalid depth -> uncertain (2)
    cls = classify_boundary_vertices(base, ref, rim, edges, sup, valid_d, intr)
    assert cls[0] == 3
    assert cls[3] == 1
    assert cls[2] == 2


def test_hand_landmark_loss_and_subdivision_topology() -> None:
    mesh = _toy_mesh()
    intr = CameraIntrinsics(
        fx=180.0, fy=180.0, cx=80.0, cy=60.0, width=160, height=120,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    lms = [
        HandLandmark2D(i, HAND_LANDMARK_NAMES[i], 68.0, 62.0, 2.0, (-0.133, 0.022, 2.0), 0.9)
        for i in range(21)
    ]
    h_det = HandDetectionResult(
        left=SingleHandResult("left", True, (40, 40, 90, 90), 3, lms, {"index": 0.08}, 21, 0.9),
        right=None,
        inference_time_ms=1.0,
    )
    assoc = build_hand_joint_vertex_associations(mesh, {"hands": np.ones(7, dtype=bool)}, h_det, k_nearest=3)
    assert len(assoc) > 0
    vt = torch.tensor(mesh.vertices, dtype=torch.float32, requires_grad=True)
    l_hand, stats = compute_hand_landmark_loss(vt, assoc, intr)
    assert float(l_hand.item()) > 0.0 and stats["hand_2d_err_px"] >= 0.0
    l_hand.backward()
    assert vt.grad is not None and torch.all(torch.isfinite(vt.grad))

    sub = subdivide_coarse_regions(mesh, np.ones(7, dtype=bool))
    assert sub.vertices.shape[0] > mesh.vertices.shape[0]
    assert sub.faces.shape[0] == mesh.faces.shape[0] * 4


@dataclass
class _MockHandBackend:
    def detect(self, mp_image: object) -> object:
        class _Res:
            hand_landmarks = []
            handedness = []
        return _Res()


def test_84c_refinement_preserves_topology_waist_and_depth() -> None:
    frame = _dummy_frame()
    mesh = _toy_mesh()
    mask = np.zeros((120, 160), dtype=bool)
    mask[25:95, 55:105] = True
    prob = mask.astype(np.float32) * 0.9
    lms = [Landmark2D(i, "nose", 0.5, 0.375, 0.0, 80.0, 45.0, 80, 45, True, 0.9, 0.9) for i in range(33)]
    est = HandEstimator(landmarker_backend=_MockHandBackend())
    res = refine_silhouette_boundary_84c(
        shape_base_mesh=mesh,
        baseline_mesh=mesh,
        frame=frame,
        completed_mask=mask,
        prob_map=prob,
        pose_landmarks_2d=lms,
        opt_config=OptimizationConfig(),
        hand_estimator=est,
        iterations=6,
        generate_subdivided=False,
    )
    assert res.refined_mesh.vertices.shape == mesh.vertices.shape
    assert np.array_equal(res.refined_mesh.faces, mesh.faces)
    assert res.metrics["refined_84c"]["nbr_jump_max_mm"] < 25.0
    assert res.metrics["torso_mean_delta_m"] < 0.02
