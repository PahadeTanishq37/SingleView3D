"""Regression tests for Phase 8.5 anatomically constrained boundary optimization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.boundary_refinement_84b import BoundarySupervision
from singleview3d.optimization.boundary_refinement_85 import (
    build_anatomical_torso_and_limb_masks,
    refine_silhouette_boundary_85,
    select_roi_weighted_boundary_targets,
)
from singleview3d.pose import Landmark2D
from singleview3d.pose.hand_estimator import HandDetectionResult, HandEstimator, SingleHandResult
from singleview3d.pose.landmarks import LANDMARK_NAME_TO_INDEX
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.utils.config import OptimizationConfig

SMPLX_JOINT_NAMES = tuple(SMPLX_JOINT_NAME_TO_INDEX.keys())


def _dummy_frame(h: int = 120, w: int = 160, z_val: float = 2.0) -> RGBDFrame:
    intr = CameraIntrinsics(
        fx=180.0, fy=180.0, cx=w / 2.0, cy=h / 2.0, width=w, height=h,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    depth_raw = np.zeros((h, w), dtype=np.uint16)
    depth_raw[20:105, 30:130] = int(round(z_val * 1000.0))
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
    joints[SMPLX_JOINT_NAME_TO_INDEX["spine2"]] = [0.0, -0.15, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["spine1"]] = [0.0, -0.05, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["pelvis"]] = [0.0, 0.05, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["left_hip"]] = [-0.08, 0.12, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["right_hip"]] = [0.08, 0.12, 2.0]
    return MeshData(vertices=verts, faces=faces, joints=joints, joint_names=SMPLX_JOINT_NAMES)


def _pose_lms() -> list[Landmark2D]:
    lms = [Landmark2D(i, "nose", 0.5, 0.2, 0.0, 80.0, 24.0, 80, 24, True, 0.9, 0.9) for i in range(33)]
    coords = {
        "left_shoulder": (95.0, 38.0), "right_shoulder": (65.0, 38.0),
        "left_elbow": (115.0, 58.0), "right_elbow": (45.0, 58.0),
        "left_wrist": (124.0, 72.0), "right_wrist": (36.0, 72.0),
        "left_hip": (92.0, 72.0), "right_hip": (68.0, 72.0),
        "left_knee": (92.0, 90.0), "right_knee": (68.0, 90.0),
        "left_ankle": (92.0, 105.0), "right_ankle": (68.0, 105.0),
    }
    for k, (u, v) in coords.items():
        idx = LANDMARK_NAME_TO_INDEX[k]
        lms[idx] = Landmark2D(idx, k, u / 160.0, v / 120.0, 0.0, u, v, int(u), int(v), True, 0.9, 0.9)
    return lms


def test_anatomical_torso_mask_excludes_arms_and_hands() -> None:
    frame = _dummy_frame()
    mesh = _toy_mesh()
    lms = _pose_lms()
    mask = np.zeros((120, 160), dtype=bool)
    mask[35:85, 32:128] = True  # Wide mask spanning both arms and torso
    masks = build_anatomical_torso_and_limb_masks(
        lms, mask, frame.depth_meters, frame.depth_meters > 0.1, frame.intrinsics, mesh
    )
    # Arm pixel at (36, 72) and (124, 72) must be excluded from torso_only_mask
    assert not masks.torso_only_mask[72, 36]
    assert not masks.torso_only_mask[72, 124]
    # Torso center pixel at (80, 56) must be included
    assert masks.torso_only_mask[56, 80]


def test_roi_specific_confidence_thresholds_and_leg_corridor() -> None:
    bnd = np.zeros((120, 160), dtype=bool)
    bnd[25, 80] = True   # inside head ROI, conf=0.16 -> KEEP
    bnd[60, 80] = True   # inside torso (outside head/hand), conf=0.16 -> DROP
    bnd[70, 124] = True  # inside hand ROI, conf=0.16 -> KEEP
    bnd[105, 10] = True  # lower leg outside corridor, conf=0.80 -> DROP
    conf = np.zeros((120, 160), dtype=np.float32)
    conf[25, 80] = 0.16
    conf[60, 80] = 0.16
    conf[70, 124] = 0.16
    conf[105, 10] = 0.80
    sup = BoundarySupervision(bnd.copy(), bnd, conf, np.zeros((120, 160), dtype=np.float32))
    leg_corr = np.zeros((120, 160), dtype=bool)
    leg_corr[85:115, 60:100] = True
    hand_det = HandDetectionResult(
        left=SingleHandResult("left", True, (115, 60, 135, 80), 3, [], {}, 0, 0.9),
        right=None,
        inference_time_ms=1.0,
    )
    uv, _ = select_roi_weighted_boundary_targets(sup, (65, 10, 95, 35), hand_det, leg_corr, lower_leg_v_start=85)
    pts = {(int(x), int(y)) for x, y in uv}
    assert (80, 25) in pts
    assert (124, 70) in pts
    assert (80, 60) not in pts
    assert (10, 105) not in pts


@dataclass
class _MockHandBackend:
    def detect(self, mp_image: object) -> object:
        class _Res:
            hand_landmarks = []
            handedness = []
        return _Res()


def test_85_refinement_preserves_topology_and_depth() -> None:
    frame = _dummy_frame()
    mesh = _toy_mesh()
    lms = _pose_lms()
    mask = np.zeros((120, 160), dtype=bool)
    mask[35:90, 62:98] = True
    prob = mask.astype(np.float32) * 0.9
    res = refine_silhouette_boundary_85(
        shape_base_mesh=mesh,
        baseline_mesh=mesh,
        input_84c_mesh=mesh,
        frame=frame,
        completed_mask=mask,
        prob_map=prob,
        pose_landmarks_2d=lms,
        opt_config=OptimizationConfig(),
        hand_estimator=HandEstimator(landmarker_backend=_MockHandBackend()),
        iterations=5,
        generate_subdivided=False,
    )
    assert res.refined_mesh.vertices.shape == mesh.vertices.shape
    assert np.array_equal(res.refined_mesh.faces, mesh.faces)
    assert res.metrics["refined_85"]["self_fold_count"] == 0
