"""Unit tests for Phase 8.6 regional 3D geometry validation & selective refinement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.boundary_refinement_84b import BoundarySupervision
from singleview3d.optimization.geometry_validation_86 import (
    classify_surface_observation_confidence,
    compute_vertex_discrete_curvature,
    run_geometry_validation_86,
)
from singleview3d.pose import Landmark2D
from singleview3d.pose.hand_estimator import HandEstimator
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
    faces = np.array([[1, 0, 6], [3, 1, 6], [5, 3, 6], [4, 5, 6], [2, 4, 6], [0, 2, 6]], dtype=np.int64)
    joints = np.zeros((len(SMPLX_JOINT_NAMES), 3), dtype=np.float32)
    joints[:, 2] = 2.0
    joints[SMPLX_JOINT_NAME_TO_INDEX["spine2"]] = [0.0, -0.15, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["spine1"]] = [0.0, -0.05, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["pelvis"]] = [0.0, 0.05, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["left_hip"]] = [-0.08, 0.12, 2.0]
    joints[SMPLX_JOINT_NAME_TO_INDEX["right_hip"]] = [0.08, 0.12, 2.0]
    return MeshData(vertices=verts, faces=faces, joints=joints, joint_names=SMPLX_JOINT_NAMES)


def test_surface_confidence_classification_and_curvature() -> None:
    frame = _dummy_frame()
    mesh = _toy_mesh()
    sil = np.ones((120, 160), dtype=bool)
    sup = BoundarySupervision(sil, np.zeros_like(sil), np.ones((120, 160), dtype=np.float32), np.zeros((120, 160), dtype=np.float32))
    cls, _ = classify_surface_observation_confidence(
        mesh, sup, frame.depth_meters, frame.depth_meters > 0.1, frame.intrinsics
    )
    assert cls.shape == (7,)
    assert np.any(cls >= 1)
    curv = compute_vertex_discrete_curvature(mesh.vertices, mesh.faces)
    assert curv.shape == (7,) and np.all(np.isfinite(curv)) and curv[6] > 0.0


@dataclass
class _MockHandBackend:
    def detect(self, mp_image: object) -> object:
        class _Res:
            hand_landmarks = []
            handedness = []
        return _Res()


def test_86_validation_preserves_topology_and_inferred_priors() -> None:
    frame = _dummy_frame()
    mesh = _toy_mesh()
    lms = [Landmark2D(i, "nose", 0.5, 0.2, 0.0, 80.0, 24.0, 80, 24, True, 0.9, 0.9) for i in range(33)]
    for k, (u, v) in (("left_shoulder", (95.0, 38.0)), ("right_shoulder", (65.0, 38.0)), ("left_hip", (92.0, 72.0)), ("right_hip", (68.0, 72.0))):
        idx = LANDMARK_NAME_TO_INDEX[k]
        lms[idx] = Landmark2D(idx, k, u / 160.0, v / 120.0, 0.0, u, v, int(u), int(v), True, 0.9, 0.9)

    mask = np.zeros((120, 160), dtype=bool)
    mask[35:90, 62:98] = True
    res = run_geometry_validation_86(
        shape_base_mesh=mesh,
        mesh_85=mesh,
        frame=frame,
        completed_mask=mask,
        prob_map=mask.astype(np.float32) * 0.9,
        pose_landmarks_2d=lms,
        opt_config=OptimizationConfig(),
        hand_estimator=HandEstimator(landmarker_backend=_MockHandBackend()),
        apply_selective_refinement=True,
    )
    assert res.refined_mesh.vertices.shape == mesh.vertices.shape
    assert np.array_equal(res.refined_mesh.faces, mesh.faces)
    assert res.subdivided_mesh.faces.shape[0] >= mesh.faces.shape[0]
    assert "regional_geometry_86" in res.metrics
