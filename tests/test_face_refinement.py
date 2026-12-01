"""Unit tests for Phase 6.2 face detection, mapping, depth, and head-only refinement."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization import refine_head_and_face
from singleview3d.pose import (
    FACE_SEMANTIC_LANDMARKS,
    UNMAPPED_FACE_LANDMARKS,
    FaceEstimator,
    Landmark2D,
    extract_facial_depth_stats,
    extract_head_roi_from_pose,
    get_face_mapped_pairs,
    roi_normalized_to_image_px,
)
from singleview3d.reconstruction import SMPLXModel, create_neutral_parameters
from singleview3d.utils.config import SMPLXConfig


class _MockFaceLandmarker:
    def detect(self, mp_img) -> SimpleNamespace:
        lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
        return SimpleNamespace(face_landmarks=[lms])

    def close(self) -> None:
        pass


class _MockFaceSMPLX(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        verts = torch.tensor(
            [[-0.1, -0.8, 0.0], [0.1, -0.8, 0.0], [0.1, -0.6, 0.0], [-0.1, -0.6, 0.0]],
            dtype=torch.float32,
        )
        self.faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
        self.register_buffer("base_verts", verts)
        self.register_buffer("base_joints", torch.zeros((127, 3), dtype=torch.float32))

    def forward(self, betas, global_orient, body_pose, transl, expression, jaw_pose, **kwargs):
        head_pose = body_pose[:, 42:45]
        neck_pose = body_pose[:, 33:36]
        shift = (0.05 * head_pose + 0.02 * neck_pose).unsqueeze(1)
        verts = self.base_verts.unsqueeze(0) + transl.unsqueeze(1) + shift
        joints = self.base_joints.unsqueeze(0) + transl.unsqueeze(1) + shift
        return SimpleNamespace(vertices=verts, joints=joints)


def test_roi_extraction_and_face_mapping() -> None:
    """Head ROI maps normalized face landmarks back to original image pixels."""
    pose_lms = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.2, 0.0, 424.0, 96.0, 424, 96, True, 1.0, 1.0)
        for i in range(33)
    ]
    roi = extract_head_roi_from_pose(pose_lms, 848, 480)
    u_px, v_px, _, _, in_bounds = roi_normalized_to_image_px(0.5, 0.5, roi, 848, 480)
    assert in_bounds is True
    assert abs(u_px - 424.0) < 2.0 and abs(v_px - 96.0) < 2.0

    pairs = get_face_mapped_pairs()
    assert len(pairs) > 10
    assert "chin" in UNMAPPED_FACE_LANDMARKS
    assert "nose_tip" in FACE_SEMANTIC_LANDMARKS


def test_facial_depth_sampling_and_body_freeze() -> None:
    """Facial depth rejects outliers and face refinement preserves all body parameters."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)

    human_mask[60:130, 390:460] = True
    depth_raw[60:130, 390:460] = 2000  # 2.0m face
    depth_raw[60:65, 390:395] = 0       # Zero depth
    depth_raw[125:130, 455:460] = 7000  # Background outlier

    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    _, clean_mask, stats = extract_facial_depth_stats(frame, (390, 60, 460, 130), human_mask)
    assert stats["rejected_outliers"] == 25
    assert not np.any(clean_mask[125:130, 455:460])

    pose_lms = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.2, 0.0, 424.0, 96.0, 424, 96, True, 1.0, 1.0)
        for i in range(33)
    ]
    fe = FaceEstimator(landmarker_backend=_MockFaceLandmarker())
    face_res = fe.estimate_face(rgb, pose_lms, frame=frame, human_mask=human_mask)
    assert face_res.detected is True

    model = SMPLXModel(SMPLXConfig(model_dir="models/smplx"), device="cpu")
    model._model = _MockFaceSMPLX()
    base_params = create_neutral_parameters()
    base_params.transl[0, 2] = 2.0
    base_params.body_pose[0, 0] = 0.25  # Non-head body joint that MUST stay frozen

    ref = refine_head_and_face(
        smplx_model=model,
        frame=frame,
        human_mask=human_mask,
        face_result=face_res,
        pose_landmarks_2d=pose_lms,
        base_params=base_params,
        iterations=5,
    )
    # Verify body outside neck(33:36) and head(42:45) is bit-for-bit frozen
    np.testing.assert_array_equal(ref.refined_params.betas, base_params.betas)
    np.testing.assert_array_equal(ref.refined_params.global_orient, base_params.global_orient)
    np.testing.assert_array_equal(ref.refined_params.transl, base_params.transl)
    np.testing.assert_array_equal(ref.refined_params.body_pose[:, :33], base_params.body_pose[:, :33])
    np.testing.assert_array_equal(ref.refined_params.body_pose[:, 36:42], base_params.body_pose[:, 36:42])
    np.testing.assert_array_equal(ref.refined_params.body_pose[:, 45:63], base_params.body_pose[:, 45:63])
