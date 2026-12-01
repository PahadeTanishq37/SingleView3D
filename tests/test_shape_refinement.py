"""Unit tests for Phase 6.3 Part A controlled SMPL-X shape optimization."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization import optimize_controlled_shape
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import SMPLXModel, create_neutral_parameters
from singleview3d.utils.config import (
    OptimizationConfig,
    OptimizationWeightsConfig,
    SMPLXConfig,
)


class _MockBetaSMPLX(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        verts = torch.tensor(
            [
                [-0.2, -0.5, 0.0],
                [0.2, -0.5, 0.0],
                [0.2, 0.5, 0.0],
                [-0.2, 0.5, 0.0],
            ],
            dtype=torch.float32,
        )
        self.faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
        self.register_buffer("base_verts", verts)
        self.register_buffer("base_joints", torch.zeros((127, 3), dtype=torch.float32))

    def forward(self, betas, global_orient, body_pose, transl, **kwargs):
        # Beta[0] shifts Z slightly to simulate chest/torso thickness adaptation.
        z_shift = 0.05 * betas[:, :1].unsqueeze(-1)
        verts = self.base_verts.unsqueeze(0) + transl.unsqueeze(1)
        verts = torch.cat((verts[:, :, :2], verts[:, :, 2:3] + z_shift), dim=-1)
        joints = self.base_joints.unsqueeze(0) + transl.unsqueeze(1)
        return SimpleNamespace(vertices=verts, joints=joints)


def test_controlled_shape_freezes_pose_and_updates_betas() -> None:
    """Only `betas` changes; pose, transl, orient, jaw, and expression stay frozen."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    human_mask[150:330, 380:470] = True
    depth_raw[150:330, 380:470] = 2050  # 2.05m

    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    pose_lms = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.5, 0.0, 424.0, 240.0, 424, 240, True, 1.0, 1.0)
        for i in range(33)
    ]

    model = SMPLXModel(SMPLXConfig(model_dir="models/smplx"), device="cpu")
    model._model = _MockBetaSMPLX()

    base_params = create_neutral_parameters()
    base_params.transl[0, 2] = 2.0
    base_params.body_pose[0, 10] = 0.12
    base_params.expression[0, 0] = 0.5

    opt_cfg = OptimizationConfig(weights=OptimizationWeightsConfig())
    res = optimize_controlled_shape(
        smplx_model=model,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_lms,
        base_params=base_params,
        opt_config=opt_cfg,
        iterations=10,
    )

    assert res.accepted is True
    np.testing.assert_array_equal(res.final_params.global_orient, base_params.global_orient)
    np.testing.assert_array_equal(res.final_params.transl, base_params.transl)
    np.testing.assert_array_equal(res.final_params.body_pose, base_params.body_pose)
    np.testing.assert_array_equal(res.final_params.jaw_pose, base_params.jaw_pose)
    np.testing.assert_array_equal(res.final_params.expression, base_params.expression)
    assert res.metrics["beta_l2_change"] > 0.0
