"""Unit tests for Phase 6 depth-guided SMPL-X optimization."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.optimization import (
    DepthGuidedOptimizer,
    build_clean_human_point_cloud,
    compute_depth_loss_and_stats,
    compute_landmark_2d_loss,
    compute_shape_prior_loss,
    compute_silhouette_iou,
    compute_silhouette_loss,
    compute_visible_vertex_mask,
    save_point_cloud_ply,
)
from singleview3d.pose import Landmark2D, RealSense3DLandmark
from singleview3d.reconstruction import SMPLXModel, create_neutral_parameters
from singleview3d.utils.config import OptimizationConfig, OptimizationWeightsConfig, SMPLXConfig


def _sample_opt_config() -> OptimizationConfig:
    return OptimizationConfig(
        stage1_iterations=4,
        stage2_iterations=4,
        stage3_iterations=3,
        stage1_lr=0.02,
        stage2_lr=0.01,
        stage3_lr=0.005,
        visibility_refresh_steps=2,
        occlusion_tolerance_m=0.05,
        max_depth_correspondence_m=0.5,
        landmark_depth_margin_m=0.4,
        mad_outlier_k=3.5,
        early_stop_patience=10,
        early_stop_min_delta=1e-5,
        weights=OptimizationWeightsConfig(),
    )


def _sample_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)


class _MockOptSMPLX(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Simple tetrahedron-like box in front of camera
        verts = torch.tensor(
            [
                [-0.2, -0.4, 0.0],
                [0.2, -0.4, 0.0],
                [0.2, 0.4, 0.0],
                [-0.2, 0.4, 0.0],
                [0.0, 0.0, 0.2],  # Rear vertex (occluded / rear-facing)
            ],
            dtype=torch.float32,
        )
        self.faces = np.array(
            [[0, 1, 2], [0, 2, 3], [0, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 0]],
            dtype=np.int64,
        )
        self.register_buffer("base_verts", verts)
        self.register_buffer("base_joints", torch.zeros((55, 3), dtype=torch.float32))

    def forward(self, betas, global_orient, body_pose, transl, **kwargs):
        scale = 1.0 + 0.05 * betas[:, :1].unsqueeze(-1)
        verts = self.base_verts.unsqueeze(0) * scale + transl.unsqueeze(1)
        joints = self.base_joints.unsqueeze(0) + transl.unsqueeze(1) + 0.01 * body_pose[:, :3].unsqueeze(1)
        return SimpleNamespace(vertices=verts, joints=joints)


def test_clean_point_cloud_rejects_zeros_and_background_outliers(tmp_path: Path) -> None:
    """Point cloud preserves uint16 scale, back-projects, and rejects background leakage."""
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)

    human_mask[200:280, 400:450] = True
    depth_raw[200:280, 400:450] = 2000  # 2.0m human
    depth_raw[200:210, 400:410] = 0     # Zero/invalid depth
    depth_raw[270:280, 440:450] = 8000  # 8.0m background leakage

    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, _sample_intrinsics(), "SN")
    lm3d = [
        RealSense3DLandmark(0, "nose", True, (0.0, -0.5, 2.0), 10, 2.0, 0.01, True, False, [])
    ]
    pc = build_clean_human_point_cloud(frame, human_mask, lm3d, _sample_opt_config())
    assert pc.stats["rejected_outliers"] == 100
    assert pc.points.shape[0] == pc.stats["kept_points"]
    assert np.all((pc.points[:, 2] >= 1.5) & (pc.points[:, 2] <= 2.5))

    ply_path = save_point_cloud_ply(pc, tmp_path / "pc.ply", tmp_path / "pc.json")
    assert ply_path.is_file() and (tmp_path / "pc.json").is_file()


def test_visibility_excludes_rear_facing_vertices() -> None:
    """Backface culling + Z-buffer excludes rear-facing/occluded vertices."""
    verts = np.array(
        [
            [-0.2, -0.2, 2.0],
            [0.2, -0.2, 2.0],
            [0.2, 0.2, 2.0],
            [-0.2, 0.2, 2.0],
            [0.0, 0.0, 2.4],  # Rear vertex behind front plane
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [[0, 2, 1], [0, 3, 2], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        dtype=np.int64,
    )
    vis, depth_buf, sil = compute_visible_vertex_mask(verts, faces, _sample_intrinsics())
    assert vis[4] == False  # noqa: E712 - rear vertex must be excluded
    assert np.any(sil)
    assert np.any(depth_buf > 0)


def test_losses_and_staged_optimization_converges_on_cpu() -> None:
    """Depth, landmark, silhouette, and shape losses drive convergence on CPU."""
    intr = _sample_intrinsics()
    obs_depth = torch.zeros((1, 1, 480, 848), dtype=torch.float32)
    obs_valid = torch.zeros((1, 1, 480, 848), dtype=torch.float32)
    obs_depth[0, 0, 140:340, 360:490] = 2.0
    obs_valid[0, 0, 140:340, 360:490] = 1.0

    verts = torch.tensor([[0.0, 0.0, 2.2]], dtype=torch.float32, requires_grad=True)
    vis_mask = torch.tensor([True])
    loss_d, stats = compute_depth_loss_and_stats(verts, vis_mask, obs_depth, obs_valid, intr)
    assert float(loss_d.item()) > 0.0
    assert np.isclose(stats["mae_m"], 0.2, atol=1e-4)

    dt = torch.zeros((1, 1, 480, 848), dtype=torch.float32)
    assert float(compute_silhouette_loss(verts, dt, intr).item()) == 0.0
    assert float(compute_shape_prior_loss(torch.ones((1, 10))).item()) == 1.0
    assert compute_silhouette_iou(np.ones((4, 4), bool), np.ones((4, 4), bool)) == 1.0

    # End-to-end staged optimizer test with mocked differentiable SMPL-X
    smplx_cfg = SMPLXConfig(model_dir="models/smplx", gender="neutral")
    model = SMPLXModel(smplx_cfg, device="cpu")
    model._model = _MockOptSMPLX()

    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    human_mask[150:330, 380:470] = True
    depth_raw[150:330, 380:470] = 2000  # True Z = 2.0m

    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    landmarks = [
        Landmark2D(i, f"lm_{i}", 0.5, 0.5, 0.0, 424.0, 240.0, 424, 240, True, 1.0, 1.0)
        for i in range(33)
    ]
    init_params = create_neutral_parameters()
    init_params.transl[0, 2] = 2.3  # Start 30 cm too far

    opt = DepthGuidedOptimizer(_sample_opt_config())
    res = opt.optimize(model, frame, human_mask, landmarks, init_params)
    assert res.metrics["mesh_valid"] is True
    assert len(res.loss_history) > 0
    assert abs(res.optimized_params.transl[0, 2] - 2.0) < abs(2.3 - 2.0)
