"""Differentiable CPU loss functions for depth-guided SMPL-X optimization."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import CameraIntrinsics


def compute_landmark_2d_loss(
    joints_3d: torch.Tensor,
    smplx_indices: torch.Tensor,
    target_uv: torch.Tensor,
    weights: torch.Tensor,
    intrinsics: CameraIntrinsics,
    huber_delta_px: float = 10.0,
) -> torch.Tensor:
    """Confidence-weighted Huber 2D reprojection loss on mapped SMPL-X joints."""
    selected = joints_3d[smplx_indices]
    z_safe = torch.clamp(selected[:, 2], min=0.2)
    u_proj = intrinsics.fx * (selected[:, 0] / z_safe) + intrinsics.cx
    v_proj = intrinsics.fy * (selected[:, 1] / z_safe) + intrinsics.cy
    proj_uv = torch.stack((u_proj, v_proj), dim=-1)

    per_joint_huber = F.smooth_l1_loss(
        proj_uv, target_uv, reduction="none", beta=huber_delta_px
    )
    return torch.mean(weights * per_joint_huber)


def compute_depth_loss_and_stats(
    vertices_3d: torch.Tensor,
    visible_mask: torch.Tensor,
    obs_depth_tensor: torch.Tensor,
    obs_valid_tensor: torch.Tensor,
    intrinsics: CameraIntrinsics,
    max_correspondence_m: float = 0.35,
    huber_beta_m: float = 0.05,
    vertex_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compare visible SMPL-X vertex depth against observed RealSense depth.

    Only visible, camera-facing vertices are evaluated; hidden rear vertices
    are excluded. Correspondences exceeding `max_correspondence_m` are rejected.
    """
    vis_verts = vertices_3d[visible_mask]
    if vis_verts.shape[0] == 0:
        zero = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
        return zero, {
            "mae_m": None,
            "median_ae_m": None,
            "rmse_m": None,
            "valid_correspondences": 0,
            "rejected_correspondences": 0,
        }

    z_pred = vis_verts[:, 2]
    z_safe = torch.clamp(z_pred, min=0.2)
    u_px = intrinsics.fx * (vis_verts[:, 0] / z_safe) + intrinsics.cx
    v_px = intrinsics.fy * (vis_verts[:, 1] / z_safe) + intrinsics.cy

    # Normalized grid coordinates in [-1, 1] for F.grid_sample.
    u_norm = (2.0 * u_px / max(intrinsics.width - 1, 1)) - 1.0
    v_norm = (2.0 * v_px / max(intrinsics.height - 1, 1)) - 1.0
    grid = torch.stack((u_norm, v_norm), dim=-1).view(1, 1, -1, 2)

    sampled_depth = F.grid_sample(
        obs_depth_tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ).view(-1)
    sampled_valid = F.grid_sample(
        obs_valid_tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ).view(-1)

    in_bounds = (u_norm >= -1.0) & (u_norm <= 1.0) & (v_norm >= -1.0) & (v_norm <= 1.0)
    has_obs = (sampled_valid > 0.9) & (sampled_depth > 0.1) & in_bounds
    diff = torch.abs(z_pred - sampled_depth)
    consistent = has_obs & (diff <= max_correspondence_m)

    valid_count = int(torch.count_nonzero(consistent).item())
    rejected_count = int(vis_verts.shape[0] - valid_count)

    if valid_count == 0:
        zero = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
        return zero, {
            "mae_m": None,
            "median_ae_m": None,
            "rmse_m": None,
            "valid_correspondences": 0,
            "rejected_correspondences": rejected_count,
        }

    z_p = z_pred[consistent]
    z_o = sampled_depth[consistent]
    if vertex_weights is not None:
        w_sel = vertex_weights[visible_mask][consistent]
        per_v_loss = F.smooth_l1_loss(z_p, z_o, reduction="none", beta=huber_beta_m)
        loss = torch.mean(w_sel * per_v_loss)
    else:
        loss = F.smooth_l1_loss(z_p, z_o, reduction="mean", beta=huber_beta_m)

    with torch.no_grad():
        abs_err = torch.abs(z_p - z_o)
        mae = float(torch.mean(abs_err).item())
        med_ae = float(torch.median(abs_err).item())
        rmse = float(torch.sqrt(torch.mean((z_p - z_o) ** 2)).item())

    return loss, {
        "mae_m": round(mae, 5),
        "median_ae_m": round(med_ae, 5),
        "rmse_m": round(rmse, 5),
        "valid_correspondences": valid_count,
        "rejected_correspondences": rejected_count,
    }


def compute_silhouette_loss(
    vertices_3d: torch.Tensor,
    dist_transform_tensor: torch.Tensor,
    intrinsics: CameraIntrinsics,
) -> torch.Tensor:
    """Penalize projected SMPL-X vertices that fall outside the human mask."""
    z_safe = torch.clamp(vertices_3d[:, 2], min=0.2)
    u_px = intrinsics.fx * (vertices_3d[:, 0] / z_safe) + intrinsics.cx
    v_px = intrinsics.fy * (vertices_3d[:, 1] / z_safe) + intrinsics.cy

    u_norm = (2.0 * u_px / max(intrinsics.width - 1, 1)) - 1.0
    v_norm = (2.0 * v_px / max(intrinsics.height - 1, 1)) - 1.0
    grid = torch.stack((u_norm, v_norm), dim=-1).view(1, 1, -1, 2)

    sampled_dt = F.grid_sample(
        dist_transform_tensor,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).view(-1)
    return torch.mean(sampled_dt**2)


def compute_silhouette_iou(
    pred_silhouette: np.ndarray,
    human_mask: np.ndarray,
) -> float:
    """Compute Intersection-over-Union between projected mesh and human mask."""
    inter = int(np.count_nonzero(pred_silhouette & human_mask))
    union = int(np.count_nonzero(pred_silhouette | human_mask))
    return round(inter / union, 4) if union > 0 else 0.0


def compute_pose_prior_loss(body_pose: torch.Tensor) -> torch.Tensor:
    """L2 regularization preventing implausible joint rotations."""
    return torch.mean(body_pose**2)


def compute_shape_prior_loss(betas: torch.Tensor) -> torch.Tensor:
    """L2 regularization keeping SMPL-X shape coefficients within plausible bounds."""
    return torch.mean(betas**2)


def compute_plausibility_loss(
    body_pose: torch.Tensor,
    init_body_pose: torch.Tensor,
    betas: torch.Tensor,
) -> torch.Tensor:
    """Anchor pose near 2D-fitted initialization and bound extreme beta magnitudes."""
    pose_drift = torch.mean((body_pose - init_body_pose) ** 2)
    extreme_betas = torch.mean(torch.relu(torch.abs(betas) - 2.5) ** 2)
    return pose_drift + extreme_betas
