"""Phase 6.3E Part B: Visibility-, normal-, and region-aware surface correspondence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import CameraIntrinsics
from singleview3d.optimization.region_aware_refinement import _build_pixel_region_map
from singleview3d.optimization.visibility import compute_vertex_normals
from singleview3d.reconstruction import MeshData


@dataclass(frozen=True)
class CorrespondenceDiagnostics:
    """Part A/B diagnostic summary for depth coverage, floor rejection, and correspondences."""

    total_clean_points: int
    floor_rejected_points: int
    kept_body_points: int
    regional_audit: dict[str, dict[str, Any]]
    floor_y_threshold_m: float


def filter_floor_and_background_points(
    valid_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    base_mesh: MeshData,
    intrinsics: CameraIntrinsics,
    floor_margin_m: float = 0.02,
) -> tuple[np.ndarray, int, float]:
    """Reject floor-plane pixels below/around the feet that share body Z-depth."""
    y_foot_max = float(np.max(base_mesh.vertices[:, 1]))
    floor_y_thresh = y_foot_max + floor_margin_m

    v_idx, u_idx = np.nonzero(valid_mask & (clean_depth_map > 0.1))
    filtered_mask = np.zeros_like(valid_mask, dtype=bool)
    if v_idx.size == 0:
        return filtered_mask, 0, floor_y_thresh

    z = clean_depth_map[v_idx, u_idx]
    y_cam = (v_idx.astype(np.float32) - intrinsics.cy) * z / intrinsics.fy
    x_cam = (u_idx.astype(np.float32) - intrinsics.cx) * z / intrinsics.fx

    # Also reject points laterally far from any mesh vertex (> 0.28 m in XY)
    x_min = float(np.min(base_mesh.vertices[:, 0])) - 0.25
    x_max = float(np.max(base_mesh.vertices[:, 0])) + 0.25

    keep = (y_cam <= floor_y_thresh) & (x_cam >= x_min) & (x_cam <= x_max)
    filtered_mask[v_idx[keep], u_idx[keep]] = True
    rejected = int(v_idx.size - np.count_nonzero(keep))
    return filtered_mask, rejected, floor_y_thresh


def compute_depth_confidence_map(
    clean_depth_map: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Compute per-pixel depth confidence in [0.1, 1.0] from local depth smoothness."""
    h, w = clean_depth_map.shape
    conf = np.zeros((h, w), dtype=np.float32)
    if not np.any(valid_mask):
        return conf

    gx = cv2.Sobel(clean_depth_map, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clean_depth_map, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    # Steep depth jumps (> 8 cm over 3x3) indicate silhouette edges / noisy boundaries
    raw_conf = np.exp(-grad_mag / 0.04)
    conf[valid_mask] = np.clip(raw_conf[valid_mask], 0.15, 1.0)
    return conf


def compute_reliable_correspondence_loss(
    vertices_3d: torch.Tensor,
    faces_np: np.ndarray,
    visible_mask: torch.Tensor,
    obs_depth_tensor: torch.Tensor,
    obs_valid_tensor: torch.Tensor,
    obs_conf_tensor: torch.Tensor,
    vertex_region_ids: torch.Tensor,
    pixel_region_id_tensor: torch.Tensor,
    vertex_depth_weights: torch.Tensor,
    vertex_max_corr_m: torch.Tensor,
    intrinsics: CameraIntrinsics,
    huber_beta_m: float = 0.025,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Visibility-, normal-, region-, and confidence-aware depth correspondence loss."""
    vis_verts = vertices_3d[visible_mask]
    if vis_verts.shape[0] == 0:
        zero = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
        return zero, {"mae_m": None, "valid_correspondences": 0, "rejected_correspondences": 0}

    with torch.no_grad():
        normals_np = compute_vertex_normals(
            vertices_3d.detach().cpu().numpy(), faces_np
        )
        normals_t = torch.from_numpy(normals_np).to(vertices_3d.device)
        vis_normals = normals_t[visible_mask]
        view_dirs = -F.normalize(vis_verts.detach(), dim=1)
        normal_compat = torch.clamp(torch.sum(vis_normals * view_dirs, dim=1), min=0.0, max=1.0)

    z_pred = vis_verts[:, 2]
    z_safe = torch.clamp(z_pred, min=0.2)
    u_px = intrinsics.fx * (vis_verts[:, 0] / z_safe) + intrinsics.cx
    v_px = intrinsics.fy * (vis_verts[:, 1] / z_safe) + intrinsics.cy

    u_norm = (2.0 * u_px / max(intrinsics.width - 1, 1)) - 1.0
    v_norm = (2.0 * v_px / max(intrinsics.height - 1, 1)) - 1.0
    grid = torch.stack((u_norm, v_norm), dim=-1).view(1, 1, -1, 2)

    sampled_depth = F.grid_sample(
        obs_depth_tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ).view(-1)
    sampled_valid = F.grid_sample(
        obs_valid_tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ).view(-1)
    sampled_conf = F.grid_sample(
        obs_conf_tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ).view(-1)
    sampled_pix_reg = F.grid_sample(
        pixel_region_id_tensor, grid, mode="nearest", padding_mode="zeros", align_corners=True
    ).view(-1)

    in_bounds = (u_norm >= -1.0) & (u_norm <= 1.0) & (v_norm >= -1.0) & (v_norm <= 1.0)
    has_obs = (sampled_valid > 0.9) & (sampled_depth > 0.1) & in_bounds

    # Reject cross-part correspondences (e.g., left thigh/leg vs right thigh/leg)
    v_reg = vertex_region_ids[visible_mask]
    # Allow adjacent regions except left/right limb cross-matches:
    # left_thigh(9) != right_thigh(10), left_arm(5) != right_arm(6)
    cross_limb = (
        ((v_reg == 9) & (sampled_pix_reg == 10))
        | ((v_reg == 10) & (sampled_pix_reg == 9))
        | ((v_reg == 5) & (sampled_pix_reg == 6))
        | ((v_reg == 6) & (sampled_pix_reg == 5))
    )

    max_corr = vertex_max_corr_m[visible_mask]
    diff = torch.abs(z_pred - sampled_depth)
    consistent = has_obs & (~cross_limb) & (normal_compat > 0.12) & (diff <= max_corr)

    valid_count = int(torch.count_nonzero(consistent).item())
    rejected_count = int(vis_verts.shape[0] - valid_count)
    if valid_count == 0:
        zero = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
        return zero, {
            "mae_m": None,
            "valid_correspondences": 0,
            "rejected_correspondences": rejected_count,
        }

    z_p = z_pred[consistent]
    z_o = sampled_depth[consistent]
    w_comb = (
        vertex_depth_weights[visible_mask][consistent]
        * sampled_conf[consistent]
        * torch.clamp(normal_compat[consistent], min=0.25)
    )
    per_v = F.smooth_l1_loss(z_p, z_o, reduction="none", beta=huber_beta_m)
    loss = torch.mean(w_comb * per_v)

    with torch.no_grad():
        mae = float(torch.mean(torch.abs(z_p - z_o)).item())

    return loss, {
        "mae_m": round(mae, 5),
        "valid_correspondences": valid_count,
        "rejected_correspondences": rejected_count,
    }


def compute_region_point_to_mesh_attraction(
    vertices_3d: torch.Tensor,
    visible_mask: torch.Tensor,
    vertex_region_ids: torch.Tensor,
    pc_points_t: torch.Tensor,
    pc_region_ids_t: torch.Tensor,
    region_weights_t: torch.Tensor,
) -> torch.Tensor:
    """Gentle same-region 3D point-cloud-to-mesh attraction to preserve clothing silhouettes."""
    if pc_points_t.shape[0] == 0 or not torch.any(visible_mask):
        return torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)

    vis_idx = torch.nonzero(visible_mask, as_tuple=False).view(-1)
    vis_v = vertices_3d[vis_idx]
    vis_reg = vertex_region_ids[vis_idx]

    total = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
    active_regions = 0
    for r_id in range(13):
        p_sel = pc_points_t[pc_region_ids_t == r_id]
        v_sel = vis_v[vis_reg == r_id]
        if p_sel.shape[0] < 4 or v_sel.shape[0] < 4:
            continue
        # Subsample up to 120 points per region for fast CPU Chamfer attraction
        if p_sel.shape[0] > 120:
            step = max(1, p_sel.shape[0] // 120)
            p_sel = p_sel[::step][:120]
        dmat = torch.cdist(p_sel, v_sel)  # (P, V_r)
        min_d, _ = torch.min(dmat, dim=1)
        # Robust clamp at 0.22 m so outliers never pull
        valid_d = min_d[min_d <= 0.22]
        if valid_d.numel() > 0:
            total = total + region_weights_t[r_id] * torch.mean(valid_d**2)
            active_regions += 1

    return total / max(active_regions, 1)


def build_correspondence_diagnostics(
    base_mesh: MeshData,
    refined_mesh: MeshData,
    clean_depth_map: np.ndarray,
    raw_valid_mask: np.ndarray,
    body_valid_mask: np.ndarray,
    heldout_mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    pred_depth: np.ndarray,
    floor_rejected: int,
    floor_y_thresh: float,
) -> CorrespondenceDiagnostics:
    """Compute Part A/B regional depth coverage, confidence, and residual diagnostics."""
    conf_map = compute_depth_confidence_map(clean_depth_map, body_valid_mask)
    pix_all = _build_pixel_region_map(base_mesh, raw_valid_mask, clean_depth_map, intrinsics)
    pix_held = _build_pixel_region_map(base_mesh, heldout_mask, clean_depth_map, intrinsics)

    regional_audit: dict[str, dict[str, Any]] = {}
    for r_name in pix_all:
        m_all = pix_all[r_name]
        m_h = pix_held[r_name]
        n_all = int(np.count_nonzero(m_all))
        n_h = int(np.count_nonzero(m_h))
        both = m_h & (pred_depth > 0.1)
        n_cov = int(np.count_nonzero(both))
        cov_pct = round(100.0 * n_cov / max(n_h, 1), 1)
        mean_conf = round(float(np.mean(conf_map[m_all & body_valid_mask])), 3) if np.any(m_all & body_valid_mask) else 0.0
        if n_cov > 0:
            diff = pred_depth[both] - clean_depth_map[both]
            med_signed = round(float(np.median(diff)), 5)
            mae = round(float(np.mean(np.abs(diff))), 5)
        else:
            med_signed = None
            mae = None
        regional_audit[r_name] = {
            "total_valid_pixels": n_all,
            "heldout_pixels": n_h,
            "matched_heldout_pixels": n_cov,
            "coverage_pct": cov_pct,
            "mean_depth_confidence": mean_conf,
            "heldout_signed_median_m": med_signed,
            "heldout_mae_m": mae,
        }

    return CorrespondenceDiagnostics(
        total_clean_points=int(np.count_nonzero(raw_valid_mask)),
        floor_rejected_points=floor_rejected,
        kept_body_points=int(np.count_nonzero(body_valid_mask)),
        regional_audit=regional_audit,
        floor_y_threshold_m=round(floor_y_thresh, 4),
    )
