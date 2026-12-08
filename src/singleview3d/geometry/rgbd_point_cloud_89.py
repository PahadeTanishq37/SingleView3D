"""Phase 8.9: Direct RGB-D human point-cloud extraction, conservative filtering & diagnostics."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open3d as o3d

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.depth_alignment import build_clean_human_point_cloud
from singleview3d.pose import RealSense3DLandmark
from singleview3d.utils.config import OptimizationConfig


@dataclass(frozen=True)
class PointCloudPipelineConfig89:
    """Configurable parameters for RGB-D foreground extraction and conservative filtering."""

    seg_prob_threshold: float = 0.42
    uncertain_prob_low: float = 0.25
    uncertain_depth_band_m: float = 0.14
    enable_spatial_filter: bool = True
    spatial_sigma_color_m: float = 0.025
    edge_discontinuity_thresh_m: float = 0.14
    sor_neighbors: int = 16
    sor_std_ratio: float = 2.8
    enable_radius_filter: bool = True
    radius_m: float = 0.04
    radius_min_neighbors: int = 3
    voxel_size_m: float | None = None
    enable_ground_plane_removal: bool = False
    ground_band_fraction: float = 0.14
    ground_plane_distance_thresh_m: float = 0.024
    ground_min_normal_y: float = 0.85
    ground_min_inliers: int = 120
    ground_protect_foot_height_m: float = 0.025


@dataclass(frozen=True)
class RGBDPointCloudResult89:
    """Measured raw and filtered RGB-D human point clouds with stage diagnostics."""

    raw_points: np.ndarray
    raw_colors: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    normals: np.ndarray
    foreground_mask: np.ndarray
    uncertain_boundary_mask: np.ndarray
    diagnostics: dict[str, Any]


def build_conservative_foreground_mask(
    frame: RGBDFrame,
    prob_map: np.ndarray | None,
    fallback_mask: np.ndarray,
    cfg: PointCloudPipelineConfig89,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine high-confidence foreground with depth-consistent uncertain boundary pixels."""
    if prob_map is None or prob_map.shape != frame.depth_raw.shape:
        return fallback_mask.copy(), np.zeros_like(fallback_mask, dtype=bool)

    high_fg = prob_map >= cfg.seg_prob_threshold
    uncertain = (prob_map >= cfg.uncertain_prob_low) & (~high_fg)
    # Keep uncertain boundary pixels only if adjacent to high_fg and depth-consistent
    near_fg = cv2.dilate(high_fg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    depth_m = frame.depth_raw.astype(np.float32) * np.float32(frame.depth_scale)
    valid_d = (frame.depth_raw > 0) & np.isfinite(depth_m)

    ref_z = None
    if realsense_3d_landmarks:
        zs = [lm.xyz_m[2] for lm in realsense_3d_landmarks if lm.valid and lm.xyz_m is not None]
        if zs:
            ref_z = float(np.median(zs))
    if ref_z is None and np.any(high_fg & valid_d):
        ref_z = float(np.median(depth_m[high_fg & valid_d]))

    if ref_z is not None:
        uncertain_kept = uncertain & near_fg & valid_d & (np.abs(depth_m - ref_z) <= cfg.uncertain_depth_band_m)
    else:
        uncertain_kept = np.zeros_like(high_fg, dtype=bool)

    fg_mask = high_fg | uncertain_kept | fallback_mask
    # Keep largest connected component to reject isolated wall/furniture blobs
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask.astype(np.uint8), connectivity=8)
    if num_lbl > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        main_lbl = int(np.argmax(areas)) + 1
        fg_mask = labels == main_lbl

    return fg_mask, uncertain_kept


def remove_ground_plane_points(
    pts: np.ndarray,
    cols: np.ndarray,
    cfg: PointCloudPipelineConfig89,
    probs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Optionally detect and remove horizontal floor-plane points while protecting feet."""
    info: dict[str, Any] = {
        "enabled": bool(cfg.enable_ground_plane_removal),
        "applied": False,
        "reason": "disabled",
        "removed_points": 0,
        "protected_foot_points": 0,
        "plane_model": None,
        "normal_y": None,
    }
    if not cfg.enable_ground_plane_removal:
        return pts, cols, info
    n_pts = int(pts.shape[0])
    if n_pts < cfg.ground_min_inliers:
        info["reason"] = "insufficient_points"
        return pts, cols, info

    y_min = float(np.min(pts[:, 1]))
    y_max = float(np.max(pts[:, 1]))
    height = y_max - y_min
    if height < 0.35:
        info["reason"] = "extent_too_small"
        return pts, cols, info

    band_y_thresh = y_max - float(cfg.ground_band_fraction) * height
    band_mask = pts[:, 1] >= band_y_thresh
    band_pts = pts[band_mask]
    if band_pts.shape[0] < cfg.ground_min_inliers:
        info["reason"] = "insufficient_band_points"
        return pts, cols, info

    band_pcd = o3d.geometry.PointCloud()
    band_pcd.points = o3d.utility.Vector3dVector(band_pts.astype(np.float64))
    plane_model, inliers = band_pcd.segment_plane(
        distance_threshold=float(cfg.ground_plane_distance_thresh_m),
        ransac_n=3,
        num_iterations=250,
    )
    a, b, c, d = [float(v) for v in plane_model]
    norm = float(np.sqrt(a * a + b * b + c * c))
    if norm < 1e-8:
        info["reason"] = "degenerate_plane"
        return pts, cols, info
    a, b, c, d = a / norm, b / norm, c / norm, d / norm
    if b < 0.0:
        a, b, c, d = -a, -b, -c, -d

    if abs(b) < cfg.ground_min_normal_y or len(inliers) < cfg.ground_min_inliers:
        info["reason"] = "no_horizontal_ground_plane"
        info["normal_y"] = round(b, 4)
        return pts, cols, info

    # Signed distance in camera coords (+Y down, so above-floor points have signed_dist < 0)
    signed_dist = pts[:, 0] * a + pts[:, 1] * b + pts[:, 2] * c + d
    in_bottom_region = pts[:, 1] >= (y_max - min(0.18, cfg.ground_band_fraction + 0.04) * height)
    on_or_below_plane = (
        in_bottom_region
        & (signed_dist >= -float(cfg.ground_plane_distance_thresh_m))
        & (signed_dist <= float(cfg.ground_plane_distance_thresh_m) * 2.0)
    )
    protected = in_bottom_region & (signed_dist < -float(cfg.ground_protect_foot_height_m))
    if probs is not None and probs.shape[0] == n_pts:
        protected = protected | (in_bottom_region & (signed_dist < -0.012) & (probs >= 0.75))

    remove_mask = on_or_below_plane & (~protected)
    keep_mask = ~remove_mask
    info.update(
        {
            "applied": True,
            "reason": "horizontal_ground_plane_removed",
            "removed_points": int(np.count_nonzero(remove_mask)),
            "protected_foot_points": int(np.count_nonzero(protected)),
            "plane_model": [round(a, 5), round(b, 5), round(c, 5), round(d, 5)],
            "normal_y": round(b, 4),
        }
    )
    return pts[keep_mask], cols[keep_mask], info


def _compute_region_stats_891(
    raw_fg_pts: np.ndarray,
    final_pts: np.ndarray,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None,
) -> dict[str, Any]:
    """Compute head, hand, and foot region statistics from measured camera-space points."""
    if final_pts.shape[0] == 0:
        empty_head = {
            "valid_depth_pixels": 0, "retained_points": 0, "rejected_pct": 0.0,
            "median_depth_m": None, "depth_std_m": None, "point_density_per_cm2": None,
        }
        return {
            "head": empty_head,
            "hands": {"left_points": 0, "right_points": 0, "total_points": 0},
            "feet": {"left_points": 0, "right_points": 0, "total_points": 0},
        }

    lm_map: dict[int, np.ndarray] = {}
    if realsense_3d_landmarks:
        for lm in realsense_3d_landmarks:
            if lm.valid and lm.xyz_m is not None:
                lm_map[int(lm.index)] = np.asarray(lm.xyz_m, dtype=np.float32)

    y_min = float(np.min(final_pts[:, 1]))
    y_max = float(np.max(final_pts[:, 1]))
    height = max(y_max - y_min, 1e-3)

    # Head region
    head_lms = [lm_map[i] for i in range(0, 11) if i in lm_map]
    if head_lms:
        head_c = np.mean(head_lms, axis=0)
        head_raw_m = np.linalg.norm(raw_fg_pts - head_c, axis=1) <= 0.18
        head_fin_m = np.linalg.norm(final_pts - head_c, axis=1) <= 0.18
    else:
        head_raw_m = raw_fg_pts[:, 1] <= (y_min + 0.15 * height)
        head_fin_m = final_pts[:, 1] <= (y_min + 0.15 * height)

    n_head_raw = int(np.count_nonzero(head_raw_m))
    head_pts = final_pts[head_fin_m]
    n_head_fin = int(head_pts.shape[0])
    head_rej_pct = round(100.0 * max(0, n_head_raw - n_head_fin) / max(n_head_raw, 1), 2)
    if n_head_fin > 0:
        dx = max(float(np.max(head_pts[:, 0]) - np.min(head_pts[:, 0])), 0.05)
        dy = max(float(np.max(head_pts[:, 1]) - np.min(head_pts[:, 1])), 0.05)
        area_cm2 = max(dx * dy * 10000.0 * 0.65, 1.0)
        head_density = round(n_head_fin / area_cm2, 3)
        head_med_z = round(float(np.median(head_pts[:, 2])), 4)
        head_std_z = round(float(np.std(head_pts[:, 2])), 4)
    else:
        head_density, head_med_z, head_std_z = None, None, None

    # Hand regions
    l_hand_lms = [lm_map[i] for i in (15, 17, 19, 21) if i in lm_map]
    r_hand_lms = [lm_map[i] for i in (16, 18, 20, 22) if i in lm_map]
    n_lh = int(np.count_nonzero(np.linalg.norm(final_pts - np.mean(l_hand_lms, axis=0), axis=1) <= 0.14)) if l_hand_lms else 0
    n_rh = int(np.count_nonzero(np.linalg.norm(final_pts - np.mean(r_hand_lms, axis=0), axis=1) <= 0.14)) if r_hand_lms else 0

    # Foot regions
    l_foot_lms = [lm_map[i] for i in (27, 29, 31) if i in lm_map]
    r_foot_lms = [lm_map[i] for i in (28, 30, 32) if i in lm_map]
    if l_foot_lms or r_foot_lms:
        n_lf = int(np.count_nonzero(np.linalg.norm(final_pts - np.mean(l_foot_lms, axis=0), axis=1) <= 0.18)) if l_foot_lms else 0
        n_rf = int(np.count_nonzero(np.linalg.norm(final_pts - np.mean(r_foot_lms, axis=0), axis=1) <= 0.18)) if r_foot_lms else 0
    else:
        foot_m = final_pts[:, 1] >= (y_max - 0.10 * height)
        x_mid = float(np.median(final_pts[:, 0]))
        n_lf = int(np.count_nonzero(foot_m & (final_pts[:, 0] >= x_mid)))
        n_rf = int(np.count_nonzero(foot_m & (final_pts[:, 0] < x_mid)))

    return {
        "head": {
            "valid_depth_pixels": n_head_raw,
            "retained_points": n_head_fin,
            "rejected_pct": head_rej_pct,
            "median_depth_m": head_med_z,
            "depth_std_m": head_std_z,
            "point_density_per_cm2": head_density,
        },
        "hands": {"left_points": n_lh, "right_points": n_rh, "total_points": n_lh + n_rh},
        "feet": {"left_points": n_lf, "right_points": n_rf, "total_points": n_lf + n_rf},
    }


def extract_rgbd_human_point_cloud_89(
    frame: RGBDFrame,
    human_mask: np.ndarray,
    prob_map: np.ndarray | None,
    opt_config: OptimizationConfig,
    pc_config: PointCloudPipelineConfig89 | None = None,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
) -> RGBDPointCloudResult89:
    """Extract dense, clean, naturally colored RGB-D human point cloud from camera measurements."""
    tracemalloc.start()
    t_total0 = time.perf_counter()
    cfg = pc_config or PointCloudPipelineConfig89()

    t_seg0 = time.perf_counter()
    raw_valid_mask = (frame.depth_raw > 0) & np.isfinite(frame.depth_meters)
    n_raw_valid = int(np.count_nonzero(raw_valid_mask))

    fg_mask, uncertain_mask = build_conservative_foreground_mask(
        frame, prob_map, human_mask, cfg, realsense_3d_landmarks
    )
    t_seg_ms = round((time.perf_counter() - t_seg0) * 1000.0, 2)

    t_deproj0 = time.perf_counter()
    pc_base = build_clean_human_point_cloud(
        frame=frame,
        human_mask=fg_mask,
        realsense_3d_landmarks=realsense_3d_landmarks,
        config=opt_config,
    )
    raw_pts = pc_base.points
    raw_cols = pc_base.colors
    n_fg = int(np.count_nonzero(fg_mask & raw_valid_mask))
    n_raw_fg = int(raw_pts.shape[0])
    t_deproj_ms = round((time.perf_counter() - t_deproj0) * 1000.0, 2)

    if n_raw_fg == 0:
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return RGBDPointCloudResult89(
            raw_points=raw_pts,
            raw_colors=raw_cols,
            points=raw_pts,
            colors=raw_cols,
            normals=np.empty((0, 3), dtype=np.float32),
            foreground_mask=fg_mask,
            uncertain_boundary_mask=uncertain_mask,
            diagnostics={
                "rgb_resolution": [int(frame.color.shape[1]), int(frame.color.shape[0])],
                "depth_resolution": [int(frame.depth_raw.shape[1]), int(frame.depth_raw.shape[0])],
                "depth_scale": float(frame.depth_scale),
                "raw_valid_depth_points": n_raw_valid,
                "foreground_mask_total_pixels": int(np.count_nonzero(fg_mask)),
                "foreground_points": 0,
                "raw_fg_points": 0,
                "filtered_points": 0,
                "final_points": 0,
                "retained_fg_pct": 0.0,
                "foreground_depth_retention_pct": 0.0,
                "foreground_depth_coverage_pct": 0.0,
                "rejected_points": 0,
                "timing_ms": {"segmentation": t_seg_ms, "deprojection": t_deproj_ms, "filtering": 0.0, "total": round((time.perf_counter() - t_total0) * 1000.0, 2)},
                "peak_memory_mb": round(peak_mem / (1024.0 * 1024.0), 2),
            },
        )

    t_filt0 = time.perf_counter()
    depth_m = pc_base.clean_depth_map.copy()
    valid_m = pc_base.valid_mask.copy()

    # 1. Edge-preserving bilateral depth smoothing (only across <= spatial_sigma_color_m steps)
    if cfg.enable_spatial_filter:
        d_filt = cv2.bilateralFilter(depth_m, d=5, sigmaColor=cfg.spatial_sigma_color_m, sigmaSpace=2.5)
        # Never smooth across foreground/background invalid boundaries
        safe_smooth = valid_m & (np.abs(d_filt - depth_m) <= cfg.spatial_sigma_color_m)
        depth_m = np.where(safe_smooth, d_filt, depth_m)

    # 2. Conservative depth-discontinuity check using 3x3 median residual
    med3 = cv2.medianBlur(depth_m, 3)
    disc_ok = valid_m & ((np.abs(depth_m - med3) <= cfg.edge_discontinuity_thresh_m) | (med3 <= 0.1))

    v_idx, u_idx = np.nonzero(disc_ok)
    n_before_disc = int(np.count_nonzero(valid_m))
    n_after_disc = int(v_idx.shape[0])
    removed_disc = max(0, n_before_disc - n_after_disc)

    intr = frame.intrinsics
    z = depth_m[v_idx, u_idx].astype(np.float32)
    x = (u_idx.astype(np.float32) - np.float32(intr.cx)) * z / np.float32(intr.fx)
    y = (v_idx.astype(np.float32) - np.float32(intr.cy)) * z / np.float32(intr.fy)
    pts_work = np.stack((x, y, z), axis=-1).astype(np.float32)
    cols_work = frame.color[v_idx, u_idx].astype(np.uint8)
    probs_work = prob_map[v_idx, u_idx].astype(np.float32) if prob_map is not None and prob_map.shape == frame.depth_raw.shape else None

    # 2b. Optional horizontal ground-plane removal (protects feet above the floor)
    pts_work, cols_work, ground_info = remove_ground_plane_points(pts_work, cols_work, cfg, probs=probs_work)
    removed_ground = int(ground_info["removed_points"])

    # 3. Open3D Statistical + Conservative Radius Outlier Removal
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_work.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(cols_work.astype(np.float64) / 255.0)
    n_before_sor = len(pcd.points)
    if pts_work.shape[0] > cfg.sor_neighbors:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=cfg.sor_neighbors, std_ratio=cfg.sor_std_ratio)
    removed_sor = max(0, n_before_sor - len(pcd.points))

    n_before_rad = len(pcd.points)
    if cfg.enable_radius_filter and len(pcd.points) > cfg.radius_min_neighbors:
        pcd, _ = pcd.remove_radius_outlier(nb_points=cfg.radius_min_neighbors, radius=cfg.radius_m)
    removed_radius = max(0, n_before_rad - len(pcd.points))

    n_before_vox = len(pcd.points)
    if cfg.voxel_size_m is not None and cfg.voxel_size_m > 0.0:
        pcd = pcd.voxel_down_sample(voxel_size=cfg.voxel_size_m)
    removed_voxel = max(0, n_before_vox - len(pcd.points))

    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=20))
    pts_out = np.asarray(pcd.points, dtype=np.float32)
    cols_out = np.clip(np.rint(np.asarray(pcd.colors) * 255.0), 0, 255).astype(np.uint8)
    norms_out = np.asarray(pcd.normals, dtype=np.float32)
    t_filt_ms = round((time.perf_counter() - t_filt0) * 1000.0, 2)

    n_final = int(pts_out.shape[0])
    retained_pct = round(100.0 * n_final / max(n_fg, 1), 2)
    fg_depth_retention_pct = round(100.0 * n_final / max(n_raw_fg, 1), 2)
    fg_depth_coverage_pct = retained_pct
    bbox_min = np.min(pts_out, axis=0) if n_final > 0 else np.zeros(3)
    bbox_max = np.max(pts_out, axis=0) if n_final > 0 else np.zeros(3)
    bbox_dims = [round(float(v), 4) for v in (bbox_max - bbox_min)]

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    region_stats = _compute_region_stats_891(raw_pts, pts_out, realsense_3d_landmarks)

    diagnostics = {
        "rgb_resolution": [int(frame.color.shape[1]), int(frame.color.shape[0])],
        "depth_resolution": [int(frame.depth_raw.shape[1]), int(frame.depth_raw.shape[0])],
        "intrinsics": {
            "fx": round(float(intr.fx), 3), "fy": round(float(intr.fy), 3),
            "cx": round(float(intr.cx), 3), "cy": round(float(intr.cy), 3),
        },
        "depth_scale": float(frame.depth_scale),
        "config": asdict(cfg),
        "raw_valid_depth_points": n_raw_valid,
        "foreground_mask_total_pixels": int(np.count_nonzero(fg_mask)),
        "foreground_points": n_fg,
        "raw_fg_points": n_raw_fg,
        "filtered_points": n_final,
        "final_points": n_final,
        "retained_fg_pct": retained_pct,
        "foreground_depth_retention_pct": fg_depth_retention_pct,
        "foreground_depth_coverage_pct": fg_depth_coverage_pct,
        "rejected_points": max(0, n_fg - n_final),
        "stage_removals": {
            "depth_discontinuity": removed_disc,
            "ground_plane": removed_ground,
            "statistical_outlier": removed_sor,
            "radius_outlier": removed_radius,
            "voxel_downsample": removed_voxel,
        },
        "ground_plane_removal": ground_info,
        "region_stats": region_stats,
        "depth_stats_m": {
            "min": round(float(np.min(pts_out[:, 2])), 4) if n_final > 0 else None,
            "max": round(float(np.max(pts_out[:, 2])), 4) if n_final > 0 else None,
            "median": round(float(np.median(pts_out[:, 2])), 4) if n_final > 0 else None,
        },
        "bbox_dimensions_m": bbox_dims,
        "timing_ms": {
            "segmentation": t_seg_ms,
            "deprojection": t_deproj_ms,
            "filtering": t_filt_ms,
            "total": round((time.perf_counter() - t_total0) * 1000.0, 2),
        },
        "peak_memory_mb": round(peak_mem / (1024.0 * 1024.0), 2),
    }
    return RGBDPointCloudResult89(
        raw_points=raw_pts,
        raw_colors=raw_cols,
        points=pts_out,
        colors=cols_out,
        normals=norms_out,
        foreground_mask=fg_mask,
        uncertain_boundary_mask=uncertain_mask,
        diagnostics=diagnostics,
    )


def export_rgbd_point_cloud_ply(
    points: np.ndarray,
    colors: np.ndarray,
    out_path: Path,
    normals: np.ndarray | None = None,
) -> Path:
    """Export RGB-D point cloud with XYZ and RGB colors (never converting to mesh)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    if normals is not None and normals.shape == points.shape:
        pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    o3d.io.write_point_cloud(str(out_path), pcd)
    return out_path
