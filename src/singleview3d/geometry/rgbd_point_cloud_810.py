"""Phase 8.10: Confidence-aware RGB-D point cloud boundary, region-specific filtering & ablation."""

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
from singleview3d.geometry.rgbd_point_cloud_89 import (
    PointCloudPipelineConfig89,
    RGBDPointCloudResult89,
    export_rgbd_point_cloud_ply,
    extract_rgbd_human_point_cloud_89,
    remove_ground_plane_points,
)
from singleview3d.optimization.depth_alignment import build_clean_human_point_cloud
from singleview3d.pose import RealSense3DLandmark
from singleview3d.utils.config import OptimizationConfig


@dataclass(frozen=True)
class PointCloudConfig810:
    """Configuration for Phase 8.10 confidence-aware boundary and region-specific filtering."""

    variant_name: str = "E_region_specific"
    use_improved_boundary: bool = True
    use_improved_depth_filter: bool = True
    use_region_specific_filter: bool = True
    seg_high_threshold: float = 0.45
    seg_uncertain_low: float = 0.25
    uncertain_depth_band_m: float = 0.12
    halo_luma_thresh: float = 175.0
    halo_depth_step_m: float = 0.045
    torso_sigma_color_m: float = 0.020
    head_sigma_color_m: float = 0.012
    torso_discontinuity_m: float = 0.09
    detail_discontinuity_m: float = 0.14
    sor_neighbors: int = 16
    torso_sor_std_ratio: float = 2.6
    detail_sor_std_ratio: float = 3.5
    radius_m: float = 0.04
    radius_min_neighbors: int = 2
    enable_ground_plane_removal: bool = True
    ground_band_fraction: float = 0.14
    ground_plane_distance_thresh_m: float = 0.024
    ground_min_normal_y: float = 0.85
    ground_min_inliers: int = 120
    ground_protect_foot_height_m: float = 0.025


@dataclass(frozen=True)
class BoundaryMasks810:
    """Diagnostic masks for Phase 8.10 boundary audit."""

    original_human_mask: np.ndarray
    completed_mask: np.ndarray
    high_confidence_mask: np.ndarray
    uncertain_boundary_mask: np.ndarray
    final_selected_mask: np.ndarray


def build_confidence_aware_boundary_masks_810(
    frame: RGBDFrame,
    prob_map: np.ndarray | None,
    original_human_mask: np.ndarray,
    completed_mask: np.ndarray,
    opt_config: OptimizationConfig,
    cfg: PointCloudConfig810,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
) -> BoundaryMasks810:
    """Select foreground pixels using depth-gated confidence and RGB/depth halo rejection."""
    valid_d = (frame.depth_raw > 0) & np.isfinite(frame.depth_meters)
    depth_m = frame.depth_meters

    # Determine adaptive plausible body-depth bounds from 3D landmarks (no fixed depth threshold)
    ref_zs = [
        float(lm.xyz_m[2])
        for lm in (realsense_3d_landmarks or [])
        if lm.valid and lm.xyz_m is not None and lm.xyz_m[2] > 0
    ]
    if ref_zs:
        z_low = max(0.1, min(ref_zs) - opt_config.landmark_depth_margin_m)
        z_high = max(ref_zs) + opt_config.landmark_depth_margin_m
        depth_plausible = valid_d & (depth_m >= z_low) & (depth_m <= z_high)
    else:
        depth_plausible = valid_d

    if prob_map is None or prob_map.shape != frame.depth_raw.shape:
        final_m = (completed_mask | original_human_mask) & depth_plausible
        return BoundaryMasks810(
            original_human_mask=original_human_mask.copy(),
            completed_mask=completed_mask.copy(),
            high_confidence_mask=final_m.copy(),
            uncertain_boundary_mask=np.zeros_like(final_m, dtype=bool),
            final_selected_mask=final_m,
        )

    high_fg = (prob_map >= cfg.seg_high_threshold) & depth_plausible
    # Keep completed-mask pixels when depth-plausible (recovers dark-clothing shins while rejecting 6.5m background)
    comp_plausible = completed_mask & depth_plausible
    core_fg = high_fg | comp_plausible

    # Uncertain boundary candidates around core_fg
    near_core = cv2.dilate(core_fg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    uncertain_cand = (
        near_core
        & (~core_fg)
        & depth_plausible
        & ((prob_map >= cfg.seg_uncertain_low) | comp_plausible)
    )

    # Local depth & RGB consistency for uncertain boundary pixels (rejects bright wall/floor halo)
    if np.any(core_fg):
        core_med_z = float(np.median(depth_m[core_fg]))
        core_depth_map = np.where(core_fg, depth_m, 0.0).astype(np.float32)
        local_z_med = cv2.medianBlur(core_depth_map, 5)
        ref_local_z = np.where(local_z_med > 0.1, local_z_med, core_med_z)
        depth_consistent = np.abs(depth_m - ref_local_z) <= cfg.uncertain_depth_band_m

        luma = np.mean(frame.color.astype(np.float32), axis=-1)
        # Bright background halo: high luma + low prob + stepping behind local core surface
        is_bright_halo = (
            (luma > cfg.halo_luma_thresh)
            & (prob_map < cfg.seg_high_threshold)
            & ((depth_m - ref_local_z) > cfg.halo_depth_step_m)
        )
        uncertain_kept = uncertain_cand & depth_consistent & (~is_bright_halo)
    else:
        uncertain_kept = np.zeros_like(core_fg, dtype=bool)

    final_m = core_fg | uncertain_kept
    # Keep largest connected component to drop isolated background islands
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(final_m.astype(np.uint8), connectivity=8)
    if num_lbl > 1:
        main_lbl = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        final_m = labels == main_lbl

    return BoundaryMasks810(
        original_human_mask=original_human_mask.copy(),
        completed_mask=completed_mask.copy(),
        high_confidence_mask=high_fg,
        uncertain_boundary_mask=uncertain_kept & final_m,
        final_selected_mask=final_m,
    )


def _assign_10_anatomical_regions(
    pts: np.ndarray,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None,
) -> np.ndarray:
    """Assign each 3D point to one of 10 anatomical regions (0..9) using 3D landmarks."""
    # 0:head_face, 1:neck, 2:torso, 3:upper_arms, 4:forearms,
    # 5:hands_fingers, 6:pelvis, 7:thighs, 8:lower_legs, 9:feet_footwear
    n = int(pts.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int32)

    lm_map: dict[int, np.ndarray] = {}
    if realsense_3d_landmarks:
        for lm in realsense_3d_landmarks:
            if lm.valid and lm.xyz_m is not None:
                lm_map[int(lm.index)] = np.asarray(lm.xyz_m, dtype=np.float32)

    y_min = float(np.min(pts[:, 1]))
    y_max = float(np.max(pts[:, 1]))
    h = max(y_max - y_min, 1e-3)
    rel_y = (pts[:, 1] - y_min) / h

    reg = np.full(n, 2, dtype=np.int32)  # default torso
    reg[rel_y <= 0.14] = 0  # head
    reg[(rel_y > 0.14) & (rel_y <= 0.19)] = 1  # neck
    reg[(rel_y > 0.44) & (rel_y <= 0.54)] = 6  # pelvis
    reg[(rel_y > 0.54) & (rel_y <= 0.72)] = 7  # thighs
    reg[(rel_y > 0.72) & (rel_y <= 0.90)] = 8  # lower legs
    reg[rel_y > 0.90] = 9  # feet

    # Landmark refinements for arms, hands, head, feet
    if 11 in lm_map and 12 in lm_map:
        sh_y = 0.5 * float(lm_map[11][1] + lm_map[12][1])
        reg[(pts[:, 1] <= sh_y - 0.03)] = 0
        reg[(pts[:, 1] > sh_y - 0.03) & (pts[:, 1] <= sh_y + 0.04)] = 1
    for idx_list, r_id, rad in (
        ((11, 13), 3, 0.11),
        ((12, 14), 3, 0.11),
        ((13, 15), 4, 0.10),
        ((14, 16), 4, 0.10),
        ((15, 17, 19, 21), 5, 0.14),
        ((16, 18, 20, 22), 5, 0.14),
        ((27, 29, 31), 9, 0.16),
        ((28, 30, 32), 9, 0.16),
    ):
        pts_lm = [lm_map[i] for i in idx_list if i in lm_map]
        if len(pts_lm) >= 2 and r_id in (3, 4):
            # Segment distance to upper arm / forearm bone
            a, b = pts_lm[0], pts_lm[1]
            ab = b - a
            denom = max(float(np.dot(ab, ab)), 1e-6)
            t = np.clip(np.dot(pts - a, ab) / denom, 0.0, 1.0)
            proj = a + t[:, None] * ab
            d = np.linalg.norm(pts - proj, axis=1)
            reg[d <= rad] = r_id
        elif pts_lm:
            c = np.mean(pts_lm, axis=0)
            reg[np.linalg.norm(pts - c, axis=1) <= rad] = r_id

    return reg


REGION_NAMES_810 = (
    "head_face",
    "neck",
    "torso",
    "upper_arms",
    "forearms",
    "hands_fingers",
    "pelvis",
    "thighs",
    "lower_legs",
    "feet_footwear",
)


def _compute_geometric_quality_810(
    pts: np.ndarray,
    depth_map_clean: np.ndarray,
    v_idx: np.ndarray,
    u_idx: np.ndarray,
) -> dict[str, Any]:
    """Compute local depth residuals and 3D nearest-neighbor spacing."""
    if pts.shape[0] < 10:
        return {"depth_residual_median_mm": None, "depth_residual_p95_mm": None, "nn_dist_median_mm": None, "nn_dist_mean_mm": None}

    med3 = cv2.medianBlur(depth_map_clean, 3)
    res_mm = np.abs(depth_map_clean[v_idx, u_idx] - med3[v_idx, u_idx]) * 1000.0
    res_mm = res_mm[np.isfinite(res_mm)]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    nn_dists = np.asarray(pcd.compute_nearest_neighbor_distance(), dtype=np.float64) * 1000.0
    return {
        "depth_residual_median_mm": round(float(np.median(res_mm)), 3) if res_mm.size else None,
        "depth_residual_p95_mm": round(float(np.percentile(res_mm, 95)), 3) if res_mm.size else None,
        "nn_dist_median_mm": round(float(np.median(nn_dists)), 3) if nn_dists.size else None,
        "nn_dist_mean_mm": round(float(np.mean(nn_dists)), 3) if nn_dists.size else None,
    }


def extract_rgbd_human_point_cloud_810(
    frame: RGBDFrame,
    original_human_mask: np.ndarray,
    completed_mask: np.ndarray,
    prob_map: np.ndarray | None,
    opt_config: OptimizationConfig,
    cfg: PointCloudConfig810 | None = None,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
) -> dict[str, Any]:
    """Run Phase 8.10 variant and return result + full quantitative & regional diagnostics."""
    cfg = cfg or PointCloudConfig810()
    if not cfg.use_improved_boundary and not cfg.use_improved_depth_filter and not cfg.use_region_specific_filter:
        # Variant A: exact Phase 8.9.1 baseline
        pc_cfg = PointCloudPipelineConfig89(enable_ground_plane_removal=cfg.enable_ground_plane_removal)
        res = extract_rgbd_human_point_cloud_89(frame, completed_mask, prob_map, opt_config, pc_cfg, realsense_3d_landmarks)
        reg_ids = _assign_10_anatomical_regions(res.points, realsense_3d_landmarks)
        reg_counts = {name: int(np.count_nonzero(reg_ids == i)) for i, name in enumerate(REGION_NAMES_810)}
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(res.points.astype(np.float64))
        nn_dists = np.asarray(pcd.compute_nearest_neighbor_distance(), dtype=np.float64) * 1000.0 if res.points.shape[0] > 1 else np.empty((0,))
        diag = dict(res.diagnostics)
        diag["variant"] = cfg.variant_name
        diag["anatomical_regions_10"] = reg_counts
        diag["geometric_quality"] = {
            "nn_dist_median_mm": round(float(np.median(nn_dists)), 3) if nn_dists.size else None,
            "nn_dist_mean_mm": round(float(np.mean(nn_dists)), 3) if nn_dists.size else None,
        }
        return {"result": res, "masks": None, "diagnostics": diag}

    tracemalloc.start()
    t_total0 = time.perf_counter()
    raw_valid_mask = (frame.depth_raw > 0) & np.isfinite(frame.depth_meters)
    n_raw_valid = int(np.count_nonzero(raw_valid_mask))

    t_seg0 = time.perf_counter()
    if cfg.use_improved_boundary:
        masks = build_confidence_aware_boundary_masks_810(
            frame, prob_map, original_human_mask, completed_mask, opt_config, cfg, realsense_3d_landmarks
        )
        fg_mask = masks.final_selected_mask
        uncertain_mask = masks.uncertain_boundary_mask
    else:
        from singleview3d.geometry.rgbd_point_cloud_89 import build_conservative_foreground_mask
        fg_mask, uncertain_mask = build_conservative_foreground_mask(
            frame, prob_map, completed_mask, PointCloudPipelineConfig89(), realsense_3d_landmarks
        )
        masks = BoundaryMasks810(original_human_mask, completed_mask, fg_mask, uncertain_mask, fg_mask)
    t_seg_ms = round((time.perf_counter() - t_seg0) * 1000.0, 2)

    t_deproj0 = time.perf_counter()
    pc_base = build_clean_human_point_cloud(frame=frame, human_mask=fg_mask, realsense_3d_landmarks=realsense_3d_landmarks, config=opt_config)
    raw_pts, raw_cols = pc_base.points, pc_base.colors
    n_fg = int(np.count_nonzero(fg_mask & raw_valid_mask))
    n_raw_fg = int(raw_pts.shape[0])
    t_deproj_ms = round((time.perf_counter() - t_deproj0) * 1000.0, 2)

    t_filt0 = time.perf_counter()
    depth_m = pc_base.clean_depth_map.copy()
    valid_m = pc_base.valid_mask.copy()

    if cfg.use_improved_depth_filter:
        # Compute 3D region per pixel by deprojecting raw valid points once
        v_raw, u_raw = np.nonzero(valid_m)
        intr = frame.intrinsics
        z_r = depth_m[v_raw, u_raw]
        x_r = (u_raw.astype(np.float32) - np.float32(intr.cx)) * z_r / np.float32(intr.fx)
        y_r = (v_raw.astype(np.float32) - np.float32(intr.cy)) * z_r / np.float32(intr.fy)
        pts_r = np.stack((x_r, y_r, z_r), axis=-1).astype(np.float32)
        reg_r = _assign_10_anatomical_regions(pts_r, realsense_3d_landmarks)
        reg_img = np.full(depth_m.shape, 2, dtype=np.int32)
        reg_img[v_raw, u_raw] = reg_r

        if cfg.use_region_specific_filter:
            d_torso = cv2.bilateralFilter(depth_m, d=5, sigmaColor=cfg.torso_sigma_color_m, sigmaSpace=2.5)
            d_head = cv2.bilateralFilter(depth_m, d=5, sigmaColor=cfg.head_sigma_color_m, sigmaSpace=2.0)
            is_head = reg_img == 0
            is_hand_or_foot = (reg_img == 5) | (reg_img == 9)
            safe_torso = valid_m & (~is_head) & (~is_hand_or_foot) & (np.abs(d_torso - depth_m) <= cfg.torso_sigma_color_m)
            safe_head = valid_m & is_head & (np.abs(d_head - depth_m) <= cfg.head_sigma_color_m)
            depth_m = np.where(safe_torso, d_torso, np.where(safe_head, d_head, depth_m))
        else:
            d_filt = cv2.bilateralFilter(depth_m, d=5, sigmaColor=cfg.torso_sigma_color_m, sigmaSpace=2.5)
            depth_m = np.where(valid_m & (np.abs(d_filt - depth_m) <= cfg.torso_sigma_color_m), d_filt, depth_m)

        med3 = cv2.medianBlur(depth_m, 3)
        if cfg.use_region_specific_filter:
            disc_thresh = np.where((reg_img == 0) | (reg_img == 5) | (reg_img == 9), cfg.detail_discontinuity_m, cfg.torso_discontinuity_m)
        else:
            disc_thresh = cfg.torso_discontinuity_m
        disc_ok = valid_m & ((np.abs(depth_m - med3) <= disc_thresh) | (med3 <= 0.1))
    else:
        d_filt = cv2.bilateralFilter(depth_m, d=5, sigmaColor=0.025, sigmaSpace=2.5)
        depth_m = np.where(valid_m & (np.abs(d_filt - depth_m) <= 0.025), d_filt, depth_m)
        med3 = cv2.medianBlur(depth_m, 3)
        disc_ok = valid_m & ((np.abs(depth_m - med3) <= 0.14) | (med3 <= 0.1))

    v_idx, u_idx = np.nonzero(disc_ok)
    removed_disc = max(0, int(np.count_nonzero(valid_m)) - int(v_idx.shape[0]))

    intr = frame.intrinsics
    z = depth_m[v_idx, u_idx].astype(np.float32)
    x = (u_idx.astype(np.float32) - np.float32(intr.cx)) * z / np.float32(intr.fx)
    y = (v_idx.astype(np.float32) - np.float32(intr.cy)) * z / np.float32(intr.fy)
    pts_work = np.stack((x, y, z), axis=-1).astype(np.float32)
    cols_work = frame.color[v_idx, u_idx].astype(np.uint8)
    probs_work = prob_map[v_idx, u_idx].astype(np.float32) if prob_map is not None and prob_map.shape == frame.depth_raw.shape else None

    # Ground-plane removal
    gp_cfg = PointCloudPipelineConfig89(
        enable_ground_plane_removal=cfg.enable_ground_plane_removal,
        ground_band_fraction=cfg.ground_band_fraction,
        ground_plane_distance_thresh_m=cfg.ground_plane_distance_thresh_m,
        ground_min_normal_y=cfg.ground_min_normal_y,
        ground_min_inliers=cfg.ground_min_inliers,
        ground_protect_foot_height_m=cfg.ground_protect_foot_height_m,
    )
    pts_work, cols_work, ground_info = remove_ground_plane_points(pts_work, cols_work, gp_cfg, probs=probs_work)
    removed_ground = int(ground_info["removed_points"])

    # Region-protected SOR + Radius
    reg_work = _assign_10_anatomical_regions(pts_work, realsense_3d_landmarks)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_work.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(cols_work.astype(np.float64) / 255.0)
    removed_sor = 0
    if pts_work.shape[0] > cfg.sor_neighbors:
        if cfg.use_region_specific_filter:
            _, inlier_idx = pcd.remove_statistical_outlier(nb_neighbors=cfg.sor_neighbors, std_ratio=cfg.torso_sor_std_ratio)
            keep_sor = np.zeros(pts_work.shape[0], dtype=bool)
            keep_sor[inlier_idx] = True
            # Protect hands/head/feet with looser SOR
            _, detail_idx = pcd.remove_statistical_outlier(nb_neighbors=cfg.sor_neighbors, std_ratio=cfg.detail_sor_std_ratio)
            keep_detail = np.zeros(pts_work.shape[0], dtype=bool)
            keep_detail[detail_idx] = True
            is_detail = (reg_work == 0) | (reg_work == 5) | (reg_work == 9)
            keep_final = np.where(is_detail, keep_detail, keep_sor)
            removed_sor = int(np.count_nonzero(~keep_final))
            pcd = pcd.select_by_index(np.nonzero(keep_final)[0])
        else:
            n_b = len(pcd.points)
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=cfg.sor_neighbors, std_ratio=2.8)
            removed_sor = max(0, n_b - len(pcd.points))

    n_b_rad = len(pcd.points)
    if len(pcd.points) > cfg.radius_min_neighbors:
        pcd, _ = pcd.remove_radius_outlier(nb_points=cfg.radius_min_neighbors, radius=cfg.radius_m)
    removed_radius = max(0, n_b_rad - len(pcd.points))

    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=20))
    pts_out = np.asarray(pcd.points, dtype=np.float32)
    cols_out = np.clip(np.rint(np.asarray(pcd.colors) * 255.0), 0, 255).astype(np.uint8)
    norms_out = np.asarray(pcd.normals, dtype=np.float32)
    t_filt_ms = round((time.perf_counter() - t_filt0) * 1000.0, 2)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    n_final = int(pts_out.shape[0])
    fg_ret_pct = round(100.0 * n_final / max(n_raw_fg, 1), 2)
    fg_cov_pct = round(100.0 * n_final / max(n_fg, 1), 2)

    from singleview3d.geometry.rgbd_point_cloud_89 import _compute_region_stats_891
    region_stats = _compute_region_stats_891(raw_pts, pts_out, realsense_3d_landmarks)
    reg_out_ids = _assign_10_anatomical_regions(pts_out, realsense_3d_landmarks)
    reg_counts_10 = {name: int(np.count_nonzero(reg_out_ids == i)) for i, name in enumerate(REGION_NAMES_810)}
    geom_q = _compute_geometric_quality_810(pts_out, depth_m, v_idx, u_idx)

    # Boundary precision/recall relative to depth-plausible original human_mask
    ref_mask = original_human_mask & raw_valid_mask & (depth_m > 0)
    tp = int(np.count_nonzero(fg_mask & ref_mask))
    fp = int(np.count_nonzero(fg_mask & raw_valid_mask & (~ref_mask)))
    fn = int(np.count_nonzero((~fg_mask) & ref_mask))
    b_prec = round(tp / max(tp + fp, 1), 4)
    b_rec = round(tp / max(tp + fn, 1), 4)

    bbox_min = np.min(pts_out, axis=0) if n_final > 0 else np.zeros(3)
    bbox_max = np.max(pts_out, axis=0) if n_final > 0 else np.zeros(3)

    diagnostics = {
        "variant": cfg.variant_name,
        "config": asdict(cfg),
        "raw_valid_depth_points": n_raw_valid,
        "foreground_mask_total_pixels": int(np.count_nonzero(fg_mask)),
        "foreground_points": n_fg,
        "raw_fg_points": n_raw_fg,
        "filtered_points": n_final,
        "final_points": n_final,
        "retained_fg_pct": fg_cov_pct,
        "foreground_depth_retention_pct": fg_ret_pct,
        "foreground_depth_coverage_pct": fg_cov_pct,
        "rejected_points": max(0, n_fg - n_final),
        "stage_removals": {
            "depth_discontinuity": removed_disc,
            "ground_plane": removed_ground,
            "statistical_outlier": removed_sor,
            "radius_outlier": removed_radius,
            "voxel_downsample": 0,
        },
        "ground_plane_removal": ground_info,
        "region_stats": region_stats,
        "anatomical_regions_10": reg_counts_10,
        "geometric_quality": geom_q,
        "boundary_vs_human_mask": {"precision": b_prec, "recall": b_rec, "tp": tp, "fp": fp, "fn": fn},
        "depth_stats_m": {
            "min": round(float(np.min(pts_out[:, 2])), 4) if n_final > 0 else None,
            "max": round(float(np.max(pts_out[:, 2])), 4) if n_final > 0 else None,
            "median": round(float(np.median(pts_out[:, 2])), 4) if n_final > 0 else None,
        },
        "bbox_dimensions_m": [round(float(v), 4) for v in (bbox_max - bbox_min)],
        "timing_ms": {
            "segmentation": t_seg_ms,
            "deprojection": t_deproj_ms,
            "filtering": t_filt_ms,
            "total": round((time.perf_counter() - t_total0) * 1000.0, 2),
        },
        "peak_memory_mb": round(peak_mem / (1024.0 * 1024.0), 2),
    }

    res = RGBDPointCloudResult89(
        raw_points=raw_pts,
        raw_colors=raw_cols,
        points=pts_out,
        colors=cols_out,
        normals=norms_out,
        foreground_mask=fg_mask,
        uncertain_boundary_mask=uncertain_mask,
        diagnostics=diagnostics,
    )
    return {"result": res, "masks": masks, "diagnostics": diagnostics}
