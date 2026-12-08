"""Phase 8.10A: Independent point-cloud quality verification, metric audit & preset selection."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from singleview3d.camera import RGBDFrame
from singleview3d.geometry.rgbd_point_cloud_89 import (
    PointCloudPipelineConfig89,
    build_conservative_foreground_mask,
    export_rgbd_point_cloud_ply,
    remove_ground_plane_points,
)
from singleview3d.geometry.rgbd_point_cloud_810 import (
    REGION_NAMES_810,
    PointCloudConfig810,
    _assign_10_anatomical_regions,
    build_confidence_aware_boundary_masks_810,
)
from singleview3d.optimization.depth_alignment import build_clean_human_point_cloud
from singleview3d.pose import RealSense3DLandmark
from singleview3d.utils.config import OptimizationConfig


# Named configuration presets for Phase 8.10A
PRESET_OFFLINE_QUALITY = PointCloudConfig810(
    variant_name="E_region_specific",
    use_improved_boundary=True,
    use_improved_depth_filter=True,
    use_region_specific_filter=True,
)
PRESET_FAST_CPU = PointCloudConfig810(
    variant_name="B_boundary_only",
    use_improved_boundary=True,
    use_improved_depth_filter=False,
    use_region_specific_filter=False,
)
PRESET_BALANCED = PointCloudConfig810(
    variant_name="D_boundary_and_depth",
    use_improved_boundary=True,
    use_improved_depth_filter=True,
    use_region_specific_filter=False,
)


def compute_segmentation_agreement_810a(
    frame: RGBDFrame,
    original_human_mask: np.ndarray,
    predicted_mask: np.ndarray,
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
) -> dict[str, Any]:
    """Compute full-image and 7px boundary-band agreement against depth-plausible human_mask."""
    valid_d = (frame.depth_raw > 0) & np.isfinite(frame.depth_meters)
    ref_zs = [
        float(lm.xyz_m[2])
        for lm in (realsense_3d_landmarks or [])
        if lm.valid and lm.xyz_m is not None and lm.xyz_m[2] > 0
    ]
    if ref_zs:
        z_low = max(0.1, min(ref_zs) - opt_config.landmark_depth_margin_m)
        z_high = max(ref_zs) + opt_config.landmark_depth_margin_m
        depth_plausible_raw = valid_d & (frame.depth_meters >= z_low) & (frame.depth_meters <= z_high)
    else:
        depth_plausible_raw = valid_d

    # Independent of pc_base.clean_depth_map: uses raw sensor depth plausibility
    ref_mask = original_human_mask & depth_plausible_raw
    pred_valid = predicted_mask & valid_d

    tp_m = pred_valid & ref_mask
    fp_m = pred_valid & (~ref_mask)
    fn_m = (~pred_valid) & ref_mask

    tp, fp, fn = int(np.count_nonzero(tp_m)), int(np.count_nonzero(fp_m)), int(np.count_nonzero(fn_m))
    prec = round(tp / max(tp + fp, 1), 4)
    rec = round(tp / max(tp + fn, 1), 4)
    iou = round(tp / max(tp + fp + fn, 1), 4)

    # 7-pixel morphological boundary band around ref_mask
    k7 = np.ones((7, 7), np.uint8)
    dil = cv2.dilate(ref_mask.astype(np.uint8), k7) > 0
    ero = cv2.erode(ref_mask.astype(np.uint8), k7) > 0
    band = (dil ^ ero) & valid_d

    b_tp = int(np.count_nonzero(tp_m & band))
    b_fp = int(np.count_nonzero(fp_m & band))
    b_fn = int(np.count_nonzero(fn_m & band))

    return {
        "note": "Agreement with depth-plausible human_mask.png (not an independent manual ground truth).",
        "full_image": {
            "precision": prec,
            "recall": rec,
            "iou": iou,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        },
        "boundary_band_7px": {
            "precision": round(b_tp / max(b_tp + b_fp, 1), 4),
            "recall": round(b_tp / max(b_tp + b_fn, 1), 4),
            "iou": round(b_tp / max(b_tp + b_fp + b_fn, 1), 4),
            "tp": b_tp,
            "fp": b_fp,
            "fn": b_fn,
        },
        "masks": {"ref": ref_mask, "pred": pred_valid, "tp": tp_m, "fp": fp_m, "fn": fn_m},
    }


def compute_independent_geometric_quality_810a(
    pts: np.ndarray,
    frame: RGBDFrame,
    removed_outliers: int,
    pts_before_outliers: int,
) -> dict[str, Any]:
    """Compute source-to-output depth deviation, 3D local plane roughness, spacing, and density CV."""
    n = int(pts.shape[0])
    if n < 20:
        return {
            "source_to_output_depth_dev_mean_mm": None,
            "source_to_output_depth_dev_median_mm": None,
            "source_to_output_depth_dev_p95_mm": None,
            "local_surface_roughness_median_mm": None,
            "local_surface_roughness_mean_mm": None,
            "nn_spacing_median_mm": None,
            "nn_spacing_mean_mm": None,
            "local_density_cv": None,
            "outlier_pct": 0.0,
        }

    # 1. Source-to-output depth deviation vs original raw frame.depth_meters
    intr = frame.intrinsics
    u = np.clip(np.rint(pts[:, 0] * intr.fx / np.maximum(pts[:, 2], 1e-4) + intr.cx).astype(int), 0, intr.width - 1)
    v = np.clip(np.rint(pts[:, 1] * intr.fy / np.maximum(pts[:, 2], 1e-4) + intr.cy).astype(int), 0, intr.height - 1)
    raw_z = frame.depth_meters[v, u]
    valid_src = raw_z > 0
    dev_mm = np.abs(pts[valid_src, 2] - raw_z[valid_src]) * 1000.0

    # 2. Nearest-neighbor spacing, local density CV, and local plane roughness via cKDTree
    tree = cKDTree(pts.astype(np.float64))
    dists, _ = tree.query(pts.astype(np.float64), k=2)
    nn_mm = dists[:, 1] * 1000.0

    # Local density within r=0.03m on deterministic subsample (up to 4,000 pts)
    step = max(1, n // 4000)
    sub_idx = np.arange(0, n, step)
    sub_pts = pts[sub_idx].astype(np.float64)
    counts = np.array([len(c) - 1 for c in tree.query_ball_point(sub_pts, r=0.03)], dtype=np.float64)
    density_cv = round(float(np.std(counts) / max(np.mean(counts), 1e-6)), 4)

    # Local 12-NN PCA plane roughness (smallest singular value / sqrt(12) -> RMS distance to local plane)
    _, knn_idx = tree.query(sub_pts, k=12)
    rough_mm: list[float] = []
    for nbrs in pts[knn_idx]:
        centered = nbrs - np.mean(nbrs, axis=0)
        cov = centered.T @ centered
        eigvals = np.linalg.eigvalsh(cov)
        # Residual of center point onto normal of local plane
        normal = np.linalg.eigh(cov)[1][:, 0]
        rough_mm.append(float(abs(np.dot(centered[0], normal)) * 1000.0))
    rough_arr = np.asarray(rough_mm, dtype=np.float64)

    return {
        "source_to_output_depth_dev_mean_mm": round(float(np.mean(dev_mm)), 3) if dev_mm.size else None,
        "source_to_output_depth_dev_median_mm": round(float(np.median(dev_mm)), 3) if dev_mm.size else None,
        "source_to_output_depth_dev_p95_mm": round(float(np.percentile(dev_mm, 95)), 3) if dev_mm.size else None,
        "local_surface_roughness_median_mm": round(float(np.median(rough_arr)), 3),
        "local_surface_roughness_mean_mm": round(float(np.mean(rough_arr)), 3),
        "nn_spacing_median_mm": round(float(np.median(nn_mm)), 3),
        "nn_spacing_mean_mm": round(float(np.mean(nn_mm)), 3),
        "local_density_cv": density_cv,
        "outlier_pct": round(100.0 * removed_outliers / max(pts_before_outliers, 1), 2),
    }


def compute_region_overlap_audit_810a(
    pts: np.ndarray,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None,
) -> dict[str, Any]:
    """Report mutually exclusive 10-region counts and explicit ROI overlap counts."""
    reg_ids = _assign_10_anatomical_regions(pts, realsense_3d_landmarks)
    mutually_exclusive = {name: int(np.count_nonzero(reg_ids == i)) for i, name in enumerate(REGION_NAMES_810)}

    lm_map: dict[int, np.ndarray] = {}
    if realsense_3d_landmarks:
        for lm in realsense_3d_landmarks:
            if lm.valid and lm.xyz_m is not None:
                lm_map[int(lm.index)] = np.asarray(lm.xyz_m, dtype=np.float32)

    head_lms = [lm_map[i] for i in range(0, 11) if i in lm_map]
    if head_lms and pts.shape[0] > 0:
        head_c = np.mean(head_lms, axis=0)
        head_roi_m = np.linalg.norm(pts - head_c, axis=1) <= 0.18
    else:
        head_roi_m = reg_ids == 0

    return {
        "mutually_exclusive_10_regions": mutually_exclusive,
        "sum_10_regions": sum(mutually_exclusive.values()),
        "total_points": int(pts.shape[0]),
        "overlap_audit": {
            "head_roi_sphere_018m_points": int(np.count_nonzero(head_roi_m)),
            "head_face_partition_points": mutually_exclusive["head_face"],
            "head_roi_inside_head_face": int(np.count_nonzero(head_roi_m & (reg_ids == 0))),
            "head_roi_inside_neck": int(np.count_nonzero(head_roi_m & (reg_ids == 1))),
            "head_roi_inside_torso_or_arms": int(np.count_nonzero(head_roi_m & (reg_ids >= 2))),
        },
    }


def profile_and_evaluate_variant_810a(
    frame: RGBDFrame,
    original_human_mask: np.ndarray,
    completed_mask: np.ndarray,
    prob_map: np.ndarray | None,
    opt_config: OptimizationConfig,
    cfg: PointCloudConfig810,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    ply_out_path: Path | None = None,
) -> dict[str, Any]:
    """Run variant without tracemalloc distortion, profiling every sub-step + independent QA."""
    t_all0 = time.perf_counter()
    raw_valid_mask = (frame.depth_raw > 0) & np.isfinite(frame.depth_meters)

    # 1. Boundary mask + connected components
    t0 = time.perf_counter()
    if cfg.use_improved_boundary:
        masks = build_confidence_aware_boundary_masks_810(
            frame, prob_map, original_human_mask, completed_mask, opt_config, cfg, realsense_3d_landmarks
        )
        fg_mask = masks.final_selected_mask
    else:
        fg_mask, _ = build_conservative_foreground_mask(
            frame, prob_map, completed_mask, PointCloudPipelineConfig89(), realsense_3d_landmarks
        )
    t_mask_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Deprojection + adaptive depth bounds
    t1 = time.perf_counter()
    pc_base = build_clean_human_point_cloud(frame=frame, human_mask=fg_mask, realsense_3d_landmarks=realsense_3d_landmarks, config=opt_config)
    n_fg = int(np.count_nonzero(fg_mask & raw_valid_mask))
    n_raw_fg = int(pc_base.points.shape[0])
    t_deproj_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    depth_m = pc_base.clean_depth_map.copy()
    valid_m = pc_base.valid_mask.copy()

    # 3. Region assignment (if needed) + Bilateral filtering
    t2 = time.perf_counter()
    reg_img = None
    if cfg.use_improved_depth_filter and cfg.use_region_specific_filter:
        v_raw, u_raw = np.nonzero(valid_m)
        intr = frame.intrinsics
        z_r = depth_m[v_raw, u_raw]
        pts_r = np.stack(((u_raw - intr.cx) * z_r / intr.fx, (v_raw - intr.cy) * z_r / intr.fy, z_r), axis=-1).astype(np.float32)
        reg_r = _assign_10_anatomical_regions(pts_r, realsense_3d_landmarks)
        reg_img = np.full(depth_m.shape, 2, dtype=np.int32)
        reg_img[v_raw, u_raw] = reg_r
    t_reg_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    t3 = time.perf_counter()
    if cfg.use_improved_depth_filter:
        if cfg.use_region_specific_filter and reg_img is not None:
            d_torso = cv2.bilateralFilter(depth_m, d=5, sigmaColor=cfg.torso_sigma_color_m, sigmaSpace=2.5)
            d_head = cv2.bilateralFilter(depth_m, d=5, sigmaColor=cfg.head_sigma_color_m, sigmaSpace=2.0)
            is_head = reg_img == 0
            is_hf = (reg_img == 5) | (reg_img == 9)
            depth_m = np.where(valid_m & (~is_head) & (~is_hf) & (np.abs(d_torso - depth_m) <= cfg.torso_sigma_color_m), d_torso,
                               np.where(valid_m & is_head & (np.abs(d_head - depth_m) <= cfg.head_sigma_color_m), d_head, depth_m))
            disc_t = np.where(is_head | is_hf, cfg.detail_discontinuity_m, cfg.torso_discontinuity_m)
        else:
            d_filt = cv2.bilateralFilter(depth_m, d=5, sigmaColor=cfg.torso_sigma_color_m, sigmaSpace=2.5)
            depth_m = np.where(valid_m & (np.abs(d_filt - depth_m) <= cfg.torso_sigma_color_m), d_filt, depth_m)
            disc_t = cfg.torso_discontinuity_m
    else:
        d_filt = cv2.bilateralFilter(depth_m, d=5, sigmaColor=0.025, sigmaSpace=2.5)
        depth_m = np.where(valid_m & (np.abs(d_filt - depth_m) <= 0.025), d_filt, depth_m)
        disc_t = 0.14

    med3 = cv2.medianBlur(depth_m, 3)
    disc_ok = valid_m & ((np.abs(depth_m - med3) <= disc_t) | (med3 <= 0.1))
    v_idx, u_idx = np.nonzero(disc_ok)
    intr = frame.intrinsics
    z = depth_m[v_idx, u_idx].astype(np.float32)
    pts_work = np.stack(((u_idx - intr.cx) * z / intr.fx, (v_idx - intr.cy) * z / intr.fy, z), axis=-1).astype(np.float32)
    cols_work = frame.color[v_idx, u_idx].astype(np.uint8)
    probs_work = prob_map[v_idx, u_idx].astype(np.float32) if prob_map is not None else None
    t_bilat_ms = round((time.perf_counter() - t3) * 1000.0, 2)

    # 4. Ground-plane removal
    t4 = time.perf_counter()
    gp_cfg = PointCloudPipelineConfig89(enable_ground_plane_removal=cfg.enable_ground_plane_removal)
    pts_work, cols_work, gp_info = remove_ground_plane_points(pts_work, cols_work, gp_cfg, probs=probs_work)
    t_gp_ms = round((time.perf_counter() - t4) * 1000.0, 2)

    # 5. Single-pass vectorized SOR (using cKDTree once!) + Radius outlier
    t5 = time.perf_counter()
    n_before_out = int(pts_work.shape[0])
    keep_sor = np.ones(n_before_out, dtype=bool)
    if n_before_out > cfg.sor_neighbors:
        tree_sor = cKDTree(pts_work.astype(np.float64))
        dists_sor, _ = tree_sor.query(pts_work.astype(np.float64), k=cfg.sor_neighbors + 1)
        mean_d = np.mean(dists_sor[:, 1:], axis=1)
        mu, sd = float(np.mean(mean_d)), float(np.std(mean_d))
        if cfg.use_improved_depth_filter and cfg.use_region_specific_filter and reg_img is not None:
            reg_w = _assign_10_anatomical_regions(pts_work, realsense_3d_landmarks)
            is_det = (reg_w == 0) | (reg_w == 5) | (reg_w == 9)
            thresh = np.where(is_det, mu + cfg.detail_sor_std_ratio * sd, mu + cfg.torso_sor_std_ratio * sd)
            keep_sor = mean_d <= thresh
        else:
            keep_sor = mean_d <= (mu + 2.8 * sd)
    pts_sor = pts_work[keep_sor]
    cols_sor = cols_work[keep_sor]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_sor.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(cols_sor.astype(np.float64) / 255.0)
    if len(pcd.points) > cfg.radius_min_neighbors:
        pcd, _ = pcd.remove_radius_outlier(nb_points=cfg.radius_min_neighbors, radius=cfg.radius_m)
    t_sor_ms = round((time.perf_counter() - t5) * 1000.0, 2)
    removed_outliers = max(0, n_before_out - len(pcd.points))

    # 6. Normal estimation
    t6 = time.perf_counter()
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=20))
    t_norm_ms = round((time.perf_counter() - t6) * 1000.0, 2)

    pts_out = np.asarray(pcd.points, dtype=np.float32)
    cols_out = np.clip(np.rint(np.asarray(pcd.colors) * 255.0), 0, 255).astype(np.uint8)
    norms_out = np.asarray(pcd.normals, dtype=np.float32)

    # 7. PLY export timing (if requested)
    t_ply_ms = 0.0
    if ply_out_path is not None:
        t7 = time.perf_counter()
        export_rgbd_point_cloud_ply(pts_out, cols_out, ply_out_path, normals=norms_out)
        t_ply_ms = round((time.perf_counter() - t7) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)

    agreement = compute_segmentation_agreement_810a(frame, original_human_mask, fg_mask, opt_config, realsense_3d_landmarks)
    geom_q = compute_independent_geometric_quality_810a(pts_out, frame, removed_outliers, n_before_out)
    reg_audit = compute_region_overlap_audit_810a(pts_out, realsense_3d_landmarks)

    n_final = int(pts_out.shape[0])
    return {
        "variant": cfg.variant_name,
        "points": pts_out,
        "colors": cols_out,
        "normals": norms_out,
        "agreement_masks": agreement.pop("masks"),
        "metrics": {
            "foreground_mask_valid_pixels": n_fg,
            "raw_fg_points": n_raw_fg,
            "final_points": n_final,
            "foreground_depth_retention_pct": round(100.0 * n_final / max(n_raw_fg, 1), 2),
            "foreground_depth_coverage_pct": round(100.0 * n_final / max(n_fg, 1), 2),
            "ground_plane_removed": int(gp_info["removed_points"]),
            "outliers_removed": removed_outliers,
            "segmentation_mask_agreement": agreement,
            "independent_geometric_quality": geom_q,
            "region_audit": reg_audit,
            "profiling_ms": {
                "boundary_mask_and_cc": t_mask_ms,
                "deprojection": t_deproj_ms,
                "region_assignment": t_reg_ms,
                "bilateral_and_discontinuity": t_bilat_ms,
                "ground_plane_removal": t_gp_ms,
                "sor_and_radius": t_sor_ms,
                "normal_estimation": t_norm_ms,
                "ply_export": t_ply_ms,
                "total_pipeline_ms": total_ms,
            },
        },
    }
