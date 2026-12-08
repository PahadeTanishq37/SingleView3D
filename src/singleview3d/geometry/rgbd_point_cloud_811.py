"""Phase 8.11: Ground-truth-guided foot-floor separation & lower-body boundary refinement."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from singleview3d.camera import RGBDFrame
from singleview3d.geometry.boundary_annotation_810b import (
    AnnotationBundle810B,
    evaluate_mask_against_annotation,
)
from singleview3d.geometry.rgbd_point_cloud_89 import remove_ground_plane_points, PointCloudPipelineConfig89
from singleview3d.geometry.rgbd_point_cloud_810 import (
    PointCloudConfig810,
    build_confidence_aware_boundary_masks_810,
)
from singleview3d.geometry.rgbd_point_cloud_810a import (
    PRESET_OFFLINE_QUALITY,
    profile_and_evaluate_variant_810a,
)
from singleview3d.pose import RealSense3DLandmark
from singleview3d.utils.config import OptimizationConfig


@dataclass(frozen=True)
class FootFloorConfig811:
    """Configurable parameters for Phase 8.11 foot-floor & lower-leg boundary refinement."""

    variant_name: str = "E_combined_811"
    use_810_boundary: bool = True
    enable_foot_floor_separation: bool = True
    enable_lower_leg_refinement: bool = True
    foot_band_bottom_fraction: float = 0.22
    ground_plane_distance_thresh_m: float = 0.022
    ground_min_normal_y: float = 0.85
    footwear_protect_height_m: float = 0.020
    footwear_xz_support_radius_m: float = 0.075
    foot_landmark_xz_radius_m: float = 0.16
    lower_leg_top_fraction: float = 0.70
    lower_leg_halo_luma: float = 175.0
    lower_leg_halo_depth_step_m: float = 0.040


def _fit_ground_plane_from_mask(
    frame: RGBDFrame,
    seed_mask: np.ndarray,
    cfg: FootFloorConfig811,
) -> tuple[tuple[float, float, float, float] | None, dict[str, Any]]:
    """Estimate horizontal floor plane from valid depth points in the bottom seed mask."""
    valid_d = (frame.depth_raw > 0) & np.isfinite(frame.depth_meters)
    m = seed_mask & valid_d
    vs, us = np.nonzero(m)
    if vs.shape[0] < 150:
        return None, {"applied": False, "reason": "insufficient_points", "plane_model": None}

    intr = frame.intrinsics
    z = frame.depth_meters[vs, us].astype(np.float32)
    x = (us.astype(np.float32) - np.float32(intr.cx)) * z / np.float32(intr.fx)
    y = (vs.astype(np.float32) - np.float32(intr.cy)) * z / np.float32(intr.fy)
    pts = np.stack((x, y, z), axis=-1)
    cols = frame.color[vs, us]

    gp_cfg = PointCloudPipelineConfig89(
        enable_ground_plane_removal=True,
        ground_band_fraction=0.16,
        ground_plane_distance_thresh_m=cfg.ground_plane_distance_thresh_m,
        ground_min_normal_y=cfg.ground_min_normal_y,
    )
    _, _, info = remove_ground_plane_points(pts, cols, gp_cfg)
    pm = info.get("plane_model")
    if not info.get("applied") or pm is None:
        return None, info
    return (float(pm[0]), float(pm[1]), float(pm[2]), float(pm[3])), info


def _build_foot_rois(
    h: int,
    w: int,
    fg_mask: np.ndarray,
    intr: Any,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Build bottom foot-band mask and separate left/right foot image ROIs from landmarks."""
    ys = np.nonzero(fg_mask)[0]
    if ys.size == 0:
        empty = np.zeros((h, w), dtype=bool)
        return empty, empty, empty, [], []

    y_min, y_max = int(ys.min()), int(ys.max())
    y_foot_start = int(y_min + 0.78 * max(y_max - y_min, 1))
    foot_band = np.zeros((h, w), dtype=bool)
    foot_band[y_foot_start:, :] = True

    lm_map = {
        int(lm.index): np.asarray(lm.xyz_m, dtype=np.float32)
        for lm in (realsense_3d_landmarks or [])
        if lm.valid and lm.xyz_m is not None
    }
    left_lms = [lm_map[i] for i in (27, 29, 31) if i in lm_map]
    right_lms = [lm_map[i] for i in (28, 30, 32) if i in lm_map]

    def _proj_roi(lms: list[np.ndarray]) -> np.ndarray:
        roi = np.zeros((h, w), dtype=bool)
        if not lms:
            return roi
        us_l = [int(round(p[0] * intr.fx / max(p[2], 1e-3) + intr.cx)) for p in lms]
        vs_l = [int(round(p[1] * intr.fy / max(p[2], 1e-3) + intr.cy)) for p in lms]
        u0, u1 = max(0, min(us_l) - 48), min(w, max(us_l) + 49)
        v0, v1 = max(0, min(vs_l) - 45), min(h, max(vs_l) + 55)
        roi[v0:v1, u0:u1] = True
        return roi

    left_roi = _proj_roi(left_lms)
    right_roi = _proj_roi(right_lms)
    if left_lms and right_lms:
        u_l = float(np.mean([p[0] * intr.fx / max(p[2], 1e-3) + intr.cx for p in left_lms]))
        u_r = float(np.mean([p[0] * intr.fx / max(p[2], 1e-3) + intr.cx for p in right_lms]))
        u_mid = int(round(0.5 * (u_l + u_r)))
        if u_l >= u_r:
            left_roi[:, :u_mid] = False
            right_roi[:, u_mid:] = False
        else:
            left_roi[:, u_mid:] = False
            right_roi[:, :u_mid] = False
    elif not np.any(left_roi) and not np.any(right_roi):
        x_mid = int(np.median(np.nonzero(fg_mask)[1]))
        left_roi = foot_band.copy(); left_roi[:, :x_mid] = False
        right_roi = foot_band.copy(); right_roi[:, x_mid:] = False
    return foot_band, left_roi, right_roi, left_lms, right_lms


def refine_foot_floor_and_lower_leg_mask_811(
    frame: RGBDFrame,
    base_fg_mask: np.ndarray,
    prob_map: np.ndarray | None,
    cfg: FootFloorConfig811,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
) -> dict[str, Any]:
    """Conservatively separate flat floor from footwear/ankles and refine lower-leg edges."""
    h, w = frame.depth_raw.shape
    valid_d = (frame.depth_raw > 0) & np.isfinite(frame.depth_meters)
    fg = base_fg_mask.copy()

    foot_band, left_roi, right_roi, left_lms, right_lms = _build_foot_rois(
        h, w, fg, frame.intrinsics, realsense_3d_landmarks
    )
    plane, gp_info = _fit_ground_plane_from_mask(frame, fg, cfg)

    floor_rejected = np.zeros((h, w), dtype=bool)
    protected_footwear = np.zeros((h, w), dtype=bool)
    uncertain_foot = np.zeros((h, w), dtype=bool)

    if cfg.enable_foot_floor_separation and plane is not None:
        a, b, c, d = plane
        cand_m = fg & foot_band & valid_d
        vs, us = np.nonzero(cand_m)
        if vs.size > 0:
            intr = frame.intrinsics
            z = frame.depth_meters[vs, us].astype(np.float32)
            x = (us.astype(np.float32) - np.float32(intr.cx)) * z / np.float32(intr.fx)
            y = (vs.astype(np.float32) - np.float32(intr.cy)) * z / np.float32(intr.fy)
            sd = a * x + b * y + c * z + d  # < 0 means above floor

            above_floor = sd < -cfg.footwear_protect_height_m
            on_floor = (sd >= -cfg.footwear_protect_height_m) & (sd <= cfg.ground_plane_distance_thresh_m * 2.2)

            # Support from above-floor ankle/upper-foot geometry in 3D (X, Z)
            supported_by_ankle = np.zeros(vs.shape[0], dtype=bool)
            if np.any(above_floor):
                xz_above = np.column_stack((x[above_floor], z[above_floor])).astype(np.float64)
                xz_all = np.column_stack((x, z)).astype(np.float64)
                tree = cKDTree(xz_above)
                dists_xz, _ = tree.query(xz_all, k=1)
                supported_by_ankle = dists_xz <= cfg.footwear_xz_support_radius_m

            # Also protect points very close in (X, Z) to actual foot landmarks
            near_foot_lm = np.zeros(vs.shape[0], dtype=bool)
            for lm_list in (left_lms, right_lms):
                if lm_list:
                    c_xz = np.mean([[p[0], p[2]] for p in lm_list], axis=0)
                    d_lm = np.sqrt((x - c_xz[0]) ** 2 + (z - c_xz[1]) ** 2)
                    near_foot_lm |= (d_lm <= cfg.foot_landmark_xz_radius_m)

            # Protect if above floor OR (close to ankle column AND within foot landmark)
            keep_pt = above_floor | (supported_by_ankle & near_foot_lm) | (~on_floor)
            rej_idx = np.nonzero(~keep_pt)[0]
            prot_idx = np.nonzero(above_floor | (supported_by_ankle & near_foot_lm))[0]
            unc_idx = np.nonzero(on_floor & supported_by_ankle & near_foot_lm)[0]

            floor_rejected[vs[rej_idx], us[rej_idx]] = True
            protected_footwear[vs[prot_idx], us[prot_idx]] = True
            uncertain_foot[vs[unc_idx], us[unc_idx]] = True
            fg[floor_rejected] = False

    # Task 3: Conservative lower-leg & inter-leg gap refinement (no global erosion)
    lower_leg_rejected = np.zeros((h, w), dtype=bool)
    if cfg.enable_lower_leg_refinement and prob_map is not None and prob_map.shape == (h, w):
        ys = np.nonzero(fg)[0]
        if ys.size > 0:
            y_min, y_max = int(ys.min()), int(ys.max())
            y_leg0 = int(y_min + cfg.lower_leg_top_fraction * (y_max - y_min))
            leg_band = np.zeros((h, w), dtype=bool)
            leg_band[y_leg0:, :] = True
            leg_band &= ~foot_band

            core_leg = fg & leg_band & (prob_map >= 0.45) & valid_d
            if np.any(core_leg):
                core_d = np.where(core_leg, frame.depth_meters, 0.0).astype(np.float32)
                loc_med = cv2.medianBlur(core_d, 5)
                luma = np.mean(frame.color.astype(np.float32), axis=-1)
                low_conf_edge = fg & leg_band & valid_d & (prob_map < 0.40) & (loc_med > 0.1)
                halo = low_conf_edge & (luma > cfg.lower_leg_halo_luma) & ((frame.depth_meters - loc_med) > cfg.lower_leg_halo_depth_step_m)
                lower_leg_rejected = halo
                fg[lower_leg_rejected] = False

    # Keep largest connected component so detached floor fragments are dropped
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if num_lbl > 1:
        main_lbl = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        fg = labels == main_lbl

    return {
        "refined_mask": fg,
        "floor_rejected_mask": floor_rejected,
        "lower_leg_rejected_mask": lower_leg_rejected,
        "protected_footwear_mask": protected_footwear,
        "uncertain_foot_mask": uncertain_foot,
        "left_foot_roi": left_roi,
        "right_foot_roi": right_roi,
        "foot_band": foot_band,
        "ground_plane_info": gp_info,
        "diagnostics": {
            "config": asdict(cfg),
            "base_mask_pixels": int(np.count_nonzero(base_fg_mask)),
            "refined_mask_pixels": int(np.count_nonzero(fg)),
            "floor_rejected_pixels": int(np.count_nonzero(floor_rejected)),
            "lower_leg_rejected_pixels": int(np.count_nonzero(lower_leg_rejected)),
            "protected_footwear_pixels": int(np.count_nonzero(protected_footwear)),
            "uncertain_foot_pixels": int(np.count_nonzero(uncertain_foot)),
        },
    }


def evaluate_811_variant(
    frame: RGBDFrame,
    orig_human_mask: np.ndarray,
    completed_mask: np.ndarray,
    prob_map: np.ndarray | None,
    opt_config: OptimizationConfig,
    cfg_811: FootFloorConfig811,
    bundle: AnnotationBundle810B,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
) -> dict[str, Any]:
    """Run 2D boundary variant + fixed 3D Variant E depth filtering and evaluate against manual GT."""
    pc_cfg_810 = PointCloudConfig810(
        variant_name=cfg_811.variant_name,
        use_improved_boundary=cfg_811.use_810_boundary,
        use_improved_depth_filter=True,
        use_region_specific_filter=True,
    )
    if cfg_811.use_810_boundary:
        masks_810 = build_confidence_aware_boundary_masks_810(
            frame, prob_map, orig_human_mask, completed_mask, opt_config, pc_cfg_810, realsense_3d_landmarks
        )
        base_2d_mask = masks_810.final_selected_mask
    else:
        base_2d_mask = completed_mask.copy()

    ref_out = refine_foot_floor_and_lower_leg_mask_811(
        frame, base_2d_mask, prob_map, cfg_811, realsense_3d_landmarks
    )
    refined_2d_mask = ref_out["refined_mask"]

    # Evaluate 2D mask against Phase 8.10B manual GT (treating unannotated as BG per Phase 8.10B)
    gt_eval_full = evaluate_mask_against_annotation(refined_2d_mask, bundle, treat_unannotated_as_bg=True)

    # Also evaluate specifically on left_foot, right_foot, foot_band, and lower_leg_band
    lbl = bundle.label_mask
    gt_fg = lbl == 1
    gt_bg = (lbl != 1) & (lbl != 3)

    def _sub_metrics(sub_roi: np.ndarray) -> dict[str, Any]:
        eval_m = sub_roi & (gt_fg | gt_bg)
        tp = int(np.count_nonzero(refined_2d_mask & gt_fg & eval_m))
        fp = int(np.count_nonzero(refined_2d_mask & gt_bg & eval_m))
        fn = int(np.count_nonzero((~refined_2d_mask) & gt_fg & eval_m))
        return {
            "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(tp + fn, 1), 4),
            "iou": round(tp / max(tp + fp + fn, 1), 4),
            "fp": fp,
            "fn": fn,
        }

    # Fixed 3D Variant E depth filtering using refined_2d_mask (keeping 2D vs 3D cleanly separated)
    pc_cfg_fixed = PointCloudConfig810(
        variant_name=cfg_811.variant_name,
        use_improved_boundary=False,  # Pass refined_2d_mask directly as completed_mask
        use_improved_depth_filter=True,
        use_region_specific_filter=True,
    )
    # Use profile_and_evaluate_variant_810a with custom refined mask by passing use_improved_boundary=False
    # and passing refined_2d_mask as both orig/comp? Better: run profile_and_evaluate_variant_810a on refined_2d_mask
    # while keeping orig_human_mask untouched for 8.10A agreement!
    out_3d = profile_and_evaluate_variant_810a(
        frame=frame,
        original_human_mask=refined_2d_mask,
        completed_mask=refined_2d_mask,
        prob_map=None,  # fallback uses completed_mask & depth_plausible directly
        opt_config=opt_config,
        cfg=PRESET_OFFLINE_QUALITY,
        realsense_3d_landmarks=realsense_3d_landmarks,
    )

    return {
        "variant": cfg_811.variant_name,
        "refined_mask": refined_2d_mask,
        "refinement_details": ref_out,
        "gt_eval_full": gt_eval_full,
        "gt_eval_regions": {
            "foot_band": _sub_metrics(ref_out["foot_band"]),
            "left_foot_roi": _sub_metrics(ref_out["left_foot_roi"] & ref_out["foot_band"]),
            "right_foot_roi": _sub_metrics(ref_out["right_foot_roi"] & ref_out["foot_band"]),
        },
        "cloud_3d": out_3d,
    }
