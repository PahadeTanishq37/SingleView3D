"""Phase 8.5: Anatomically constrained boundary correction & regional geometry optimization."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.boundary_refinement_84b import (
    BoundarySupervision,
    build_boundary_confidence_map,
    identify_silhouette_rim_vertices,
)
from singleview3d.optimization.boundary_refinement_84c import (
    EIGHT_REGIONS_MAP,
    assess_mesh_resolution,
    build_hand_joint_vertex_associations,
    compute_coherent_boundary_loss_84c,
    compute_hand_landmark_loss,
    subdivide_coarse_regions,
)
from singleview3d.optimization.depth_alignment import (
    HumanPointCloud,
    build_clean_human_point_cloud,
)
from singleview3d.optimization.loss_functions import (
    compute_depth_loss_and_stats,
    compute_silhouette_iou,
    compute_silhouette_loss,
)
from singleview3d.optimization.mesh_quality_refinement import (
    _build_face_adjacency,
    audit_mesh_geometry,
)
from singleview3d.optimization.region_aware_refinement import (
    _build_pixel_region_map,
    _smooth_vertex_weights,
    partition_13_anatomical_regions,
)
from singleview3d.optimization.surface_deformation import (
    build_graph_laplacian,
    identify_face_protection_mask,
)
from singleview3d.optimization.visibility import compute_visible_vertex_mask
from singleview3d.pose import Landmark2D, RealSense3DLandmark
from singleview3d.pose.face_landmarks import extract_head_roi_from_pose
from singleview3d.pose.hand_estimator import (
    FINGER_CHAINS,
    HandDetectionResult,
    HandEstimator,
    get_hand_to_smplx_joint_map,
)
from singleview3d.pose.landmarks import LANDMARK_NAME_TO_INDEX
from singleview3d.reconstruction import (
    SMPLX_JOINT_NAME_TO_INDEX,
    MeshData,
    validate_mesh_data,
)
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer

logger = get_logger("optimization.boundary_refinement_85")

REGION_85_WEIGHTS: dict[str, dict[str, float]] = {
    "face_head": {"bnd": 1.25, "delta_lap": 185.0, "rel_edge": 2.8, "anchor": 1.3, "max_delta": 0.032},
    "neck": {"bnd": 0.85, "delta_lap": 200.0, "rel_edge": 2.8, "anchor": 2.0, "max_delta": 0.025},
    "shoulders": {"bnd": 1.20, "delta_lap": 165.0, "rel_edge": 2.2, "anchor": 0.45, "max_delta": 0.045},
    "chest_torso": {"bnd": 0.04, "delta_lap": 260.0, "rel_edge": 4.0, "anchor": 18.0, "max_delta": 0.015},
    "abdomen_waist": {"bnd": 1.10, "delta_lap": 180.0, "rel_edge": 2.4, "anchor": 0.65, "max_delta": 0.035},
    "hips": {"bnd": 1.25, "delta_lap": 175.0, "rel_edge": 2.3, "anchor": 0.50, "max_delta": 0.045},
    "left_arm": {"bnd": 1.25, "delta_lap": 160.0, "rel_edge": 2.2, "anchor": 0.40, "max_delta": 0.045},
    "right_arm": {"bnd": 1.25, "delta_lap": 160.0, "rel_edge": 2.2, "anchor": 0.40, "max_delta": 0.045},
    "hands": {"bnd": 1.35, "delta_lap": 170.0, "rel_edge": 2.6, "anchor": 0.35, "max_delta": 0.045},
    "left_thigh": {"bnd": 1.20, "delta_lap": 160.0, "rel_edge": 2.2, "anchor": 0.40, "max_delta": 0.050},
    "right_thigh": {"bnd": 1.20, "delta_lap": 160.0, "rel_edge": 2.2, "anchor": 0.40, "max_delta": 0.050},
    "knees": {"bnd": 1.15, "delta_lap": 170.0, "rel_edge": 2.2, "anchor": 0.45, "max_delta": 0.045},
    "legs_feet": {"bnd": 1.15, "delta_lap": 175.0, "rel_edge": 2.4, "anchor": 0.45, "max_delta": 0.045},
}


@dataclass(frozen=True)
class AnatomicalTorsoMasks:
    """Anatomically constrained torso polygon, arm exclusion, and 4 waist/hip masks."""

    torso_polygon_mask: np.ndarray
    arm_exclusion_mask: np.ndarray
    torso_only_mask: np.ndarray
    sub_region_masks: dict[str, np.ndarray]
    sub_region_stats: dict[str, dict[str, Any]]
    leg_corridor_mask: np.ndarray


@dataclass(frozen=True)
class BoundaryRefinement85Result:
    """Complete output of Phase 8.5 anatomically constrained boundary refinement."""

    shape_base_mesh: MeshData
    baseline_mesh: MeshData
    input_84c_mesh: MeshData
    refined_mesh: MeshData
    subdivided_mesh: MeshData | None
    displacement_field: np.ndarray
    point_cloud: HumanPointCloud
    supervision: BoundarySupervision
    torso_masks: AnatomicalTorsoMasks
    hand_detection: HandDetectionResult
    head_roi_bbox: tuple[int, int, int, int]
    visible_vertex_mask: np.ndarray
    rim_vertex_mask: np.ndarray
    regions_13: dict[str, np.ndarray]
    metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]


def _lm_uv(pose_2d: list[Landmark2D], name: str) -> tuple[float, float] | None:
    idx = LANDMARK_NAME_TO_INDEX.get(name)
    if idx is not None and idx < len(pose_2d) and pose_2d[idx].in_image_bounds:
        return (pose_2d[idx].u_px, pose_2d[idx].v_px)
    return None


def _draw_capsule(mask: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], radius_px: int) -> None:
    cv2.line(
        mask.view(np.uint8),
        (int(round(p0[0])), int(round(p0[1]))),
        (int(round(p1[0])), int(round(p1[1]))),
        1,
        thickness=max(2, int(round(2 * radius_px))),
    )


def build_anatomical_torso_and_limb_masks(
    pose_landmarks_2d: list[Landmark2D],
    human_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    shape_base_mesh: MeshData,
) -> AnatomicalTorsoMasks:
    """Construct pose-polygon torso mask excluding arms/underarms + leg corridor mask."""
    h, w = human_mask.shape
    torso_poly = np.zeros((h, w), dtype=bool)
    arm_excl = np.zeros((h, w), dtype=bool)
    leg_corridor = np.zeros((h, w), dtype=bool)

    ls = _lm_uv(pose_landmarks_2d, "left_shoulder")
    rs = _lm_uv(pose_landmarks_2d, "right_shoulder")
    lh = _lm_uv(pose_landmarks_2d, "left_hip")
    rh = _lm_uv(pose_landmarks_2d, "right_hip")

    if ls and rs and lh and rh:
        sh_w = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
        pad_x = 0.08 * sh_w
        hip_drop = 0.35 * abs(0.5 * (lh[1] + rh[1]) - 0.5 * (ls[1] + rs[1]))
        # Quadrilateral: right_shoulder -> left_shoulder -> left_hip(extended) -> right_hip(extended)
        pts = np.array(
            [
                [rs[0] - pad_x, rs[1]],
                [ls[0] + pad_x, ls[1]],
                [lh[0] + 1.4 * pad_x, lh[1] + hip_drop],
                [rh[0] - 1.4 * pad_x, rh[1] + hip_drop],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(torso_poly.view(np.uint8), pts, 1)
    else:
        torso_poly = human_mask.copy()

    # Arm exclusion capsules (shoulder -> elbow -> wrist + hand span)
    for side in ("left", "right"):
        s = _lm_uv(pose_landmarks_2d, f"{side}_shoulder")
        e = _lm_uv(pose_landmarks_2d, f"{side}_elbow")
        wr = _lm_uv(pose_landmarks_2d, f"{side}_wrist")
        idx_lm = _lm_uv(pose_landmarks_2d, f"{side}_index")
        if s and e:
            arm_len = float(np.hypot(e[0] - s[0], e[1] - s[1]))
            r_arm = max(14, int(round(0.24 * arm_len)))
            # Start slightly lateral of shoulder joint to protect torso core while excluding underarm
            s_out = (s[0] + 0.18 * (e[0] - s[0]), s[1] + 0.18 * (e[1] - s[1]))
            _draw_capsule(arm_excl, s_out, e, r_arm)
            if wr:
                _draw_capsule(arm_excl, e, wr, max(12, int(round(0.85 * r_arm))))
                if idx_lm:
                    _draw_capsule(arm_excl, wr, idx_lm, max(12, int(round(0.95 * r_arm))))

    torso_only = human_mask & torso_poly & (~arm_excl)

    # Lower-leg & foot corridor mask (knee -> ankle -> heel -> foot_index)
    for side in ("left", "right"):
        kn = _lm_uv(pose_landmarks_2d, f"{side}_knee")
        an = _lm_uv(pose_landmarks_2d, f"{side}_ankle")
        hl = _lm_uv(pose_landmarks_2d, f"{side}_heel")
        ft = _lm_uv(pose_landmarks_2d, f"{side}_foot_index")
        if kn and an:
            shin_len = float(np.hypot(an[0] - kn[0], an[1] - kn[1]))
            r_leg = max(24, int(round(0.38 * shin_len)))
            _draw_capsule(leg_corridor, kn, an, r_leg)
            if hl:
                _draw_capsule(leg_corridor, an, hl, max(20, int(round(0.85 * r_leg))))
            if ft:
                _draw_capsule(leg_corridor, an, ft, max(20, int(round(0.90 * r_leg))))
    if not np.any(leg_corridor):
        leg_corridor = np.ones((h, w), dtype=bool)

    # 4 independent waist/hip observation masks & stats using torso_only
    def _j(name: str) -> np.ndarray:
        return shape_base_mesh.joints[SMPLX_JOINT_NAME_TO_INDEX[name]]

    y_sp2 = float(_j("spine2")[1])
    y_sp1 = float(_j("spine1")[1])
    y_pel = float(_j("pelvis")[1])
    y_hip = float(0.5 * (_j("left_hip")[1] + _j("right_hip")[1]))

    sub_bands = {
        "upper_abdomen": (y_sp2, y_sp1),
        "natural_waist": (y_sp1, 0.5 * (y_sp1 + y_pel)),
        "pelvis": (0.5 * (y_sp1 + y_pel), y_hip),
        "max_hip_width": (y_pel, y_hip + 0.08),
    }

    obs_valid_torso = torso_only & valid_depth_mask & (clean_depth_map > 0.1)
    tv, tu = np.nonzero(obs_valid_torso)
    tz = clean_depth_map[tv, tu]
    tx = (tu.astype(np.float32) - intrinsics.cx) * tz / intrinsics.fx
    ty = (tv.astype(np.float32) - intrinsics.cy) * tz / intrinsics.fy

    sub_masks: dict[str, np.ndarray] = {}
    sub_stats: dict[str, dict[str, Any]] = {}
    for b_name, (y0, y1) in sub_bands.items():
        m_sub = np.zeros((h, w), dtype=bool)
        sel = (ty >= y0) & (ty <= y1)
        if np.any(sel):
            m_sub[tv[sel], tu[sel]] = True
        sub_masks[b_name] = m_sub
        n_tot_band = int(np.count_nonzero(m_sub))
        if np.count_nonzero(sel) >= 15:
            xs_b, zs_b = tx[sel], tz[sel]
            sub_stats[b_name] = {
                "obs_points": n_tot_band,
                "obs_width_m": round(float(np.percentile(xs_b, 98) - np.percentile(xs_b, 2)), 4),
                "obs_front_z_m": round(float(np.percentile(zs_b, 25)), 4),
                "obs_median_z_m": round(float(np.median(zs_b)), 4),
            }
        else:
            sub_stats[b_name] = {"obs_points": n_tot_band, "obs_width_m": None, "obs_front_z_m": None, "obs_median_z_m": None}

    return AnatomicalTorsoMasks(
        torso_polygon_mask=torso_poly,
        arm_exclusion_mask=arm_excl,
        torso_only_mask=torso_only,
        sub_region_masks=sub_masks,
        sub_region_stats=sub_stats,
        leg_corridor_mask=leg_corridor,
    )


def select_roi_weighted_boundary_targets(
    supervision: BoundarySupervision,
    head_roi_bbox: tuple[int, int, int, int],
    hand_detection: HandDetectionResult,
    leg_corridor_mask: np.ndarray,
    lower_leg_v_start: int,
    max_targets: int = 1600,
) -> tuple[np.ndarray, np.ndarray]:
    """Select boundary targets with ROI-specific confidence thresholds (0.14 head/hands, 0.22 torso/legs)."""
    h, w = supervision.boundary_mask.shape
    low_thresh_roi = np.zeros((h, w), dtype=bool)
    hx0, hy0, hx1, hy1 = head_roi_bbox
    low_thresh_roi[max(0, hy0):min(h, hy1), max(0, hx0):min(w, hx1)] = True
    for h_res in (hand_detection.left, hand_detection.right):
        if h_res is not None:
            x0, y0, x1, y1 = h_res.roi_bbox
            low_thresh_roi[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = True

    conf = supervision.confidence_map
    keep = supervision.boundary_mask & (
        (low_thresh_roi & (conf >= 0.14)) | ((~low_thresh_roi) & (conf >= 0.22))
    )
    # Gate lower-leg boundary pixels by limb pose corridor to reject floor shadows
    lower_band = np.zeros((h, w), dtype=bool)
    lower_band[max(0, lower_leg_v_start):, :] = True
    keep &= (~lower_band) | leg_corridor_mask

    bv, bu = np.nonzero(keep)
    if bv.size > max_targets:
        step = max(1, bv.size // max_targets)
        bv, bu = bv[::step][:max_targets], bu[::step][:max_targets]
    if bv.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)
    uv = np.stack((bu, bv), axis=1).astype(np.float32)
    w_t = conf[bv, bu].astype(np.float32)
    return uv, w_t


def _estimate_self_intersections_bbox(vertices: np.ndarray, faces: np.ndarray, max_check_tris: int = 2000) -> int:
    """Fast conservative proxy for non-adjacent near-coincident triangle centroid/AABB overlaps."""
    # Check flipped/inverted normal pairs among adjacent triangles as fast mesh-fold proxy
    fa, fb = _build_face_adjacency(faces)
    if fa.size == 0:
        return 0
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_n = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fn_n, 1e-10)
    dots = np.sum(fn[fa] * fn[fb], axis=1)
    # Adjacent faces folding completely back on themselves (< -0.85) indicate local self-folding
    return int(np.count_nonzero(dots < -0.85))


def evaluate_metrics_85(
    mesh: MeshData,
    baseline_mesh: MeshData,
    shape_base_mesh: MeshData,
    supervision: BoundarySupervision,
    torso_masks: AnatomicalTorsoMasks,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    regions_13: dict[str, np.ndarray],
    hand_detection: HandDetectionResult,
    intrinsics: CameraIntrinsics,
) -> dict[str, Any]:
    """Compute global, regional, waist, per-hand, and geometry metrics under identical conditions."""
    z_exact = rasterize_exact_depth_buffer(mesh.vertices, mesh.faces, intrinsics)
    sil = z_exact > 0.1
    clean_sil = supervision.clean_silhouette

    tp = int(np.count_nonzero(sil & clean_sil))
    fp = int(np.count_nonzero(sil & (~clean_sil)))
    fn = int(np.count_nonzero((~sil) & clean_sil))
    prec = round(float(tp / max(tp + fp, 1)), 4)
    rec = round(float(tp / max(tp + fn, 1)), 4)
    iou = compute_silhouette_iou(sil, clean_sil)

    contours_m, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mesh_bnd = np.zeros_like(sil)
    cv2.drawContours(mesh_bnd.view(np.uint8), contours_m, -1, 1, 1)
    dt_to_mesh = cv2.distanceTransform((~mesh_bnd).astype(np.uint8), cv2.DIST_L2, 5)
    dt_to_mask = cv2.distanceTransform((~supervision.boundary_mask).astype(np.uint8), cv2.DIST_L2, 5)
    b_dists = dt_to_mesh[supervision.boundary_mask]
    m_dists = dt_to_mask[mesh_bnd]

    both = valid_depth_mask & sil & (clean_depth_map > 0.1)
    d_err = np.abs(z_exact[both] - clean_depth_map[both]) if np.any(both) else np.empty((0,), dtype=np.float32)

    pix_reg = _build_pixel_region_map(
        baseline_mesh, clean_sil & (clean_depth_map > 0.1), clean_depth_map, intrinsics
    )
    regional: dict[str, Any] = {}
    for g_name, sub_keys in EIGHT_REGIONS_MAP.items():
        g_mask = np.zeros_like(clean_sil)
        for sk in sub_keys:
            g_mask |= pix_reg[sk]
        n_tot = int(np.count_nonzero(g_mask))
        n_hit = int(np.count_nonzero(g_mask & sil))
        g_bnd = (cv2.dilate(g_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & supervision.boundary_mask
        g_bd = dt_to_mesh[g_bnd]
        r_both = valid_depth_mask & sil & g_mask & (clean_depth_map > 0.1)
        r_d = np.abs(z_exact[r_both] - clean_depth_map[r_both]) if np.any(r_both) else np.empty((0,), dtype=np.float32)
        regional[g_name] = {
            "mask_pixels": n_tot,
            "mesh_recall_pct": round(100.0 * n_hit / max(n_tot, 1), 1),
            "median_bnd_dist_px": round(float(np.median(g_bd)), 2) if g_bd.size else 0.0,
            "p90_bnd_dist_px": round(float(np.percentile(g_bd, 90)), 2) if g_bd.size else 0.0,
            "depth_mae_mm": round(float(np.mean(r_d) * 1000.0), 2) if r_d.size else None,
        }

    # Waist & hip comparison vs torso-only observed measurements
    def _j(name: str) -> np.ndarray:
        return shape_base_mesh.joints[SMPLX_JOINT_NAME_TO_INDEX[name]]

    y_sp2, y_sp1 = float(_j("spine2")[1]), float(_j("spine1")[1])
    y_pel, y_hip = float(_j("pelvis")[1]), float(0.5 * (_j("left_hip")[1] + _j("right_hip")[1]))
    sub_bands = {
        "upper_abdomen": (y_sp2, y_sp1),
        "natural_waist": (y_sp1, 0.5 * (y_sp1 + y_pel)),
        "pelvis": (0.5 * (y_sp1 + y_pel), y_hip),
        "max_hip_width": (y_pel, y_hip + 0.08),
    }
    torso_verts_mask = regions_13["chest_torso"] | regions_13["abdomen_waist"] | regions_13["hips"] | regions_13["left_thigh"] | regions_13["right_thigh"]
    waist_cmp: dict[str, Any] = {}
    for b_name, (y0, y1) in sub_bands.items():
        vm = torso_verts_mask & (mesh.vertices[:, 1] >= y0) & (mesh.vertices[:, 1] <= y1)
        vs = mesh.vertices[vm]
        obs_s = torso_masks.sub_region_stats[b_name]
        waist_cmp[b_name] = {
            "obs_width_m": obs_s["obs_width_m"],
            "mesh_width_m": round(float(np.percentile(vs[:, 0], 98) - np.percentile(vs[:, 0], 2)), 4) if vs.shape[0] >= 5 else None,
            "obs_front_z_m": obs_s["obs_front_z_m"],
            "mesh_front_z_m": round(float(np.percentile(vs[:, 2], 15)), 4) if vs.shape[0] >= 5 else None,
            "obs_points": obs_s["obs_points"],
        }

    # Per-hand diagnostics
    hands_eval: dict[str, Any] = {}
    for side, h_res in (("left", hand_detection.left), ("right", hand_detection.right)):
        if h_res is None:
            continue
        x0, y0, x1, y1 = h_res.roi_bbox
        roi_m = np.zeros_like(clean_sil)
        roi_m[y0:y1, x0:x1] = True
        gt_h = clean_sil & roi_m
        hs = sil & roi_m
        htp = int(np.count_nonzero(hs & gt_h))
        hfp = int(np.count_nonzero(hs & (~gt_h)))
        hfn = int(np.count_nonzero((~hs) & gt_h))
        assoc = build_hand_joint_vertex_associations(
            shape_base_mesh, regions_13,
            HandDetectionResult(left=h_res if side == "left" else None, right=h_res if side == "right" else None, inference_time_ms=0.0),
            k_nearest=6,
        )
        e2d, e3d = [], []
        for item in assoc:
            pos = np.sum(item["weights"][:, None] * mesh.vertices[item["v_ids"]], axis=0)
            zs = max(float(pos[2]), 0.2)
            u_p = intrinsics.fx * (pos[0] / zs) + intrinsics.cx
            v_p = intrinsics.fy * (pos[1] / zs) + intrinsics.cy
            e2d.append(float(np.hypot(u_p - item["u_px"], v_p - item["v_px"])))
            if item["xyz_cam"] is not None:
                e3d.append(float(np.linalg.norm(pos - np.asarray(item["xyz_cam"]))))
        hands_eval[side] = {
            "detected": h_res.detected,
            "valid_depth_count": h_res.valid_depth_count,
            "valid_depth_pct": round(100.0 * h_res.valid_depth_count / max(len(h_res.landmarks), 1), 1),
            "reproj_2d_mean_px": round(float(np.mean(e2d)), 2) if e2d else None,
            "err_3d_mean_mm": round(float(np.mean(e3d) * 1000.0), 2) if e3d else None,
            "silhouette_precision": round(float(htp / max(htp + hfp, 1)), 4),
            "silhouette_recall": round(float(htp / max(htp + hfn, 1)), 4),
        }

    edges = np.unique(
        np.sort(np.vstack((mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]])), axis=1),
        axis=0,
    )
    dv = mesh.vertices - baseline_mesh.vertices
    nbr_jump_mm = np.linalg.norm(dv[edges[:, 0]] - dv[edges[:, 1]], axis=1) * 1000.0

    return {
        "silhouette_iou": iou,
        "silhouette_precision": prec,
        "silhouette_recall": rec,
        "boundary_precision_1px": round(float(np.mean(m_dists <= 1.0)), 4) if m_dists.size else 0.0,
        "boundary_recall_1px": round(float(np.mean(b_dists <= 1.0)), 4) if b_dists.size else 0.0,
        "boundary_precision_3px": round(float(np.mean(m_dists <= 3.0)), 4) if m_dists.size else 0.0,
        "boundary_recall_3px": round(float(np.mean(b_dists <= 3.0)), 4) if b_dists.size else 0.0,
        "boundary_precision_5px": round(float(np.mean(m_dists <= 5.0)), 4) if m_dists.size else 0.0,
        "boundary_recall_5px": round(float(np.mean(b_dists <= 5.0)), 4) if b_dists.size else 0.0,
        "median_mask_to_mesh_dist_px": round(float(np.median(b_dists)), 2) if b_dists.size else 0.0,
        "p90_mask_to_mesh_dist_px": round(float(np.percentile(b_dists, 90)), 2) if b_dists.size else 0.0,
        "depth_mae_m": round(float(np.mean(d_err)), 5) if d_err.size else None,
        "depth_rmse_m": round(float(np.sqrt(np.mean(d_err**2))), 5) if d_err.size else None,
        "valid_depth_count": int(np.count_nonzero(both)),
        "nbr_jump_mean_mm": round(float(np.mean(nbr_jump_mm)), 2),
        "nbr_jump_p95_mm": round(float(np.percentile(nbr_jump_mm, 95)), 2),
        "nbr_jump_max_mm": round(float(np.max(nbr_jump_mm)), 2),
        "self_fold_count": _estimate_self_intersections_bbox(mesh.vertices, mesh.faces),
        "waist_hips": waist_cmp,
        "hands": hands_eval,
        "regional": regional,
    }


def refine_silhouette_boundary_85(
    shape_base_mesh: MeshData,
    baseline_mesh: MeshData,
    input_84c_mesh: MeshData,
    frame: RGBDFrame,
    completed_mask: np.ndarray,
    prob_map: np.ndarray | None,
    pose_landmarks_2d: list[Landmark2D],
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    hand_estimator: HandEstimator | None = None,
    mesh_84b: MeshData | None = None,
    iterations: int = 60,
    lr: float = 0.0018,
    w_depth: float = 28.0,
    w_landmark: float = 0.08,
    w_hand: float = 1.3,
    w_waist_width: float = 0.35,
    w_silhouette: float = 2.2,
    w_boundary: float = 1.45,
    w_delta_laplacian: float = 2.4,
    w_edge: float = 2.0,
    w_shape_prior: float = 0.65,
    generate_subdivided: bool = True,
) -> BoundaryRefinement85Result:
    """Run Phase 8.5 anatomically constrained boundary correction from 8.4C mesh."""
    tracemalloc.start()
    t_total0 = time.perf_counter()
    validate_mesh_data(shape_base_mesh)
    validate_mesh_data(baseline_mesh)
    validate_mesh_data(input_84c_mesh)
    device = torch.device("cpu")

    t_obs0 = time.perf_counter()
    point_cloud = build_clean_human_point_cloud(
        frame=frame,
        human_mask=completed_mask,
        realsense_3d_landmarks=realsense_3d_landmarks,
        config=opt_config,
        initial_mesh=input_84c_mesh,
    )
    supervision = build_boundary_confidence_map(
        prob_map=prob_map,
        completed_mask=completed_mask,
        depth_raw=frame.depth_raw,
        depth_scale=frame.depth_scale,
        valid_depth_mask=point_cloud.valid_mask,
        clean_depth_map=point_cloud.clean_depth_map,
        pose_landmarks_2d=pose_landmarks_2d,
        hole_dilation_px=opt_config.silhouette_hole_dilation_px,
    )
    torso_masks = build_anatomical_torso_and_limb_masks(
        pose_landmarks_2d=pose_landmarks_2d,
        human_mask=supervision.clean_silhouette,
        clean_depth_map=point_cloud.clean_depth_map,
        valid_depth_mask=point_cloud.valid_mask,
        intrinsics=frame.intrinsics,
        shape_base_mesh=shape_base_mesh,
    )
    obs_time_s = round(time.perf_counter() - t_obs0, 3)

    est = hand_estimator or HandEstimator()
    hand_det = est.estimate_hands(frame, pose_landmarks_2d, point_cloud.clean_depth_map, point_cloud.valid_mask)
    regions_13 = partition_13_anatomical_regions(shape_base_mesh)
    hand_assoc = build_hand_joint_vertex_associations(shape_base_mesh, regions_13, hand_det, k_nearest=6)

    h, w = frame.depth_raw.shape
    head_roi_bbox = extract_head_roi_from_pose(pose_landmarks_2d, w, h)
    # Determine lower-leg pixel start from knee landmarks
    l_kn = _lm_uv(pose_landmarks_2d, "left_knee")
    r_kn = _lm_uv(pose_landmarks_2d, "right_knee")
    lower_v_start = int(min([p[1] for p in (l_kn, r_kn) if p is not None], default=int(h * 0.65)))

    target_uv_np, target_w_np = select_roi_weighted_boundary_targets(
        supervision=supervision,
        head_roi_bbox=head_roi_bbox,
        hand_detection=hand_det,
        leg_corridor_mask=torso_masks.leg_corridor_mask,
        lower_leg_v_start=lower_v_start,
    )
    target_uv_t = torch.from_numpy(target_uv_np).to(device)
    target_w_t = torch.from_numpy(target_w_np).to(device)

    obs_depth_t = torch.from_numpy(point_cloud.clean_depth_map).to(device).view(1, 1, h, w)
    obs_valid_t = torch.from_numpy(point_cloud.valid_mask.astype(np.float32)).to(device).view(1, 1, h, w)
    dt_norm_t = torch.from_numpy(supervision.dt_outside_norm).to(device).view(1, 1, h, w)
    dt_px_t = dt_norm_t * 50.0

    v_base_np = shape_base_mesh.vertices.astype(np.float32)
    v_base_t = torch.from_numpy(v_base_np).to(device)
    laplacian_t, edges_np, base_edge_len_t = build_graph_laplacian(
        v_base_np.shape[0], shape_base_mesh.faces, v_base_np, device
    )
    e0_t = torch.tensor(edges_np[:, 0], dtype=torch.long, device=device)
    e1_t = torch.tensor(edges_np[:, 1], dtype=torch.long, device=device)
    inv_base_len_t = 1.0 / torch.clamp(base_edge_len_t, min=0.002)

    faces_t = torch.tensor(shape_base_mesh.faces, dtype=torch.long, device=device)
    v0_b, v1_b, v2_b = v_base_t[faces_t[:, 0]], v_base_t[faces_t[:, 1]], v_base_t[faces_t[:, 2]]
    base_areas_safe_t = torch.clamp(
        0.5 * torch.norm(torch.cross(v1_b - v0_b, v2_b - v0_b, dim=1), dim=1), min=1e-7
    )
    fa_np, fb_np = _build_face_adjacency(shape_base_mesh.faces)
    fa_t = torch.tensor(fa_np, dtype=torch.long, device=device)
    fb_t = torch.tensor(fb_np, dtype=torch.long, device=device)

    vis_np, _, _ = compute_visible_vertex_mask(
        input_84c_mesh.vertices, input_84c_mesh.faces, frame.intrinsics, opt_config.occlusion_tolerance_m
    )
    rim_np = identify_silhouette_rim_vertices(input_84c_mesh.vertices, input_84c_mesh.faces, vis_np, edges_np)
    vis_mask_t = torch.from_numpy(vis_np).to(device)
    rim_mask_t = torch.from_numpy(rim_np).to(device)
    hidden_mask_t = ~vis_mask_t
    face_mask_t = torch.from_numpy(identify_face_protection_mask(shape_base_mesh, radius_m=0.13)).to(device)
    waist_vis_t = torch.from_numpy(regions_13["abdomen_waist"] & vis_np).to(device)

    n_verts = v_base_np.shape[0]
    w_bnd_np = np.ones(n_verts, dtype=np.float32)
    w_dlap_np = np.full(n_verts, 175.0, dtype=np.float32)
    w_edge_np = np.full(n_verts, 2.3, dtype=np.float32)
    w_anc_np = np.full(n_verts, 0.5, dtype=np.float32)
    max_delta_np = np.full(n_verts, 0.045, dtype=np.float32)
    for r_name, r_mask in regions_13.items():
        rw = REGION_85_WEIGHTS[r_name]
        w_bnd_np[r_mask] = rw["bnd"]
        w_dlap_np[r_mask] = rw["delta_lap"]
        w_edge_np[r_mask] = rw["rel_edge"]
        w_anc_np[r_mask] = rw["anchor"]
        max_delta_np[r_mask] = rw["max_delta"]

    w_bnd_t = torch.from_numpy(_smooth_vertex_weights(w_bnd_np, edges_np, 1)).to(device)
    w_dlap_t = torch.from_numpy(_smooth_vertex_weights(w_dlap_np, edges_np, 1)).to(device)
    w_edge_v_t = torch.from_numpy(_smooth_vertex_weights(w_edge_np, edges_np, 1)).to(device)
    w_edge_e_t = 0.5 * (w_edge_v_t[e0_t] + w_edge_v_t[e1_t])
    w_anc_t = torch.from_numpy(_smooth_vertex_weights(w_anc_np, edges_np, 1)).to(device)
    max_delta_t = torch.from_numpy(max_delta_np).to(device).unsqueeze(-1)

    disp_84c_np = (input_84c_mesh.vertices - v_base_np).astype(np.float32)
    disp_84c_t = torch.from_numpy(disp_84c_np).to(device)
    disp_base_t = torch.from_numpy((baseline_mesh.vertices - v_base_np).astype(np.float32)).to(device)
    disp = torch.tensor(disp_84c_np, dtype=torch.float32, device=device, requires_grad=True)

    nat_waist_obs_w = torso_masks.sub_region_stats["natural_waist"]["obs_width_m"]
    optimizer = torch.optim.Adam([disp], lr=lr)
    loss_history: list[dict[str, Any]] = []
    t_opt0 = time.perf_counter()

    for step in range(iterations):
        optimizer.zero_grad()
        v_def = v_base_t + disp
        delta_from_base = disp - disp_base_t
        delta_step = disp - disp_84c_t

        l_depth, _ = compute_depth_loss_and_stats(
            v_def, vis_mask_t, obs_depth_t, obs_valid_t, frame.intrinsics,
            max_correspondence_m=0.14, huber_beta_m=0.018,
        )
        l_sil = compute_silhouette_loss(v_def, dt_norm_t, frame.intrinsics)
        l_bnd = compute_coherent_boundary_loss_84c(
            v_def, rim_mask_t, target_uv_t, target_w_t, w_bnd_t, dt_px_t, frame.intrinsics,
            max_pull_px=30.0, huber_beta_px=3.5,
        )
        l_hand, _ = compute_hand_landmark_loss(v_def, hand_assoc, frame.intrinsics)

        # Lateral X-width only on torso-only natural waist (zero Z pull!)
        if nat_waist_obs_w is not None and torch.any(waist_vis_t):
            wv = v_def[waist_vis_t]
            pred_w = torch.max(wv[:, 0]) - torch.min(wv[:, 0])
            l_waist_w = F.smooth_l1_loss(pred_w, torch.tensor(nat_waist_obs_w, device=device), beta=0.02)
        else:
            l_waist_w = torch.tensor(0.0, device=device)

        edge_vecs = v_def[e0_t] - v_def[e1_t]
        edge_lens = torch.sqrt(torch.sum(edge_vecs**2, dim=1) + 1e-10)
        l_rel_edge = torch.mean(w_edge_e_t * (((edge_lens - base_edge_len_t) * inv_base_len_t) ** 2))
        lap_delta = torch.sparse.mm(laplacian_t, delta_from_base)
        l_delta_lap = torch.mean(w_dlap_t.unsqueeze(-1) * (lap_delta**2))

        fv0, fv1, fv2 = v_def[faces_t[:, 0]], v_def[faces_t[:, 1]], v_def[faces_t[:, 2]]
        f_cross = torch.cross(fv1 - fv0, fv2 - fv0, dim=1)
        f_areas = 0.5 * torch.sqrt(torch.sum(f_cross**2, dim=1) + 1e-16)
        l_tri_area = torch.mean(F.relu(0.40 - (f_areas / base_areas_safe_t)) ** 2)

        f_normals = f_cross / torch.clamp(2.0 * f_areas.unsqueeze(-1), min=1e-8)
        l_normal = (
            torch.mean(1.0 - torch.sum(f_normals[fa_t] * f_normals[fb_t], dim=1))
            if fa_t.numel() > 0 else torch.tensor(0.0, device=device)
        )

        l_hidden = torch.mean(delta_from_base[hidden_mask_t] ** 2) if torch.any(hidden_mask_t) else torch.tensor(0.0, device=device)
        l_face_z = torch.mean(delta_from_base[face_mask_t, 2] ** 2) if torch.any(face_mask_t) else torch.tensor(0.0, device=device)
        l_prior = torch.mean(w_anc_t.unsqueeze(-1) * (delta_step**2))

        total_loss = (
            w_depth * l_depth
            + w_landmark * l_face_z
            + w_hand * l_hand
            + w_waist_width * l_waist_w
            + w_silhouette * l_sil
            + w_boundary * l_bnd
            + w_delta_laplacian * l_delta_lap
            + w_edge * l_rel_edge
            + w_shape_prior * l_prior
            + 8.0 * l_tri_area
            + 0.12 * l_normal
            + 30.0 * l_hidden
        )

        if not torch.isfinite(total_loss):
            break
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([disp], max_norm=0.8)
        optimizer.step()

        with torch.no_grad():
            d_now = disp - disp_base_t
            d_norms = torch.norm(d_now, dim=1, keepdim=True)
            scale = torch.clamp(max_delta_t / torch.clamp(d_norms, min=1e-8), max=1.0)
            disp.copy_(disp_base_t + d_now * scale)

        loss_history.append({
            "step": step,
            "total": round(float(total_loss.item()), 5),
            "depth": round(float(l_depth.item()), 5),
            "boundary": round(float(l_bnd.item()), 5),
            "hand": round(float(l_hand.item()), 5),
            "waist_w": round(float(l_waist_w.item()), 5),
        })

    opt_time_s = round(time.perf_counter() - t_opt0, 3)

    with torch.no_grad():
        disp_np = disp.detach().cpu().numpy().astype(np.float32)
        v_ref_np = (v_base_np + disp_np).astype(np.float32)
        lap_r = float(torch.mean(torch.sparse.mm(laplacian_t, disp) ** 2).item())

    refined_mesh = MeshData(
        vertices=v_ref_np,
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )
    validate_mesh_data(refined_mesh)

    res_audit = assess_mesh_resolution(refined_mesh, regions_13)
    coarse_mask = regions_13["abdomen_waist"] | regions_13["hips"] | regions_13["legs_feet"]
    sub_mesh = subdivide_coarse_regions(refined_mesh, coarse_mask) if generate_subdivided else None

    m_base = evaluate_metrics_85(
        baseline_mesh, baseline_mesh, shape_base_mesh, supervision, torso_masks,
        point_cloud.clean_depth_map, point_cloud.valid_mask, regions_13, hand_det, frame.intrinsics,
    )
    m_84b = (
        evaluate_metrics_85(
            mesh_84b, baseline_mesh, shape_base_mesh, supervision, torso_masks,
            point_cloud.clean_depth_map, point_cloud.valid_mask, regions_13, hand_det, frame.intrinsics,
        )
        if mesh_84b is not None else None
    )
    m_84c = evaluate_metrics_85(
        input_84c_mesh, baseline_mesh, shape_base_mesh, supervision, torso_masks,
        point_cloud.clean_depth_map, point_cloud.valid_mask, regions_13, hand_det, frame.intrinsics,
    )
    m_85 = evaluate_metrics_85(
        refined_mesh, baseline_mesh, shape_base_mesh, supervision, torso_masks,
        point_cloud.clean_depth_map, point_cloud.valid_mask, regions_13, hand_det, frame.intrinsics,
    )
    q_85 = audit_mesh_geometry(shape_base_mesh, refined_mesh, disp_np, lap_r)

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics = {
        "timing": {
            "observation_extraction_sec": obs_time_s,
            "hand_inference_ms": hand_det.inference_time_ms,
            "optimization_sec": opt_time_s,
            "total_sec": round(time.perf_counter() - t_total0, 3),
            "peak_memory_mb": round(peak_mem_bytes / (1024.0 * 1024.0), 2),
        },
        "weights": {
            "w_depth": w_depth, "w_landmark": w_landmark, "w_hand": w_hand,
            "w_waist_width": w_waist_width, "w_silhouette": w_silhouette,
            "w_boundary": w_boundary, "w_delta_laplacian": w_delta_laplacian,
            "w_edge": w_edge, "w_shape_prior": w_shape_prior,
        },
        "baseline": m_base,
        "refined_84b": m_84b,
        "refined_84c": m_84c,
        "refined_85": m_85,
        "mesh_quality_85": q_85,
        "mesh_resolution_audit": res_audit,
        "subdivided_topology": {
            "vertices": int(sub_mesh.vertices.shape[0]), "faces": int(sub_mesh.faces.shape[0]),
        } if sub_mesh is not None else None,
    }
    logger.info(
        "Phase 8.5 finished in %.2fs | recall: %.4f->%.4f | depth_mae: %s->%s | max_nbr_jump: %.2fmm",
        metrics["timing"]["total_sec"],
        m_84c["silhouette_recall"], m_85["silhouette_recall"],
        m_84c["depth_mae_m"], m_85["depth_mae_m"],
        m_85["nbr_jump_max_mm"],
    )
    return BoundaryRefinement85Result(
        shape_base_mesh=shape_base_mesh,
        baseline_mesh=baseline_mesh,
        input_84c_mesh=input_84c_mesh,
        refined_mesh=refined_mesh,
        subdivided_mesh=sub_mesh,
        displacement_field=disp_np,
        point_cloud=point_cloud,
        supervision=supervision,
        torso_masks=torso_masks,
        hand_detection=hand_det,
        head_roi_bbox=head_roi_bbox,
        visible_vertex_mask=vis_np,
        rim_vertex_mask=rim_np,
        regions_13=regions_13,
        metrics=metrics,
        loss_history=loss_history,
    )
