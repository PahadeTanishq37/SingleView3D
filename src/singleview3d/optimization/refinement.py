"""Phase 6.1 refinement: depth-consistent silhouette, fair fixed evaluation, and anatomy."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from singleview3d.camera import CameraIntrinsics
from singleview3d.optimization.depth_alignment import HumanPointCloud
from singleview3d.optimization.loss_functions import compute_silhouette_iou
from singleview3d.optimization.visibility import rasterize_mesh_depth_and_silhouette
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import (
    SMPLX_JOINT_NAME_TO_INDEX,
    MeshData,
    project_joints_to_image,
)


def build_depth_consistent_silhouette(
    human_mask: np.ndarray,
    depth_raw: np.ndarray,
    clean_depth_valid_mask: np.ndarray,
    hole_dilation_px: int = 12,
) -> tuple[np.ndarray, dict[str, int]]:
    """Refine human_mask by removing confirmed background depth leakage.

    Preserves valid human extremities that have zero/missing depth near the
    clean foreground depth region, while rejecting pixels whose measured
    RealSense depth was flagged as background/outlier.
    """
    if human_mask.shape != depth_raw.shape or human_mask.shape != clean_depth_valid_mask.shape:
        raise ValueError("All masks and depth_raw must have identical (H, W) shapes.")

    if hole_dilation_px > 0 and np.any(clean_depth_valid_mask):
        k = 2 * hole_dilation_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        near_clean = cv2.dilate(clean_depth_valid_mask.astype(np.uint8), kernel) > 0
    else:
        near_clean = clean_depth_valid_mask

    zero_depth_near_body = human_mask & (depth_raw == 0) & near_clean
    refined_mask = clean_depth_valid_mask | zero_depth_near_body

    # Keep the primary connected component overlapping the clean depth foreground.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        refined_mask.astype(np.uint8), connectivity=8
    )
    if num_labels > 1:
        best_label = 0
        best_overlap = -1
        for lid in range(1, num_labels):
            overlap = int(np.count_nonzero((labels == lid) & clean_depth_valid_mask))
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = lid
        if best_label > 0:
            refined_mask = labels == best_label

    raw_px = int(np.count_nonzero(human_mask))
    refined_px = int(np.count_nonzero(refined_mask))
    return refined_mask, {
        "raw_mask_pixels": raw_px,
        "refined_mask_pixels": refined_px,
        "removed_leakage_pixels": max(0, raw_px - refined_px),
    }


def build_fixed_evaluation_set(
    point_cloud: HumanPointCloud,
    max_points: int = 4000,
) -> dict[str, np.ndarray]:
    """Create a deterministic fixed set of (v, u, z_obs) evaluation pixels."""
    v_idx, u_idx = np.nonzero(point_cloud.valid_mask)
    if v_idx.size == 0:
        return {
            "v_idx": np.empty((0,), dtype=np.int32),
            "u_idx": np.empty((0,), dtype=np.int32),
            "z_obs": np.empty((0,), dtype=np.float32),
        }

    step = max(1, v_idx.size // max_points)
    v_sub = v_idx[::step].astype(np.int32)
    u_sub = u_idx[::step].astype(np.int32)
    z_sub = point_cloud.clean_depth_map[v_sub, u_sub].astype(np.float32)
    return {"v_idx": v_sub, "u_idx": u_sub, "z_obs": z_sub}


def _depth_error_stats(z_pred: np.ndarray, z_obs: np.ndarray) -> dict[str, Any]:
    if z_pred.size == 0:
        return {"count": 0, "mae_m": None, "median_ae_m": None, "rmse_m": None}
    err = np.abs(z_pred - z_obs)
    return {
        "count": int(err.size),
        "mae_m": round(float(np.mean(err)), 5),
        "median_ae_m": round(float(np.median(err)), 5),
        "rmse_m": round(float(np.sqrt(np.mean(err**2))), 5),
    }


def evaluate_models_on_fixed_set(
    models: dict[str, MeshData],
    fixed_eval_set: dict[str, np.ndarray],
    eval_silhouette: np.ndarray,
    raw_mask: np.ndarray,
    landmarks_2d: list[Landmark2D],
    intrinsics: CameraIntrinsics,
) -> dict[str, Any]:
    """Fairly evaluate multiple meshes on identical fixed pixels, silhouette, and landmarks."""
    v_idx = fixed_eval_set["v_idx"]
    u_idx = fixed_eval_set["u_idx"]
    z_obs = fixed_eval_set["z_obs"]

    pred_depths: dict[str, np.ndarray] = {}
    pred_sils: dict[str, np.ndarray] = {}
    shared_valid = np.ones(v_idx.shape[0], dtype=bool)

    for name, mesh in models.items():
        d_buf, sil = rasterize_mesh_depth_and_silhouette(
            mesh.vertices, mesh.faces, intrinsics
        )
        sampled = d_buf[v_idx, u_idx]
        pred_depths[name] = sampled
        pred_sils[name] = sil
        shared_valid &= sampled > 0.1

    results: dict[str, Any] = {
        "fixed_eval_total_pixels": int(v_idx.size),
        "shared_intersection_pixels": int(np.count_nonzero(shared_valid)),
        "models": {},
    }

    for name, mesh in models.items():
        sampled = pred_depths[name]
        model_valid = sampled > 0.1
        reproj = project_joints_to_image(mesh.joints, landmarks_2d, intrinsics)
        results["models"][name] = {
            "shared_intersection_depth": _depth_error_stats(
                sampled[shared_valid], z_obs[shared_valid]
            ),
            "model_covered_depth": _depth_error_stats(
                sampled[model_valid], z_obs[model_valid]
            ),
            "silhouette_iou_depth_consistent": compute_silhouette_iou(
                pred_sils[name], eval_silhouette
            ),
            "silhouette_iou_raw_mask": compute_silhouette_iou(
                pred_sils[name], raw_mask
            ),
            "mean_2d_error_px": reproj["mean_error_px"],
            "median_2d_error_px": reproj["median_error_px"],
            "max_2d_error_px": reproj["max_error_px"],
        }

    return results


def _joint_dist(joints: np.ndarray, name_a: str, name_b: str) -> float:
    a = joints[SMPLX_JOINT_NAME_TO_INDEX[name_a]]
    b = joints[SMPLX_JOINT_NAME_TO_INDEX[name_b]]
    return float(np.linalg.norm(a - b))


def compute_anatomical_metrics(mesh: MeshData) -> dict[str, float]:
    """Compute segment lengths and height from SMPL-X joints/vertices (in metres)."""
    j = mesh.joints
    sh_mid = 0.5 * (
        j[SMPLX_JOINT_NAME_TO_INDEX["left_shoulder"]]
        + j[SMPLX_JOINT_NAME_TO_INDEX["right_shoulder"]]
    )
    hip_mid = 0.5 * (
        j[SMPLX_JOINT_NAME_TO_INDEX["left_hip"]]
        + j[SMPLX_JOINT_NAME_TO_INDEX["right_hip"]]
    )
    height_m = float(np.max(mesh.vertices[:, 1]) - np.min(mesh.vertices[:, 1]))

    return {
        "shoulder_width_m": round(_joint_dist(j, "left_shoulder", "right_shoulder"), 4),
        "hip_width_m": round(_joint_dist(j, "left_hip", "right_hip"), 4),
        "torso_length_m": round(float(np.linalg.norm(sh_mid - hip_mid)), 4),
        "left_upper_arm_m": round(_joint_dist(j, "left_shoulder", "left_elbow"), 4),
        "right_upper_arm_m": round(_joint_dist(j, "right_shoulder", "right_elbow"), 4),
        "left_forearm_m": round(_joint_dist(j, "left_elbow", "left_wrist"), 4),
        "right_forearm_m": round(_joint_dist(j, "right_elbow", "right_wrist"), 4),
        "left_thigh_m": round(_joint_dist(j, "left_hip", "left_knee"), 4),
        "right_thigh_m": round(_joint_dist(j, "right_hip", "right_knee"), 4),
        "left_lower_leg_m": round(_joint_dist(j, "left_knee", "left_ankle"), 4),
        "right_lower_leg_m": round(_joint_dist(j, "right_knee", "right_ankle"), 4),
        "body_height_m": round(height_m, 4),
    }


def compare_anatomical_stability(
    baseline: dict[str, float],
    candidate: dict[str, float],
    max_rel_change: float = 0.10,
) -> dict[str, Any]:
    """Compare anatomical segment lengths against a baseline and flag >10% drift."""
    deltas: dict[str, dict[str, float]] = {}
    flagged: list[str] = []
    for key, base_val in baseline.items():
        cand_val = candidate[key]
        diff = cand_val - base_val
        rel = abs(diff) / max(base_val, 1e-6)
        deltas[key] = {
            "baseline_m": base_val,
            "candidate_m": cand_val,
            "diff_m": round(diff, 4),
            "rel_change_pct": round(rel * 100.0, 2),
        }
        if rel > max_rel_change:
            flagged.append(key)

    return {
        "stable": len(flagged) == 0,
        "flagged_segments": flagged,
        "segments": deltas,
    }
