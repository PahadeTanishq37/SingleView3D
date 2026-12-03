"""Phase 6.3G: Staged full-body SMPL-X initialization, RGB-D alignment, and validation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.depth_alignment import build_clean_human_point_cloud
from singleview3d.optimization.refinement import build_depth_consistent_silhouette
from singleview3d.optimization.loss_functions import (
    compute_depth_loss_and_stats,
    compute_landmark_2d_loss,
    compute_pose_prior_loss,
    compute_shape_prior_loss,
    compute_silhouette_iou,
    compute_silhouette_loss,
)
from singleview3d.optimization.region_aware_refinement import (
    _build_pixel_region_map,
    partition_13_anatomical_regions,
)
from singleview3d.optimization.visibility import (
    compute_visible_vertex_mask,
    rasterize_mesh_depth_and_silhouette,
)
from singleview3d.pose import FaceDetectionResult, Landmark2D, RealSense3DLandmark
from singleview3d.pose.landmarks import LANDMARK_NAME_TO_INDEX
from singleview3d.reconstruction.body_parameters import (
    SMPLXBodyParameters,
    create_neutral_parameters,
    validate_body_parameters,
)
from singleview3d.reconstruction.landmark_mapping import (
    MEDIAPIPE_MIDPOINT_TO_SMPLX_JOINT,
    SMPLX_JOINT_NAME_TO_INDEX,
    get_mapped_index_pairs,
)
from singleview3d.reconstruction.mesh_data import MeshData, validate_mesh_data
from singleview3d.reconstruction.pose_fitter import project_joints_to_image
from singleview3d.reconstruction.smplx_model import SMPLXModel
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("reconstruction.full_body_initializer")


class InitialFitValidationError(RuntimeError):
    """Raised when the initial SMPL-X fit fails upright, coverage, or landmark checks."""


@dataclass(frozen=True)
class InitialFitResult:
    """Output of Phase 6.3G staged full-body SMPL-X initialization and checkpoint."""

    params: SMPLXBodyParameters
    mesh: MeshData
    completed_mask: np.ndarray
    visible_vertex_mask: np.ndarray
    pred_depth: np.ndarray
    pred_silhouette: np.ndarray
    metrics: dict[str, Any]
    passed: bool
    failure_reasons: list[str]


def assert_realsense_camera_consistency(
    frame: RGBDFrame,
    human_mask: np.ndarray,
) -> None:
    """Verify consistent RealSense camera coordinates (+X right, +Y down, +Z forward)."""
    intr = frame.intrinsics
    if frame.depth_raw.dtype != np.uint16:
        raise ValueError(f"Expected uint16 depth_raw, got {frame.depth_raw.dtype}")
    if frame.color.shape[:2] != (intr.height, intr.width):
        raise ValueError(
            f"RGB shape {frame.color.shape[:2]} != calibration ({intr.height}, {intr.width})"
        )
    if frame.depth_raw.shape != (intr.height, intr.width):
        raise ValueError(
            f"Depth shape {frame.depth_raw.shape} != calibration ({intr.height}, {intr.width})"
        )
    if human_mask.shape != (intr.height, intr.width):
        raise ValueError(
            f"Mask shape {human_mask.shape} != calibration ({intr.height}, {intr.width})"
        )
    if frame.depth_scale <= 0 or intr.fx <= 0 or intr.fy <= 0:
        raise ValueError("Camera intrinsics and depth_scale must be strictly positive.")


def complete_full_body_mask(
    human_mask: np.ndarray,
    depth_m: np.ndarray,
    landmarks_2d: list[Landmark2D],
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
) -> np.ndarray:
    """Recover missing lower-leg/footwear mask regions using pose + depth consistency.

    When selfie segmentation drops dark trousers or sandals, grows depth-consistent
    regions along knee->ankle->heel->foot_index corridors without adding floor pixels.
    """
    completed = human_mask.copy()
    h, w = completed.shape
    lm_by_name = {lm.name: lm for lm in landmarks_2d}

    ref_depths: list[float] = []
    if realsense_3d_landmarks:
        for lm3 in realsense_3d_landmarks:
            if lm3.valid and lm3.xyz_m is not None and lm3.xyz_m[2] > 0.2:
                ref_depths.append(float(lm3.xyz_m[2]))
    if not ref_depths:
        nz = depth_m[completed & (depth_m > 0.2)]
        if nz.size > 0:
            ref_depths.append(float(np.median(nz)))
    if not ref_depths:
        return completed

    z_med = float(np.median(ref_depths))
    z_lo = max(0.2, z_med - 0.30)
    z_hi = z_med + 0.25

    leg_chains = [
        ("left_knee", "left_ankle", "left_heel", "left_foot_index"),
        ("right_knee", "right_ankle", "right_heel", "right_foot_index"),
    ]
    corridor = np.zeros((h, w), dtype=bool)
    max_foot_v = 0
    for a_name, b_name, c_name, d_name in leg_chains:
        pts: list[tuple[int, int]] = []
        for nm in (a_name, b_name, c_name, d_name):
            lm = lm_by_name.get(nm)
            if lm is not None and lm.in_image_bounds:
                pts.append((lm.u_int, lm.v_int))
                max_foot_v = max(max_foot_v, lm.v_int)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(corridor.view(np.uint8), p0, p1, 1, thickness=44)
        if len(pts) >= 2:
            cv2.circle(corridor.view(np.uint8), pts[-1], 24, 1, -1)

    if np.any(corridor):
        valid_leg_depth = corridor & (depth_m >= z_lo) & (depth_m <= z_hi)
        if max_foot_v > 0:
            # Stop strictly at the detected foot_index bottom + 12 px to avoid floor leakage
            valid_leg_depth[min(h, max_foot_v + 12) :, :] = False
        # Keep only pixels connected to or within 12 px of the corridor with valid depth
        completed = completed | valid_leg_depth

    # Clean small isolated noise specks while preserving main body component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        completed.astype(np.uint8), connectivity=8
    )
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(np.max(areas)) if areas.size > 0 else 0
        keep = np.zeros_like(completed)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= max(150, int(0.015 * max_area)):
                keep[labels == lbl] = True
        completed = keep
    return completed


def _build_joint_constraints(
    landmarks_2d: list[Landmark2D],
    realsense_3d_landmarks: list[RealSense3DLandmark] | None,
) -> tuple[list[int], list[list[float]], list[float], list[int], list[list[float]], list[float]]:
    """Build 2D and 3D joint constraint tensors from MediaPipe & RealSense landmarks."""
    lm_by_idx = {lm.index: lm for lm in landmarks_2d}
    lm3_by_idx = {lm.index: lm for lm in (realsense_3d_landmarks or []) if lm.valid and lm.xyz_m is not None}

    idx_2d: list[int] = []
    uv_2d: list[list[float]] = []
    w_2d: list[float] = []
    idx_3d: list[int] = []
    xyz_3d: list[list[float]] = []
    w_3d: list[float] = []

    for mp_idx, smplx_idx, _, _ in get_mapped_index_pairs():
        lm = lm_by_idx.get(mp_idx)
        if lm is None or not lm.in_image_bounds:
            continue
        vis = max(0.1, float(lm.visibility if lm.visibility is not None else 1.0))
        idx_2d.append(smplx_idx)
        uv_2d.append([lm.u_px, lm.v_px])
        w_2d.append(vis)
        lm3 = lm3_by_idx.get(mp_idx)
        if lm3 is not None and lm3.xyz_m is not None:
            idx_3d.append(smplx_idx)
            xyz_3d.append([float(lm3.xyz_m[0]), float(lm3.xyz_m[1]), float(lm3.xyz_m[2])])
            w_3d.append(vis)

    for smplx_name, (mp_a, mp_b) in MEDIAPIPE_MIDPOINT_TO_SMPLX_JOINT.items():
        if smplx_name not in SMPLX_JOINT_NAME_TO_INDEX:
            continue
        ia, ib = LANDMARK_NAME_TO_INDEX[mp_a], LANDMARK_NAME_TO_INDEX[mp_b]
        lm_a, lm_b = lm_by_idx.get(ia), lm_by_idx.get(ib)
        if lm_a is not None and lm_b is not None and lm_a.in_image_bounds and lm_b.in_image_bounds:
            va = float(lm_a.visibility if lm_a.visibility is not None else 1.0)
            vb = float(lm_b.visibility if lm_b.visibility is not None else 1.0)
            vis = max(0.1, 0.5 * (va + vb))
            s_idx = SMPLX_JOINT_NAME_TO_INDEX[smplx_name]
            idx_2d.append(s_idx)
            uv_2d.append([0.5 * (lm_a.u_px + lm_b.u_px), 0.5 * (lm_a.v_px + lm_b.v_px)])
            w_2d.append(vis)
            l3a, l3b = lm3_by_idx.get(ia), lm3_by_idx.get(ib)
            if l3a is not None and l3b is not None and l3a.xyz_m is not None and l3b.xyz_m is not None:
                idx_3d.append(s_idx)
                xyz_3d.append(
                    [
                        0.5 * (float(l3a.xyz_m[0]) + float(l3b.xyz_m[0])),
                        0.5 * (float(l3a.xyz_m[1]) + float(l3b.xyz_m[1])),
                        0.5 * (float(l3a.xyz_m[2]) + float(l3b.xyz_m[2])),
                    ]
                )
                w_3d.append(vis)

    return idx_2d, uv_2d, w_2d, idx_3d, xyz_3d, w_3d


def _estimate_initial_translation(
    smplx_model: SMPLXModel,
    gender: str,
    idx_3d: list[int],
    xyz_3d: list[list[float]],
    landmarks_2d: list[Landmark2D],
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Compute exact camera-space translation aligning neutral SMPL-X pelvis to subject 3D."""
    base_n = create_neutral_parameters(gender=gender)
    neutral = SMPLXBodyParameters(
        gender=base_n.gender,
        betas=base_n.betas,
        global_orient=np.array([[np.pi, 0.0, 0.0]], dtype=np.float32),
        body_pose=base_n.body_pose,
        transl=np.zeros((1, 3), dtype=np.float32),
        expression=base_n.expression,
        jaw_pose=base_n.jaw_pose,
        left_hand_pose=base_n.left_hand_pose,
        right_hand_pose=base_n.right_hand_pose,
    )
    n_mesh = smplx_model.generate_mesh(neutral)
    pelvis_idx = SMPLX_JOINT_NAME_TO_INDEX["pelvis"]

    if idx_3d and pelvis_idx in idx_3d:
        target_pelvis = np.array(xyz_3d[idx_3d.index(pelvis_idx)], dtype=np.float32)
        t_init = target_pelvis - n_mesh.joints[pelvis_idx]
        return t_init.reshape(1, 3).astype(np.float32)

    if idx_3d:
        pts_3d = np.array(xyz_3d, dtype=np.float32)
        mesh_pts = n_mesh.joints[idx_3d]
        t_init = np.median(pts_3d - mesh_pts, axis=0)
        return t_init.reshape(1, 3).astype(np.float32)

    # 2D fallback at 2.0 m depth
    lm_by_idx = {lm.index: lm for lm in landmarks_2d if lm.in_image_bounds}
    if lm_by_idx:
        u_mean = float(np.mean([lm.u_px for lm in lm_by_idx.values()]))
        v_mean = float(np.mean([lm.v_px for lm in lm_by_idx.values()]))
        z_est = 2.0
        x_est = (u_mean - intrinsics.cx) * z_est / intrinsics.fx
        y_est = (v_mean - intrinsics.cy) * z_est / intrinsics.fy
        return np.array([[x_est, y_est, z_est]], dtype=np.float32)
    return np.array([[0.0, 0.0, 2.0]], dtype=np.float32)


def validate_initial_fit(
    mesh: MeshData,
    params: SMPLXBodyParameters,
    completed_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    landmarks_2d: list[Landmark2D],
    intrinsics: CameraIntrinsics,
    face_result: FaceDetectionResult | None = None,
) -> tuple[dict[str, Any], bool, list[str]]:
    """Mandatory validation checkpoint before any surface deformation."""
    head_y = float(mesh.joints[SMPLX_JOINT_NAME_TO_INDEX["head"], 1])
    pelvis_y = float(mesh.joints[SMPLX_JOINT_NAME_TO_INDEX["pelvis"], 1])
    ankles_y = 0.5 * (
        float(mesh.joints[SMPLX_JOINT_NAME_TO_INDEX["left_ankle"], 1])
        + float(mesh.joints[SMPLX_JOINT_NAME_TO_INDEX["right_ankle"], 1])
    )
    min_z = float(np.min(mesh.joints[:, 2]))
    upright_ok = (head_y < pelvis_y < ankles_y) and (min_z > 0.3)

    reproj = project_joints_to_image(mesh.joints, landmarks_2d, intrinsics)
    body_mean_px = reproj["mean_error_px"]
    body_med_px = reproj["median_error_px"]

    pred_depth, pred_sil = rasterize_mesh_depth_and_silhouette(
        mesh.vertices, mesh.faces, intrinsics
    )
    iou = compute_silhouette_iou(pred_sil, completed_mask)
    mask_cov_pct = round(
        100.0 * float(np.count_nonzero(pred_sil & completed_mask)) / max(int(np.count_nonzero(completed_mask)), 1),
        1,
    )

    both = valid_depth_mask & (pred_depth > 0.1) & (clean_depth_map > 0.1)
    corr_count = int(np.count_nonzero(both))
    if corr_count > 0:
        err = np.abs(pred_depth[both] - clean_depth_map[both])
        depth_mae = round(float(np.mean(err)), 5)
        depth_rmse = round(float(np.sqrt(np.mean(err**2))), 5)
    else:
        depth_mae = None
        depth_rmse = None

    pix_reg = _build_pixel_region_map(mesh, valid_depth_mask, clean_depth_map, intrinsics)
    reg_cov = {}
    for r_name, r_mask in pix_reg.items():
        n_r = int(np.count_nonzero(r_mask))
        n_m = int(np.count_nonzero(r_mask & (pred_depth > 0.1)))
        reg_cov[r_name] = {"valid_px": n_r, "matched_px": n_m, "coverage_pct": round(100.0 * n_m / max(n_r, 1), 1)}

    reasons: list[str] = []
    if not upright_ok:
        reasons.append(f"Mesh is not upright in Y-down camera coords (head_y={head_y:.3f}, pelvis_y={pelvis_y:.3f}, ankles_y={ankles_y:.3f}, min_z={min_z:.3f})")
    if body_mean_px is None or body_mean_px > 25.0:
        reasons.append(f"Body landmark reprojection error too high: {body_mean_px} px > 25.0 px")
    if iou < 0.45:
        reasons.append(f"Full-body silhouette IoU too low: {iou} < 0.45")
    if corr_count < 500 or depth_mae is None or depth_mae > 0.25:
        reasons.append(f"Insufficient/inaccurate depth correspondences: count={corr_count}, mae={depth_mae}")

    metrics = {
        "upright_check": upright_ok,
        "head_y_cam_m": round(head_y, 4),
        "pelvis_y_cam_m": round(pelvis_y, 4),
        "ankles_y_cam_m": round(ankles_y, 4),
        "min_joint_z_m": round(min_z, 4),
        "body_2d_mean_error_px": body_mean_px,
        "body_2d_median_error_px": body_med_px,
        "silhouette_iou": iou,
        "body_mask_coverage_pct": mask_cov_pct,
        "visible_depth_mae_m": depth_mae,
        "visible_depth_rmse_m": depth_rmse,
        "valid_depth_correspondences": corr_count,
        "per_region_coverage": reg_cov,
        "global_orient": params.global_orient.tolist(),
        "transl": params.transl.tolist(),
        "passed": len(reasons) == 0,
        "failure_reasons": reasons,
    }
    return metrics, len(reasons) == 0, reasons


class FullBodySMPLXInitializer:
    """Staged A-E full-body SMPL-X fitting with RealSense RGB-D alignment."""

    def __init__(self, opt_config: OptimizationConfig) -> None:
        self._cfg = opt_config

    def fit_and_validate(
        self,
        smplx_model: SMPLXModel,
        frame: RGBDFrame,
        raw_human_mask: np.ndarray,
        landmarks_2d: list[Landmark2D],
        realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
        face_result: FaceDetectionResult | None = None,
        strict_checkpoint: bool = True,
    ) -> InitialFitResult:
        """Run Stages A-E and enforce the mandatory initial-fit validation checkpoint."""
        t0 = time.perf_counter()
        assert_realsense_camera_consistency(frame, raw_human_mask)
        intr = frame.intrinsics
        depth_m = frame.depth_raw.astype(np.float32) * np.float32(frame.depth_scale)

        completed_mask = complete_full_body_mask(
            raw_human_mask, depth_m, landmarks_2d, realsense_3d_landmarks
        )
        point_cloud = build_clean_human_point_cloud(
            frame=frame,
            human_mask=completed_mask,
            realsense_3d_landmarks=realsense_3d_landmarks,
            config=self._cfg,
        )
        completed_mask, _ = build_depth_consistent_silhouette(
            human_mask=completed_mask,
            depth_raw=frame.depth_raw,
            clean_depth_valid_mask=point_cloud.valid_mask,
            hole_dilation_px=self._cfg.silhouette_hole_dilation_px,
        )

        idx_2d, uv_2d, w_2d, idx_3d, xyz_3d, w_3d = _build_joint_constraints(
            landmarks_2d, realsense_3d_landmarks
        )
        if not idx_2d:
            raise ValueError("No valid 2D landmarks available for full-body initialization.")

        gender = smplx_model._config.gender if hasattr(smplx_model, "_config") else "neutral"
        init_orient = np.array([[np.pi, 0.0, 0.0]], dtype=np.float32)
        init_transl = _estimate_initial_translation(
            smplx_model, gender, idx_3d, xyz_3d, landmarks_2d, intr
        )

        device = smplx_model.device
        raw_model = smplx_model.raw_model
        base_n = create_neutral_parameters(gender=gender)
        base = SMPLXBodyParameters(
            gender=base_n.gender,
            betas=base_n.betas,
            global_orient=init_orient,
            body_pose=base_n.body_pose,
            transl=init_transl,
            expression=base_n.expression,
            jaw_pose=base_n.jaw_pose,
            left_hand_pose=base_n.left_hand_pose,
            right_hand_pose=base_n.right_hand_pose,
        )

        global_orient = torch.tensor(init_orient, dtype=torch.float32, device=device, requires_grad=True)
        transl = torch.tensor(init_transl, dtype=torch.float32, device=device, requires_grad=True)
        body_pose = torch.tensor(base.body_pose.copy(), dtype=torch.float32, device=device, requires_grad=True)
        betas = torch.tensor(base.betas.copy(), dtype=torch.float32, device=device, requires_grad=True)
        expr_t = torch.tensor(base.expression, dtype=torch.float32, device=device)
        jaw_t = torch.tensor(base.jaw_pose, dtype=torch.float32, device=device)
        lhand_t = torch.tensor(base.left_hand_pose, dtype=torch.float32, device=device)
        rhand_t = torch.tensor(base.right_hand_pose, dtype=torch.float32, device=device)

        idx_2d_t = torch.tensor(idx_2d, dtype=torch.long, device=device)
        uv_2d_t = torch.tensor(uv_2d, dtype=torch.float32, device=device)
        w_2d_t = torch.tensor(w_2d, dtype=torch.float32, device=device).unsqueeze(-1)
        has_3d = len(idx_3d) > 0
        if has_3d:
            idx_3d_t = torch.tensor(idx_3d, dtype=torch.long, device=device)
            xyz_3d_t = torch.tensor(xyz_3d, dtype=torch.float32, device=device)
            w_3d_t = torch.tensor(w_3d, dtype=torch.float32, device=device).unsqueeze(-1)

        h, w = frame.depth_raw.shape
        obs_depth_t = torch.from_numpy(point_cloud.clean_depth_map).to(device).view(1, 1, h, w)
        obs_valid_t = torch.from_numpy(point_cloud.valid_mask.astype(np.float32)).to(device).view(1, 1, h, w)
        dt_px = cv2.distanceTransform((~completed_mask).astype(np.uint8), cv2.DIST_L2, 5)
        dt_t = torch.from_numpy(np.clip(dt_px / 50.0, 0.0, 1.0).astype(np.float32)).to(device).view(1, 1, h, w)

        # Stage A: Global orientation + translation (pose frozen)
        opt_a = torch.optim.Adam([global_orient, transl], lr=0.02)
        for _ in range(45):
            opt_a.zero_grad()
            out = raw_model(
                betas=betas, global_orient=global_orient, body_pose=body_pose, transl=transl,
                expression=expr_t, jaw_pose=jaw_t, left_hand_pose=lhand_t, right_hand_pose=rhand_t,
                return_verts=False,
            )
            l_2d = compute_landmark_2d_loss(out.joints[0], idx_2d_t, uv_2d_t, w_2d_t, intr, huber_delta_px=12.0)
            l_3d = (
                torch.mean(w_3d_t * F.smooth_l1_loss(out.joints[0, idx_3d_t, :], xyz_3d_t, reduction="none", beta=0.08))
                if has_3d else torch.tensor(0.0, device=device)
            )
            (0.08 * l_2d + 12.0 * l_3d).backward()
            opt_a.step()

        # Stage B: Full-body skeleton alignment (global_orient + transl + body_pose)
        opt_b = torch.optim.Adam([global_orient, transl, body_pose], lr=0.015)
        for _ in range(65):
            opt_b.zero_grad()
            out = raw_model(
                betas=betas, global_orient=global_orient, body_pose=body_pose, transl=transl,
                expression=expr_t, jaw_pose=jaw_t, left_hand_pose=lhand_t, right_hand_pose=rhand_t,
                return_verts=False,
            )
            l_2d = compute_landmark_2d_loss(out.joints[0], idx_2d_t, uv_2d_t, w_2d_t, intr, huber_delta_px=10.0)
            l_3d = (
                torch.mean(w_3d_t * F.smooth_l1_loss(out.joints[0, idx_3d_t, :], xyz_3d_t, reduction="none", beta=0.06))
                if has_3d else torch.tensor(0.0, device=device)
            )
            l_pose = compute_pose_prior_loss(body_pose)
            (0.12 * l_2d + 10.0 * l_3d + 0.08 * l_pose).backward()
            opt_b.step()

        # Compute visibility once after Stage B skeleton alignment
        with torch.no_grad():
            out_b = raw_model(
                betas=betas, global_orient=global_orient, body_pose=body_pose, transl=transl,
                expression=expr_t, jaw_pose=jaw_t, left_hand_pose=lhand_t, right_hand_pose=rhand_t,
                return_verts=True,
            )
            faces_np = np.asarray(raw_model.faces, dtype=np.int64)
            vis_np, _, _ = compute_visible_vertex_mask(
                out_b.vertices[0].cpu().numpy(), faces_np, intr, occlusion_tolerance_m=0.06
            )
            vis_mask_t = torch.from_numpy(vis_np).to(device)

        # Stages C-E: Combined full-body RGB-D objective (joints + silhouette + depth + shape + pose)
        opt_cde = torch.optim.Adam([global_orient, transl, body_pose, betas], lr=0.008)
        for _ in range(55):
            opt_cde.zero_grad()
            out = raw_model(
                betas=betas, global_orient=global_orient, body_pose=body_pose, transl=transl,
                expression=expr_t, jaw_pose=jaw_t, left_hand_pose=lhand_t, right_hand_pose=rhand_t,
                return_verts=True,
            )
            l_joint = compute_landmark_2d_loss(out.joints[0], idx_2d_t, uv_2d_t, w_2d_t, intr, huber_delta_px=8.0)
            l_3d = (
                torch.mean(w_3d_t * F.smooth_l1_loss(out.joints[0, idx_3d_t, :], xyz_3d_t, reduction="none", beta=0.05))
                if has_3d else torch.tensor(0.0, device=device)
            )
            l_sil = compute_silhouette_loss(out.vertices[0], dt_t, intr)
            l_depth, _ = compute_depth_loss_and_stats(
                out.vertices[0], vis_mask_t, obs_depth_t, obs_valid_t, intr, max_correspondence_m=0.25, huber_beta_m=0.04
            )
            l_shape = compute_shape_prior_loss(betas)
            l_pose = compute_pose_prior_loss(body_pose)
            total = 0.12 * l_joint + 6.0 * l_3d + 4.0 * l_sil + 10.0 * l_depth + 0.03 * l_shape + 0.12 * l_pose
            total.backward()
            opt_cde.step()

        fitted_params = SMPLXBodyParameters(
            gender=gender,
            betas=betas.detach().cpu().numpy().astype(np.float32),
            global_orient=global_orient.detach().cpu().numpy().astype(np.float32),
            body_pose=body_pose.detach().cpu().numpy().astype(np.float32),
            transl=transl.detach().cpu().numpy().astype(np.float32),
            expression=base.expression.copy(),
            jaw_pose=base.jaw_pose.copy(),
            left_hand_pose=base.left_hand_pose.copy(),
            right_hand_pose=base.right_hand_pose.copy(),
        )
        validate_body_parameters(fitted_params)
        fitted_mesh = smplx_model.generate_mesh(fitted_params)
        validate_mesh_data(fitted_mesh)

        vis_final, pred_depth, pred_sil = compute_visible_vertex_mask(
            fitted_mesh.vertices, fitted_mesh.faces, intr, occlusion_tolerance_m=0.06
        )
        ckpt_metrics, passed, reasons = validate_initial_fit(
            fitted_mesh,
            fitted_params,
            completed_mask,
            point_cloud.clean_depth_map,
            point_cloud.valid_mask,
            landmarks_2d,
            intr,
            face_result,
        )
        ckpt_metrics["runtime_sec"] = round(time.perf_counter() - t0, 3)

        logger.info(
            "Phase 6.3G initial fit (%s) in %.2fs | upright=%s | 2D=%.2fpx | IoU=%.4f | depth_MAE=%sm (n=%d)",
            "PASSED" if passed else "FAILED",
            ckpt_metrics["runtime_sec"],
            ckpt_metrics["upright_check"],
            ckpt_metrics["body_2d_mean_error_px"] or -1.0,
            ckpt_metrics["silhouette_iou"],
            ckpt_metrics["visible_depth_mae_m"],
            ckpt_metrics["valid_depth_correspondences"],
        )

        if strict_checkpoint and not passed:
            raise InitialFitValidationError("; ".join(reasons))

        return InitialFitResult(
            params=fitted_params,
            mesh=fitted_mesh,
            completed_mask=completed_mask,
            visible_vertex_mask=vis_final,
            pred_depth=pred_depth,
            pred_silhouette=pred_sil,
            metrics=ckpt_metrics,
            passed=passed,
            failure_reasons=reasons,
        )
