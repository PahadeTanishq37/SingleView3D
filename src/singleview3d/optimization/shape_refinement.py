"""Phase 6.3 Part A: Controlled Personalized SMPL-X Shape Optimization (betas only)."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.depth_alignment import (
    HumanPointCloud,
    build_clean_human_point_cloud,
)
from singleview3d.optimization.face_refinement import evaluate_face_reprojection
from singleview3d.optimization.loss_functions import (
    compute_depth_loss_and_stats,
    compute_landmark_2d_loss,
    compute_shape_prior_loss,
    compute_silhouette_loss,
)
from singleview3d.optimization.optimizer import _prepare_landmark_tensors
from singleview3d.optimization.refinement import (
    build_depth_consistent_silhouette,
    build_fixed_evaluation_set,
    compare_anatomical_stability,
    compute_anatomical_metrics,
    evaluate_models_on_fixed_set,
)
from singleview3d.optimization.visibility import compute_visible_vertex_mask
from singleview3d.pose import (
    FaceDetectionResult,
    Landmark2D,
    RealSense3DLandmark,
    get_face_mapped_pairs,
)
from singleview3d.reconstruction import (
    MeshData,
    SMPLXBodyParameters,
    SMPLXModel,
    validate_body_parameters,
)
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("optimization.shape_refinement")


@dataclass(frozen=True)
class ShapeOptimizationResult:
    """Complete result of controlled beta-only SMPL-X shape optimization."""

    accepted: bool
    rejection_reason: str | None
    final_params: SMPLXBodyParameters
    final_mesh: MeshData
    baseline_mesh: MeshData
    point_cloud: HumanPointCloud
    refined_silhouette: np.ndarray
    metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]


def _prepare_face_tensors(
    face_result: FaceDetectionResult | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if face_result is None or not face_result.detected:
        return None
    lm_by_name = {lm.name: lm for lm in face_result.semantic_landmarks}
    idx_list: list[int] = []
    uv_list: list[list[float]] = []
    w_list: list[float] = []
    for mp_name, _, _, smplx_idx in get_face_mapped_pairs():
        lm = lm_by_name.get(mp_name)
        if lm is None or not lm.in_image_bounds:
            continue
        idx_list.append(smplx_idx)
        uv_list.append([lm.u_px, lm.v_px])
        w_list.append(lm.weight)
    if not idx_list:
        return None
    return (
        torch.tensor(idx_list, dtype=torch.long, device=device),
        torch.tensor(uv_list, dtype=torch.float32, device=device),
        torch.tensor(w_list, dtype=torch.float32, device=device).unsqueeze(-1),
    )


def optimize_controlled_shape(
    smplx_model: SMPLXModel,
    frame: RGBDFrame,
    human_mask: np.ndarray,
    pose_landmarks_2d: list[Landmark2D],
    base_params: SMPLXBodyParameters,
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    face_result: FaceDetectionResult | None = None,
    iterations: int = 60,
    lr: float = 0.02,
    max_beta_abs: float = 3.0,
    max_face_drift_px: float = 1.5,
) -> ShapeOptimizationResult:
    """Optimize ONLY SMPL-X `betas` while freezing pose, orientation, translation, and face."""
    t_start = time.perf_counter()
    validate_body_parameters(base_params)
    device = smplx_model.device

    baseline_mesh = smplx_model.generate_mesh(base_params)
    point_cloud = build_clean_human_point_cloud(
        frame=frame,
        human_mask=human_mask,
        realsense_3d_landmarks=realsense_3d_landmarks,
        config=opt_config,
        initial_mesh=baseline_mesh,
    )
    if point_cloud.points.shape[0] == 0:
        raise ValueError("Clean human point cloud is empty; cannot optimize shape.")

    refined_silhouette, sil_stats = build_depth_consistent_silhouette(
        human_mask=human_mask,
        depth_raw=frame.depth_raw,
        clean_depth_valid_mask=point_cloud.valid_mask,
        hole_dilation_px=opt_config.silhouette_hole_dilation_px,
    )
    fixed_eval_set = build_fixed_evaluation_set(point_cloud, max_points=4000)

    # Tensors for differentiable losses
    h, w = frame.depth_raw.shape
    obs_depth_t = torch.from_numpy(point_cloud.clean_depth_map).to(device).view(1, 1, h, w)
    obs_valid_t = torch.from_numpy(point_cloud.valid_mask.astype(np.float32)).to(device).view(
        1, 1, h, w
    )
    dt_px = cv2.distanceTransform((~refined_silhouette).astype(np.uint8), cv2.DIST_L2, 5)
    dt_norm = np.clip(dt_px / 50.0, 0.0, 1.0).astype(np.float32)
    dt_t = torch.from_numpy(dt_norm).to(device).view(1, 1, h, w)

    body_idx_t, body_uv_t, body_w_t = _prepare_landmark_tensors(pose_landmarks_2d, device)
    face_tensors = _prepare_face_tensors(face_result, device)

    # Frozen parameters
    orient_t = torch.tensor(base_params.global_orient, dtype=torch.float32, device=device)
    transl_t = torch.tensor(base_params.transl, dtype=torch.float32, device=device)
    body_pose_t = torch.tensor(base_params.body_pose, dtype=torch.float32, device=device)
    expr_t = torch.tensor(base_params.expression, dtype=torch.float32, device=device)
    jaw_t = torch.tensor(base_params.jaw_pose, dtype=torch.float32, device=device)
    lhand_t = torch.tensor(base_params.left_hand_pose, dtype=torch.float32, device=device)
    rhand_t = torch.tensor(base_params.right_hand_pose, dtype=torch.float32, device=device)

    init_betas_t = torch.tensor(base_params.betas, dtype=torch.float32, device=device)
    betas = torch.tensor(
        base_params.betas.copy(), dtype=torch.float32, device=device, requires_grad=True
    )

    vis_np, _, _ = compute_visible_vertex_mask(
        baseline_mesh.vertices,
        baseline_mesh.faces,
        frame.intrinsics,
        occlusion_tolerance_m=opt_config.occlusion_tolerance_m,
    )
    vis_mask_t = torch.from_numpy(vis_np).to(device)

    optimizer = torch.optim.Adam([betas], lr=lr)
    raw_model = smplx_model.raw_model
    loss_history: list[dict[str, Any]] = []

    best_loss = float("inf")
    best_betas = base_params.betas.copy()

    for step in range(iterations):
        if step > 0 and step % 15 == 0:
            with torch.no_grad():
                cur_out = raw_model(
                    betas=betas,
                    global_orient=orient_t,
                    body_pose=body_pose_t,
                    transl=transl_t,
                    expression=expr_t,
                    jaw_pose=jaw_t,
                    left_hand_pose=lhand_t,
                    right_hand_pose=rhand_t,
                    return_verts=True,
                )
                vis_np, _, _ = compute_visible_vertex_mask(
                    cur_out.vertices[0].detach().cpu().numpy(),
                    baseline_mesh.faces,
                    frame.intrinsics,
                    occlusion_tolerance_m=opt_config.occlusion_tolerance_m,
                )
                vis_mask_t = torch.from_numpy(vis_np).to(device)

        optimizer.zero_grad()
        out = raw_model(
            betas=betas,
            global_orient=orient_t,
            body_pose=body_pose_t,
            transl=transl_t,
            expression=expr_t,
            jaw_pose=jaw_t,
            left_hand_pose=lhand_t,
            right_hand_pose=rhand_t,
            return_verts=True,
        )
        verts_3d = out.vertices[0]
        joints_3d = out.joints[0]

        # Clothing-aware robust depth loss (beta=0.06m avoids overfitting jacket thickness)
        l_depth, d_stats = compute_depth_loss_and_stats(
            verts_3d,
            vis_mask_t,
            obs_depth_t,
            obs_valid_t,
            frame.intrinsics,
            max_correspondence_m=opt_config.max_depth_correspondence_m,
            huber_beta_m=0.06,
        )
        l_sil = compute_silhouette_loss(verts_3d, dt_t, frame.intrinsics)
        l_body_2d = compute_landmark_2d_loss(
            joints_3d, body_idx_t, body_uv_t, body_w_t, frame.intrinsics, huber_delta_px=8.0
        )

        if face_tensors is not None:
            f_idx_t, f_uv_t, f_w_t = face_tensors
            l_face_2d = compute_landmark_2d_loss(
                joints_3d, f_idx_t, f_uv_t, f_w_t, frame.intrinsics, huber_delta_px=3.0
            )
        else:
            l_face_2d = torch.tensor(0.0, dtype=torch.float32, device=device)

        l_shape_prior = compute_shape_prior_loss(betas)
        l_beta_anchor = torch.mean((betas - init_betas_t) ** 2)
        l_plaus = torch.mean(torch.relu(torch.abs(betas) - 2.5) ** 2)

        total_loss = (
            15.0 * l_depth
            + 3.0 * l_sil
            + 2.0 * l_body_2d
            + 2.0 * l_face_2d
            + 0.4 * l_shape_prior
            + 0.3 * l_beta_anchor
            + 2.0 * l_plaus
        )

        if not torch.isfinite(total_loss):
            logger.warning("Non-finite loss at shape step %d; stopping.", step)
            break

        val = float(total_loss.item())
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([betas], max_norm=1.0)
        optimizer.step()

        loss_history.append(
            {
                "step": step,
                "total_loss": round(val, 5),
                "depth": round(float(l_depth.item()), 5),
                "silhouette": round(float(l_sil.item()), 5),
                "body_2d": round(float(l_body_2d.item()), 5),
                "face_2d": round(float(l_face_2d.item()), 5),
                "shape_prior": round(float(l_shape_prior.item()), 5),
                "depth_mae_m": d_stats["mae_m"],
            }
        )
        if val < best_loss:
            best_loss = val
            best_betas = betas.detach().cpu().numpy().copy()

    candidate_params = SMPLXBodyParameters(
        gender=base_params.gender,
        betas=best_betas.astype(np.float32),
        global_orient=copy.deepcopy(base_params.global_orient),
        body_pose=copy.deepcopy(base_params.body_pose),
        transl=copy.deepcopy(base_params.transl),
        expression=copy.deepcopy(base_params.expression),
        jaw_pose=copy.deepcopy(base_params.jaw_pose),
        left_hand_pose=copy.deepcopy(base_params.left_hand_pose),
        right_hand_pose=copy.deepcopy(base_params.right_hand_pose),
    )
    validate_body_parameters(candidate_params)
    candidate_mesh = smplx_model.generate_mesh(candidate_params)

    # Fair fixed-pixel evaluation: Baseline (Phase 6.2) vs Candidate (Phase 6.3 Part A)
    fixed_eval = evaluate_models_on_fixed_set(
        models={"baseline_6_2": baseline_mesh, "shape_opt_6_3a": candidate_mesh},
        fixed_eval_set=fixed_eval_set,
        eval_silhouette=refined_silhouette,
        raw_mask=human_mask,
        landmarks_2d=pose_landmarks_2d,
        intrinsics=frame.intrinsics,
    )

    anat_base = compute_anatomical_metrics(baseline_mesh)
    anat_cand = compute_anatomical_metrics(candidate_mesh)
    anat_stability = compare_anatomical_stability(anat_base, anat_cand, max_rel_change=0.10)

    face_before = (
        evaluate_face_reprojection(baseline_mesh.joints, face_result, frame.intrinsics)
        if face_result is not None and face_result.detected
        else None
    )
    face_after = (
        evaluate_face_reprojection(candidate_mesh.joints, face_result, frame.intrinsics)
        if face_result is not None and face_result.detected
        else None
    )

    # Acceptance gate
    accepted = True
    rejection_reason: str | None = None
    if not anat_stability["stable"]:
        accepted = False
        rejection_reason = (
            f"Anatomical drift >10% in segments: {anat_stability['flagged_segments']}"
        )
    elif float(np.max(np.abs(candidate_params.betas))) > max_beta_abs:
        accepted = False
        rejection_reason = (
            f"Max |beta| ({np.max(np.abs(candidate_params.betas)):.2f}) exceeds {max_beta_abs}"
        )
    elif (
        face_before is not None
        and face_after is not None
        and face_before["mean_error_px"] is not None
        and face_after["mean_error_px"] is not None
        and (face_after["mean_error_px"] - face_before["mean_error_px"]) > max_face_drift_px
    ):
        accepted = False
        rejection_reason = (
            f"Facial alignment degraded by {face_after['mean_error_px'] - face_before['mean_error_px']:.2f} px"
        )

    final_params = candidate_params if accepted else copy.deepcopy(base_params)
    final_mesh = candidate_mesh if accepted else baseline_mesh

    beta_delta = candidate_params.betas[0] - base_params.betas[0]
    runtime_sec = round(time.perf_counter() - t_start, 3)

    metrics = {
        "runtime_sec": runtime_sec,
        "iterations_executed": len(loss_history),
        "accepted": accepted,
        "rejection_reason": rejection_reason,
        "num_shape_coefficients": int(base_params.betas.shape[1]),
        "initial_betas": [round(float(v), 4) for v in base_params.betas[0]],
        "optimized_betas": [round(float(v), 4) for v in candidate_params.betas[0]],
        "beta_l2_change": round(float(np.linalg.norm(beta_delta)), 4),
        "silhouette_stats": sil_stats,
        "fixed_evaluation": fixed_eval,
        "anatomical_stability": anat_stability,
        "facial_reprojection": {
            "before_mean_px": face_before["mean_error_px"] if face_before else None,
            "after_mean_px": face_after["mean_error_px"] if face_after else None,
            "before_median_px": face_before["median_error_px"] if face_before else None,
            "after_median_px": face_after["median_error_px"] if face_after else None,
        },
    }

    logger.info(
        "Phase 6.3 Part A finished in %.2fs | accepted=%s | beta L2 delta=%.4f",
        runtime_sec,
        accepted,
        metrics["beta_l2_change"],
    )

    return ShapeOptimizationResult(
        accepted=accepted,
        rejection_reason=rejection_reason,
        final_params=final_params,
        final_mesh=final_mesh,
        baseline_mesh=baseline_mesh,
        point_cloud=point_cloud,
        refined_silhouette=refined_silhouette,
        metrics=metrics,
        loss_history=loss_history,
    )


def save_shape_comparison_image(
    rgb: np.ndarray,
    baseline_mesh: MeshData,
    final_mesh: MeshData,
    frame: RGBDFrame,
    metrics: dict[str, Any],
    output_path: Path,
) -> Path:
    """Save side-by-side before (Phase 6.2) vs after (Phase 6.3 Part A) RGB overlay."""
    from singleview3d.optimization.visibility import rasterize_mesh_depth_and_silhouette

    def _overlay(mesh: MeshData, title: str) -> np.ndarray:
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        _, sil = rasterize_mesh_depth_and_silhouette(
            mesh.vertices, mesh.faces, frame.intrinsics
        )
        contours, _ = cv2.findContours(
            sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, (0, 165, 255), 2)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            title,
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return canvas

    m_base = metrics["fixed_evaluation"]["models"]["baseline_6_2"]
    m_opt = metrics["fixed_evaluation"]["models"]["shape_opt_6_3a"]
    left = _overlay(
        baseline_mesh,
        f"Before (6.2): MAE={m_base['shared_intersection_depth']['mae_m']}m IoU={m_base['silhouette_iou_depth_consistent']}",
    )
    right = _overlay(
        final_mesh,
        f"After (6.3A): MAE={m_opt['shared_intersection_depth']['mae_m']}m IoU={m_opt['silhouette_iou_depth_consistent']}",
    )
    combined = np.hstack((left, right))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), combined)
    return output_path
