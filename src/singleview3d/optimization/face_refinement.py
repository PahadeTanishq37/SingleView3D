"""Phase 6.2 face-aware SMPL-X head/neck/jaw/expression refinement on CPU."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.loss_functions import (
    compute_depth_loss_and_stats,
    compute_silhouette_iou,
    compute_silhouette_loss,
)
from singleview3d.optimization.visibility import (
    compute_visible_vertex_mask,
    rasterize_mesh_depth_and_silhouette,
)
from singleview3d.pose import (
    FaceDetectionResult,
    Landmark2D,
    extract_facial_depth_stats,
    get_face_mapped_pairs,
)
from singleview3d.reconstruction import (
    MeshData,
    SMPLXBodyParameters,
    SMPLXModel,
    project_joints_to_image,
    validate_body_parameters,
)
from singleview3d.utils.logger import get_logger

logger = get_logger("optimization.face_refinement")


@dataclass(frozen=True)
class FaceRefinementResult:
    """Output of Phase 6.2 face/head-only SMPL-X refinement."""

    refined_params: SMPLXBodyParameters
    refined_mesh: MeshData
    facial_depth_map: np.ndarray
    facial_depth_mask: np.ndarray
    metrics: dict[str, Any]
    before_face_reproj: dict[str, Any]
    after_face_reproj: dict[str, Any]


def evaluate_face_reprojection(
    joints_3d: np.ndarray,
    face_result: FaceDetectionResult,
    intrinsics: CameraIntrinsics,
) -> dict[str, Any]:
    """Compute pixel reprojection errors for mapped MediaPipe <-> SMPL-X facial points."""
    lm_by_name = {lm.name: lm for lm in face_result.semantic_landmarks}
    per_point: list[dict[str, Any]] = []
    errors: list[float] = []

    for mp_name, _, smplx_name, smplx_idx in get_face_mapped_pairs():
        lm = lm_by_name.get(mp_name)
        if lm is None or not lm.in_image_bounds:
            continue
        xyz = joints_3d[smplx_idx]
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        if z <= 0.0 or not np.isfinite(z):
            per_point.append(
                {
                    "mp_name": mp_name,
                    "smplx_name": smplx_name,
                    "valid": False,
                    "target_uv": [round(lm.u_px, 2), round(lm.v_px, 2)],
                    "projected_uv": None,
                    "error_px": None,
                }
            )
            continue

        u_p = intrinsics.fx * (x / z) + intrinsics.cx
        v_p = intrinsics.fy * (y / z) + intrinsics.cy
        err = float(np.hypot(u_p - lm.u_px, v_p - lm.v_px))
        errors.append(err)
        per_point.append(
            {
                "mp_name": mp_name,
                "smplx_name": smplx_name,
                "valid": True,
                "target_uv": [round(lm.u_px, 2), round(lm.v_px, 2)],
                "projected_uv": [round(u_p, 2), round(v_p, 2)],
                "error_px": round(err, 3),
            }
        )

    return {
        "valid_facial_correspondences": len(errors),
        "mean_error_px": round(float(np.mean(errors)), 3) if errors else None,
        "median_error_px": round(float(np.median(errors)), 3) if errors else None,
        "max_error_px": round(float(np.max(errors)), 3) if errors else None,
        "per_point": per_point,
    }


def _compute_head_roi_iou(
    mesh: MeshData,
    human_mask: np.ndarray,
    roi_bbox: tuple[int, int, int, int],
    intrinsics: CameraIntrinsics,
) -> float:
    _, pred_sil = rasterize_mesh_depth_and_silhouette(
        mesh.vertices, mesh.faces, intrinsics
    )
    x0, y0, x1, y1 = roi_bbox
    return compute_silhouette_iou(pred_sil[y0:y1, x0:x1], human_mask[y0:y1, x0:x1])


def refine_head_and_face(
    smplx_model: SMPLXModel,
    frame: RGBDFrame,
    human_mask: np.ndarray,
    face_result: FaceDetectionResult,
    pose_landmarks_2d: list[Landmark2D],
    base_params: SMPLXBodyParameters,
    iterations: int = 80,
    lr: float = 0.03,
) -> FaceRefinementResult:
    """Optimize ONLY neck, head, jaw, and expression parameters while freezing body."""
    if not face_result.detected:
        raise ValueError("Cannot refine face: no face landmarks detected.")
    validate_body_parameters(base_params)

    t0 = time.perf_counter()
    device = smplx_model.device
    base_mesh = smplx_model.generate_mesh(base_params)

    before_face = evaluate_face_reprojection(
        base_mesh.joints, face_result, frame.intrinsics
    )
    before_body = project_joints_to_image(
        base_mesh.joints, pose_landmarks_2d, frame.intrinsics
    )
    before_head_iou = _compute_head_roi_iou(
        base_mesh, human_mask, face_result.roi_bbox, frame.intrinsics
    )

    facial_depth_map, facial_depth_mask, facial_depth_stats = extract_facial_depth_stats(
        frame, face_result.roi_bbox, human_mask=human_mask
    )

    # Prepare mapped facial landmark tensors.
    lm_by_name = {lm.name: lm for lm in face_result.semantic_landmarks}
    smplx_idx_list: list[int] = []
    target_uv_list: list[list[float]] = []
    weight_list: list[float] = []
    for mp_name, _, _, smplx_idx in get_face_mapped_pairs():
        lm = lm_by_name.get(mp_name)
        if lm is None or not lm.in_image_bounds:
            continue
        smplx_idx_list.append(smplx_idx)
        target_uv_list.append([lm.u_px, lm.v_px])
        weight_list.append(lm.weight)

    if not smplx_idx_list:
        raise ValueError("No valid mapped facial landmarks inside image bounds.")

    smplx_idx_t = torch.tensor(smplx_idx_list, dtype=torch.long, device=device)
    target_uv_t = torch.tensor(target_uv_list, dtype=torch.float32, device=device)
    weights_t = torch.tensor(weight_list, dtype=torch.float32, device=device).unsqueeze(-1)

    # Head-ROI distance transform for facial silhouette constraint.
    x0, y0, x1, y1 = face_result.roi_bbox
    h, w = frame.depth_raw.shape
    roi_human = np.zeros((h, w), dtype=bool)
    roi_human[y0:y1, x0:x1] = human_mask[y0:y1, x0:x1]
    dt_px = cv2.distanceTransform((~roi_human).astype(np.uint8), cv2.DIST_L2, 5)
    dt_norm = np.clip(dt_px / 25.0, 0.0, 1.0).astype(np.float32)
    dt_t = torch.from_numpy(dt_norm).to(device).view(1, 1, h, w)

    obs_depth_t = torch.from_numpy(facial_depth_map).to(device).view(1, 1, h, w)
    obs_valid_t = torch.from_numpy(facial_depth_mask.astype(np.float32)).to(device).view(
        1, 1, h, w
    )

    # Identify head-region vertices (inside initial ROI projection + visible).
    vis_np, _, _ = compute_visible_vertex_mask(
        base_mesh.vertices, base_mesh.faces, frame.intrinsics, occlusion_tolerance_m=0.05
    )
    z_safe_np = np.maximum(base_mesh.vertices[:, 2], 0.1)
    u_v = frame.intrinsics.fx * (base_mesh.vertices[:, 0] / z_safe_np) + frame.intrinsics.cx
    v_v = frame.intrinsics.fy * (base_mesh.vertices[:, 1] / z_safe_np) + frame.intrinsics.cy
    in_roi_verts = (u_v >= x0) & (u_v < x1) & (v_v >= y0) & (v_v < y1)
    head_vis_mask_t = torch.from_numpy(vis_np & in_roi_verts).to(device)
    head_sil_mask_t = torch.from_numpy(in_roi_verts).to(device)

    # Freeze all non-head body parameters explicitly.
    bp_np = base_params.body_pose
    bp_prefix = torch.tensor(bp_np[:, :33], dtype=torch.float32, device=device)
    bp_mid = torch.tensor(bp_np[:, 36:42], dtype=torch.float32, device=device)
    bp_suffix = torch.tensor(bp_np[:, 45:63], dtype=torch.float32, device=device)

    init_neck_t = torch.tensor(bp_np[:, 33:36], dtype=torch.float32, device=device)
    neck_pose = torch.tensor(
        bp_np[:, 33:36].copy(), dtype=torch.float32, device=device, requires_grad=True
    )
    head_pose = torch.tensor(
        bp_np[:, 42:45].copy(), dtype=torch.float32, device=device, requires_grad=True
    )
    jaw_pose = torch.tensor(
        base_params.jaw_pose.copy(), dtype=torch.float32, device=device, requires_grad=True
    )
    expression = torch.tensor(
        base_params.expression.copy(),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )

    betas_t = torch.tensor(base_params.betas, dtype=torch.float32, device=device)
    orient_t = torch.tensor(base_params.global_orient, dtype=torch.float32, device=device)
    transl_t = torch.tensor(base_params.transl, dtype=torch.float32, device=device)
    lhand_t = torch.tensor(base_params.left_hand_pose, dtype=torch.float32, device=device)
    rhand_t = torch.tensor(base_params.right_hand_pose, dtype=torch.float32, device=device)

    opt = torch.optim.Adam([neck_pose, head_pose, jaw_pose, expression], lr=lr)
    raw_model = smplx_model.raw_model

    for _ in range(iterations):
        opt.zero_grad()
        full_body_pose = torch.cat(
            (bp_prefix, neck_pose, bp_mid, head_pose, bp_suffix), dim=1
        )
        out = raw_model(
            betas=betas_t,
            global_orient=orient_t,
            body_pose=full_body_pose,
            transl=transl_t,
            expression=expression,
            jaw_pose=jaw_pose,
            left_hand_pose=lhand_t,
            right_hand_pose=rhand_t,
            return_verts=True,
        )
        joints_3d = out.joints[0]
        verts_3d = out.vertices[0]

        sel_j = joints_3d[smplx_idx_t]
        z_s = torch.clamp(sel_j[:, 2], min=0.2)
        u_p = frame.intrinsics.fx * (sel_j[:, 0] / z_s) + frame.intrinsics.cx
        v_p = frame.intrinsics.fy * (sel_j[:, 1] / z_s) + frame.intrinsics.cy
        proj_uv = torch.stack((u_p, v_p), dim=-1)

        l_face_2d = torch.mean(
            weights_t * F.smooth_l1_loss(proj_uv, target_uv_t, reduction="none", beta=3.0)
        )
        l_face_depth, _ = compute_depth_loss_and_stats(
            verts_3d,
            head_vis_mask_t,
            obs_depth_t,
            obs_valid_t,
            frame.intrinsics,
            max_correspondence_m=0.25,
            huber_beta_m=0.03,
        )
        l_face_sil = (
            compute_silhouette_loss(verts_3d[head_sil_mask_t], dt_t, frame.intrinsics)
            if torch.any(head_sil_mask_t)
            else torch.tensor(0.0, device=device)
        )

        l_expr_reg = torch.mean(expression**2)
        l_pose_reg = (
            torch.mean(head_pose**2)
            + 2.0 * torch.mean((neck_pose - init_neck_t) ** 2)
            + 2.0 * torch.mean(jaw_pose**2)
        )

        loss = (
            2.0 * l_face_2d
            + 20.0 * l_face_depth
            + 1.0 * l_face_sil
            + 0.05 * l_expr_reg
            + 1.5 * l_pose_reg
        )
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_([neck_pose, head_pose, jaw_pose, expression], 2.0)
        opt.step()

    with torch.no_grad():
        final_bp = torch.cat(
            (bp_prefix, neck_pose, bp_mid, head_pose, bp_suffix), dim=1
        )
    refined_params = SMPLXBodyParameters(
        gender=base_params.gender,
        betas=copy.deepcopy(base_params.betas),
        global_orient=copy.deepcopy(base_params.global_orient),
        body_pose=final_bp.cpu().numpy().astype(np.float32),
        transl=copy.deepcopy(base_params.transl),
        expression=expression.detach().cpu().numpy().astype(np.float32),
        jaw_pose=jaw_pose.detach().cpu().numpy().astype(np.float32),
        left_hand_pose=copy.deepcopy(base_params.left_hand_pose),
        right_hand_pose=copy.deepcopy(base_params.right_hand_pose),
    )
    validate_body_parameters(refined_params)
    refined_mesh = smplx_model.generate_mesh(refined_params)

    after_face = evaluate_face_reprojection(
        refined_mesh.joints, face_result, frame.intrinsics
    )
    after_body = project_joints_to_image(
        refined_mesh.joints, pose_landmarks_2d, frame.intrinsics
    )
    after_head_iou = _compute_head_roi_iou(
        refined_mesh, human_mask, face_result.roi_bbox, frame.intrinsics
    )

    runtime_sec = round(time.perf_counter() - t0, 3)
    metrics = {
        "runtime_sec": runtime_sec,
        "iterations": iterations,
        "facial_depth_stats": facial_depth_stats,
        "before_face": {
            "mean_error_px": before_face["mean_error_px"],
            "median_error_px": before_face["median_error_px"],
            "max_error_px": before_face["max_error_px"],
            "valid_correspondences": before_face["valid_facial_correspondences"],
            "head_roi_silhouette_iou": before_head_iou,
        },
        "after_face": {
            "mean_error_px": after_face["mean_error_px"],
            "median_error_px": after_face["median_error_px"],
            "max_error_px": after_face["max_error_px"],
            "valid_correspondences": after_face["valid_facial_correspondences"],
            "head_roi_silhouette_iou": after_head_iou,
        },
        "full_body_2d_error_px": {
            "before_mean_px": before_body["mean_error_px"],
            "after_mean_px": after_body["mean_error_px"],
            "before_median_px": before_body["median_error_px"],
            "after_median_px": after_body["median_error_px"],
        },
    }
    logger.info(
        "Face refinement finished in %.2fs | face mean: %s -> %s px | head IoU: %.4f -> %.4f | body 2D: %s -> %s px",
        runtime_sec,
        before_face["mean_error_px"],
        after_face["mean_error_px"],
        before_head_iou,
        after_head_iou,
        before_body["mean_error_px"],
        after_body["mean_error_px"],
    )

    return FaceRefinementResult(
        refined_params=refined_params,
        refined_mesh=refined_mesh,
        facial_depth_map=facial_depth_map,
        facial_depth_mask=facial_depth_mask,
        metrics=metrics,
        before_face_reproj=before_face,
        after_face_reproj=after_face,
    )
