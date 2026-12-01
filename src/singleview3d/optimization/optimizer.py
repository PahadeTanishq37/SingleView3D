"""Staged CPU depth-guided SMPL-X optimization engine."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.depth_alignment import (
    HumanPointCloud,
    build_clean_human_point_cloud,
)
from singleview3d.optimization.loss_functions import (
    compute_depth_loss_and_stats,
    compute_landmark_2d_loss,
    compute_plausibility_loss,
    compute_pose_prior_loss,
    compute_shape_prior_loss,
    compute_silhouette_iou,
    compute_silhouette_loss,
)
from singleview3d.optimization.optimization_result import DepthOptimizationResult
from singleview3d.optimization.visibility import compute_visible_vertex_mask
from singleview3d.pose import Landmark2D, RealSense3DLandmark
from singleview3d.pose.landmarks import LANDMARK_NAME_TO_INDEX
from singleview3d.reconstruction import (
    MEDIAPIPE_MIDPOINT_TO_SMPLX_JOINT,
    SMPLX_JOINT_NAME_TO_INDEX,
    MeshData,
    SMPLXBodyParameters,
    SMPLXModel,
    get_mapped_index_pairs,
    project_joints_to_image,
    validate_body_parameters,
)
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("optimization.optimizer")


def _prepare_landmark_tensors(
    landmarks_2d: list[Landmark2D],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lm_by_idx = {lm.index: lm for lm in landmarks_2d}
    smplx_indices: list[int] = []
    target_uv: list[list[float]] = []
    weights: list[float] = []

    for mp_idx, smplx_idx, _, _ in get_mapped_index_pairs():
        lm = lm_by_idx.get(mp_idx)
        if lm is None or not lm.in_image_bounds:
            continue
        vis = lm.visibility if lm.visibility is not None else 1.0
        smplx_indices.append(smplx_idx)
        target_uv.append([lm.u_px, lm.v_px])
        weights.append(max(0.0, float(vis)))

    for smplx_name, (mp_a, mp_b) in MEDIAPIPE_MIDPOINT_TO_SMPLX_JOINT.items():
        lm_a = lm_by_idx.get(LANDMARK_NAME_TO_INDEX[mp_a])
        lm_b = lm_by_idx.get(LANDMARK_NAME_TO_INDEX[mp_b])
        if (
            lm_a is not None
            and lm_b is not None
            and lm_a.in_image_bounds
            and lm_b.in_image_bounds
            and smplx_name in SMPLX_JOINT_NAME_TO_INDEX
        ):
            vis_a = lm_a.visibility if lm_a.visibility is not None else 1.0
            vis_b = lm_b.visibility if lm_b.visibility is not None else 1.0
            smplx_indices.append(SMPLX_JOINT_NAME_TO_INDEX[smplx_name])
            target_uv.append(
                [0.5 * (lm_a.u_px + lm_b.u_px), 0.5 * (lm_a.v_px + lm_b.v_px)]
            )
            weights.append(max(0.0, 0.5 * (float(vis_a) + float(vis_b))))

    if not smplx_indices:
        raise ValueError("No valid in-bounds mapped landmarks for optimization.")

    return (
        torch.tensor(smplx_indices, dtype=torch.long, device=device),
        torch.tensor(target_uv, dtype=torch.float32, device=device),
        torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(-1),
    )


class DepthGuidedOptimizer:
    """Three-stage CPU optimizer aligning SMPL-X to RealSense depth and silhouette."""

    def __init__(self, config: OptimizationConfig) -> None:
        self._config = config

    def optimize(
        self,
        smplx_model: SMPLXModel,
        frame: RGBDFrame,
        human_mask: np.ndarray,
        landmarks_2d: list[Landmark2D],
        initial_params: SMPLXBodyParameters,
        realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    ) -> DepthOptimizationResult:
        """Run staged depth-guided SMPL-X optimization on CPU."""
        t_start = time.perf_counter()
        validate_body_parameters(initial_params)
        if human_mask.shape != frame.depth_raw.shape:
            raise ValueError(
                f"human_mask shape {human_mask.shape} != depth shape {frame.depth_raw.shape}"
            )

        initial_mesh = smplx_model.generate_mesh(initial_params)
        point_cloud: HumanPointCloud = build_clean_human_point_cloud(
            frame=frame,
            human_mask=human_mask,
            realsense_3d_landmarks=realsense_3d_landmarks,
            config=self._config,
            initial_mesh=initial_mesh,
        )
        if point_cloud.points.shape[0] == 0:
            raise ValueError("Clean human point cloud is empty; cannot optimize depth.")

        device = smplx_model.device
        obs_depth_t = torch.from_numpy(point_cloud.clean_depth_map).to(device).view(
            1, 1, frame.depth_raw.shape[0], frame.depth_raw.shape[1]
        )
        obs_valid_t = torch.from_numpy(
            point_cloud.valid_mask.astype(np.float32)
        ).to(device).view(1, 1, frame.depth_raw.shape[0], frame.depth_raw.shape[1])

        # Normalized Euclidean distance transform outside human_mask for silhouette loss.
        bg_u8 = (~human_mask).astype(np.uint8)
        dt_px = cv2.distanceTransform(bg_u8, cv2.DIST_L2, 5)
        dt_norm = np.clip(dt_px / 50.0, 0.0, 1.0).astype(np.float32)
        dt_t = torch.from_numpy(dt_norm).to(device).view(
            1, 1, frame.depth_raw.shape[0], frame.depth_raw.shape[1]
        )

        smplx_idx_t, target_uv_t, weights_t = _prepare_landmark_tensors(
            landmarks_2d, device=device
        )

        # Evaluate Phase 5 initial metrics on CPU.
        init_vis_mask, init_pred_depth, init_sil = compute_visible_vertex_mask(
            initial_mesh.vertices,
            initial_mesh.faces,
            frame.intrinsics,
            occlusion_tolerance_m=self._config.occlusion_tolerance_m,
        )
        with torch.no_grad():
            _, init_depth_stats = compute_depth_loss_and_stats(
                torch.from_numpy(initial_mesh.vertices).to(device),
                torch.from_numpy(init_vis_mask).to(device),
                obs_depth_t,
                obs_valid_t,
                frame.intrinsics,
                max_correspondence_m=self._config.max_depth_correspondence_m,
            )
        init_reproj = project_joints_to_image(
            initial_mesh.joints, landmarks_2d, frame.intrinsics
        )
        init_iou = compute_silhouette_iou(init_sil, human_mask)

        # Learnable & fixed parameters on CPU.
        transl = torch.tensor(
            initial_params.transl, dtype=torch.float32, device=device, requires_grad=True
        )
        global_orient = torch.tensor(
            initial_params.global_orient,
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        body_pose = torch.tensor(
            initial_params.body_pose,
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        betas = torch.tensor(
            initial_params.betas, dtype=torch.float32, device=device, requires_grad=True
        )
        init_body_pose_t = torch.tensor(
            initial_params.body_pose, dtype=torch.float32, device=device
        )
        expr_t = torch.tensor(
            initial_params.expression, dtype=torch.float32, device=device
        )
        jaw_t = torch.tensor(initial_params.jaw_pose, dtype=torch.float32, device=device)
        lhand_t = torch.tensor(
            initial_params.left_hand_pose, dtype=torch.float32, device=device
        )
        rhand_t = torch.tensor(
            initial_params.right_hand_pose, dtype=torch.float32, device=device
        )

        raw_model = smplx_model.raw_model
        faces_np = initial_mesh.faces
        w = self._config.weights
        loss_history: list[dict[str, Any]] = []

        stages = [
            ("stage1_global", self._config.stage1_iterations, self._config.stage1_lr, [transl, global_orient]),
            ("stage2_pose", self._config.stage2_iterations, self._config.stage2_lr, [body_pose, transl, global_orient]),
            ("stage3_shape", self._config.stage3_iterations, self._config.stage3_lr, [betas, body_pose]),
        ]

        global_step = 0
        for stage_name, num_iters, lr, opt_vars in stages:
            optimizer = torch.optim.Adam(opt_vars, lr=lr)
            best_stage_loss = float("inf")
            best_snapshot: dict[str, np.ndarray] | None = None
            stale_steps = 0
            vis_mask_t = torch.from_numpy(init_vis_mask).to(device)

            for step in range(num_iters):
                if step % self._config.visibility_refresh_steps == 0:
                    with torch.no_grad():
                        cur_out = raw_model(
                            betas=betas,
                            global_orient=global_orient,
                            body_pose=body_pose,
                            transl=transl,
                            expression=expr_t,
                            jaw_pose=jaw_t,
                            left_hand_pose=lhand_t,
                            right_hand_pose=rhand_t,
                            return_verts=True,
                        )
                        cur_verts = cur_out.vertices[0].detach().cpu().numpy()
                        vis_np, _, _ = compute_visible_vertex_mask(
                            cur_verts,
                            faces_np,
                            frame.intrinsics,
                            occlusion_tolerance_m=self._config.occlusion_tolerance_m,
                        )
                        vis_mask_t = torch.from_numpy(vis_np).to(device)

                optimizer.zero_grad()
                out = raw_model(
                    betas=betas,
                    global_orient=global_orient,
                    body_pose=body_pose,
                    transl=transl,
                    expression=expr_t,
                    jaw_pose=jaw_t,
                    left_hand_pose=lhand_t,
                    right_hand_pose=rhand_t,
                    return_verts=True,
                )
                verts_3d = out.vertices[0]
                joints_3d = out.joints[0]

                l_2d = compute_landmark_2d_loss(
                    joints_3d, smplx_idx_t, target_uv_t, weights_t, frame.intrinsics
                )
                l_depth, d_stats = compute_depth_loss_and_stats(
                    verts_3d,
                    vis_mask_t,
                    obs_depth_t,
                    obs_valid_t,
                    frame.intrinsics,
                    max_correspondence_m=self._config.max_depth_correspondence_m,
                )
                l_sil = compute_silhouette_loss(verts_3d, dt_t, frame.intrinsics)
                l_pose = compute_pose_prior_loss(body_pose)
                l_shape = compute_shape_prior_loss(betas)
                l_plaus = compute_plausibility_loss(body_pose, init_body_pose_t, betas)

                total_loss = (
                    w.landmark_2d * l_2d
                    + w.depth * l_depth
                    + w.silhouette * l_sil
                    + w.pose_prior * l_pose
                    + w.shape_prior * l_shape
                    + w.plausibility * l_plaus
                )

                if not torch.isfinite(total_loss):
                    logger.warning("Non-finite loss at %s step %d; restoring checkpoint.", stage_name, step)
                    break

                total_val = float(total_loss.item())
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_vars, max_norm=2.0)
                optimizer.step()

                loss_history.append(
                    {
                        "global_step": global_step,
                        "stage": stage_name,
                        "stage_step": step,
                        "total_loss": round(total_val, 5),
                        "landmark_2d": round(float(l_2d.item()), 5),
                        "depth": round(float(l_depth.item()), 5),
                        "silhouette": round(float(l_sil.item()), 5),
                        "pose_prior": round(float(l_pose.item()), 5),
                        "shape_prior": round(float(l_shape.item()), 5),
                        "plausibility": round(float(l_plaus.item()), 5),
                        "depth_mae_m": d_stats["mae_m"],
                    }
                )
                global_step += 1

                if total_val < best_stage_loss - self._config.early_stop_min_delta:
                    best_stage_loss = total_val
                    best_snapshot = {
                        "transl": transl.detach().cpu().numpy().copy(),
                        "global_orient": global_orient.detach().cpu().numpy().copy(),
                        "body_pose": body_pose.detach().cpu().numpy().copy(),
                        "betas": betas.detach().cpu().numpy().copy(),
                    }
                    stale_steps = 0
                else:
                    stale_steps += 1
                    if stale_steps >= self._config.early_stop_patience:
                        logger.info("Early stopping %s at step %d.", stage_name, step)
                        break

            if best_snapshot is not None:
                with torch.no_grad():
                    transl.copy_(torch.from_numpy(best_snapshot["transl"]).to(device))
                    global_orient.copy_(torch.from_numpy(best_snapshot["global_orient"]).to(device))
                    body_pose.copy_(torch.from_numpy(best_snapshot["body_pose"]).to(device))
                    betas.copy_(torch.from_numpy(best_snapshot["betas"]).to(device))

        optimized_params = SMPLXBodyParameters(
            gender=initial_params.gender,
            betas=betas.detach().cpu().numpy().astype(np.float32),
            global_orient=global_orient.detach().cpu().numpy().astype(np.float32),
            body_pose=body_pose.detach().cpu().numpy().astype(np.float32),
            transl=transl.detach().cpu().numpy().astype(np.float32),
            expression=copy.deepcopy(initial_params.expression),
            jaw_pose=copy.deepcopy(initial_params.jaw_pose),
            left_hand_pose=copy.deepcopy(initial_params.left_hand_pose),
            right_hand_pose=copy.deepcopy(initial_params.right_hand_pose),
        )
        validate_body_parameters(optimized_params)
        optimized_mesh: MeshData = smplx_model.generate_mesh(optimized_params)

        final_vis_mask, final_pred_depth, final_sil = compute_visible_vertex_mask(
            optimized_mesh.vertices,
            optimized_mesh.faces,
            frame.intrinsics,
            occlusion_tolerance_m=self._config.occlusion_tolerance_m,
        )
        with torch.no_grad():
            _, final_depth_stats = compute_depth_loss_and_stats(
                torch.from_numpy(optimized_mesh.vertices).to(device),
                torch.from_numpy(final_vis_mask).to(device),
                obs_depth_t,
                obs_valid_t,
                frame.intrinsics,
                max_correspondence_m=self._config.max_depth_correspondence_m,
            )
        final_reproj = project_joints_to_image(
            optimized_mesh.joints, landmarks_2d, frame.intrinsics
        )
        final_iou = compute_silhouette_iou(final_sil, human_mask)

        # Residual map where both observed clean depth and predicted depth exist.
        residual_map = np.zeros_like(final_pred_depth, dtype=np.float32)
        both_valid = point_cloud.valid_mask & (final_pred_depth > 0.0)
        residual_map[both_valid] = (
            final_pred_depth[both_valid] - point_cloud.clean_depth_map[both_valid]
        )

        runtime_sec = round(time.perf_counter() - t_start, 3)
        metrics = {
            "runtime_sec": runtime_sec,
            "total_steps_executed": len(loss_history),
            "point_cloud_stats": point_cloud.stats,
            "phase5_initial": {
                "mean_2d_error_px": init_reproj["mean_error_px"],
                "median_2d_error_px": init_reproj["median_error_px"],
                "max_2d_error_px": init_reproj["max_error_px"],
                "depth_mae_m": init_depth_stats["mae_m"],
                "depth_median_ae_m": init_depth_stats["median_ae_m"],
                "depth_rmse_m": init_depth_stats["rmse_m"],
                "valid_depth_correspondences": init_depth_stats["valid_correspondences"],
                "silhouette_iou": init_iou,
            },
            "phase6_optimized": {
                "mean_2d_error_px": final_reproj["mean_error_px"],
                "median_2d_error_px": final_reproj["median_error_px"],
                "max_2d_error_px": final_reproj["max_error_px"],
                "depth_mae_m": final_depth_stats["mae_m"],
                "depth_median_ae_m": final_depth_stats["median_ae_m"],
                "depth_rmse_m": final_depth_stats["rmse_m"],
                "valid_depth_correspondences": final_depth_stats["valid_correspondences"],
                "rejected_depth_correspondences": final_depth_stats["rejected_correspondences"],
                "silhouette_iou": final_iou,
                "visible_vertices": int(np.count_nonzero(final_vis_mask)),
                "total_vertices": int(optimized_mesh.vertices.shape[0]),
            },
            "mesh_valid": True,
        }

        logger.info(
            "Phase 6 optimization finished in %.2fs | depth MAE: %s -> %s m | IoU: %.4f -> %.4f | 2D mean: %s -> %s px",
            runtime_sec,
            init_depth_stats["mae_m"],
            final_depth_stats["mae_m"],
            init_iou,
            final_iou,
            init_reproj["mean_error_px"],
            final_reproj["mean_error_px"],
        )

        return DepthOptimizationResult(
            optimized_params=optimized_params,
            optimized_mesh=optimized_mesh,
            point_cloud=point_cloud,
            metrics=metrics,
            loss_history=loss_history,
            runtime_sec=runtime_sec,
            predicted_depth_map=final_pred_depth,
            depth_residual_map=residual_map,
            predicted_silhouette=final_sil,
            visible_vertex_mask=final_vis_mask,
        )


def save_optimization_json_outputs(
    result: DepthOptimizationResult,
    output_dir: Path,
) -> None:
    """Save optimization_metrics.json and optimization_loss_history.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "optimization_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(result.metrics, h, indent=2)
    with (output_dir / "optimization_loss_history.json").open("w", encoding="utf-8") as h:
        json.dump(result.loss_history, h, indent=2)
