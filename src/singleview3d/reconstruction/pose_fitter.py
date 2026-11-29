"""Initial 2D MediaPipe landmark pose fitting for SMPL-X on CPU."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from singleview3d.camera import CameraIntrinsics
from singleview3d.pose.landmarks import LANDMARK_NAME_TO_INDEX
from singleview3d.pose.pose_result import Landmark2D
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
from singleview3d.reconstruction.smplx_model import SMPLXModel
from singleview3d.utils.config import SMPLXConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("reconstruction.pose_fitter")


class PoseFitter:
    """Fits SMPL-X global orientation, translation, and body pose to 2D landmarks."""

    def __init__(self, config: SMPLXConfig) -> None:
        self._config = config

    def fit(
        self,
        smplx_model: SMPLXModel,
        landmarks_2d: list[Landmark2D],
        intrinsics: CameraIntrinsics,
        initial_params: SMPLXBodyParameters | None = None,
        initial_depth_m: float = 2.1,
    ) -> tuple[SMPLXBodyParameters, dict[str, Any]]:
        """Optimize global_orient, transl, and body_pose with fixed betas on CPU."""
        if not landmarks_2d:
            raise ValueError("Cannot fit SMPL-X pose: landmarks_2d is empty.")
        if initial_depth_m <= 0:
            raise ValueError(f"initial_depth_m must be positive, got {initial_depth_m}")

        base = initial_params or create_neutral_parameters(
            gender=self._config.gender,
            num_betas=self._config.num_betas,
            num_expression_coeffs=self._config.num_expression_coeffs,
        )
        validate_body_parameters(base)

        # SMPL-X +Y is up while OpenCV/RealSense +Y is down; initialize 180 deg around X.
        init_orient = (
            base.global_orient.copy()
            if np.any(base.global_orient != 0)
            else np.array([[np.pi, 0.0, 0.0]], dtype=np.float32)
        )
        init_transl = (
            base.transl.copy()
            if np.any(base.transl != 0)
            else np.array([[0.0, 0.0, float(initial_depth_m)]], dtype=np.float32)
        )

        lm_by_idx = {lm.index: lm for lm in landmarks_2d}
        direct_pairs = get_mapped_index_pairs()

        mp_indices: list[int] = []
        smplx_indices: list[int] = []
        target_uv: list[list[float]] = []
        weights: list[float] = []

        for mp_idx, smplx_idx, _, _ in direct_pairs:
            lm = lm_by_idx.get(mp_idx)
            if lm is None or not lm.in_image_bounds:
                continue
            vis = lm.visibility if lm.visibility is not None else 1.0
            mp_indices.append(mp_idx)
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
                    [(lm_a.u_px + lm_b.u_px) * 0.5, (lm_a.v_px + lm_b.v_px) * 0.5]
                )
                weights.append(max(0.0, 0.5 * (float(vis_a) + float(vis_b))))

        if not smplx_indices:
            raise ValueError("No valid in-bounds mapped landmarks available for fitting.")

        device = smplx_model.device
        target_t = torch.tensor(target_uv, dtype=torch.float32, device=device)
        weights_t = torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(-1)
        smplx_idx_t = torch.tensor(smplx_indices, dtype=torch.long, device=device)

        betas_t = torch.tensor(base.betas, dtype=torch.float32, device=device)
        expr_t = torch.tensor(base.expression, dtype=torch.float32, device=device)
        jaw_t = torch.tensor(base.jaw_pose, dtype=torch.float32, device=device)
        lhand_t = torch.tensor(base.left_hand_pose, dtype=torch.float32, device=device)
        rhand_t = torch.tensor(base.right_hand_pose, dtype=torch.float32, device=device)

        global_orient = torch.tensor(
            init_orient, dtype=torch.float32, device=device, requires_grad=True
        )
        transl = torch.tensor(
            init_transl, dtype=torch.float32, device=device, requires_grad=True
        )
        body_pose = torch.tensor(
            base.body_pose.copy(), dtype=torch.float32, device=device, requires_grad=True
        )

        optimizer = torch.optim.Adam(
            [global_orient, transl, body_pose], lr=self._config.learning_rate
        )
        fx = torch.tensor(intrinsics.fx, dtype=torch.float32, device=device)
        fy = torch.tensor(intrinsics.fy, dtype=torch.float32, device=device)
        cx = torch.tensor(intrinsics.cx, dtype=torch.float32, device=device)
        cy = torch.tensor(intrinsics.cy, dtype=torch.float32, device=device)

        initial_loss = 0.0
        final_loss = 0.0
        raw_model = smplx_model.raw_model

        for step in range(self._config.fitting_iterations):
            optimizer.zero_grad()
            out = raw_model(
                betas=betas_t,
                global_orient=global_orient,
                body_pose=body_pose,
                transl=transl,
                expression=expr_t,
                jaw_pose=jaw_t,
                left_hand_pose=lhand_t,
                right_hand_pose=rhand_t,
                return_verts=False,
            )
            joints_3d = out.joints[0, smplx_idx_t, :]
            z_safe = torch.clamp(joints_3d[:, 2], min=0.2)
            u_proj = fx * (joints_3d[:, 0] / z_safe) + cx
            v_proj = fy * (joints_3d[:, 1] / z_safe) + cy
            proj_uv = torch.stack((u_proj, v_proj), dim=-1)

            reproj_err = torch.mean(weights_t * ((proj_uv - target_t) ** 2))
            pose_reg = self._config.pose_reg_weight * torch.mean(body_pose**2)
            loss = reproj_err + pose_reg

            if step == 0:
                initial_loss = float(loss.item())
            final_loss = float(loss.item())

            loss.backward()
            optimizer.step()

        fitted = SMPLXBodyParameters(
            gender=base.gender,
            betas=base.betas.copy(),
            global_orient=global_orient.detach().cpu().numpy().astype(np.float32),
            body_pose=body_pose.detach().cpu().numpy().astype(np.float32),
            transl=transl.detach().cpu().numpy().astype(np.float32),
            expression=base.expression.copy(),
            jaw_pose=base.jaw_pose.copy(),
            left_hand_pose=base.left_hand_pose.copy(),
            right_hand_pose=base.right_hand_pose.copy(),
        )
        validate_body_parameters(fitted)

        metrics = {
            "iterations": self._config.fitting_iterations,
            "num_joint_constraints": len(smplx_indices),
            "initial_loss": round(initial_loss, 4),
            "final_loss": round(final_loss, 4),
        }
        logger.info(
            "2D pose fitting completed: constraints=%d, loss %.4f -> %.4f",
            len(smplx_indices),
            initial_loss,
            final_loss,
        )
        return fitted, metrics
