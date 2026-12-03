"""Phase 8.9 Part B: Facial detail protection, landmark alignment, and edge-preserving depth check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.face_refinement import evaluate_face_reprojection
from singleview3d.optimization.loss_functions import compute_depth_loss_and_stats
from singleview3d.optimization.surface_deformation import (
    build_graph_laplacian,
    identify_face_protection_mask,
)
from singleview3d.optimization.visibility import compute_visible_vertex_mask
from singleview3d.pose import FaceDetectionResult, Landmark2D
from singleview3d.pose.face_estimator import FaceEstimator, extract_facial_depth_stats
from singleview3d.pose.face_landmarks import extract_head_roi_from_pose
from singleview3d.reconstruction import MeshData, validate_mesh_data
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer


@dataclass(frozen=True)
class FaceRecoveryResult89:
    """Facial landmark, depth, and edge-preserving refinement diagnostics."""

    mesh: MeshData
    face_detection: FaceDetectionResult
    roi_bbox: tuple[int, int, int, int]
    facial_depth_map: np.ndarray
    facial_depth_mask: np.ndarray
    face_protection_mask: np.ndarray
    metrics: dict[str, Any]


def recover_facial_detail_89(
    shape_base_mesh: MeshData,
    input_mesh: MeshData,
    frame: RGBDFrame,
    human_mask: np.ndarray,
    pose_landmarks_2d: list[Landmark2D],
    face_estimator: FaceEstimator | None = None,
    iterations: int = 20,
    lr: float = 0.0008,
) -> FaceRecoveryResult89:
    """Refine facial vertices only against valid RealSense facial depth while protecting landmarks."""
    validate_mesh_data(input_mesh)
    fe = face_estimator or FaceEstimator()
    face_det = fe.estimate_face(frame.color, pose_landmarks_2d, frame=frame, human_mask=human_mask)
    h, w = frame.depth_raw.shape
    roi_bbox = face_det.roi_bbox if face_det.detected else extract_head_roi_from_pose(pose_landmarks_2d, w, h)
    f_depth, f_mask, f_dstats = extract_facial_depth_stats(frame, roi_bbox, human_mask=human_mask)
    face_prot = identify_face_protection_mask(shape_base_mesh, radius_m=0.13)

    # Evaluate facial depth MAE/RMSE before refinement
    def _face_depth_err(msh: MeshData) -> tuple[float | None, float | None]:
        ze = rasterize_exact_depth_buffer(msh.vertices, msh.faces, frame.intrinsics)
        both = f_mask & (ze > 0.1) & (f_depth > 0.1)
        if not np.any(both):
            return None, None
        err = np.abs(ze[both] - f_depth[both])
        return round(float(np.mean(err)), 5), round(float(np.sqrt(np.mean(err**2))), 5)

    mae_before, rmse_before = _face_depth_err(input_mesh)
    reproj = evaluate_face_reprojection(input_mesh.joints, face_det, frame.intrinsics) if face_det.detected else {}

    # Edge-preserving refinement strictly inside facial ROI where depth is valid
    if np.any(f_mask):
        device = torch.device("cpu")
        obs_d_t = torch.from_numpy(f_depth).to(device).view(1, 1, h, w)
        obs_v_t = torch.from_numpy(f_mask.astype(np.float32)).to(device).view(1, 1, h, w)
        v_in_t = torch.from_numpy(input_mesh.vertices.astype(np.float32)).to(device)
        lap_t, edges_np, base_len_t = build_graph_laplacian(
            input_mesh.vertices.shape[0], input_mesh.faces, input_mesh.vertices, device
        )
        e0_t = torch.tensor(edges_np[:, 0], dtype=torch.long, device=device)
        e1_t = torch.tensor(edges_np[:, 1], dtype=torch.long, device=device)
        inv_len_t = 1.0 / torch.clamp(base_len_t, min=0.002)

        vis_np, _, _ = compute_visible_vertex_mask(input_mesh.vertices, input_mesh.faces, frame.intrinsics, 0.04)
        face_vis_t = torch.from_numpy(face_prot & vis_np).to(device)
        non_face_t = torch.from_numpy(~face_prot).to(device)

        delta = torch.zeros_like(v_in_t, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        for _ in range(iterations):
            opt.zero_grad()
            v_def = v_in_t + delta
            l_d, _ = compute_depth_loss_and_stats(
                v_def, face_vis_t, obs_d_t, obs_v_t, frame.intrinsics,
                max_correspondence_m=0.05, huber_beta_m=0.010,
            )
            e_lens = torch.sqrt(torch.sum((v_def[e0_t] - v_def[e1_t]) ** 2, dim=1) + 1e-10)
            l_edge = torch.mean(((e_lens - base_len_t) * inv_len_t) ** 2)
            l_lap = torch.mean(torch.sparse.mm(lap_t, delta) ** 2)
            l_lock = torch.mean(delta[non_face_t] ** 2) if torch.any(non_face_t) else torch.tensor(0.0)
            loss = 18.0 * l_d + 220.0 * l_lap + 4.0 * l_edge + 80.0 * l_lock
            if not torch.isfinite(loss):
                break
            loss.backward()
            opt.step()
            with torch.no_grad():
                dn = torch.norm(delta, dim=1, keepdim=True)
                delta.mul_(torch.clamp(0.008 / torch.clamp(dn, min=1e-8), max=1.0))

        v_out = (v_in_t + delta).detach().cpu().numpy().astype(np.float32)
        out_mesh = MeshData(v_out, input_mesh.faces.copy(), input_mesh.joints.copy(), input_mesh.joint_names)
        validate_mesh_data(out_mesh)
    else:
        out_mesh = input_mesh

    mae_after, rmse_after = _face_depth_err(out_mesh)
    roi_px = max(f_dstats.get("roi_pixels", 1), 1)
    valid_px = f_dstats.get("valid_facial_depth_pixels", 0)
    metrics = {
        "face_detected": face_det.detected,
        "all_landmarks_count": len(face_det.all_landmarks_uv),
        "semantic_landmarks_count": len(face_det.semantic_landmarks),
        "roi_bbox": list(roi_bbox),
        "roi_size_px": [int(roi_bbox[2] - roi_bbox[0]), int(roi_bbox[3] - roi_bbox[1])],
        "valid_facial_depth_pixels": valid_px,
        "valid_facial_depth_pct": round(100.0 * valid_px / roi_px, 2),
        "facial_depth_mae_before_m": mae_before,
        "facial_depth_rmse_before_m": rmse_before,
        "facial_depth_mae_after_m": mae_after,
        "facial_depth_rmse_after_m": rmse_after,
        "facial_reprojection": reproj,
    }
    return FaceRecoveryResult89(
        mesh=out_mesh,
        face_detection=face_det,
        roi_bbox=roi_bbox,
        facial_depth_map=f_depth,
        facial_depth_mask=f_mask,
        face_protection_mask=face_prot,
        metrics=metrics,
    )
