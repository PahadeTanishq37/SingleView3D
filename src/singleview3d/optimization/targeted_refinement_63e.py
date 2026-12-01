"""Phase 6.3E: Targeted surface accuracy & clothing contour refinement."""

from __future__ import annotations

import time
from dataclasses import dataclass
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
    compute_silhouette_iou,
    compute_silhouette_loss,
)
from singleview3d.optimization.mesh_quality_refinement import (
    _build_face_adjacency,
    _evaluate_depth_on_mask,
    audit_mesh_geometry,
)
from singleview3d.optimization.refinement import build_depth_consistent_silhouette
from singleview3d.optimization.region_aware_refinement import (
    _build_pixel_region_map,
    _evaluate_regional_depth_from_raster,
    _smooth_vertex_weights,
    partition_13_anatomical_regions,
    split_depth_spatially_blocked,
)
from singleview3d.optimization.surface_correspondence import (
    CorrespondenceDiagnostics,
    build_correspondence_diagnostics,
    compute_depth_confidence_map,
    compute_region_point_to_mesh_attraction,
    compute_reliable_correspondence_loss,
    filter_floor_and_background_points,
)
from singleview3d.optimization.surface_deformation import (
    build_graph_laplacian,
    identify_face_protection_mask,
)
from singleview3d.optimization.visibility import (
    compute_visible_vertex_mask,
    rasterize_mesh_depth_and_silhouette,
)
from singleview3d.pose import FaceDetectionResult, Landmark2D, RealSense3DLandmark
from singleview3d.reconstruction import (
    MeshData,
    project_joints_to_image,
    validate_mesh_data,
)
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("optimization.targeted_refinement_63e")

REGION_NAMES_13: tuple[str, ...] = (
    "face_head",
    "neck",
    "shoulders",
    "chest_torso",
    "abdomen_waist",
    "left_arm",
    "right_arm",
    "hands",
    "hips",
    "left_thigh",
    "right_thigh",
    "knees",
    "legs_feet",
)

# Adaptive per-region parameters for Phase 6.3E:
# - High preservation on face_head, neck, hands
# - Flexible depth & silhouette recovery on right_thigh, left_thigh, knees, legs_feet, arms, torso
REGION_PARAMS_63E: dict[str, dict[str, float]] = {
    "face_head": {"lap": 380.0, "rel_edge": 4.2, "depth": 0.20, "anchor": 25.0, "chamfer": 0.0, "max_corr": 0.12, "max_disp": 0.12},
    "neck": {"lap": 260.0, "rel_edge": 3.0, "depth": 0.65, "anchor": 8.0, "chamfer": 0.2, "max_corr": 0.14, "max_disp": 0.12},
    "shoulders": {"lap": 65.0, "rel_edge": 1.1, "depth": 1.70, "anchor": 0.1, "chamfer": 1.0, "max_corr": 0.16, "max_disp": 0.15},
    "chest_torso": {"lap": 55.0, "rel_edge": 1.0, "depth": 1.75, "anchor": 0.05, "chamfer": 1.0, "max_corr": 0.16, "max_disp": 0.15},
    "abdomen_waist": {"lap": 50.0, "rel_edge": 0.9, "depth": 1.85, "anchor": 0.05, "chamfer": 1.0, "max_corr": 0.16, "max_disp": 0.15},
    "left_arm": {"lap": 80.0, "rel_edge": 1.4, "depth": 1.60, "anchor": 0.15, "chamfer": 1.2, "max_corr": 0.18, "max_disp": 0.16},
    "right_arm": {"lap": 95.0, "rel_edge": 1.6, "depth": 1.35, "anchor": 0.35, "chamfer": 0.9, "max_corr": 0.16, "max_disp": 0.14},
    "hands": {"lap": 200.0, "rel_edge": 2.8, "depth": 1.00, "anchor": 3.0, "chamfer": 0.5, "max_corr": 0.15, "max_disp": 0.13},
    "hips": {"lap": 34.0, "rel_edge": 0.75, "depth": 2.20, "anchor": 0.0, "chamfer": 1.3, "max_corr": 0.18, "max_disp": 0.16},
    "left_thigh": {"lap": 30.0, "rel_edge": 0.7, "depth": 2.40, "anchor": 0.0, "chamfer": 1.4, "max_corr": 0.22, "max_disp": 0.19},
    "right_thigh": {"lap": 26.0, "rel_edge": 0.65, "depth": 2.80, "anchor": 0.0, "chamfer": 1.6, "max_corr": 0.24, "max_disp": 0.21},
    "knees": {"lap": 55.0, "rel_edge": 1.1, "depth": 2.00, "anchor": 0.05, "chamfer": 1.2, "max_corr": 0.22, "max_disp": 0.20},
    "legs_feet": {"lap": 75.0, "rel_edge": 1.4, "depth": 1.70, "anchor": 0.15, "chamfer": 1.0, "max_corr": 0.20, "max_disp": 0.18},
}


@dataclass(frozen=True)
class TargetedRefinement63EResult:
    """Complete output of Phase 6.3E targeted surface refinement."""

    shape_base_mesh: MeshData
    part_b_mesh: MeshData
    refined_63c_mesh: MeshData
    refined_63d_mesh: MeshData
    refined_63e_mesh: MeshData
    displacement_63e: np.ndarray
    point_cloud: HumanPointCloud
    refined_silhouette: np.ndarray
    body_train_mask: np.ndarray
    train_mask: np.ndarray
    heldout_mask: np.ndarray
    visible_vertex_mask: np.ndarray
    regions: dict[str, np.ndarray]
    correspondence_diagnostics: CorrespondenceDiagnostics
    refinement_parameters: dict[str, Any]
    refinement_metrics: dict[str, Any]
    regional_validation_metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]


def refine_targeted_surface_63e(
    shape_base_mesh: MeshData,
    part_b_mesh: MeshData,
    refined_63c_mesh: MeshData,
    refined_63d_mesh: MeshData,
    displacement_63d: np.ndarray,
    frame: RGBDFrame,
    human_mask: np.ndarray,
    pose_landmarks_2d: list[Landmark2D],
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    face_result: FaceDetectionResult | None = None,
    iterations: int = 90,
    lr: float = 0.002,
    block_size_px: int = 8,
) -> TargetedRefinement63EResult:
    """Run Phase 6.3E refinement from Phase 6.3D with reliable correspondences."""
    t0 = time.perf_counter()
    for m in (shape_base_mesh, part_b_mesh, refined_63c_mesh, refined_63d_mesh):
        validate_mesh_data(m)
    device = torch.device("cpu")

    point_cloud = build_clean_human_point_cloud(
        frame=frame,
        human_mask=human_mask,
        realsense_3d_landmarks=realsense_3d_landmarks,
        config=opt_config,
        initial_mesh=shape_base_mesh,
    )
    refined_silhouette, _ = build_depth_consistent_silhouette(
        human_mask=human_mask,
        depth_raw=frame.depth_raw,
        clean_depth_valid_mask=point_cloud.valid_mask,
        hole_dilation_px=opt_config.silhouette_hole_dilation_px,
    )

    # Identical spatially blocked 80/20 split for fair validation across 6.3B–6.3E
    train_mask, heldout_mask = split_depth_spatially_blocked(
        point_cloud.valid_mask, block_size_px=block_size_px, heldout_fraction=0.20, seed=42
    )

    # Reject floor/background pixels ONLY in optimization masks (never alter heldout evaluation)
    body_valid_mask, floor_rejected, floor_y_thresh = filter_floor_and_background_points(
        point_cloud.valid_mask, point_cloud.clean_depth_map, refined_63d_mesh, frame.intrinsics
    )
    body_train_mask = train_mask & body_valid_mask
    conf_map = compute_depth_confidence_map(point_cloud.clean_depth_map, body_train_mask)

    h, w = frame.depth_raw.shape
    train_depth_map = np.where(body_train_mask, point_cloud.clean_depth_map, np.float32(0.0))
    obs_depth_t = torch.from_numpy(train_depth_map).to(device).view(1, 1, h, w)
    obs_valid_t = torch.from_numpy(body_train_mask.astype(np.float32)).to(device).view(1, 1, h, w)
    obs_conf_t = torch.from_numpy(conf_map).to(device).view(1, 1, h, w)

    # Pixel-level region map on training body pixels to prevent cross-limb pulling
    train_pix_regions = _build_pixel_region_map(
        shape_base_mesh, body_train_mask, point_cloud.clean_depth_map, frame.intrinsics
    )
    pix_reg_id_np = np.full((h, w), -1, dtype=np.float32)
    for r_idx, r_name in enumerate(REGION_NAMES_13):
        pix_reg_id_np[train_pix_regions[r_name]] = float(r_idx)
    pix_reg_id_t = torch.from_numpy(pix_reg_id_np).to(device).view(1, 1, h, w)

    # Floor-free silhouette for training dt_t
    v_all, u_all = np.nonzero(refined_silhouette)
    sil_train = refined_silhouette.copy()
    if v_all.size > 0:
        z_est = np.where(point_cloud.clean_depth_map[v_all, u_all] > 0.1, point_cloud.clean_depth_map[v_all, u_all], 2.05)
        y_est = (v_all.astype(np.float32) - frame.intrinsics.cy) * z_est / frame.intrinsics.fy
        floor_sil = y_est > floor_y_thresh
        sil_train[v_all[floor_sil], u_all[floor_sil]] = False
    dt_px = cv2.distanceTransform((~sil_train).astype(np.uint8), cv2.DIST_L2, 5)
    dt_t = torch.from_numpy(np.clip(dt_px / 50.0, 0.0, 1.0).astype(np.float32)).to(device).view(1, 1, h, w)

    # Prepare 3D body point cloud points & region IDs for same-region Chamfer attraction
    tv, tu = np.nonzero(body_train_mask)
    if tv.size > 0:
        tz = point_cloud.clean_depth_map[tv, tu]
        tx = (tu.astype(np.float32) - frame.intrinsics.cx) * tz / frame.intrinsics.fx
        ty = (tv.astype(np.float32) - frame.intrinsics.cy) * tz / frame.intrinsics.fy
        pc_pts_t = torch.from_numpy(np.stack((tx, ty, tz), axis=1)).to(device)
        pc_reg_t = torch.from_numpy(pix_reg_id_np[tv, tu].astype(np.int64)).to(device)
    else:
        pc_pts_t = torch.empty((0, 3), dtype=torch.float32, device=device)
        pc_reg_t = torch.empty((0,), dtype=torch.long, device=device)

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
    base_areas_safe_t = torch.clamp(0.5 * torch.norm(torch.cross(v1_b - v0_b, v2_b - v0_b, dim=1), dim=1), min=1e-7)
    fa_np, fb_np = _build_face_adjacency(shape_base_mesh.faces)
    fa_t = torch.tensor(fa_np, dtype=torch.long, device=device)
    fb_t = torch.tensor(fb_np, dtype=torch.long, device=device)

    vis_np, _, _ = compute_visible_vertex_mask(
        refined_63d_mesh.vertices,
        refined_63d_mesh.faces,
        frame.intrinsics,
        occlusion_tolerance_m=opt_config.occlusion_tolerance_m,
    )
    vis_mask_t = torch.from_numpy(vis_np).to(device)
    face_mask_t = torch.from_numpy(identify_face_protection_mask(shape_base_mesh, radius_m=0.13)).to(device)
    hidden_mask_t = ~vis_mask_t

    regions = partition_13_anatomical_regions(shape_base_mesh)
    n_verts = v_base_np.shape[0]
    v_reg_id_np = np.zeros(n_verts, dtype=np.int64)
    w_lap_np = np.full(n_verts, 80.0, dtype=np.float32)
    w_edge_np = np.full(n_verts, 1.4, dtype=np.float32)
    w_depth_np = np.full(n_verts, 1.5, dtype=np.float32)
    w_anchor_np = np.full(n_verts, 0.2, dtype=np.float32)
    max_corr_np = np.full(n_verts, 0.16, dtype=np.float32)
    max_disp_np = np.full(n_verts, 0.16, dtype=np.float32)

    for r_idx, r_name in enumerate(REGION_NAMES_13):
        r_mask = regions[r_name]
        rp = REGION_PARAMS_63E[r_name]
        v_reg_id_np[r_mask] = r_idx
        w_lap_np[r_mask] = rp["lap"]
        w_edge_np[r_mask] = rp["rel_edge"]
        w_depth_np[r_mask] = rp["depth"]
        w_anchor_np[r_mask] = rp["anchor"]
        max_corr_np[r_mask] = rp["max_corr"]
        max_disp_np[r_mask] = rp["max_disp"]

    w_lap_np = _smooth_vertex_weights(w_lap_np, edges_np, num_iters=3)
    w_edge_np = _smooth_vertex_weights(w_edge_np, edges_np, num_iters=3)
    w_depth_np = _smooth_vertex_weights(w_depth_np, edges_np, num_iters=3)
    w_anchor_np = _smooth_vertex_weights(w_anchor_np, edges_np, num_iters=3)
    max_disp_np = _smooth_vertex_weights(max_disp_np, edges_np, num_iters=3)

    v_reg_id_t = torch.from_numpy(v_reg_id_np).to(device)
    w_lap_t = torch.from_numpy(w_lap_np).to(device)
    w_edge_e_t = 0.5 * (torch.from_numpy(w_edge_np).to(device)[e0_t] + torch.from_numpy(w_edge_np).to(device)[e1_t])
    w_depth_t = torch.from_numpy(w_depth_np).to(device)
    w_anchor_t = torch.from_numpy(w_anchor_np).to(device)
    max_corr_t = torch.from_numpy(max_corr_np).to(device)
    max_disp_t = torch.from_numpy(max_disp_np).to(device).unsqueeze(-1)
    chamfer_w_t = torch.tensor([REGION_PARAMS_63E[r]["chamfer"] for r in REGION_NAMES_13], dtype=torch.float32, device=device)

    disp_63d_np = displacement_63d.astype(np.float32)
    disp_63d_t = torch.from_numpy(disp_63d_np).to(device)
    disp = torch.tensor(disp_63d_np, dtype=torch.float32, device=device, requires_grad=True)

    optimizer = torch.optim.Adam([disp], lr=lr)
    loss_history: list[dict[str, Any]] = []

    for step in range(iterations):
        optimizer.zero_grad()
        v_def = v_base_t + disp

        l_depth, d_stats = compute_reliable_correspondence_loss(
            v_def,
            shape_base_mesh.faces,
            vis_mask_t,
            obs_depth_t,
            obs_valid_t,
            obs_conf_t,
            v_reg_id_t,
            pix_reg_id_t,
            w_depth_t,
            max_corr_t,
            frame.intrinsics,
            huber_beta_m=0.025,
        )
        l_sil = compute_silhouette_loss(v_def, dt_t, frame.intrinsics)
        l_chamfer = compute_region_point_to_mesh_attraction(
            v_def, vis_mask_t, v_reg_id_t, pc_pts_t, pc_reg_t, chamfer_w_t
        )

        edge_vecs = v_def[e0_t] - v_def[e1_t]
        edge_lens = torch.sqrt(torch.sum(edge_vecs**2, dim=1) + 1e-10)
        rel_edge_err = (edge_lens - base_edge_len_t) * inv_base_len_t
        l_rel_edge = torch.mean(w_edge_e_t * (rel_edge_err**2))

        lap_d = torch.sparse.mm(laplacian_t, disp)
        l_lap = torch.mean(w_lap_t.unsqueeze(-1) * (lap_d**2))

        fv0, fv1, fv2 = v_def[faces_t[:, 0]], v_def[faces_t[:, 1]], v_def[faces_t[:, 2]]
        f_cross = torch.cross(fv1 - fv0, fv2 - fv0, dim=1)
        f_areas = 0.5 * torch.sqrt(torch.sum(f_cross**2, dim=1) + 1e-16)
        l_tri_area = torch.mean(F.relu(0.35 - (f_areas / base_areas_safe_t)) ** 2)

        f_normals = f_cross / torch.clamp(2.0 * f_areas.unsqueeze(-1), min=1e-8)
        l_normal = (
            torch.mean(1.0 - torch.sum(f_normals[fa_t] * f_normals[fb_t], dim=1))
            if fa_t.numel() > 0
            else torch.tensor(0.0, device=device)
        )

        l_face = (
            torch.mean((disp[face_mask_t] - disp_63d_t[face_mask_t]) ** 2)
            if torch.any(face_mask_t)
            else torch.tensor(0.0, device=device)
        )
        l_hidden = (
            torch.mean((disp[hidden_mask_t] - disp_63d_t[hidden_mask_t]) ** 2)
            if torch.any(hidden_mask_t)
            else torch.tensor(0.0, device=device)
        )
        l_region_anchor = torch.mean(w_anchor_t.unsqueeze(-1) * ((disp - disp_63d_t) ** 2))

        total_loss = (
            20.0 * l_depth
            + 5.5 * l_sil
            + 3.5 * l_chamfer
            + l_rel_edge
            + l_lap
            + 5.5 * l_tri_area
            + 0.08 * l_normal
            + 50.0 * l_face
            + 20.0 * l_hidden
            + l_region_anchor
        )

        if not torch.isfinite(total_loss):
            logger.warning("Non-finite loss at 6.3E step %d; stopping.", step)
            break

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([disp], max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            norms = torch.norm(disp, dim=1, keepdim=True)
            scale = torch.clamp(max_disp_t / torch.clamp(norms, min=1e-8), max=1.0)
            disp.mul_(scale)

        loss_history.append(
            {
                "step": step,
                "total_loss": round(float(total_loss.item()), 6),
                "depth": round(float(l_depth.item()), 6),
                "silhouette": round(float(l_sil.item()), 6),
                "chamfer": round(float(l_chamfer.item()), 6),
                "rel_edge": round(float(l_rel_edge.item()), 6),
                "laplacian": round(float(l_lap.item()), 8),
                "tri_area": round(float(l_tri_area.item()), 6),
                "train_depth_mae_m": d_stats["mae_m"],
            }
        )

    with torch.no_grad():
        disp_63e_np = disp.detach().cpu().numpy().astype(np.float32)
        v_63e_np = (v_base_np + disp_63e_np).astype(np.float32)
        lap_b = float(torch.mean(torch.sparse.mm(laplacian_t, torch.from_numpy((part_b_mesh.vertices - v_base_np).astype(np.float32)).to(device)) ** 2).item())
        lap_c = float(torch.mean(torch.sparse.mm(laplacian_t, torch.from_numpy((refined_63c_mesh.vertices - v_base_np).astype(np.float32)).to(device)) ** 2).item())
        lap_d = float(torch.mean(torch.sparse.mm(laplacian_t, disp_63d_t) ** 2).item())
        lap_e = float(torch.mean(torch.sparse.mm(laplacian_t, disp) ** 2).item())

    refined_63e_mesh = MeshData(
        vertices=v_63e_np,
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )
    validate_mesh_data(refined_63e_mesh)

    # Identical geometry audit & spatially blocked held-out evaluation across 6.3B–6.3E
    q_b = audit_mesh_geometry(shape_base_mesh, part_b_mesh, (part_b_mesh.vertices - v_base_np).astype(np.float32), lap_b)
    q_c = audit_mesh_geometry(shape_base_mesh, refined_63c_mesh, (refined_63c_mesh.vertices - v_base_np).astype(np.float32), lap_c)
    q_d = audit_mesh_geometry(shape_base_mesh, refined_63d_mesh, disp_63d_np, lap_d)
    q_e = audit_mesh_geometry(shape_base_mesh, refined_63e_mesh, disp_63e_np, lap_e)

    eval_train_b = _evaluate_depth_on_mask(part_b_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_train_c = _evaluate_depth_on_mask(refined_63c_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_train_d = _evaluate_depth_on_mask(refined_63d_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_train_e = _evaluate_depth_on_mask(refined_63e_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)

    eval_held_b = _evaluate_depth_on_mask(part_b_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_held_c = _evaluate_depth_on_mask(refined_63c_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_held_d = _evaluate_depth_on_mask(refined_63d_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_held_e = _evaluate_depth_on_mask(refined_63e_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)

    iou_b = compute_silhouette_iou(eval_held_b["pred_sil"], refined_silhouette)
    iou_c = compute_silhouette_iou(eval_held_c["pred_sil"], refined_silhouette)
    iou_d = compute_silhouette_iou(eval_held_d["pred_sil"], refined_silhouette)
    iou_e = compute_silhouette_iou(eval_held_e["pred_sil"], refined_silhouette)

    body_eval = project_joints_to_image(refined_63e_mesh.joints, pose_landmarks_2d, frame.intrinsics)
    face_eval = (
        evaluate_face_reprojection(refined_63e_mesh.joints, face_result, frame.intrinsics)
        if face_result is not None and face_result.detected
        else None
    )

    pd_b, _ = rasterize_mesh_depth_and_silhouette(part_b_mesh.vertices, part_b_mesh.faces, frame.intrinsics)
    pd_c, _ = rasterize_mesh_depth_and_silhouette(refined_63c_mesh.vertices, refined_63c_mesh.faces, frame.intrinsics)
    pd_d, _ = rasterize_mesh_depth_and_silhouette(refined_63d_mesh.vertices, refined_63d_mesh.faces, frame.intrinsics)
    pd_e, _ = rasterize_mesh_depth_and_silhouette(refined_63e_mesh.vertices, refined_63e_mesh.faces, frame.intrinsics)

    pixel_regions = _build_pixel_region_map(
        shape_base_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics
    )
    reg_b = _evaluate_regional_depth_from_raster(pd_b, pixel_regions, point_cloud.clean_depth_map)
    reg_c = _evaluate_regional_depth_from_raster(pd_c, pixel_regions, point_cloud.clean_depth_map)
    reg_d = _evaluate_regional_depth_from_raster(pd_d, pixel_regions, point_cloud.clean_depth_map)
    reg_e = _evaluate_regional_depth_from_raster(pd_e, pixel_regions, point_cloud.clean_depth_map)

    corr_diag = build_correspondence_diagnostics(
        shape_base_mesh,
        refined_63e_mesh,
        point_cloud.clean_depth_map,
        point_cloud.valid_mask,
        body_valid_mask,
        heldout_mask,
        frame.intrinsics,
        pd_e,
        floor_rejected,
        floor_y_thresh,
    )

    runtime_sec = round(time.perf_counter() - t0, 3)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "pred_sil"}

    refinement_parameters = {
        "iterations": iterations,
        "lr": lr,
        "block_size_px": block_size_px,
        "floor_y_threshold_m": round(floor_y_thresh, 4),
        "region_params": REGION_PARAMS_63E,
    }
    refinement_metrics = {
        "runtime_sec": runtime_sec,
        "split_method": f"spatially_blocked_{block_size_px}x{block_size_px}",
        "train_pixel_count": int(np.count_nonzero(train_mask)),
        "heldout_pixel_count": int(np.count_nonzero(heldout_mask)),
        "models": {
            "phase_6_3b": {"train_depth": _strip(eval_train_b), "heldout_depth": _strip(eval_held_b), "silhouette_iou": iou_b, "mesh_quality": q_b},
            "phase_6_3c": {"train_depth": _strip(eval_train_c), "heldout_depth": _strip(eval_held_c), "silhouette_iou": iou_c, "mesh_quality": q_c},
            "phase_6_3d": {"train_depth": _strip(eval_train_d), "heldout_depth": _strip(eval_held_d), "silhouette_iou": iou_d, "mesh_quality": q_d},
            "phase_6_3e": {
                "train_depth": _strip(eval_train_e),
                "heldout_depth": _strip(eval_held_e),
                "silhouette_iou": iou_e,
                "body_2d_mean_error_px": body_eval["mean_error_px"],
                "facial_2d_mean_error_px": face_eval["mean_error_px"] if face_eval else None,
                "mesh_quality": q_e,
            },
        },
    }
    regional_validation_metrics = {
        "split_method": f"spatially_blocked_{block_size_px}x{block_size_px}",
        "heldout_regional_depth": {
            "phase_6_3b": reg_b,
            "phase_6_3c": reg_c,
            "phase_6_3d": reg_d,
            "phase_6_3e": reg_e,
        },
    }

    logger.info(
        "Phase 6.3E finished in %.2fs | near_degen: %d->%d->%d->%d | heldout MAE: %s->%s->%s->%s m | IoU: %.4f->%.4f->%.4f->%.4f",
        runtime_sec,
        q_b["near_degenerate_triangles_1e7"],
        q_c["near_degenerate_triangles_1e7"],
        q_d["near_degenerate_triangles_1e7"],
        q_e["near_degenerate_triangles_1e7"],
        eval_held_b["mae_m"],
        eval_held_c["mae_m"],
        eval_held_d["mae_m"],
        eval_held_e["mae_m"],
        iou_b,
        iou_c,
        iou_d,
        iou_e,
    )

    return TargetedRefinement63EResult(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=part_b_mesh,
        refined_63c_mesh=refined_63c_mesh,
        refined_63d_mesh=refined_63d_mesh,
        refined_63e_mesh=refined_63e_mesh,
        displacement_63e=disp_63e_np,
        point_cloud=point_cloud,
        refined_silhouette=refined_silhouette,
        body_train_mask=body_train_mask,
        train_mask=train_mask,
        heldout_mask=heldout_mask,
        visible_vertex_mask=vis_np,
        regions=regions,
        correspondence_diagnostics=corr_diag,
        refinement_parameters=refinement_parameters,
        refinement_metrics=refinement_metrics,
        regional_validation_metrics=regional_validation_metrics,
        loss_history=loss_history,
    )
