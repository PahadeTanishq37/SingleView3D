"""Phase 8.4B: Confidence-weighted human silhouette boundary refinement."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import CameraIntrinsics, RGBDFrame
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
from singleview3d.optimization.refinement import build_depth_consistent_silhouette
from singleview3d.optimization.region_aware_refinement import (
    _build_pixel_region_map,
    _smooth_vertex_weights,
    partition_13_anatomical_regions,
)
from singleview3d.optimization.surface_deformation import (
    build_graph_laplacian,
    identify_face_protection_mask,
)
from singleview3d.optimization.visibility import (
    compute_vertex_normals,
    compute_visible_vertex_mask,
)
from singleview3d.pose import Landmark2D, RealSense3DLandmark
from singleview3d.reconstruction import (
    MeshData,
    project_joints_to_image,
    validate_mesh_data,
)
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer

logger = get_logger("optimization.boundary_refinement_84b")

SEVEN_REGIONS_MAP: dict[str, tuple[str, ...]] = {
    "head_face": ("face_head", "neck"),
    "hands_fingers": ("hands",),
    "shoulders_arms": ("shoulders", "left_arm", "right_arm"),
    "chest_torso": ("chest_torso",),
    "waist_hips": ("abdomen_waist", "hips"),
    "thighs_knees": ("left_thigh", "right_thigh", "knees"),
    "lower_legs_feet": ("legs_feet",),
}

# Region-aware weights:
# - Priority boundary refinement: hands_fingers, shoulders_arms, head_face, thighs_knees, lower_legs_feet
# - Protected: chest_torso (already ~100% recall)
REGION_BOUNDARY_WEIGHTS: dict[str, dict[str, float]] = {
    "face_head": {"bnd": 1.35, "lap": 180.0, "rel_edge": 2.5, "anchor": 1.2},
    "neck": {"bnd": 0.90, "lap": 180.0, "rel_edge": 2.5, "anchor": 2.0},
    "shoulders": {"bnd": 1.50, "lap": 65.0, "rel_edge": 1.1, "anchor": 0.25},
    "chest_torso": {"bnd": 0.05, "lap": 200.0, "rel_edge": 3.0, "anchor": 18.0},
    "abdomen_waist": {"bnd": 0.70, "lap": 90.0, "rel_edge": 1.5, "anchor": 2.0},
    "left_arm": {"bnd": 1.65, "lap": 60.0, "rel_edge": 1.0, "anchor": 0.15},
    "right_arm": {"bnd": 1.65, "lap": 60.0, "rel_edge": 1.0, "anchor": 0.15},
    "hands": {"bnd": 1.85, "lap": 75.0, "rel_edge": 1.3, "anchor": 0.15},
    "hips": {"bnd": 1.15, "lap": 55.0, "rel_edge": 1.0, "anchor": 0.5},
    "left_thigh": {"bnd": 1.40, "lap": 45.0, "rel_edge": 0.9, "anchor": 0.25},
    "right_thigh": {"bnd": 1.45, "lap": 45.0, "rel_edge": 0.9, "anchor": 0.25},
    "knees": {"bnd": 1.40, "lap": 50.0, "rel_edge": 1.0, "anchor": 0.25},
    "legs_feet": {"bnd": 1.55, "lap": 60.0, "rel_edge": 1.1, "anchor": 0.20},
}


@dataclass(frozen=True)
class BoundarySupervision:
    """Confidence-weighted silhouette and contour supervision maps."""

    clean_silhouette: np.ndarray
    boundary_mask: np.ndarray
    confidence_map: np.ndarray
    dt_outside_norm: np.ndarray


@dataclass(frozen=True)
class BoundaryRefinement84BResult:
    """Complete output of Phase 8.4B silhouette boundary refinement."""

    shape_base_mesh: MeshData
    baseline_mesh: MeshData
    refined_mesh: MeshData
    displacement_field: np.ndarray
    point_cloud: HumanPointCloud
    supervision: BoundarySupervision
    visible_vertex_mask: np.ndarray
    rim_vertex_mask: np.ndarray
    regions_13: dict[str, np.ndarray]
    metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]


def build_boundary_confidence_map(
    prob_map: np.ndarray | None,
    completed_mask: np.ndarray,
    depth_raw: np.ndarray,
    depth_scale: float,
    valid_depth_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    pose_landmarks_2d: list[Landmark2D],
    hole_dilation_px: int = 5,
) -> BoundarySupervision:
    """Construct confidence-weighted silhouette & contour maps from RGB-D + pose."""
    h, w = completed_mask.shape
    clean_sil, _ = build_depth_consistent_silhouette(
        human_mask=completed_mask,
        depth_raw=depth_raw,
        clean_depth_valid_mask=valid_depth_mask,
        hole_dilation_px=hole_dilation_px,
    )

    contours, _ = cv2.findContours(
        clean_sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    boundary_mask = np.zeros((h, w), dtype=bool)
    cv2.drawContours(boundary_mask.view(np.uint8), contours, -1, 1, 1)

    # 1. Segmentation probability factor (floor at 0.35 for pose+depth recovered lower-leg pixels)
    if prob_map is not None and prob_map.shape == (h, w):
        p_seg = np.where(clean_sil, np.maximum(prob_map.astype(np.float32), 0.35), 0.0)
    else:
        p_seg = clean_sil.astype(np.float32) * 0.85

    # 2. Depth validity & discontinuity factor in 3x3 neighborhood
    depth_m = depth_raw.astype(np.float32) * np.float32(depth_scale)
    gx = cv2.Sobel(depth_m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth_m, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)
    has_valid_3x3 = cv2.dilate(valid_depth_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    w_depth = np.where(
        has_valid_3x3,
        np.clip(np.exp(-grad / 0.12), 0.35, 1.0),
        0.30,  # Lower confidence on invalid-depth boundary pixels (~42% of rim)
    ).astype(np.float32)

    # 3. Pose-corridor consistency factor (penalizes isolated segmentation blobs far from pose)
    pose_pts = np.array(
        [[lm.u_px, lm.v_px] for lm in pose_landmarks_2d if lm.in_image_bounds],
        dtype=np.float32,
    )
    if pose_pts.shape[0] > 0 and np.any(boundary_mask):
        bv, bu = np.nonzero(boundary_mask)
        b_uv = np.stack((bu.astype(np.float32), bv.astype(np.float32)), axis=1)
        d_pose = np.min(np.linalg.norm(b_uv[:, None, :] - pose_pts[None, :, :], axis=2), axis=1)
        w_pose_b = np.where(d_pose <= 110.0, 1.0, 0.25).astype(np.float32)
        w_pose = np.zeros((h, w), dtype=np.float32)
        w_pose[bv, bu] = w_pose_b
    else:
        w_pose = np.ones((h, w), dtype=np.float32)

    conf_map = np.zeros((h, w), dtype=np.float32)
    conf_map[boundary_mask] = np.clip(
        p_seg[boundary_mask] * w_depth[boundary_mask] * w_pose[boundary_mask],
        0.05,
        1.0,
    )

    dt_out = cv2.distanceTransform((~clean_sil).astype(np.uint8), cv2.DIST_L2, 5)
    dt_out_norm = np.clip(dt_out / 50.0, 0.0, 1.0).astype(np.float32)
    return BoundarySupervision(
        clean_silhouette=clean_sil,
        boundary_mask=boundary_mask,
        confidence_map=conf_map,
        dt_outside_norm=dt_out_norm,
    )


def identify_silhouette_rim_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    visible_mask: np.ndarray,
    edges_np: np.ndarray,
) -> np.ndarray:
    """Find visible vertices on the mesh's silhouette rim (1-ring vis boundary or grazing normal)."""
    normals = compute_vertex_normals(vertices, faces)
    v_norm = np.maximum(np.linalg.norm(vertices, axis=1, keepdims=True), 1e-8)
    cos_inc = np.sum(normals * (-vertices / v_norm), axis=1)
    grazing = visible_mask & (cos_inc <= 0.55)

    # Vertices that are visible but have at least one non-visible neighbor
    vis_u = visible_mask[edges_np[:, 0]]
    vis_v = visible_mask[edges_np[:, 1]]
    rim_edges = vis_u != vis_v
    rim = grazing.copy()
    if np.any(rim_edges):
        e_sel = edges_np[rim_edges]
        rim[e_sel[:, 0]] |= visible_mask[e_sel[:, 0]]
        rim[e_sel[:, 1]] |= visible_mask[e_sel[:, 1]]
    return rim


def compute_confidence_weighted_boundary_loss(
    vertices_3d: torch.Tensor,
    rim_mask: torch.Tensor,
    target_uv: torch.Tensor,
    target_weights: torch.Tensor,
    vertex_bnd_weights: torch.Tensor,
    intrinsics: CameraIntrinsics,
    max_pull_px: float = 35.0,
    huber_beta_px: float = 4.0,
) -> torch.Tensor:
    """Penalize mesh rim sitting inside high-confidence human silhouette boundaries."""
    if target_uv.shape[0] == 0 or not torch.any(rim_mask):
        return torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)

    rim_verts = vertices_3d[rim_mask]
    rim_w = vertex_bnd_weights[rim_mask]
    z_safe = torch.clamp(rim_verts[:, 2], min=0.2)
    u_proj = intrinsics.fx * (rim_verts[:, 0] / z_safe) + intrinsics.cx
    v_proj = intrinsics.fy * (rim_verts[:, 1] / z_safe) + intrinsics.cy
    proj_uv = torch.stack((u_proj, v_proj), dim=-1)

    dmat = torch.cdist(target_uv, proj_uv)  # (Q, R)
    min_d, nearest_idx = torch.min(dmat, dim=1)
    valid = min_d <= max_pull_px
    if not torch.any(valid):
        return torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)

    d_sel = min_d[valid]
    w_comb = target_weights[valid] * rim_w[nearest_idx[valid]]
    per_q = F.smooth_l1_loss(d_sel, torch.zeros_like(d_sel), reduction="none", beta=huber_beta_px)
    return torch.mean(w_comb * per_q)


def evaluate_boundary_metrics(
    mesh: MeshData,
    supervision: BoundarySupervision,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    regions_13: dict[str, np.ndarray],
    intrinsics: CameraIntrinsics,
) -> dict[str, Any]:
    """Compute global & 7-region silhouette precision/recall, boundary distances, and depth MAE."""
    z_exact = rasterize_exact_depth_buffer(mesh.vertices, mesh.faces, intrinsics)
    sil_exact = z_exact > 0.1
    clean_sil = supervision.clean_silhouette

    tp = int(np.count_nonzero(sil_exact & clean_sil))
    fp = int(np.count_nonzero(sil_exact & (~clean_sil)))
    fn = int(np.count_nonzero((~sil_exact) & clean_sil))
    prec = round(float(tp / max(tp + fp, 1)), 4)
    rec = round(float(tp / max(tp + fn, 1)), 4)
    iou = compute_silhouette_iou(sil_exact, clean_sil)

    # Boundary precision & recall within 3 px tolerance
    contours_m, _ = cv2.findContours(sil_exact.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mesh_bnd = np.zeros_like(sil_exact)
    cv2.drawContours(mesh_bnd.view(np.uint8), contours_m, -1, 1, 1)

    dt_to_mesh = cv2.distanceTransform((~mesh_bnd).astype(np.uint8), cv2.DIST_L2, 5)
    dt_to_mask = cv2.distanceTransform((~supervision.boundary_mask).astype(np.uint8), cv2.DIST_L2, 5)
    b_dists = dt_to_mesh[supervision.boundary_mask]
    m_dists = dt_to_mask[mesh_bnd]

    bnd_rec_3px = round(float(np.mean(b_dists <= 3.0)), 4) if b_dists.size else 0.0
    bnd_prec_3px = round(float(np.mean(m_dists <= 3.0)), 4) if m_dists.size else 0.0

    both = valid_depth_mask & sil_exact & (clean_depth_map > 0.1)
    if np.any(both):
        err = np.abs(z_exact[both] - clean_depth_map[both])
        d_mae = round(float(np.mean(err)), 5)
        d_rmse = round(float(np.sqrt(np.mean(err**2))), 5)
    else:
        d_mae, d_rmse = None, None

    pix_reg = _build_pixel_region_map(
        mesh, clean_sil & (clean_depth_map > 0.1), clean_depth_map, intrinsics
    )
    regional: dict[str, Any] = {}
    for g_name, sub_keys in SEVEN_REGIONS_MAP.items():
        g_mask = np.zeros_like(clean_sil)
        for sk in sub_keys:
            g_mask |= pix_reg[sk]
        n_tot = int(np.count_nonzero(g_mask))
        n_hit = int(np.count_nonzero(g_mask & sil_exact))
        g_bnd = (cv2.dilate(g_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & supervision.boundary_mask
        g_bd = dt_to_mesh[g_bnd]
        regional[g_name] = {
            "mask_pixels": n_tot,
            "mesh_recall_pct": round(100.0 * n_hit / max(n_tot, 1), 1),
            "median_bnd_dist_px": round(float(np.median(g_bd)), 2) if g_bd.size else 0.0,
            "p90_bnd_dist_px": round(float(np.percentile(g_bd, 90)), 2) if g_bd.size else 0.0,
        }

    return {
        "silhouette_iou": iou,
        "silhouette_precision": prec,
        "silhouette_recall": rec,
        "boundary_precision_3px": bnd_prec_3px,
        "boundary_recall_3px": bnd_rec_3px,
        "median_mask_to_mesh_dist_px": round(float(np.median(b_dists)), 2) if b_dists.size else 0.0,
        "p90_mask_to_mesh_dist_px": round(float(np.percentile(b_dists, 90)), 2) if b_dists.size else 0.0,
        "depth_mae_m": d_mae,
        "depth_rmse_m": d_rmse,
        "valid_depth_count": int(np.count_nonzero(both)),
        "regional": regional,
    }


def refine_silhouette_boundary_84b(
    shape_base_mesh: MeshData,
    baseline_mesh: MeshData,
    frame: RGBDFrame,
    completed_mask: np.ndarray,
    prob_map: np.ndarray | None,
    pose_landmarks_2d: list[Landmark2D],
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    iterations: int = 80,
    lr: float = 0.0022,
    w_depth: float = 14.0,
    w_landmark: float = 0.05,
    w_silhouette: float = 6.0,
    w_boundary: float = 1.6,
    w_laplacian: float = 1.0,
    w_edge: float = 1.0,
    w_shape_prior: float = 0.5,
    max_displacement_m: float = 0.22,
) -> BoundaryRefinement84BResult:
    """Run Phase 8.4B confidence-weighted silhouette boundary refinement."""
    t0 = time.perf_counter()
    validate_mesh_data(shape_base_mesh)
    validate_mesh_data(baseline_mesh)
    device = torch.device("cpu")

    point_cloud = build_clean_human_point_cloud(
        frame=frame,
        human_mask=completed_mask,
        realsense_3d_landmarks=realsense_3d_landmarks,
        config=opt_config,
        initial_mesh=baseline_mesh,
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

    h, w = frame.depth_raw.shape
    obs_depth_t = torch.from_numpy(point_cloud.clean_depth_map).to(device).view(1, 1, h, w)
    obs_valid_t = torch.from_numpy(point_cloud.valid_mask.astype(np.float32)).to(device).view(1, 1, h, w)
    dt_t = torch.from_numpy(supervision.dt_outside_norm).to(device).view(1, 1, h, w)

    bv, bu = np.nonzero(supervision.boundary_mask & (supervision.confidence_map >= 0.15))
    if bv.size > 1400:
        step = max(1, bv.size // 1400)
        bv, bu = bv[::step][:1400], bu[::step][:1400]
    if bv.size > 0:
        target_uv_t = torch.from_numpy(np.stack((bu, bv), axis=1).astype(np.float32)).to(device)
        target_w_t = torch.from_numpy(supervision.confidence_map[bv, bu].astype(np.float32)).to(device)
    else:
        target_uv_t = torch.empty((0, 2), dtype=torch.float32, device=device)
        target_w_t = torch.empty((0,), dtype=torch.float32, device=device)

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
        baseline_mesh.vertices, baseline_mesh.faces, frame.intrinsics, opt_config.occlusion_tolerance_m
    )
    rim_np = identify_silhouette_rim_vertices(baseline_mesh.vertices, baseline_mesh.faces, vis_np, edges_np)
    vis_mask_t = torch.from_numpy(vis_np).to(device)
    rim_mask_t = torch.from_numpy(rim_np).to(device)
    hidden_mask_t = ~vis_mask_t
    face_mask_t = torch.from_numpy(identify_face_protection_mask(shape_base_mesh, radius_m=0.13)).to(device)

    regions_13 = partition_13_anatomical_regions(shape_base_mesh)
    n_verts = v_base_np.shape[0]
    w_bnd_np = np.ones(n_verts, dtype=np.float32)
    w_lap_np = np.full(n_verts, 70.0, dtype=np.float32)
    w_edge_np = np.full(n_verts, 1.2, dtype=np.float32)
    w_anc_np = np.full(n_verts, 0.5, dtype=np.float32)
    for r_name, r_mask in regions_13.items():
        rw = REGION_BOUNDARY_WEIGHTS[r_name]
        w_bnd_np[r_mask] = rw["bnd"]
        w_lap_np[r_mask] = rw["lap"]
        w_edge_np[r_mask] = rw["rel_edge"]
        w_anc_np[r_mask] = rw["anchor"]

    w_bnd_t = torch.from_numpy(_smooth_vertex_weights(w_bnd_np, edges_np, 2)).to(device)
    w_lap_t = torch.from_numpy(_smooth_vertex_weights(w_lap_np, edges_np, 2)).to(device)
    w_edge_v_t = torch.from_numpy(_smooth_vertex_weights(w_edge_np, edges_np, 2)).to(device)
    w_edge_e_t = 0.5 * (w_edge_v_t[e0_t] + w_edge_v_t[e1_t])
    w_anc_t = torch.from_numpy(_smooth_vertex_weights(w_anc_np, edges_np, 2)).to(device)

    disp_init_np = (baseline_mesh.vertices - v_base_np).astype(np.float32)
    disp_init_t = torch.from_numpy(disp_init_np).to(device)
    disp = torch.tensor(disp_init_np, dtype=torch.float32, device=device, requires_grad=True)

    optimizer = torch.optim.Adam([disp], lr=lr)
    loss_history: list[dict[str, Any]] = []

    for step in range(iterations):
        optimizer.zero_grad()
        v_def = v_base_t + disp

        l_depth, _ = compute_depth_loss_and_stats(
            v_def, vis_mask_t, obs_depth_t, obs_valid_t, frame.intrinsics,
            max_correspondence_m=0.18, huber_beta_m=0.025,
        )
        l_sil = compute_silhouette_loss(v_def, dt_t, frame.intrinsics)
        l_bnd = compute_confidence_weighted_boundary_loss(
            v_def, rim_mask_t, target_uv_t, target_w_t, w_bnd_t, frame.intrinsics
        )

        edge_vecs = v_def[e0_t] - v_def[e1_t]
        edge_lens = torch.sqrt(torch.sum(edge_vecs**2, dim=1) + 1e-10)
        l_rel_edge = torch.mean(w_edge_e_t * (((edge_lens - base_edge_len_t) * inv_base_len_t) ** 2))
        lap_d = torch.sparse.mm(laplacian_t, disp)
        l_lap_val = torch.mean(w_lap_t.unsqueeze(-1) * (lap_d**2))

        fv0, fv1, fv2 = v_def[faces_t[:, 0]], v_def[faces_t[:, 1]], v_def[faces_t[:, 2]]
        f_cross = torch.cross(fv1 - fv0, fv2 - fv0, dim=1)
        f_areas = 0.5 * torch.sqrt(torch.sum(f_cross**2, dim=1) + 1e-16)
        l_tri_area = torch.mean(F.relu(0.35 - (f_areas / base_areas_safe_t)) ** 2)

        f_normals = f_cross / torch.clamp(2.0 * f_areas.unsqueeze(-1), min=1e-8)
        l_normal = (
            torch.mean(1.0 - torch.sum(f_normals[fa_t] * f_normals[fb_t], dim=1))
            if fa_t.numel() > 0 else torch.tensor(0.0, device=device)
        )

        # Protect hidden rear geometry, face interior, and chest_torso
        l_hidden = torch.mean((disp[hidden_mask_t] - disp_init_t[hidden_mask_t]) ** 2) if torch.any(hidden_mask_t) else torch.tensor(0.0, device=device)
        l_face_z = torch.mean((disp[face_mask_t, 2] - disp_init_t[face_mask_t, 2]) ** 2) if torch.any(face_mask_t) else torch.tensor(0.0, device=device)
        l_prior = torch.mean(w_anc_t.unsqueeze(-1) * ((disp - disp_init_t) ** 2))
        l_landmark = l_face_z  # Preserves Phase 6.2 facial Z-alignment

        total_loss = (
            w_depth * l_depth
            + w_landmark * l_landmark
            + w_silhouette * l_sil
            + w_boundary * l_bnd
            + w_laplacian * l_lap_val
            + w_edge * l_rel_edge
            + w_shape_prior * l_prior
            + 6.0 * l_tri_area
            + 0.08 * l_normal
            + 25.0 * l_hidden
        )

        if not torch.isfinite(total_loss):
            break
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([disp], max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            norms = torch.norm(disp, dim=1, keepdim=True)
            scale = torch.clamp(max_displacement_m / torch.clamp(norms, min=1e-8), max=1.0)
            disp.mul_(scale)

        loss_history.append({
            "step": step,
            "total": round(float(total_loss.item()), 5),
            "depth": round(float(l_depth.item()), 5),
            "silhouette": round(float(l_sil.item()), 5),
            "boundary": round(float(l_bnd.item()), 5),
        })

    with torch.no_grad():
        disp_np = disp.detach().cpu().numpy().astype(np.float32)
        v_ref_np = (v_base_np + disp_np).astype(np.float32)
        lap_b = float(torch.mean(torch.sparse.mm(laplacian_t, disp_init_t) ** 2).item())
        lap_r = float(torch.mean(torch.sparse.mm(laplacian_t, disp) ** 2).item())

    refined_mesh = MeshData(
        vertices=v_ref_np,
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )
    validate_mesh_data(refined_mesh)

    m_base = evaluate_boundary_metrics(baseline_mesh, supervision, point_cloud.clean_depth_map, point_cloud.valid_mask, regions_13, frame.intrinsics)
    m_ref = evaluate_boundary_metrics(refined_mesh, supervision, point_cloud.clean_depth_map, point_cloud.valid_mask, regions_13, frame.intrinsics)
    q_base = audit_mesh_geometry(shape_base_mesh, baseline_mesh, disp_init_np, lap_b)
    q_ref = audit_mesh_geometry(shape_base_mesh, refined_mesh, disp_np, lap_r)

    delta_norms = np.linalg.norm(refined_mesh.vertices - baseline_mesh.vertices, axis=1)
    reg_disp = {
        g_name: round(
            float(np.mean(delta_norms[np.logical_or.reduce([regions_13[sk] for sk in sub_keys])])),
            5,
        )
        for g_name, sub_keys in SEVEN_REGIONS_MAP.items()
    }

    metrics = {
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "weights": {
            "w_depth": w_depth, "w_landmark": w_landmark, "w_silhouette": w_silhouette,
            "w_boundary": w_boundary, "w_laplacian": w_laplacian, "w_edge": w_edge, "w_shape_prior": w_shape_prior,
        },
        "baseline": m_base,
        "refined_84b": m_ref,
        "mesh_quality_baseline": q_base,
        "mesh_quality_refined": q_ref,
        "regional_mean_delta_m": reg_disp,
        "torso_mean_delta_m": reg_disp["chest_torso"],
    }
    logger.info(
        "Phase 8.4B finished in %.2fs | recall: %.4f->%.4f | bnd_dist: %.2f->%.2f px | IoU: %.4f->%.4f | near_degen: %d->%d",
        metrics["runtime_sec"],
        m_base["silhouette_recall"], m_ref["silhouette_recall"],
        m_base["median_mask_to_mesh_dist_px"], m_ref["median_mask_to_mesh_dist_px"],
        m_base["silhouette_iou"], m_ref["silhouette_iou"],
        q_base["near_degenerate_triangles_1e7"], q_ref["near_degenerate_triangles_1e7"],
    )
    return BoundaryRefinement84BResult(
        shape_base_mesh=shape_base_mesh,
        baseline_mesh=baseline_mesh,
        refined_mesh=refined_mesh,
        displacement_field=disp_np,
        point_cloud=point_cloud,
        supervision=supervision,
        visible_vertex_mask=vis_np,
        rim_vertex_mask=rim_np,
        regions_13=regions_13,
        metrics=metrics,
        loss_history=loss_history,
    )
