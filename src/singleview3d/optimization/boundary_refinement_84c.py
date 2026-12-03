"""Phase 8.4C: Anatomical boundary correction, hand detail recovery, and regional optimization."""

from __future__ import annotations

import time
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
from singleview3d.optimization.visibility import (
    compute_vertex_normals,
    compute_visible_vertex_mask,
)
from singleview3d.pose import Landmark2D, RealSense3DLandmark
from singleview3d.pose.hand_estimator import (
    FINGER_CHAINS,
    HandDetectionResult,
    HandEstimator,
    SingleHandResult,
    get_hand_to_smplx_joint_map,
)
from singleview3d.reconstruction import MeshData, validate_mesh_data
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer

logger = get_logger("optimization.boundary_refinement_84c")

EIGHT_REGIONS_MAP: dict[str, tuple[str, ...]] = {
    "head_face": ("face_head", "neck"),
    "hands_fingers": ("hands",),
    "shoulders_arms": ("shoulders", "left_arm", "right_arm"),
    "chest_torso": ("chest_torso",),
    "abdomen_waist": ("abdomen_waist",),
    "hips": ("hips",),
    "thighs_knees": ("left_thigh", "right_thigh", "knees"),
    "lower_legs_feet": ("legs_feet",),
}

# Region weights:
# - Strong incremental delta_lap & edge preservation prevent single-vertex protrusions
# - Independent abdomen_waist & hips weights allow waist-to-hip contour refinement
# - chest_torso remains protected
REGION_84C_WEIGHTS: dict[str, dict[str, float]] = {
    "face_head": {"bnd": 0.90, "delta_lap": 220.0, "rel_edge": 3.5, "anchor": 2.0, "max_delta": 0.020},
    "neck": {"bnd": 0.70, "delta_lap": 220.0, "rel_edge": 3.0, "anchor": 2.5, "max_delta": 0.022},
    "shoulders": {"bnd": 1.15, "delta_lap": 170.0, "rel_edge": 2.2, "anchor": 0.45, "max_delta": 0.045},
    "chest_torso": {"bnd": 0.04, "delta_lap": 260.0, "rel_edge": 4.0, "anchor": 18.0, "max_delta": 0.015},
    "abdomen_waist": {"bnd": 1.15, "delta_lap": 180.0, "rel_edge": 2.4, "anchor": 0.55, "max_delta": 0.045},
    "hips": {"bnd": 1.25, "delta_lap": 180.0, "rel_edge": 2.4, "anchor": 0.45, "max_delta": 0.055},
    "left_arm": {"bnd": 1.25, "delta_lap": 160.0, "rel_edge": 2.2, "anchor": 0.35, "max_delta": 0.050},
    "right_arm": {"bnd": 1.25, "delta_lap": 160.0, "rel_edge": 2.2, "anchor": 0.35, "max_delta": 0.050},
    "hands": {"bnd": 1.05, "delta_lap": 190.0, "rel_edge": 3.2, "anchor": 0.40, "max_delta": 0.045},
    "left_thigh": {"bnd": 1.20, "delta_lap": 160.0, "rel_edge": 2.2, "anchor": 0.40, "max_delta": 0.055},
    "right_thigh": {"bnd": 1.20, "delta_lap": 160.0, "rel_edge": 2.2, "anchor": 0.40, "max_delta": 0.055},
    "knees": {"bnd": 1.15, "delta_lap": 170.0, "rel_edge": 2.2, "anchor": 0.45, "max_delta": 0.045},
    "legs_feet": {"bnd": 1.20, "delta_lap": 170.0, "rel_edge": 2.4, "anchor": 0.40, "max_delta": 0.050},
}


@dataclass(frozen=True)
class BoundaryRefinement84CResult:
    """Complete output of Phase 8.4C anatomical boundary & hand refinement."""

    shape_base_mesh: MeshData
    baseline_mesh: MeshData
    refined_mesh: MeshData
    subdivided_mesh: MeshData | None
    displacement_field: np.ndarray
    point_cloud: HumanPointCloud
    supervision: BoundarySupervision
    hand_detection: HandDetectionResult
    visible_vertex_mask: np.ndarray
    rim_vertex_mask: np.ndarray
    vertex_classification_84b: np.ndarray | None
    vertex_classification_84c: np.ndarray
    regions_13: dict[str, np.ndarray]
    metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]


def classify_boundary_vertices(
    baseline_verts: np.ndarray,
    refined_verts: np.ndarray,
    rim_mask: np.ndarray,
    edges_np: np.ndarray,
    supervision: BoundarySupervision,
    valid_depth_mask: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Classify vertices into 0=non-rim, 1=stable, 2=uncertain, 3=excessive_disp, 4=unsupported."""
    n_verts = baseline_verts.shape[0]
    labels = np.zeros(n_verts, dtype=np.int32)
    delta_v = refined_verts - baseline_verts
    delta = np.linalg.norm(delta_v, axis=1)

    max_nbr_jump = np.zeros(n_verts, dtype=np.float32)
    ej = np.linalg.norm(delta_v[edges_np[:, 0]] - delta_v[edges_np[:, 1]], axis=1)
    np.maximum.at(max_nbr_jump, edges_np[:, 0], ej)
    np.maximum.at(max_nbr_jump, edges_np[:, 1], ej)

    h, w = valid_depth_mask.shape
    z = np.maximum(refined_verts[:, 2], 0.2)
    u = np.clip(np.rint(intrinsics.fx * (refined_verts[:, 0] / z) + intrinsics.cx).astype(int), 0, w - 1)
    v = np.clip(np.rint(intrinsics.fy * (refined_verts[:, 1] / z) + intrinsics.cy).astype(int), 0, h - 1)
    has_depth = valid_depth_mask[v, u]
    outside_px = supervision.dt_outside_norm[v, u] * 50.0

    for i in np.nonzero(rim_mask)[0]:
        if delta[i] > 0.025 or max_nbr_jump[i] > 0.015:
            labels[i] = 3  # excessively displaced / spike
        elif outside_px[i] > 2.5 or (delta[i] > 0.015 and not has_depth[i]):
            labels[i] = 4  # unsupported boundary expansion
        elif not has_depth[i]:
            labels[i] = 2  # uncertain (invalid depth)
        else:
            labels[i] = 1  # stable
    return labels


def compute_coherent_boundary_loss_84c(
    vertices_3d: torch.Tensor,
    rim_mask: torch.Tensor,
    target_uv: torch.Tensor,
    target_weights: torch.Tensor,
    vertex_bnd_weights: torch.Tensor,
    dt_outside_px_map: torch.Tensor,
    intrinsics: CameraIntrinsics,
    max_pull_px: float = 26.0,
    huber_beta_px: float = 3.5,
) -> torch.Tensor:
    """Collision-damped symmetric contour loss preventing multi-target rim spikes."""
    if target_uv.shape[0] == 0 or not torch.any(rim_mask):
        return torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)

    rim_verts = vertices_3d[rim_mask]
    rim_w = vertex_bnd_weights[rim_mask]
    z_safe = torch.clamp(rim_verts[:, 2], min=0.2)
    u_proj = intrinsics.fx * (rim_verts[:, 0] / z_safe) + intrinsics.cx
    v_proj = intrinsics.fy * (rim_verts[:, 1] / z_safe) + intrinsics.cy
    proj_uv = torch.stack((u_proj, v_proj), dim=-1)

    dmat = torch.cdist(target_uv, proj_uv)  # (Q, R)

    # 1. Forward: contour -> nearest rim vertex, with inverse-sqrt collision damping
    min_d_fwd, nearest_r = torch.min(dmat, dim=1)
    valid_fwd = min_d_fwd <= max_pull_px
    if torch.any(valid_fwd):
        idx_hit = nearest_r[valid_fwd]
        counts = torch.bincount(idx_hit, minlength=rim_verts.shape[0]).to(vertices_3d.dtype)
        damping = 1.0 / torch.sqrt(torch.clamp(counts[idx_hit], min=1.0))
        d_sel = min_d_fwd[valid_fwd]
        w_comb = target_weights[valid_fwd] * rim_w[idx_hit] * damping
        l_fwd = torch.mean(
            w_comb * F.smooth_l1_loss(d_sel, torch.zeros_like(d_sel), reduction="none", beta=huber_beta_px)
        )
    else:
        l_fwd = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)

    # 2. Reverse: penalize rim vertices sitting outside reliable silhouette (> 1.5 px)
    h, w = dt_outside_px_map.shape[-2:]
    u_norm = (2.0 * u_proj / max(w - 1, 1)) - 1.0
    v_norm = (2.0 * v_proj / max(h - 1, 1)) - 1.0
    grid = torch.stack((u_norm, v_norm), dim=-1).view(1, 1, -1, 2)
    out_px = F.grid_sample(dt_outside_px_map, grid, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
    outside_rim = out_px > 1.5
    if torch.any(outside_rim):
        min_d_rev, _ = torch.min(dmat[:, outside_rim], dim=0)
        valid_rev = min_d_rev <= max_pull_px
        if torch.any(valid_rev):
            d_rev = min_d_rev[valid_rev]
            l_rev = torch.mean(
                F.smooth_l1_loss(d_rev, torch.zeros_like(d_rev), reduction="none", beta=huber_beta_px)
            )
        else:
            l_rev = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
    else:
        l_rev = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)

    return l_fwd + 0.65 * l_rev


def build_hand_joint_vertex_associations(
    shape_base_mesh: MeshData,
    regions_13: dict[str, np.ndarray],
    hand_detection: HandDetectionResult,
    k_nearest: int = 6,
) -> list[dict[str, Any]]:
    """Associate detected 21 hand landmarks with local SMPL-X hand vertex neighborhoods."""
    hand_vert_idx = np.nonzero(regions_13["hands"])[0]
    if hand_vert_idx.size == 0:
        return []
    hand_verts = shape_base_mesh.vertices[hand_vert_idx]
    assoc: list[dict[str, Any]] = []

    for hand_res in (hand_detection.left, hand_detection.right):
        if hand_res is None or not hand_res.detected or not hand_res.landmarks:
            continue
        jmap = get_hand_to_smplx_joint_map(hand_res.side)
        for lm in hand_res.landmarks:
            j_idx = jmap.get(lm.index)
            if j_idx is None:
                continue
            j_pos = shape_base_mesh.joints[j_idx]
            dists = np.linalg.norm(hand_verts - j_pos[None, :], axis=1)
            k = min(k_nearest, dists.size)
            top_local = np.argpartition(dists, k - 1)[:k]
            v_ids = hand_vert_idx[top_local]
            w = 1.0 / np.maximum(dists[top_local], 0.004)
            w = (w / np.sum(w)).astype(np.float32)
            assoc.append(
                {
                    "side": hand_res.side,
                    "lm_index": lm.index,
                    "u_px": lm.u_px,
                    "v_px": lm.v_px,
                    "xyz_cam": lm.xyz_cam,
                    "confidence": lm.confidence,
                    "v_ids": v_ids,
                    "weights": w,
                }
            )
    return assoc


def compute_hand_landmark_loss(
    vertices_3d: torch.Tensor,
    associations: list[dict[str, Any]],
    intrinsics: CameraIntrinsics,
    max_2d_err_px: float = 45.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute 2D reprojection + RealSense 3D hand landmark loss on SMPL-X hand neighborhoods."""
    if not associations:
        zero = torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
        return zero, {"hand_2d_err_px": 0.0, "hand_3d_err_m": 0.0}

    l2d_list: list[torch.Tensor] = []
    l3d_list: list[torch.Tensor] = []
    errs_2d: list[float] = []
    errs_3d: list[float] = []

    for item in associations:
        v_ids = torch.tensor(item["v_ids"], dtype=torch.long, device=vertices_3d.device)
        w = torch.tensor(item["weights"], dtype=vertices_3d.dtype, device=vertices_3d.device).unsqueeze(-1)
        pos_3d = torch.sum(w * vertices_3d[v_ids], dim=0)
        z_safe = torch.clamp(pos_3d[2], min=0.2)
        u = intrinsics.fx * (pos_3d[0] / z_safe) + intrinsics.cx
        v = intrinsics.fy * (pos_3d[1] / z_safe) + intrinsics.cy
        tgt_uv = torch.tensor([item["u_px"], item["v_px"]], dtype=vertices_3d.dtype, device=vertices_3d.device)
        err_px = torch.norm(torch.stack((u, v)) - tgt_uv)
        if float(err_px.detach().item()) <= max_2d_err_px:
            l2d_list.append(
                item["confidence"] * F.smooth_l1_loss(err_px, torch.zeros_like(err_px), beta=2.5)
            )
            errs_2d.append(float(err_px.detach().item()))

        if item["xyz_cam"] is not None:
            tgt_3d = torch.tensor(item["xyz_cam"], dtype=vertices_3d.dtype, device=vertices_3d.device)
            d3 = torch.norm(pos_3d - tgt_3d)
            if float(d3.detach().item()) <= 0.10:
                l3d_list.append(F.smooth_l1_loss(d3, torch.zeros_like(d3), beta=0.015))
                errs_3d.append(float(d3.detach().item()))

    l2d = torch.mean(torch.stack(l2d_list)) if l2d_list else torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
    l3d = torch.mean(torch.stack(l3d_list)) if l3d_list else torch.tensor(0.0, dtype=vertices_3d.dtype, device=vertices_3d.device)
    return 0.04 * l2d + 4.0 * l3d, {
        "hand_2d_err_px": round(float(np.mean(errs_2d)), 2) if errs_2d else 0.0,
        "hand_3d_err_m": round(float(np.mean(errs_3d)), 5) if errs_3d else 0.0,
    }


def _compute_waist_observation_stats(
    shape_base_mesh: MeshData,
    point_cloud: HumanPointCloud,
    regions_13: dict[str, np.ndarray],
) -> dict[str, float] | None:
    waist_v = shape_base_mesh.vertices[regions_13["abdomen_waist"]]
    if waist_v.shape[0] < 10 or point_cloud.points.shape[0] < 20:
        return None
    y_min, y_max = float(np.min(waist_v[:, 1])), float(np.max(waist_v[:, 1]))
    band = (point_cloud.points[:, 1] >= y_min) & (point_cloud.points[:, 1] <= y_max)
    pts = point_cloud.points[band]
    if pts.shape[0] < 30:
        return None
    obs_width = float(np.percentile(pts[:, 0], 96) - np.percentile(pts[:, 0], 4))
    obs_z = float(np.median(pts[:, 2]))
    return {"obs_width_m": obs_width, "obs_z_m": obs_z}


def assess_mesh_resolution(mesh: MeshData, regions_13: dict[str, np.ndarray]) -> dict[str, Any]:
    """Evaluate per-region triangle/edge resolution to identify coarse anatomical regions."""
    edges = np.unique(
        np.sort(np.vstack((mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]])), axis=1),
        axis=0,
    )
    e_len_mm = np.linalg.norm(mesh.vertices[edges[:, 0]] - mesh.vertices[edges[:, 1]], axis=1) * 1000.0
    out: dict[str, Any] = {}
    for rk, rmask in regions_13.items():
        re = rmask[edges[:, 0]] & rmask[edges[:, 1]]
        lens = e_len_mm[re]
        out[rk] = {
            "vertices": int(np.count_nonzero(rmask)),
            "mean_edge_mm": round(float(np.mean(lens)), 2) if lens.size else 0.0,
            "p95_edge_mm": round(float(np.percentile(lens, 95)), 2) if lens.size else 0.0,
            "needs_subdivision": bool(lens.size and float(np.mean(lens)) > 15.0),
        }
    return out


def subdivide_coarse_regions(mesh: MeshData, coarse_vertex_mask: np.ndarray) -> MeshData:
    """Create a separate locally subdivided mesh (1-to-4 in coarse faces, 1-to-2 on borders)."""
    verts = mesh.vertices.tolist()
    edge_mid: dict[tuple[int, int], int] = {}

    def _get_mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in edge_mid:
            mid = 0.5 * (mesh.vertices[a] + mesh.vertices[b])
            edge_mid[key] = len(verts)
            verts.append(mid.tolist())
        return edge_mid[key]

    # Mark edges touching any coarse face for splitting
    face_is_coarse = np.all(coarse_vertex_mask[mesh.faces], axis=1)
    split_edges: set[tuple[int, int]] = set()
    for f in mesh.faces[face_is_coarse]:
        for a, b in ((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))):
            split_edges.add((a, b) if a < b else (b, a))

    new_faces: list[list[int]] = []
    for f in mesh.faces:
        v0, v1, v2 = int(f[0]), int(f[1]), int(f[2])
        s01 = ((v0, v1) if v0 < v1 else (v1, v0)) in split_edges
        s12 = ((v1, v2) if v1 < v2 else (v2, v1)) in split_edges
        s20 = ((v2, v0) if v2 < v0 else (v0, v2)) in split_edges
        n_split = int(s01) + int(s12) + int(s20)
        if n_split == 3:
            m01, m12, m20 = _get_mid(v0, v1), _get_mid(v1, v2), _get_mid(v2, v0)
            new_faces.extend([[v0, m01, m20], [m01, v1, m12], [m20, m12, v2], [m01, m12, m20]])
        elif n_split == 2:
            # Rotate so unsplit edge is (a, b)
            if not s01:
                a, b, c = v0, v1, v2
            elif not s12:
                a, b, c = v1, v2, v0
            else:
                a, b, c = v2, v0, v1
            mbc, mca = _get_mid(b, c), _get_mid(c, a)
            new_faces.extend([[a, b, mbc], [a, mbc, mca], [mca, mbc, c]])
        elif n_split == 1:
            if s01:
                a, b, c = v0, v1, v2
            elif s12:
                a, b, c = v1, v2, v0
            else:
                a, b, c = v2, v0, v1
            mab = _get_mid(a, b)
            new_faces.extend([[a, mab, c], [mab, b, c]])
        else:
            new_faces.append([v0, v1, v2])

    sub = MeshData(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(new_faces, dtype=np.int64),
        joints=mesh.joints.copy(),
        joint_names=mesh.joint_names,
    )
    validate_mesh_data(sub)
    return sub


def evaluate_boundary_metrics_84c(
    mesh: MeshData,
    baseline_mesh: MeshData,
    supervision: BoundarySupervision,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    regions_13: dict[str, np.ndarray],
    hand_assoc: list[dict[str, Any]],
    waist_obs: dict[str, float] | None,
    intrinsics: CameraIntrinsics,
    occlusion_tolerance_m: float = 0.05,
) -> dict[str, Any]:
    """Compute Phase 8.4C metrics: 1/3/5px boundary PR, depth MAE/RMSE, waist F/S/R, hand err."""
    z_exact = rasterize_exact_depth_buffer(mesh.vertices, mesh.faces, intrinsics)
    sil_exact = z_exact > 0.1
    clean_sil = supervision.clean_silhouette

    tp = int(np.count_nonzero(sil_exact & clean_sil))
    fp = int(np.count_nonzero(sil_exact & (~clean_sil)))
    fn = int(np.count_nonzero((~sil_exact) & clean_sil))
    prec = round(float(tp / max(tp + fp, 1)), 4)
    rec = round(float(tp / max(tp + fn, 1)), 4)
    iou = compute_silhouette_iou(sil_exact, clean_sil)

    contours_m, _ = cv2.findContours(sil_exact.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mesh_bnd = np.zeros_like(sil_exact)
    cv2.drawContours(mesh_bnd.view(np.uint8), contours_m, -1, 1, 1)

    dt_to_mesh = cv2.distanceTransform((~mesh_bnd).astype(np.uint8), cv2.DIST_L2, 5)
    dt_to_mask = cv2.distanceTransform((~supervision.boundary_mask).astype(np.uint8), cv2.DIST_L2, 5)
    b_dists = dt_to_mesh[supervision.boundary_mask]
    m_dists = dt_to_mask[mesh_bnd]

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
    for g_name, sub_keys in EIGHT_REGIONS_MAP.items():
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

    # Waist front / side / rear geometry evaluation
    waist_mask = regions_13["abdomen_waist"] | regions_13["hips"]
    vis_np, _, _ = compute_visible_vertex_mask(mesh.vertices, mesh.faces, intrinsics, occlusion_tolerance_m)
    normals = compute_vertex_normals(mesh.vertices, mesh.faces)
    v_norm = np.maximum(np.linalg.norm(mesh.vertices, axis=1, keepdims=True), 1e-8)
    cos_inc = np.sum(normals * (-mesh.vertices / v_norm), axis=1)
    waist_front = waist_mask & vis_np & (cos_inc > 0.45)
    waist_side = waist_mask & (np.abs(cos_inc) <= 0.45)
    waist_rear = waist_mask & (~vis_np) & (cos_inc < -0.20)
    delta_v = np.linalg.norm(mesh.vertices - baseline_mesh.vertices, axis=1)
    ab_v = mesh.vertices[regions_13["abdomen_waist"]]
    waist_width = round(float(np.percentile(ab_v[:, 0], 98) - np.percentile(ab_v[:, 0], 2)), 4) if ab_v.size else 0.0
    waist_z = round(float(np.median(ab_v[vis_np[regions_13["abdomen_waist"]], 2])), 4) if np.any(vis_np[regions_13["abdomen_waist"]]) else 0.0
    waist_stats = {
        "mesh_waist_width_m": waist_width,
        "mesh_waist_front_z_m": waist_z,
        "obs_waist_width_m": round(waist_obs["obs_width_m"], 4) if waist_obs else None,
        "obs_waist_z_m": round(waist_obs["obs_z_m"], 4) if waist_obs else None,
        "front_mean_delta_mm": round(float(np.mean(delta_v[waist_front]) * 1000.0), 2) if np.any(waist_front) else 0.0,
        "side_mean_delta_mm": round(float(np.mean(delta_v[waist_side]) * 1000.0), 2) if np.any(waist_side) else 0.0,
        "rear_mean_delta_mm": round(float(np.mean(delta_v[waist_rear]) * 1000.0), 2) if np.any(waist_rear) else 0.0,
    }

    # Hand landmark 2D reprojection error
    hand_errs: list[float] = []
    for item in hand_assoc:
        pos = np.sum(item["weights"][:, None] * mesh.vertices[item["v_ids"]], axis=0)
        zs = max(float(pos[2]), 0.2)
        u_p = intrinsics.fx * (pos[0] / zs) + intrinsics.cx
        v_p = intrinsics.fy * (pos[1] / zs) + intrinsics.cy
        hand_errs.append(float(np.hypot(u_p - item["u_px"], v_p - item["v_px"])))

    # Neighbor displacement jump stats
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
        "depth_mae_m": d_mae,
        "depth_rmse_m": d_rmse,
        "valid_depth_count": int(np.count_nonzero(both)),
        "hand_landmark_reproj_err_px": round(float(np.mean(hand_errs)), 2) if hand_errs else None,
        "nbr_jump_mean_mm": round(float(np.mean(nbr_jump_mm)), 2),
        "nbr_jump_p95_mm": round(float(np.percentile(nbr_jump_mm, 95)), 2),
        "nbr_jump_max_mm": round(float(np.max(nbr_jump_mm)), 2),
        "waist_stats": waist_stats,
        "regional": regional,
    }


def refine_silhouette_boundary_84c(
    shape_base_mesh: MeshData,
    baseline_mesh: MeshData,
    frame: RGBDFrame,
    completed_mask: np.ndarray,
    prob_map: np.ndarray | None,
    pose_landmarks_2d: list[Landmark2D],
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    hand_estimator: HandEstimator | None = None,
    mesh_84b: MeshData | None = None,
    iterations: int = 80,
    lr: float = 0.0020,
    w_depth: float = 26.0,
    w_landmark: float = 0.08,
    w_hand: float = 1.2,
    w_silhouette: float = 2.5,
    w_boundary: float = 1.25,
    w_delta_laplacian: float = 2.8,
    w_edge: float = 2.2,
    w_shape_prior: float = 0.75,
    generate_subdivided: bool = True,
) -> BoundaryRefinement84CResult:
    """Run Phase 8.4C anatomical boundary correction, hand detail recovery, and waist optimization."""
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

    est = hand_estimator or HandEstimator()
    hand_det = est.estimate_hands(frame, pose_landmarks_2d, point_cloud.clean_depth_map, point_cloud.valid_mask)
    regions_13 = partition_13_anatomical_regions(shape_base_mesh)
    hand_assoc = build_hand_joint_vertex_associations(shape_base_mesh, regions_13, hand_det, k_nearest=6)
    waist_obs = _compute_waist_observation_stats(shape_base_mesh, point_cloud, regions_13)

    h, w = frame.depth_raw.shape
    obs_depth_t = torch.from_numpy(point_cloud.clean_depth_map).to(device).view(1, 1, h, w)
    obs_valid_t = torch.from_numpy(point_cloud.valid_mask.astype(np.float32)).to(device).view(1, 1, h, w)
    dt_norm_t = torch.from_numpy(supervision.dt_outside_norm).to(device).view(1, 1, h, w)
    dt_px_t = dt_norm_t * 50.0

    bv, bu = np.nonzero(supervision.boundary_mask & (supervision.confidence_map >= 0.22))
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
    waist_vis_t = torch.from_numpy(regions_13["abdomen_waist"] & vis_np).to(device)

    n_verts = v_base_np.shape[0]
    w_bnd_np = np.ones(n_verts, dtype=np.float32)
    w_dlap_np = np.full(n_verts, 170.0, dtype=np.float32)
    w_edge_np = np.full(n_verts, 2.2, dtype=np.float32)
    w_anc_np = np.full(n_verts, 0.5, dtype=np.float32)
    max_delta_np = np.full(n_verts, 0.050, dtype=np.float32)
    for r_name, r_mask in regions_13.items():
        rw = REGION_84C_WEIGHTS[r_name]
        w_bnd_np[r_mask] = rw["bnd"]
        w_dlap_np[r_mask] = rw["delta_lap"]
        w_edge_np[r_mask] = rw["rel_edge"]
        w_anc_np[r_mask] = rw["anchor"]
        max_delta_np[r_mask] = rw["max_delta"]

    # Smooth only 1 ring so chest_torso anchor does not suppress abdomen_waist
    w_bnd_t = torch.from_numpy(_smooth_vertex_weights(w_bnd_np, edges_np, 1)).to(device)
    w_dlap_t = torch.from_numpy(_smooth_vertex_weights(w_dlap_np, edges_np, 1)).to(device)
    w_edge_v_t = torch.from_numpy(_smooth_vertex_weights(w_edge_np, edges_np, 1)).to(device)
    w_edge_e_t = 0.5 * (w_edge_v_t[e0_t] + w_edge_v_t[e1_t])
    w_anc_t = torch.from_numpy(_smooth_vertex_weights(w_anc_np, edges_np, 1)).to(device)
    max_delta_t = torch.from_numpy(max_delta_np).to(device).unsqueeze(-1)

    disp_init_np = (baseline_mesh.vertices - v_base_np).astype(np.float32)
    disp_init_t = torch.from_numpy(disp_init_np).to(device)
    disp = torch.tensor(disp_init_np, dtype=torch.float32, device=device, requires_grad=True)

    optimizer = torch.optim.Adam([disp], lr=lr)
    loss_history: list[dict[str, Any]] = []

    for step in range(iterations):
        optimizer.zero_grad()
        v_def = v_base_t + disp
        delta = disp - disp_init_t

        l_depth, _ = compute_depth_loss_and_stats(
            v_def, vis_mask_t, obs_depth_t, obs_valid_t, frame.intrinsics,
            max_correspondence_m=0.16, huber_beta_m=0.020,
        )
        l_sil = compute_silhouette_loss(v_def, dt_norm_t, frame.intrinsics)
        l_bnd = compute_coherent_boundary_loss_84c(
            v_def, rim_mask_t, target_uv_t, target_w_t, w_bnd_t, dt_px_t, frame.intrinsics
        )
        l_hand, hand_step_stats = compute_hand_landmark_loss(v_def, hand_assoc, frame.intrinsics)

        # Waist width & depth consistency
        if waist_obs is not None and torch.any(waist_vis_t):
            wv = v_def[waist_vis_t]
            pred_w = torch.max(wv[:, 0]) - torch.min(wv[:, 0])
            pred_z = torch.mean(wv[:, 2])
            l_waist = F.smooth_l1_loss(pred_w, torch.tensor(waist_obs["obs_width_m"], device=device), beta=0.02) + 2.0 * F.smooth_l1_loss(pred_z, torch.tensor(waist_obs["obs_z_m"], device=device), beta=0.015)
        else:
            l_waist = torch.tensor(0.0, device=device)

        edge_vecs = v_def[e0_t] - v_def[e1_t]
        edge_lens = torch.sqrt(torch.sum(edge_vecs**2, dim=1) + 1e-10)
        l_rel_edge = torch.mean(w_edge_e_t * (((edge_lens - base_edge_len_t) * inv_base_len_t) ** 2))
        lap_delta = torch.sparse.mm(laplacian_t, delta)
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

        l_hidden = torch.mean(delta[hidden_mask_t] ** 2) if torch.any(hidden_mask_t) else torch.tensor(0.0, device=device)
        l_face_z = torch.mean(delta[face_mask_t, 2] ** 2) if torch.any(face_mask_t) else torch.tensor(0.0, device=device)
        l_prior = torch.mean(w_anc_t.unsqueeze(-1) * (delta**2))

        total_loss = (
            w_depth * l_depth
            + w_landmark * l_face_z
            + w_hand * l_hand
            + 2.0 * l_waist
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
            delta_now = disp - disp_init_t
            d_norms = torch.norm(delta_now, dim=1, keepdim=True)
            scale = torch.clamp(max_delta_t / torch.clamp(d_norms, min=1e-8), max=1.0)
            disp.copy_(disp_init_t + delta_now * scale)

        loss_history.append({
            "step": step,
            "total": round(float(total_loss.item()), 5),
            "depth": round(float(l_depth.item()), 5),
            "boundary": round(float(l_bnd.item()), 5),
            "hand": round(float(l_hand.item()), 5),
            "delta_lap": round(float(l_delta_lap.item()), 5),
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

    # Part E: resolution audit & separate subdivided mesh for coarse regions
    res_audit = assess_mesh_resolution(refined_mesh, regions_13)
    coarse_mask = regions_13["abdomen_waist"] | regions_13["hips"] | regions_13["legs_feet"]
    sub_mesh = subdivide_coarse_regions(refined_mesh, coarse_mask) if generate_subdivided else None

    cls_84b = (
        classify_boundary_vertices(
            baseline_mesh.vertices, mesh_84b.vertices, rim_np, edges_np,
            supervision, point_cloud.valid_mask, frame.intrinsics,
        )
        if mesh_84b is not None else None
    )
    cls_84c = classify_boundary_vertices(
        baseline_mesh.vertices, refined_mesh.vertices, rim_np, edges_np,
        supervision, point_cloud.valid_mask, frame.intrinsics,
    )

    m_base = evaluate_boundary_metrics_84c(
        baseline_mesh, baseline_mesh, supervision, point_cloud.clean_depth_map,
        point_cloud.valid_mask, regions_13, hand_assoc, waist_obs, frame.intrinsics, opt_config.occlusion_tolerance_m,
    )
    m_84b = (
        evaluate_boundary_metrics_84c(
            mesh_84b, baseline_mesh, supervision, point_cloud.clean_depth_map,
            point_cloud.valid_mask, regions_13, hand_assoc, waist_obs, frame.intrinsics, opt_config.occlusion_tolerance_m,
        )
        if mesh_84b is not None else None
    )
    m_84c = evaluate_boundary_metrics_84c(
        refined_mesh, baseline_mesh, supervision, point_cloud.clean_depth_map,
        point_cloud.valid_mask, regions_13, hand_assoc, waist_obs, frame.intrinsics, opt_config.occlusion_tolerance_m,
    )
    q_base = audit_mesh_geometry(shape_base_mesh, baseline_mesh, disp_init_np, lap_b)
    q_ref = audit_mesh_geometry(shape_base_mesh, refined_mesh, disp_np, lap_r)

    delta_norms = np.linalg.norm(refined_mesh.vertices - baseline_mesh.vertices, axis=1)
    reg_disp = {
        g_name: round(
            float(np.mean(delta_norms[np.logical_or.reduce([regions_13[sk] for sk in sub_keys])])),
            5,
        )
        for g_name, sub_keys in EIGHT_REGIONS_MAP.items()
    }

    metrics = {
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "weights": {
            "w_depth": w_depth, "w_landmark": w_landmark, "w_hand": w_hand,
            "w_silhouette": w_silhouette, "w_boundary": w_boundary,
            "w_delta_laplacian": w_delta_laplacian, "w_edge": w_edge, "w_shape_prior": w_shape_prior,
        },
        "hand_detection": {
            "left_detected": bool(hand_det.left and hand_det.left.detected),
            "right_detected": bool(hand_det.right and hand_det.right.detected),
            "left_valid_depth": hand_det.left.valid_depth_count if hand_det.left else 0,
            "right_valid_depth": hand_det.right.valid_depth_count if hand_det.right else 0,
            "left_finger_lengths_m": hand_det.left.finger_lengths_m if hand_det.left else {},
            "right_finger_lengths_m": hand_det.right.finger_lengths_m if hand_det.right else {},
        },
        "vertex_classification_counts_84b": {
            "stable": int(np.sum(cls_84b == 1)), "uncertain": int(np.sum(cls_84b == 2)),
            "excessively_displaced": int(np.sum(cls_84b == 3)), "unsupported": int(np.sum(cls_84b == 4)),
        } if cls_84b is not None else None,
        "vertex_classification_counts_84c": {
            "stable": int(np.sum(cls_84c == 1)), "uncertain": int(np.sum(cls_84c == 2)),
            "excessively_displaced": int(np.sum(cls_84c == 3)), "unsupported": int(np.sum(cls_84c == 4)),
        },
        "mesh_resolution_audit": res_audit,
        "subdivided_topology": {
            "vertices": int(sub_mesh.vertices.shape[0]), "faces": int(sub_mesh.faces.shape[0]),
        } if sub_mesh is not None else None,
        "baseline": m_base,
        "refined_84b": m_84b,
        "refined_84c": m_84c,
        "mesh_quality_baseline": q_base,
        "mesh_quality_refined_84c": q_ref,
        "regional_mean_delta_m": reg_disp,
        "torso_mean_delta_m": reg_disp["chest_torso"],
    }
    logger.info(
        "Phase 8.4C finished in %.2fs | recall: %.4f->%.4f | bnd_3px_prec: %.4f->%.4f | depth_mae: %s->%s | max_nbr_jump: %.2fmm",
        metrics["runtime_sec"],
        m_base["silhouette_recall"], m_84c["silhouette_recall"],
        m_base["boundary_precision_3px"], m_84c["boundary_precision_3px"],
        m_base["depth_mae_m"], m_84c["depth_mae_m"],
        m_84c["nbr_jump_max_mm"],
    )
    return BoundaryRefinement84CResult(
        shape_base_mesh=shape_base_mesh,
        baseline_mesh=baseline_mesh,
        refined_mesh=refined_mesh,
        subdivided_mesh=sub_mesh,
        displacement_field=disp_np,
        point_cloud=point_cloud,
        supervision=supervision,
        hand_detection=hand_det,
        visible_vertex_mask=vis_np,
        rim_vertex_mask=rim_np,
        vertex_classification_84b=cls_84b,
        vertex_classification_84c=cls_84c,
        regions_13=regions_13,
        metrics=metrics,
        loss_history=loss_history,
    )
