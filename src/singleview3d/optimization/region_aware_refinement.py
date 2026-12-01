"""Phase 6.3D: Region-aware personalized mesh refinement and blocked validation."""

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
from singleview3d.optimization.face_refinement import evaluate_face_reprojection
from singleview3d.optimization.loss_functions import (
    compute_depth_loss_and_stats,
    compute_silhouette_iou,
    compute_silhouette_loss,
)
from singleview3d.optimization.mesh_quality_refinement import (
    _build_face_adjacency,
    _evaluate_depth_on_mask,
    audit_mesh_geometry,
)
from singleview3d.optimization.refinement import build_depth_consistent_silhouette
from singleview3d.optimization.surface_deformation import (
    build_graph_laplacian,
    identify_face_protection_mask,
)
from singleview3d.optimization.visibility import compute_visible_vertex_mask
from singleview3d.pose import FaceDetectionResult, Landmark2D, RealSense3DLandmark
from singleview3d.reconstruction import (
    SMPLX_JOINT_NAME_TO_INDEX,
    MeshData,
    project_joints_to_image,
    validate_mesh_data,
)
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("optimization.region_aware_refinement")


# Region-specific regularization weights:
# - Strong preservation in face_head, neck, hands
# - Flexible depth-guided refinement in hips, thighs, abdomen_waist, chest_torso, shoulders
REGION_REGULARIZATION_WEIGHTS: dict[str, dict[str, float]] = {
    "face_head": {"lap": 350.0, "rel_edge": 4.0, "depth": 0.25, "anchor_63c": 20.0},
    "neck": {"lap": 260.0, "rel_edge": 3.0, "depth": 0.60, "anchor_63c": 8.0},
    "shoulders": {"lap": 65.0, "rel_edge": 1.1, "depth": 1.60, "anchor_63c": 0.1},
    "chest_torso": {"lap": 55.0, "rel_edge": 1.0, "depth": 1.75, "anchor_63c": 0.05},
    "abdomen_waist": {"lap": 50.0, "rel_edge": 0.9, "depth": 1.85, "anchor_63c": 0.05},
    "left_arm": {"lap": 120.0, "rel_edge": 2.0, "depth": 1.10, "anchor_63c": 1.0},
    "right_arm": {"lap": 100.0, "rel_edge": 1.7, "depth": 1.25, "anchor_63c": 0.5},
    "hands": {"lap": 260.0, "rel_edge": 3.5, "depth": 0.70, "anchor_63c": 6.0},
    "hips": {"lap": 32.0, "rel_edge": 0.7, "depth": 2.20, "anchor_63c": 0.0},
    "left_thigh": {"lap": 30.0, "rel_edge": 0.7, "depth": 2.30, "anchor_63c": 0.0},
    "right_thigh": {"lap": 28.0, "rel_edge": 0.65, "depth": 2.40, "anchor_63c": 0.0},
    "knees": {"lap": 95.0, "rel_edge": 1.6, "depth": 1.30, "anchor_63c": 0.3},
    "legs_feet": {"lap": 130.0, "rel_edge": 2.0, "depth": 1.10, "anchor_63c": 1.0},
}


@dataclass(frozen=True)
class RegionAwareRefinementResult:
    """Complete output of Phase 6.3D region-aware refinement."""

    shape_base_mesh: MeshData
    part_b_mesh: MeshData
    refined_63c_mesh: MeshData
    refined_63d_mesh: MeshData
    displacement_63d: np.ndarray
    point_cloud: HumanPointCloud
    refined_silhouette: np.ndarray
    train_mask: np.ndarray
    heldout_mask: np.ndarray
    visible_vertex_mask: np.ndarray
    regions: dict[str, np.ndarray]
    mesh_quality_metrics: dict[str, Any]
    heldout_validation_metrics: dict[str, Any]
    regional_deformation_metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]


def split_depth_spatially_blocked(
    valid_mask: np.ndarray,
    block_size_px: int = 16,
    heldout_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split valid depth pixels into spatially blocked train/held-out sets."""
    h, w = valid_mask.shape
    train_mask = np.zeros_like(valid_mask, dtype=bool)
    heldout_mask = np.zeros_like(valid_mask, dtype=bool)
    if not np.any(valid_mask):
        return train_mask, heldout_mask

    by = np.arange(h) // block_size_px
    bx = np.arange(w) // block_size_px
    block_ids = by[:, None] * ((w + block_size_px - 1) // block_size_px) + bx[None, :]

    active_blocks = np.unique(block_ids[valid_mask])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(active_blocks.size)
    n_held = max(1, int(round(active_blocks.size * heldout_fraction)))
    held_blocks = active_blocks[perm[:n_held]]

    is_held_block = np.isin(block_ids, held_blocks)
    heldout_mask = valid_mask & is_held_block
    train_mask = valid_mask & (~is_held_block)
    return train_mask, heldout_mask


def partition_13_anatomical_regions(base_mesh: MeshData) -> dict[str, np.ndarray]:
    """Partition mesh vertices into 13 anatomical regions including thighs and knees."""

    def _j(name: str) -> np.ndarray | None:
        idx = SMPLX_JOINT_NAME_TO_INDEX.get(name)
        return base_mesh.joints[idx] if idx is not None else None

    def _mid(a: str, b: str) -> np.ndarray | None:
        ja, jb = _j(a), _j(b)
        if ja is not None and jb is not None:
            return 0.5 * (ja + jb)
        return ja if ja is not None else jb

    region_centers_spec: dict[str, list[np.ndarray | None]] = {
        "face_head": [_j("head"), _j("nose"), _j("left_eye"), _j("right_eye")],
        "neck": [_j("neck")],
        "shoulders": [_j("left_shoulder"), _j("right_shoulder"), _j("left_collar"), _j("right_collar")],
        "chest_torso": [_j("spine3"), _j("spine2")],
        "abdomen_waist": [_j("spine1"), _j("pelvis")],
        "left_arm": [_j("left_elbow")],
        "right_arm": [_j("right_elbow")],
        "hands": [_j("left_wrist"), _j("right_wrist"), _j("left_index"), _j("right_index")],
        "hips": [_j("left_hip"), _j("right_hip")],
        "left_thigh": [_mid("left_hip", "left_knee")],
        "right_thigh": [_mid("right_hip", "right_knee")],
        "knees": [_j("left_knee"), _j("right_knee")],
        "legs_feet": [
            _mid("left_knee", "left_ankle"),
            _mid("right_knee", "right_ankle"),
            _j("left_ankle"),
            _j("right_ankle"),
            _j("left_foot"),
            _j("right_foot"),
        ],
    }

    names = list(region_centers_spec.keys())
    centers: list[np.ndarray] = []
    r_ids: list[int] = []
    for r_idx, r_name in enumerate(names):
        for pt in region_centers_spec[r_name]:
            if pt is not None:
                centers.append(pt)
                r_ids.append(r_idx)

    centers_arr = np.array(centers, dtype=np.float32)
    r_ids_arr = np.array(r_ids, dtype=np.int32)
    dists = np.linalg.norm(base_mesh.vertices[:, None, :] - centers_arr[None, :, :], axis=2)
    nearest = r_ids_arr[np.argmin(dists, axis=1)]
    return {r_name: (nearest == r_idx) for r_idx, r_name in enumerate(names)}


def _smooth_vertex_weights(
    weights: np.ndarray,
    edges_np: np.ndarray,
    num_iters: int = 3,
) -> np.ndarray:
    """Smooth per-vertex weights along mesh edges to prevent abrupt boundary transitions."""
    n = weights.shape[0]
    w = weights.astype(np.float32).copy()
    deg = np.zeros(n, dtype=np.float32)
    np.add.at(deg, edges_np[:, 0], 1.0)
    np.add.at(deg, edges_np[:, 1], 1.0)
    deg = np.maximum(deg, 1.0)

    for _ in range(num_iters):
        acc = np.zeros(n, dtype=np.float32)
        np.add.at(acc, edges_np[:, 0], w[edges_np[:, 1]])
        np.add.at(acc, edges_np[:, 1], w[edges_np[:, 0]])
        w = 0.5 * w + 0.5 * (acc / deg)
    return w


def _build_pixel_region_map(
    base_mesh: MeshData,
    eval_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> dict[str, np.ndarray]:
    """Assign each pixel in eval_mask to its nearest 3D anatomical region center."""
    def _j(name: str) -> np.ndarray | None:
        idx = SMPLX_JOINT_NAME_TO_INDEX.get(name)
        return base_mesh.joints[idx] if idx is not None else None

    def _mid(a: str, b: str) -> np.ndarray | None:
        ja, jb = _j(a), _j(b)
        if ja is not None and jb is not None:
            return 0.5 * (ja + jb)
        return ja if ja is not None else jb

    region_centers_spec: dict[str, list[np.ndarray | None]] = {
        "face_head": [_j("head"), _j("nose"), _j("left_eye"), _j("right_eye")],
        "neck": [_j("neck")],
        "shoulders": [_j("left_shoulder"), _j("right_shoulder"), _j("left_collar"), _j("right_collar")],
        "chest_torso": [_j("spine3"), _j("spine2")],
        "abdomen_waist": [_j("spine1"), _j("pelvis")],
        "left_arm": [_j("left_elbow")],
        "right_arm": [_j("right_elbow")],
        "hands": [_j("left_wrist"), _j("right_wrist"), _j("left_index"), _j("right_index")],
        "hips": [_j("left_hip"), _j("right_hip")],
        "left_thigh": [_mid("left_hip", "left_knee")],
        "right_thigh": [_mid("right_hip", "right_knee")],
        "knees": [_j("left_knee"), _j("right_knee")],
        "legs_feet": [
            _mid("left_knee", "left_ankle"),
            _mid("right_knee", "right_ankle"),
            _j("left_ankle"),
            _j("right_ankle"),
            _j("left_foot"),
            _j("right_foot"),
        ],
    }
    names = list(region_centers_spec.keys())
    centers: list[np.ndarray] = []
    r_ids: list[int] = []
    for r_idx, r_name in enumerate(names):
        for pt in region_centers_spec[r_name]:
            if pt is not None:
                centers.append(pt)
                r_ids.append(r_idx)
    centers_arr = np.array(centers, dtype=np.float32)
    r_ids_arr = np.array(r_ids, dtype=np.int32)

    v_idx, u_idx = np.nonzero(eval_mask & (clean_depth_map > 0.1))
    out = {r_name: np.zeros_like(eval_mask, dtype=bool) for r_name in names}
    if v_idx.size == 0:
        return out

    z = clean_depth_map[v_idx, u_idx]
    x = (u_idx.astype(np.float32) - intrinsics.cx) * z / intrinsics.fx
    y = (v_idx.astype(np.float32) - intrinsics.cy) * z / intrinsics.fy
    pts = np.stack((x, y, z), axis=1)
    dists = np.linalg.norm(pts[:, None, :] - centers_arr[None, :, :], axis=2)
    nearest = r_ids_arr[np.argmin(dists, axis=1)]
    for r_idx, r_name in enumerate(names):
        sel = nearest == r_idx
        if np.any(sel):
            out[r_name][v_idx[sel], u_idx[sel]] = True
    return out


def _evaluate_regional_depth_from_raster(
    pred_depth: np.ndarray,
    pixel_regions: dict[str, np.ndarray],
    clean_depth_map: np.ndarray,
) -> dict[str, dict[str, float | int | None]]:
    """Evaluate per-region depth MAE and valid correspondence counts on identical pixel regions."""
    out: dict[str, dict[str, float | int | None]] = {}
    valid_pred = pred_depth > 0.1
    for r_name, r_mask in pixel_regions.items():
        both = r_mask & valid_pred & (clean_depth_map > 0.1)
        if not np.any(both):
            out[r_name] = {"mae_m": None, "count": 0}
            continue
        err = np.abs(pred_depth[both] - clean_depth_map[both])
        out[r_name] = {
            "mae_m": round(float(np.mean(err)), 5),
            "count": int(err.size),
        }
    return out


def refine_region_aware_mesh(
    shape_base_mesh: MeshData,
    part_b_mesh: MeshData,
    refined_63c_mesh: MeshData,
    displacement_63c: np.ndarray,
    frame: RGBDFrame,
    human_mask: np.ndarray,
    pose_landmarks_2d: list[Landmark2D],
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    face_result: FaceDetectionResult | None = None,
    iterations: int = 85,
    lr: float = 0.002,
    max_displacement_m: float = 0.12,
    block_size_px: int = 8,
) -> RegionAwareRefinementResult:
    """Run Phase 6.3D region-aware refinement starting from Phase 6.3C mesh."""
    t0 = time.perf_counter()
    for m in (shape_base_mesh, part_b_mesh, refined_63c_mesh):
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

    # Spatially blocked 80/20 held-out evaluation split
    train_mask, heldout_mask = split_depth_spatially_blocked(
        point_cloud.valid_mask, block_size_px=block_size_px, heldout_fraction=0.20, seed=42
    )

    h, w = frame.depth_raw.shape
    train_depth_map = np.where(train_mask, point_cloud.clean_depth_map, np.float32(0.0))
    obs_depth_t = torch.from_numpy(train_depth_map).to(device).view(1, 1, h, w)
    obs_valid_t = torch.from_numpy(train_mask.astype(np.float32)).to(device).view(
        1, 1, h, w
    )

    dt_px = cv2.distanceTransform((~refined_silhouette).astype(np.uint8), cv2.DIST_L2, 5)
    dt_norm = np.clip(dt_px / 50.0, 0.0, 1.0).astype(np.float32)
    dt_t = torch.from_numpy(dt_norm).to(device).view(1, 1, h, w)

    v_base_np = shape_base_mesh.vertices.astype(np.float32)
    v_base_t = torch.from_numpy(v_base_np).to(device)
    laplacian_t, edges_np, base_edge_len_t = build_graph_laplacian(
        v_base_np.shape[0], shape_base_mesh.faces, v_base_np, device
    )
    e0_t = torch.tensor(edges_np[:, 0], dtype=torch.long, device=device)
    e1_t = torch.tensor(edges_np[:, 1], dtype=torch.long, device=device)
    inv_base_len_t = 1.0 / torch.clamp(base_edge_len_t, min=0.002)

    # Triangle area & face-adjacency normals
    faces_t = torch.tensor(shape_base_mesh.faces, dtype=torch.long, device=device)
    v0_b = v_base_t[faces_t[:, 0]]
    v1_b = v_base_t[faces_t[:, 1]]
    v2_b = v_base_t[faces_t[:, 2]]
    base_areas_t = 0.5 * torch.norm(torch.cross(v1_b - v0_b, v2_b - v0_b, dim=1), dim=1)
    base_areas_safe_t = torch.clamp(base_areas_t, min=1e-7)

    fa_np, fb_np = _build_face_adjacency(shape_base_mesh.faces)
    fa_t = torch.tensor(fa_np, dtype=torch.long, device=device)
    fb_t = torch.tensor(fb_np, dtype=torch.long, device=device)

    vis_np, _, _ = compute_visible_vertex_mask(
        refined_63c_mesh.vertices,
        refined_63c_mesh.faces,
        frame.intrinsics,
        occlusion_tolerance_m=opt_config.occlusion_tolerance_m,
    )
    vis_mask_t = torch.from_numpy(vis_np).to(device)
    face_mask_np = identify_face_protection_mask(shape_base_mesh, radius_m=0.13)
    face_mask_t = torch.from_numpy(face_mask_np).to(device)
    hidden_mask_t = ~vis_mask_t

    # Build 13 anatomical regions and smooth per-vertex regularization weights
    regions = partition_13_anatomical_regions(shape_base_mesh)
    n_verts = v_base_np.shape[0]
    w_lap_np = np.full(n_verts, 100.0, dtype=np.float32)
    w_edge_np = np.full(n_verts, 1.5, dtype=np.float32)
    w_depth_np = np.full(n_verts, 1.0, dtype=np.float32)
    w_anchor_np = np.full(n_verts, 0.5, dtype=np.float32)

    for r_name, r_mask in regions.items():
        rw = REGION_REGULARIZATION_WEIGHTS[r_name]
        w_lap_np[r_mask] = rw["lap"]
        w_edge_np[r_mask] = rw["rel_edge"]
        w_depth_np[r_mask] = rw["depth"]
        w_anchor_np[r_mask] = rw["anchor_63c"]

    w_lap_np = _smooth_vertex_weights(w_lap_np, edges_np, num_iters=3)
    w_edge_np = _smooth_vertex_weights(w_edge_np, edges_np, num_iters=3)
    w_depth_np = _smooth_vertex_weights(w_depth_np, edges_np, num_iters=3)
    w_anchor_np = _smooth_vertex_weights(w_anchor_np, edges_np, num_iters=3)

    w_lap_t = torch.from_numpy(w_lap_np).to(device)
    w_edge_v_t = torch.from_numpy(w_edge_np).to(device)
    w_edge_e_t = 0.5 * (w_edge_v_t[e0_t] + w_edge_v_t[e1_t])
    w_depth_t = torch.from_numpy(w_depth_np).to(device)
    w_anchor_t = torch.from_numpy(w_anchor_np).to(device)

    disp_63c_np = displacement_63c.astype(np.float32)
    disp_63c_t = torch.from_numpy(disp_63c_np).to(device)
    disp = torch.tensor(disp_63c_np, dtype=torch.float32, device=device, requires_grad=True)

    optimizer = torch.optim.Adam([disp], lr=lr)
    loss_history: list[dict[str, Any]] = []

    for step in range(iterations):
        optimizer.zero_grad()
        v_def = v_base_t + disp

        l_depth, d_stats = compute_depth_loss_and_stats(
            v_def,
            vis_mask_t,
            obs_depth_t,
            obs_valid_t,
            frame.intrinsics,
            max_correspondence_m=0.15,
            huber_beta_m=0.025,
            vertex_weights=w_depth_t,
        )
        l_sil = compute_silhouette_loss(v_def, dt_t, frame.intrinsics)

        # Region-aware relative edge length preservation
        edge_vecs = v_def[e0_t] - v_def[e1_t]
        edge_lens = torch.sqrt(torch.sum(edge_vecs**2, dim=1) + 1e-10)
        rel_edge_err = (edge_lens - base_edge_len_t) * inv_base_len_t
        l_rel_edge = torch.mean(w_edge_e_t * (rel_edge_err**2))

        # Region-aware Laplacian displacement smoothness
        lap_d = torch.sparse.mm(laplacian_t, disp)
        l_lap = torch.mean(w_lap_t.unsqueeze(-1) * (lap_d**2))

        # Uniformly strong triangle area collapse guard (retains 6.3C triangle quality)
        fv0 = v_def[faces_t[:, 0]]
        fv1 = v_def[faces_t[:, 1]]
        fv2 = v_def[faces_t[:, 2]]
        f_cross = torch.cross(fv1 - fv0, fv2 - fv0, dim=1)
        f_areas = 0.5 * torch.sqrt(torch.sum(f_cross**2, dim=1) + 1e-16)
        area_ratio = f_areas / base_areas_safe_t
        l_tri_area = torch.mean(F.relu(0.35 - area_ratio) ** 2)

        # Gentle face-normal consistency to prevent spikes without flattening clothing folds
        f_normals = f_cross / torch.clamp(2.0 * f_areas.unsqueeze(-1), min=1e-8)
        l_normal = (
            torch.mean(1.0 - torch.sum(f_normals[fa_t] * f_normals[fb_t], dim=1))
            if fa_t.numel() > 0
            else torch.tensor(0.0, device=device)
        )

        # Facial and hidden-surface protection anchored to Phase 6.3C
        l_face = (
            torch.mean((disp[face_mask_t] - disp_63c_t[face_mask_t]) ** 2)
            if torch.any(face_mask_t)
            else torch.tensor(0.0, device=device)
        )
        l_hidden = (
            torch.mean((disp[hidden_mask_t] - disp_63c_t[hidden_mask_t]) ** 2)
            if torch.any(hidden_mask_t)
            else torch.tensor(0.0, device=device)
        )
        l_region_anchor = torch.mean(w_anchor_t.unsqueeze(-1) * ((disp - disp_63c_t) ** 2))

        total_loss = (
            15.0 * l_depth
            + 5.5 * l_sil
            + l_rel_edge
            + l_lap
            + 5.0 * l_tri_area
            + 0.08 * l_normal
            + 45.0 * l_face
            + 18.0 * l_hidden
            + l_region_anchor
        )

        if not torch.isfinite(total_loss):
            logger.warning("Non-finite loss at 6.3D step %d; stopping.", step)
            break

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([disp], max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            norms = torch.norm(disp, dim=1, keepdim=True)
            scale = torch.clamp(max_displacement_m / torch.clamp(norms, min=1e-8), max=1.0)
            disp.mul_(scale)

        loss_history.append(
            {
                "step": step,
                "total_loss": round(float(total_loss.item()), 6),
                "depth": round(float(l_depth.item()), 6),
                "silhouette": round(float(l_sil.item()), 6),
                "rel_edge": round(float(l_rel_edge.item()), 6),
                "laplacian": round(float(l_lap.item()), 8),
                "tri_area": round(float(l_tri_area.item()), 6),
                "normal": round(float(l_normal.item()), 6),
                "train_depth_mae_m": d_stats["mae_m"],
            }
        )

    with torch.no_grad():
        disp_63d_np = disp.detach().cpu().numpy().astype(np.float32)
        v_63d_np = (v_base_np + disp_63d_np).astype(np.float32)
        disp_b_t = torch.from_numpy((part_b_mesh.vertices - v_base_np).astype(np.float32)).to(device)
        lap_energy_b = float(torch.mean(torch.sparse.mm(laplacian_t, disp_b_t) ** 2).item())
        lap_energy_c = float(torch.mean(torch.sparse.mm(laplacian_t, disp_63c_t) ** 2).item())
        lap_energy_d = float(torch.mean(torch.sparse.mm(laplacian_t, disp) ** 2).item())

    refined_63d_mesh = MeshData(
        vertices=v_63d_np,
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )
    validate_mesh_data(refined_63d_mesh)

    # Identical geometry audit across 6.3B, 6.3C, and 6.3D
    disp_b_np = (part_b_mesh.vertices - v_base_np).astype(np.float32)
    quality_b = audit_mesh_geometry(shape_base_mesh, part_b_mesh, disp_b_np, lap_energy_b)
    quality_c = audit_mesh_geometry(shape_base_mesh, refined_63c_mesh, disp_63c_np, lap_energy_c)
    quality_d = audit_mesh_geometry(shape_base_mesh, refined_63d_mesh, disp_63d_np, lap_energy_d)

    # Identical spatially blocked evaluation across 6.3B, 6.3C, and 6.3D
    eval_train_b = _evaluate_depth_on_mask(part_b_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_train_c = _evaluate_depth_on_mask(refined_63c_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_train_d = _evaluate_depth_on_mask(refined_63d_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)

    eval_held_b = _evaluate_depth_on_mask(part_b_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_held_c = _evaluate_depth_on_mask(refined_63c_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_held_d = _evaluate_depth_on_mask(refined_63d_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)

    iou_b = compute_silhouette_iou(eval_held_b["pred_sil"], refined_silhouette)
    iou_c = compute_silhouette_iou(eval_held_c["pred_sil"], refined_silhouette)
    iou_d = compute_silhouette_iou(eval_held_d["pred_sil"], refined_silhouette)

    body_eval = project_joints_to_image(refined_63d_mesh.joints, pose_landmarks_2d, frame.intrinsics)
    face_eval = (
        evaluate_face_reprojection(refined_63d_mesh.joints, face_result, frame.intrinsics)
        if face_result is not None and face_result.detected
        else None
    )

    from singleview3d.optimization.visibility import rasterize_mesh_depth_and_silhouette

    pred_depth_b, _ = rasterize_mesh_depth_and_silhouette(
        part_b_mesh.vertices, part_b_mesh.faces, frame.intrinsics
    )
    pred_depth_c, _ = rasterize_mesh_depth_and_silhouette(
        refined_63c_mesh.vertices, refined_63c_mesh.faces, frame.intrinsics
    )
    pred_depth_d, _ = rasterize_mesh_depth_and_silhouette(
        refined_63d_mesh.vertices, refined_63d_mesh.faces, frame.intrinsics
    )
    pixel_regions = _build_pixel_region_map(
        shape_base_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics
    )
    reg_b = _evaluate_regional_depth_from_raster(
        pred_depth_b, pixel_regions, point_cloud.clean_depth_map
    )
    reg_c = _evaluate_regional_depth_from_raster(
        pred_depth_c, pixel_regions, point_cloud.clean_depth_map
    )
    reg_d = _evaluate_regional_depth_from_raster(
        pred_depth_d, pixel_regions, point_cloud.clean_depth_map
    )

    runtime_sec = round(time.perf_counter() - t0, 3)

    def _strip_sil(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "pred_sil"}

    mesh_quality_metrics = {
        "runtime_sec": runtime_sec,
        "phase_6_3b": quality_b,
        "phase_6_3c": quality_c,
        "phase_6_3d": quality_d,
    }
    heldout_validation_metrics = {
        "split_method": f"spatially_blocked_{block_size_px}x{block_size_px}",
        "train_pixel_count": int(np.count_nonzero(train_mask)),
        "heldout_pixel_count": int(np.count_nonzero(heldout_mask)),
        "phase_6_3b": {
            "train_depth": _strip_sil(eval_train_b),
            "heldout_depth": _strip_sil(eval_held_b),
            "silhouette_iou_depth_consistent": iou_b,
        },
        "phase_6_3c": {
            "train_depth": _strip_sil(eval_train_c),
            "heldout_depth": _strip_sil(eval_held_c),
            "silhouette_iou_depth_consistent": iou_c,
        },
        "phase_6_3d": {
            "train_depth": _strip_sil(eval_train_d),
            "heldout_depth": _strip_sil(eval_held_d),
            "silhouette_iou_depth_consistent": iou_d,
            "body_2d_mean_error_px": body_eval["mean_error_px"],
            "facial_2d_mean_error_px": face_eval["mean_error_px"] if face_eval else None,
        },
    }
    regional_deformation_metrics = {
        "split_method": f"spatially_blocked_{block_size_px}x{block_size_px}",
        "region_weights": REGION_REGULARIZATION_WEIGHTS,
        "heldout_regional_depth": {
            "phase_6_3b": reg_b,
            "phase_6_3c": reg_c,
            "phase_6_3d": reg_d,
        },
    }

    logger.info(
        "Phase 6.3D finished in %.2fs | near_degen: %d->%d->%d | heldout MAE: %s->%s->%s m | IoU: %.4f->%.4f->%.4f",
        runtime_sec,
        quality_b["near_degenerate_triangles_1e7"],
        quality_c["near_degenerate_triangles_1e7"],
        quality_d["near_degenerate_triangles_1e7"],
        eval_held_b["mae_m"],
        eval_held_c["mae_m"],
        eval_held_d["mae_m"],
        iou_b,
        iou_c,
        iou_d,
    )

    return RegionAwareRefinementResult(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=part_b_mesh,
        refined_63c_mesh=refined_63c_mesh,
        refined_63d_mesh=refined_63d_mesh,
        displacement_63d=disp_63d_np,
        point_cloud=point_cloud,
        refined_silhouette=refined_silhouette,
        train_mask=train_mask,
        heldout_mask=heldout_mask,
        visible_vertex_mask=vis_np,
        regions=regions,
        mesh_quality_metrics=mesh_quality_metrics,
        heldout_validation_metrics=heldout_validation_metrics,
        regional_deformation_metrics=regional_deformation_metrics,
        loss_history=loss_history,
    )
