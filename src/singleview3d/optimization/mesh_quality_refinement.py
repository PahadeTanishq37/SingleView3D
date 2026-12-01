"""Phase 6.3C: Geometry-preserving displacement refinement & held-out validation."""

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
from singleview3d.optimization.refinement import build_depth_consistent_silhouette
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
    SMPLX_JOINT_NAME_TO_INDEX,
    MeshData,
    project_joints_to_image,
    validate_mesh_data,
)
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("optimization.mesh_quality_refinement")


@dataclass(frozen=True)
class MeshQualityRefinementResult:
    """Complete output of Phase 6.3C geometry-preserving refinement."""

    shape_base_mesh: MeshData
    part_b_mesh: MeshData
    refined_mesh: MeshData
    refined_displacement: np.ndarray
    point_cloud: HumanPointCloud
    refined_silhouette: np.ndarray
    train_mask: np.ndarray
    heldout_mask: np.ndarray
    visible_vertex_mask: np.ndarray
    mesh_quality_metrics: dict[str, Any]
    heldout_validation_metrics: dict[str, Any]
    regional_validation_metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]


def split_depth_train_heldout(
    valid_mask: np.ndarray,
    heldout_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split valid depth pixels into train and held-out sets."""
    v_idx, u_idx = np.nonzero(valid_mask)
    train_mask = np.zeros_like(valid_mask, dtype=bool)
    heldout_mask = np.zeros_like(valid_mask, dtype=bool)
    if v_idx.size == 0:
        return train_mask, heldout_mask

    rng = np.random.default_rng(seed)
    perm = rng.permutation(v_idx.size)
    n_held = max(1, int(round(v_idx.size * heldout_fraction)))
    held_idx = perm[:n_held]
    train_idx = perm[n_held:]

    heldout_mask[v_idx[held_idx], u_idx[held_idx]] = True
    train_mask[v_idx[train_idx], u_idx[train_idx]] = True
    return train_mask, heldout_mask


def audit_mesh_geometry(
    base_mesh: MeshData,
    target_mesh: MeshData,
    displacement: np.ndarray,
    laplacian_energy: float,
) -> dict[str, Any]:
    """Compute comprehensive absolute & relative edge, triangle, and displacement metrics."""
    e01 = base_mesh.faces[:, [0, 1]]
    e12 = base_mesh.faces[:, [1, 2]]
    e20 = base_mesh.faces[:, [2, 0]]
    edges = np.unique(np.sort(np.vstack((e01, e12, e20)), axis=1), axis=0)

    l_base = np.linalg.norm(
        base_mesh.vertices[edges[:, 0]] - base_mesh.vertices[edges[:, 1]], axis=1
    )
    l_targ = np.linalg.norm(
        target_mesh.vertices[edges[:, 0]] - target_mesh.vertices[edges[:, 1]], axis=1
    )
    abs_diff = np.abs(l_targ - l_base)
    rel_pct = (abs_diff / np.maximum(l_base, 1e-8)) * 100.0

    # Triangle areas & aspect ratio (longest_edge * perimeter / (4 * sqrt(3) * area))
    v0 = target_mesh.vertices[target_mesh.faces[:, 0]]
    v1 = target_mesh.vertices[target_mesh.faces[:, 1]]
    v2 = target_mesh.vertices[target_mesh.faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    le0 = np.linalg.norm(v1 - v0, axis=1)
    le1 = np.linalg.norm(v2 - v1, axis=1)
    le2 = np.linalg.norm(v0 - v2, axis=1)
    max_e = np.maximum(np.maximum(le0, le1), le2)
    perim = le0 + le1 + le2
    aspect_ratios = (max_e * perim) / np.maximum(4.0 * np.sqrt(3.0) * areas, 1e-12)

    disp_norms = np.linalg.norm(displacement, axis=1)
    return {
        "finite_vertices": bool(np.all(np.isfinite(target_mesh.vertices))),
        "num_vertices": int(target_mesh.vertices.shape[0]),
        "num_faces": int(target_mesh.faces.shape[0]),
        "degenerate_triangles": int(np.count_nonzero(areas < 1e-10)),
        "near_degenerate_triangles_1e7": int(np.count_nonzero(areas < 1e-7)),
        "min_triangle_area_m2": float(np.min(areas)),
        "median_aspect_ratio": round(float(np.median(aspect_ratios)), 3),
        "p95_aspect_ratio": round(float(np.percentile(aspect_ratios, 95)), 3),
        "abs_edge_diff_mean_m": round(float(np.mean(abs_diff)), 5),
        "abs_edge_diff_p95_m": round(float(np.percentile(abs_diff, 95)), 5),
        "abs_edge_diff_max_m": round(float(np.max(abs_diff)), 5),
        "rel_edge_distortion_median_pct": round(float(np.median(rel_pct)), 3),
        "rel_edge_distortion_mean_pct": round(float(np.mean(rel_pct)), 3),
        "rel_edge_distortion_max_pct": round(float(np.max(rel_pct)), 3),
        "mean_displacement_m": round(float(np.mean(disp_norms)), 5),
        "max_displacement_m": round(float(np.max(disp_norms)), 5),
        "laplacian_energy": round(float(laplacian_energy), 8),
    }


def partition_12_anatomical_regions(base_mesh: MeshData) -> dict[str, np.ndarray]:
    """Partition mesh vertices into 12 anatomical regions for granular evaluation."""
    region_joints = {
        "face_head": ["head", "nose", "left_eye", "right_eye"],
        "neck": ["neck"],
        "shoulders": ["left_shoulder", "right_shoulder", "left_collar", "right_collar"],
        "chest_torso": ["spine3", "spine2"],
        "abdomen_waist": ["spine1", "pelvis"],
        "left_arm": ["left_elbow"],
        "right_arm": ["right_elbow"],
        "hands": ["left_wrist", "right_wrist", "left_index", "right_index"],
        "hips": ["left_hip", "right_hip"],
        "left_thigh": ["left_knee"],
        "right_thigh": ["right_knee"],
        "legs_feet": ["left_ankle", "right_ankle", "left_foot", "right_foot"],
    }
    names = list(region_joints.keys())
    centers: list[np.ndarray] = []
    r_ids: list[int] = []
    for r_idx, r_name in enumerate(names):
        for jn in region_joints[r_name]:
            if jn in SMPLX_JOINT_NAME_TO_INDEX:
                centers.append(base_mesh.joints[SMPLX_JOINT_NAME_TO_INDEX[jn]])
                r_ids.append(r_idx)

    centers_arr = np.array(centers, dtype=np.float32)
    r_ids_arr = np.array(r_ids, dtype=np.int32)
    dists = np.linalg.norm(base_mesh.vertices[:, None, :] - centers_arr[None, :, :], axis=2)
    nearest = r_ids_arr[np.argmin(dists, axis=1)]
    return {r_name: (nearest == r_idx) for r_idx, r_name in enumerate(names)}


def _evaluate_depth_on_mask(
    mesh: MeshData,
    eval_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> dict[str, Any]:
    pred_depth, pred_sil = rasterize_mesh_depth_and_silhouette(
        mesh.vertices, mesh.faces, intrinsics
    )
    both = eval_mask & (pred_depth > 0.1) & (clean_depth_map > 0.1)
    if not np.any(both):
        return {
            "count": 0,
            "mae_m": None,
            "median_ae_m": None,
            "rmse_m": None,
            "pred_sil": pred_sil,
        }
    err = np.abs(pred_depth[both] - clean_depth_map[both])
    return {
        "count": int(err.size),
        "mae_m": round(float(np.mean(err)), 5),
        "median_ae_m": round(float(np.median(err)), 5),
        "rmse_m": round(float(np.sqrt(np.mean(err**2))), 5),
        "pred_sil": pred_sil,
    }


def _evaluate_regional_depth_on_mask(
    mesh: MeshData,
    vis_mask: np.ndarray,
    regions: dict[str, np.ndarray],
    eval_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for r_name, r_mask in regions.items():
        sel = mesh.vertices[vis_mask & r_mask]
        if sel.shape[0] == 0:
            out[r_name] = None
            continue
        z_s = np.maximum(sel[:, 2], 0.1)
        u = np.rint(intrinsics.fx * (sel[:, 0] / z_s) + intrinsics.cx).astype(np.int32)
        v = np.rint(intrinsics.fy * (sel[:, 1] / z_s) + intrinsics.cy).astype(np.int32)
        ok = (u >= 0) & (u < intrinsics.width) & (v >= 0) & (v < intrinsics.height)
        if not np.any(ok):
            out[r_name] = None
            continue
        u_ok, v_ok, z_ok = u[ok], v[ok], sel[ok, 2]
        has_obs = eval_mask[v_ok, u_ok]
        if not np.any(has_obs):
            out[r_name] = None
            continue
        err = np.abs(z_ok[has_obs] - clean_depth_map[v_ok[has_obs], u_ok[has_obs]])
        err = err[err <= 0.35]
        out[r_name] = round(float(np.mean(err)), 5) if err.size > 0 else None
    return out


def _build_face_adjacency(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find pairs of adjacent triangles sharing an edge for normal consistency."""
    edge_to_face: dict[tuple[int, int], list[int]] = {}
    for f_idx, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(min(u, v)), int(max(u, v)))
            edge_to_face.setdefault(key, []).append(f_idx)
    f_a: list[int] = []
    f_b: list[int] = []
    for flist in edge_to_face.values():
        if len(flist) == 2:
            f_a.append(flist[0])
            f_b.append(flist[1])
    return np.array(f_a, dtype=np.int64), np.array(f_b, dtype=np.int64)


def refine_personalized_mesh_quality(
    shape_base_mesh: MeshData,
    part_b_mesh: MeshData,
    initial_displacement: np.ndarray,
    frame: RGBDFrame,
    human_mask: np.ndarray,
    pose_landmarks_2d: list[Landmark2D],
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    face_result: FaceDetectionResult | None = None,
    iterations: int = 75,
    lr: float = 0.002,
    max_displacement_m: float = 0.12,
) -> MeshQualityRefinementResult:
    """Refine Part B displacement field with scale-normalized edge, triangle, and normal losses."""
    t0 = time.perf_counter()
    validate_mesh_data(shape_base_mesh)
    validate_mesh_data(part_b_mesh)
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

    # Held-out split: ONLY train_mask participates in optimization!
    train_mask, heldout_mask = split_depth_train_heldout(
        point_cloud.valid_mask, heldout_fraction=0.20, seed=42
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

    # Triangle area & face-adjacency normals for geometric regularity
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
        v_base_np,
        shape_base_mesh.faces,
        frame.intrinsics,
        occlusion_tolerance_m=opt_config.occlusion_tolerance_m,
    )
    vis_mask_t = torch.from_numpy(vis_np).to(device)
    face_mask_np = identify_face_protection_mask(shape_base_mesh, radius_m=0.13)
    face_mask_t = torch.from_numpy(face_mask_np).to(device)
    hidden_mask_t = ~vis_mask_t

    disp = torch.tensor(
        initial_displacement.astype(np.float32),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    init_disp_t = torch.tensor(
        initial_displacement.astype(np.float32), dtype=torch.float32, device=device
    )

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
            huber_beta_m=0.03,
        )
        l_sil = compute_silhouette_loss(v_def, dt_t, frame.intrinsics)

        # Scale-normalized relative edge preservation (protects sub-mm facial/hand edges!)
        edge_vecs = v_def[e0_t] - v_def[e1_t]
        edge_lens = torch.sqrt(torch.sum(edge_vecs**2, dim=1) + 1e-10)
        rel_edge_err = (edge_lens - base_edge_len_t) * inv_base_len_t
        l_rel_edge = torch.mean(rel_edge_err**2)

        # Laplacian displacement smoothness
        lap_d = torch.sparse.mm(laplacian_t, disp)
        l_lap = torch.mean(lap_d**2)

        # Triangle area collapse prevention
        fv0 = v_def[faces_t[:, 0]]
        fv1 = v_def[faces_t[:, 1]]
        fv2 = v_def[faces_t[:, 2]]
        f_cross = torch.cross(fv1 - fv0, fv2 - fv0, dim=1)
        f_areas = 0.5 * torch.sqrt(torch.sum(f_cross**2, dim=1) + 1e-16)
        area_ratio = f_areas / base_areas_safe_t
        l_tri_area = torch.mean(F.relu(0.35 - area_ratio) ** 2)

        # Local face normal consistency across adjacent triangles
        f_normals = f_cross / torch.clamp(2.0 * f_areas.unsqueeze(-1), min=1e-8)
        l_normal = (
            torch.mean(1.0 - torch.sum(f_normals[fa_t] * f_normals[fb_t], dim=1))
            if fa_t.numel() > 0
            else torch.tensor(0.0, device=device)
        )

        # Face & hidden-surface anchoring + gentle anchor to Part B adaptation
        l_face = (
            torch.mean(disp[face_mask_t] ** 2)
            if torch.any(face_mask_t)
            else torch.tensor(0.0, device=device)
        )
        l_hidden = (
            torch.mean(disp[hidden_mask_t] ** 2)
            if torch.any(hidden_mask_t)
            else torch.tensor(0.0, device=device)
        )
        l_part_b_anchor = torch.mean((disp - init_disp_t) ** 2)

        total_loss = (
            12.0 * l_depth
            + 3.0 * l_sil
            + 2.5 * l_rel_edge
            + 300.0 * l_lap
            + 5.0 * l_tri_area
            + 0.15 * l_normal
            + 35.0 * l_face
            + 12.0 * l_hidden
            + 1.0 * l_part_b_anchor
        )

        if not torch.isfinite(total_loss):
            logger.warning("Non-finite loss at 6.3C step %d; stopping.", step)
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
        ref_disp_np = disp.detach().cpu().numpy().astype(np.float32)
        v_ref_np = (v_base_np + ref_disp_np).astype(np.float32)
        lap_energy_b = float(torch.mean(torch.sparse.mm(laplacian_t, init_disp_t) ** 2).item())
        lap_energy_c = float(torch.mean(torch.sparse.mm(laplacian_t, disp) ** 2).item())

    refined_mesh = MeshData(
        vertices=v_ref_np,
        faces=shape_base_mesh.faces.copy(),
        joints=shape_base_mesh.joints.copy(),
        joint_names=shape_base_mesh.joint_names,
    )
    validate_mesh_data(refined_mesh)

    # Quality comparison: Part B vs Refined 6.3C
    quality_b = audit_mesh_geometry(shape_base_mesh, part_b_mesh, initial_displacement, lap_energy_b)
    quality_c = audit_mesh_geometry(shape_base_mesh, refined_mesh, ref_disp_np, lap_energy_c)

    # Held-out validation (strictly unseen during optimization)
    eval_train_b = _evaluate_depth_on_mask(part_b_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_train_c = _evaluate_depth_on_mask(refined_mesh, train_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_held_b = _evaluate_depth_on_mask(part_b_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)
    eval_held_c = _evaluate_depth_on_mask(refined_mesh, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics)

    iou_b = compute_silhouette_iou(eval_held_b["pred_sil"], refined_silhouette)
    iou_c = compute_silhouette_iou(eval_held_c["pred_sil"], refined_silhouette)

    body_eval = project_joints_to_image(refined_mesh.joints, pose_landmarks_2d, frame.intrinsics)
    face_eval = (
        evaluate_face_reprojection(refined_mesh.joints, face_result, frame.intrinsics)
        if face_result is not None and face_result.detected
        else None
    )

    regions = partition_12_anatomical_regions(shape_base_mesh)
    reg_held_b = _evaluate_regional_depth_on_mask(
        part_b_mesh, vis_np, regions, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics
    )
    reg_held_c = _evaluate_regional_depth_on_mask(
        refined_mesh, vis_np, regions, heldout_mask, point_cloud.clean_depth_map, frame.intrinsics
    )

    runtime_sec = round(time.perf_counter() - t0, 3)

    def _strip_sil(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "pred_sil"}

    mesh_quality_metrics = {
        "runtime_sec": runtime_sec,
        "part_b": quality_b,
        "refined_6_3c": quality_c,
    }
    heldout_validation_metrics = {
        "train_pixel_count": int(np.count_nonzero(train_mask)),
        "heldout_pixel_count": int(np.count_nonzero(heldout_mask)),
        "part_b": {
            "train_depth": _strip_sil(eval_train_b),
            "heldout_depth": _strip_sil(eval_held_b),
            "silhouette_iou_depth_consistent": iou_b,
        },
        "refined_6_3c": {
            "train_depth": _strip_sil(eval_train_c),
            "heldout_depth": _strip_sil(eval_held_c),
            "silhouette_iou_depth_consistent": iou_c,
            "body_2d_mean_error_px": body_eval["mean_error_px"],
            "facial_2d_mean_error_px": face_eval["mean_error_px"] if face_eval else None,
        },
    }
    regional_validation_metrics = {
        "heldout_regional_depth_mae_m": {
            "part_b": reg_held_b,
            "refined_6_3c": reg_held_c,
        }
    }

    logger.info(
        "Phase 6.3C finished in %.2fs | near_degen: %d -> %d | rel_edge_max: %.1f%% -> %.1f%% | heldout MAE: %s -> %s m | IoU: %.4f -> %.4f",
        runtime_sec,
        quality_b["near_degenerate_triangles_1e7"],
        quality_c["near_degenerate_triangles_1e7"],
        quality_b["rel_edge_distortion_max_pct"],
        quality_c["rel_edge_distortion_max_pct"],
        eval_held_b["mae_m"],
        eval_held_c["mae_m"],
        iou_b,
        iou_c,
    )

    return MeshQualityRefinementResult(
        shape_base_mesh=shape_base_mesh,
        part_b_mesh=part_b_mesh,
        refined_mesh=refined_mesh,
        refined_displacement=ref_disp_np,
        point_cloud=point_cloud,
        refined_silhouette=refined_silhouette,
        train_mask=train_mask,
        heldout_mask=heldout_mask,
        visible_vertex_mask=vis_np,
        mesh_quality_metrics=mesh_quality_metrics,
        heldout_validation_metrics=heldout_validation_metrics,
        regional_validation_metrics=regional_validation_metrics,
        loss_history=loss_history,
    )
