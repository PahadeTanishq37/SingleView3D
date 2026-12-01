"""Phase 6.3 Part B: RGB-D guided non-rigid human surface deformation on CPU."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.depth_alignment import (
    HumanPointCloud,
    build_clean_human_point_cloud,
)
from singleview3d.optimization.face_refinement import evaluate_face_reprojection
from singleview3d.optimization.loss_functions import (
    compute_depth_loss_and_stats,
    compute_silhouette_loss,
)
from singleview3d.optimization.refinement import (
    build_depth_consistent_silhouette,
    build_fixed_evaluation_set,
    evaluate_models_on_fixed_set,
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
from singleview3d.utils.config import OptimizationConfig, SurfaceDeformationConfig
from singleview3d.utils.logger import get_logger

logger = get_logger("optimization.surface_deformation")


@dataclass(frozen=True)
class SurfaceDeformationResult:
    """Complete result of Phase 6.3 Part B non-rigid surface deformation."""

    base_mesh: MeshData
    deformed_mesh: MeshData
    displacement_field: np.ndarray
    point_cloud: HumanPointCloud
    refined_silhouette: np.ndarray
    visible_vertex_mask: np.ndarray
    face_protection_mask: np.ndarray
    predicted_depth_map: np.ndarray
    depth_residual_map: np.ndarray
    metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]


def build_graph_laplacian(
    num_vertices: int,
    faces: np.ndarray,
    base_vertices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
    """Build sparse uniform graph Laplacian (V, V) and unique edge rest lengths."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    all_edges = np.vstack((e01, e12, e20))
    sorted_edges = np.sort(all_edges, axis=1)
    unique_edges = np.unique(sorted_edges, axis=0)

    # Symmetric adjacency for Laplacian: L[i, i] = deg(i), L[i, j] = -1
    u = unique_edges[:, 0]
    v = unique_edges[:, 1]
    rows = np.concatenate((u, v))
    cols = np.concatenate((v, u))
    deg = np.bincount(rows, minlength=num_vertices).astype(np.float32)

    diag_idx = np.arange(num_vertices, dtype=np.int64)
    all_rows = np.concatenate((rows, diag_idx))
    all_cols = np.concatenate((cols, diag_idx))
    vals = np.concatenate(
        (-np.ones(rows.shape[0], dtype=np.float32), deg)
    )
    # Normalize rows by max(deg, 1) for scale-consistent Laplacian energy
    inv_deg = 1.0 / np.maximum(deg, 1.0)
    vals = vals * inv_deg[all_rows]

    indices = torch.tensor(
        np.vstack((all_rows, all_cols)), dtype=torch.long, device=device
    )
    values = torch.tensor(vals, dtype=torch.float32, device=device)
    laplacian = torch.sparse_coo_tensor(
        indices, values, size=(num_vertices, num_vertices)
    ).coalesce()

    edge_vecs = base_vertices[unique_edges[:, 0]] - base_vertices[unique_edges[:, 1]]
    base_lengths = torch.tensor(
        np.linalg.norm(edge_vecs, axis=1), dtype=torch.float32, device=device
    )
    return laplacian, unique_edges, base_lengths


def identify_face_protection_mask(
    base_mesh: MeshData,
    radius_m: float = 0.13,
) -> np.ndarray:
    """Identify inner-face and head-front vertices to anchor against distortion."""
    if "nose" in SMPLX_JOINT_NAME_TO_INDEX:
        anchor = base_mesh.joints[SMPLX_JOINT_NAME_TO_INDEX["nose"]]
    else:
        anchor = base_mesh.joints[SMPLX_JOINT_NAME_TO_INDEX["head"]]
    dists = np.linalg.norm(base_mesh.vertices - anchor[None, :], axis=1)
    return dists <= radius_m


def partition_body_regions(base_mesh: MeshData) -> dict[str, np.ndarray]:
    """Assign each vertex to its nearest anatomical region for regional evaluation."""
    region_joints = {
        "head": ["head", "neck"],
        "torso": ["pelvis", "spine1", "spine2", "spine3", "left_collar", "right_collar"],
        "left_arm": ["left_shoulder", "left_elbow", "left_wrist"],
        "right_arm": ["right_shoulder", "right_elbow", "right_wrist"],
        "left_leg": ["left_hip", "left_knee", "left_ankle", "left_foot"],
        "right_leg": ["right_hip", "right_knee", "right_ankle", "right_foot"],
    }
    region_names = list(region_joints.keys())
    centers: list[np.ndarray] = []
    region_ids: list[int] = []
    for r_idx, r_name in enumerate(region_names):
        for j_name in region_joints[r_name]:
            if j_name in SMPLX_JOINT_NAME_TO_INDEX:
                centers.append(base_mesh.joints[SMPLX_JOINT_NAME_TO_INDEX[j_name]])
                region_ids.append(r_idx)

    centers_arr = np.array(centers, dtype=np.float32)
    region_ids_arr = np.array(region_ids, dtype=np.int32)
    dists = np.linalg.norm(
        base_mesh.vertices[:, None, :] - centers_arr[None, :, :], axis=2
    )
    nearest_region = region_ids_arr[np.argmin(dists, axis=1)]
    return {
        r_name: (nearest_region == r_idx) for r_idx, r_name in enumerate(region_names)
    }


def _compute_regional_depth_mae(
    vertices: np.ndarray,
    vis_mask: np.ndarray,
    regions: dict[str, np.ndarray],
    clean_depth_map: np.ndarray,
    clean_valid_mask: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for r_name, r_mask in regions.items():
        sel = vertices[vis_mask & r_mask]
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
        has_obs = clean_valid_mask[v_ok, u_ok]
        if not np.any(has_obs):
            out[r_name] = None
            continue
        err = np.abs(z_ok[has_obs] - clean_depth_map[v_ok[has_obs], u_ok[has_obs]])
        err = err[err <= 0.35]
        out[r_name] = round(float(np.mean(err)), 5) if err.size > 0 else None
    return out


def compute_mesh_quality_metrics(
    base_vertices: np.ndarray,
    deformed_vertices: np.ndarray,
    faces: np.ndarray,
    edges_np: np.ndarray,
    base_edge_lengths_np: np.ndarray,
    displacement: np.ndarray,
    laplacian_energy: float,
) -> dict[str, Any]:
    """Compute triangle degeneracy, edge-length distortion, and displacement stats."""
    v0 = deformed_vertices[faces[:, 0]]
    v1 = deformed_vertices[faces[:, 1]]
    v2 = deformed_vertices[faces[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    degenerate_tris = int(np.count_nonzero(tri_areas < 1e-10))

    def_edges = deformed_vertices[edges_np[:, 0]] - deformed_vertices[edges_np[:, 1]]
    def_lengths = np.linalg.norm(def_edges, axis=1)
    rel_edge_dist = np.abs(def_lengths - base_edge_lengths_np) / np.maximum(
        base_edge_lengths_np, 1e-6
    )

    disp_norms = np.linalg.norm(displacement, axis=1)
    return {
        "finite_vertices": bool(np.all(np.isfinite(deformed_vertices))),
        "degenerate_triangles": degenerate_tris,
        "mean_edge_distortion_pct": round(float(np.mean(rel_edge_dist)) * 100.0, 3),
        "max_edge_distortion_pct": round(float(np.max(rel_edge_dist)) * 100.0, 3),
        "mean_displacement_m": round(float(np.mean(disp_norms)), 5),
        "max_displacement_m": round(float(np.max(disp_norms)), 5),
        "laplacian_energy": round(float(laplacian_energy), 7),
    }


class PersonalizedSurfaceDeformer:
    """Staged CPU non-rigid deformer: V_deformed = V_base + D."""

    def __init__(
        self,
        config: SurfaceDeformationConfig,
        opt_config: OptimizationConfig,
    ) -> None:
        self._cfg = config
        self._opt_cfg = opt_config

    def deform(
        self,
        base_mesh: MeshData,
        frame: RGBDFrame,
        human_mask: np.ndarray,
        pose_landmarks_2d: list[Landmark2D],
        realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
        face_result: FaceDetectionResult | None = None,
        phase62_mesh: MeshData | None = None,
    ) -> SurfaceDeformationResult:
        """Deform visible surface vertices toward RealSense RGB-D geometry on CPU."""
        t0 = time.perf_counter()
        validate_mesh_data(base_mesh)
        device = torch.device("cpu")

        # Filter out residual floor points below ankle_y + 0.08 m if ankle 3D landmarks exist
        point_cloud = build_clean_human_point_cloud(
            frame=frame,
            human_mask=human_mask,
            realsense_3d_landmarks=realsense_3d_landmarks,
            config=self._opt_cfg,
            initial_mesh=base_mesh,
        )
        if point_cloud.points.shape[0] == 0:
            raise ValueError("Clean human point cloud is empty; cannot deform surface.")

        refined_silhouette, sil_stats = build_depth_consistent_silhouette(
            human_mask=human_mask,
            depth_raw=frame.depth_raw,
            clean_depth_valid_mask=point_cloud.valid_mask,
            hole_dilation_px=self._opt_cfg.silhouette_hole_dilation_px,
        )
        fixed_eval_set = build_fixed_evaluation_set(point_cloud, max_points=4000)

        h, w = frame.depth_raw.shape
        obs_depth_t = torch.from_numpy(point_cloud.clean_depth_map).to(device).view(1, 1, h, w)
        obs_valid_t = torch.from_numpy(point_cloud.valid_mask.astype(np.float32)).to(device).view(
            1, 1, h, w
        )
        dt_px = cv2.distanceTransform((~refined_silhouette).astype(np.uint8), cv2.DIST_L2, 5)
        dt_norm = np.clip(dt_px / 50.0, 0.0, 1.0).astype(np.float32)
        dt_t = torch.from_numpy(dt_norm).to(device).view(1, 1, h, w)

        v_base_np = base_mesh.vertices.astype(np.float32)
        v_base_t = torch.from_numpy(v_base_np).to(device)
        laplacian_t, edges_np, base_edge_len_t = build_graph_laplacian(
            v_base_np.shape[0], base_mesh.faces, v_base_np, device
        )
        e0_t = torch.tensor(edges_np[:, 0], dtype=torch.long, device=device)
        e1_t = torch.tensor(edges_np[:, 1], dtype=torch.long, device=device)

        vis_np, _, _ = compute_visible_vertex_mask(
            v_base_np,
            base_mesh.faces,
            frame.intrinsics,
            occlusion_tolerance_m=self._opt_cfg.occlusion_tolerance_m,
        )
        vis_mask_t = torch.from_numpy(vis_np).to(device)
        face_mask_np = identify_face_protection_mask(base_mesh, radius_m=0.13)
        face_mask_t = torch.from_numpy(face_mask_np).to(device)
        hidden_mask_t = ~vis_mask_t

        # Subsample clean point cloud for Stage B nearest-neighbor pull (exclude floor points)
        pc_pts = point_cloud.points
        if "left_ankle" in SMPLX_JOINT_NAME_TO_INDEX and "right_ankle" in SMPLX_JOINT_NAME_TO_INDEX:
            ankle_y = max(
                float(base_mesh.joints[SMPLX_JOINT_NAME_TO_INDEX["left_ankle"], 1]),
                float(base_mesh.joints[SMPLX_JOINT_NAME_TO_INDEX["right_ankle"], 1]),
            )
            max_body_y = ankle_y + 0.06
        else:
            max_body_y = float(np.max(v_base_np[:, 1]))
        pc_pts = pc_pts[pc_pts[:, 1] <= max_body_y]
        pc_step = max(1, pc_pts.shape[0] // 2500)
        pc_sub_np = pc_pts[::pc_step].astype(np.float32)
        pc_sub_t = torch.from_numpy(pc_sub_np).to(device)

        disp = torch.zeros_like(v_base_t, requires_grad=True)
        w_cfg = self._cfg.weights
        loss_history: list[dict[str, Any]] = []

        stages = [
            ("stage_a_broad", self._cfg.stage_a_iterations, self._cfg.stage_a_lr, False, 1.0),
            ("stage_b_local", self._cfg.stage_b_iterations, self._cfg.stage_b_lr, True, 0.7),
            ("stage_c_polish", self._cfg.stage_c_iterations, self._cfg.stage_c_lr, False, 1.5),
        ]

        global_step = 0
        nn_vert_idx_t: torch.Tensor | None = None
        nn_pc_idx_t: torch.Tensor | None = None
        nn_weights_t: torch.Tensor | None = None

        for stage_name, num_iters, lr, use_pc_pull, reg_scale in stages:
            optimizer = torch.optim.Adam([disp], lr=lr)
            for step in range(num_iters):
                if use_pc_pull and step % self._cfg.corr_refresh_steps == 0:
                    with torch.no_grad():
                        cur_v = (v_base_t + disp).detach().cpu().numpy()
                        vis_indices = np.nonzero(vis_np & (~face_mask_np))[0]
                        if vis_indices.size > 0 and pc_sub_np.shape[0] > 0:
                            tree = cKDTree(cur_v[vis_indices])
                            dists, nn_local = tree.query(pc_sub_np, k=1)
                            ok = dists <= self._cfg.max_point_corr_m
                            if np.any(ok):
                                nn_vert_idx_t = torch.tensor(
                                    vis_indices[nn_local[ok]], dtype=torch.long, device=device
                                )
                                nn_pc_idx_t = torch.tensor(
                                    np.nonzero(ok)[0], dtype=torch.long, device=device
                                )
                                conf = np.exp(-(dists[ok] ** 2) / (2.0 * (0.08**2))).astype(
                                    np.float32
                                )
                                nn_weights_t = torch.tensor(
                                    conf, dtype=torch.float32, device=device
                                ).unsqueeze(-1)
                            else:
                                nn_vert_idx_t = None

                optimizer.zero_grad()
                v_def = v_base_t + disp

                l_depth, d_stats = compute_depth_loss_and_stats(
                    v_def,
                    vis_mask_t,
                    obs_depth_t,
                    obs_valid_t,
                    frame.intrinsics,
                    max_correspondence_m=self._cfg.max_point_corr_m,
                    huber_beta_m=0.03,
                )
                l_sil = compute_silhouette_loss(v_def, dt_t, frame.intrinsics)

                if use_pc_pull and nn_vert_idx_t is not None and nn_pc_idx_t is not None and nn_weights_t is not None:
                    diff_pc = v_def[nn_vert_idx_t] - pc_sub_t[nn_pc_idx_t]
                    l_pc = torch.mean(
                        nn_weights_t * F.smooth_l1_loss(diff_pc, torch.zeros_like(diff_pc), reduction="none", beta=0.03)
                    )
                else:
                    l_pc = torch.tensor(0.0, dtype=torch.float32, device=device)

                lap_d = torch.sparse.mm(laplacian_t, disp)
                l_lap = torch.mean(lap_d**2)

                edge_vecs = v_def[e0_t] - v_def[e1_t]
                edge_lens = torch.sqrt(torch.sum(edge_vecs**2, dim=1) + 1e-10)
                l_edge = torch.mean((edge_lens - base_edge_len_t) ** 2)

                l_disp = torch.mean(disp**2)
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

                total_loss = (
                    w_cfg.depth * l_depth
                    + w_cfg.point_cloud * l_pc
                    + w_cfg.silhouette * l_sil
                    + (w_cfg.laplacian * reg_scale) * l_lap
                    + (w_cfg.edge_length * reg_scale) * l_edge
                    + w_cfg.displacement * l_disp
                    + self._cfg.face_anchor_weight * l_face
                    + self._cfg.hidden_anchor_weight * l_hidden
                )

                if not torch.isfinite(total_loss):
                    logger.warning("Non-finite loss at %s step %d; stopping.", stage_name, step)
                    break

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([disp], max_norm=1.0)
                optimizer.step()

                with torch.no_grad():
                    norms = torch.norm(disp, dim=1, keepdim=True)
                    scale = torch.clamp(self._cfg.max_displacement_m / torch.clamp(norms, min=1e-8), max=1.0)
                    disp.mul_(scale)

                loss_history.append(
                    {
                        "global_step": global_step,
                        "stage": stage_name,
                        "total_loss": round(float(total_loss.item()), 6),
                        "depth": round(float(l_depth.item()), 6),
                        "point_cloud": round(float(l_pc.item()), 6),
                        "silhouette": round(float(l_sil.item()), 6),
                        "laplacian": round(float(l_lap.item()), 7),
                        "edge_length": round(float(l_edge.item()), 7),
                        "depth_mae_m": d_stats["mae_m"],
                    }
                )
                global_step += 1

        with torch.no_grad():
            disp_np = disp.detach().cpu().numpy().astype(np.float32)
            v_def_np = (v_base_np + disp_np).astype(np.float32)
            lap_energy = float(torch.mean(torch.sparse.mm(laplacian_t, disp) ** 2).item())

        deformed_mesh = MeshData(
            vertices=v_def_np,
            faces=base_mesh.faces.copy(),
            joints=base_mesh.joints.copy(),
            joint_names=base_mesh.joint_names,
        )
        validate_mesh_data(deformed_mesh)

        # Evaluate Phase 6.2 (if provided), Phase 6.3A (base_mesh), and Phase 6.3B (deformed_mesh)
        eval_models: dict[str, MeshData] = {}
        if phase62_mesh is not None:
            eval_models["phase6_2_face_refined"] = phase62_mesh
        eval_models["phase6_3a_shape"] = base_mesh
        eval_models["phase6_3b_deformed"] = deformed_mesh

        fixed_eval = evaluate_models_on_fixed_set(
            models=eval_models,
            fixed_eval_set=fixed_eval_set,
            eval_silhouette=refined_silhouette,
            raw_mask=human_mask,
            landmarks_2d=pose_landmarks_2d,
            intrinsics=frame.intrinsics,
        )

        # Regional depth errors
        regions = partition_body_regions(base_mesh)
        regional_before = _compute_regional_depth_mae(
            v_base_np, vis_np, regions, point_cloud.clean_depth_map, point_cloud.valid_mask, frame.intrinsics
        )
        regional_after = _compute_regional_depth_mae(
            v_def_np, vis_np, regions, point_cloud.clean_depth_map, point_cloud.valid_mask, frame.intrinsics
        )

        # Depth & residual maps for deformed mesh
        pred_depth, _ = rasterize_mesh_depth_and_silhouette(
            v_def_np, deformed_mesh.faces, frame.intrinsics
        )
        residual_map = np.zeros_like(pred_depth, dtype=np.float32)
        both = point_cloud.valid_mask & (pred_depth > 0.0)
        residual_map[both] = pred_depth[both] - point_cloud.clean_depth_map[both]

        mesh_quality = compute_mesh_quality_metrics(
            v_base_np,
            v_def_np,
            base_mesh.faces,
            edges_np,
            base_edge_len_t.cpu().numpy(),
            disp_np,
            lap_energy,
        )

        face_eval = (
            evaluate_face_reprojection(deformed_mesh.joints, face_result, frame.intrinsics)
            if face_result is not None and face_result.detected
            else None
        )
        body_eval = project_joints_to_image(
            deformed_mesh.joints, pose_landmarks_2d, frame.intrinsics
        )

        runtime_sec = round(time.perf_counter() - t0, 3)
        metrics = {
            "runtime_sec": runtime_sec,
            "total_steps_executed": len(loss_history),
            "visible_vertices": int(np.count_nonzero(vis_np)),
            "hidden_vertices": int(v_base_np.shape[0] - np.count_nonzero(vis_np)),
            "face_protected_vertices": int(np.count_nonzero(face_mask_np)),
            "silhouette_stats": sil_stats,
            "fixed_evaluation": fixed_eval,
            "regional_depth_mae_m": {
                "before_6_3a": regional_before,
                "after_6_3b": regional_after,
            },
            "mesh_quality": mesh_quality,
            "body_2d_error_px": body_eval["mean_error_px"],
            "facial_2d_error_px": face_eval["mean_error_px"] if face_eval else None,
        }

        logger.info(
            "Phase 6.3 Part B finished in %.2fs | mean_disp=%.4fm | max_disp=%.4fm | degen_tris=%d",
            runtime_sec,
            mesh_quality["mean_displacement_m"],
            mesh_quality["max_displacement_m"],
            mesh_quality["degenerate_triangles"],
        )

        return SurfaceDeformationResult(
            base_mesh=base_mesh,
            deformed_mesh=deformed_mesh,
            displacement_field=disp_np,
            point_cloud=point_cloud,
            refined_silhouette=refined_silhouette,
            visible_vertex_mask=vis_np,
            face_protection_mask=face_mask_np,
            predicted_depth_map=pred_depth,
            depth_residual_map=residual_map,
            metrics=metrics,
            loss_history=loss_history,
        )
