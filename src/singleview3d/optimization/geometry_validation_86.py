"""Phase 8.6: Regional 3D geometry validation, surface confidence classification, and selective refinement."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.boundary_refinement_84b import (
    BoundarySupervision,
    build_boundary_confidence_map,
)
from singleview3d.optimization.boundary_refinement_84c import (
    EIGHT_REGIONS_MAP,
    assess_mesh_resolution,
    build_hand_joint_vertex_associations,
    subdivide_coarse_regions,
)
from singleview3d.optimization.boundary_refinement_85 import (
    AnatomicalTorsoMasks,
    build_anatomical_torso_and_limb_masks,
)
from singleview3d.optimization.depth_alignment import (
    HumanPointCloud,
    build_clean_human_point_cloud,
)
from singleview3d.optimization.loss_functions import compute_depth_loss_and_stats
from singleview3d.optimization.mesh_quality_refinement import (
    _build_face_adjacency,
    audit_mesh_geometry,
)
from singleview3d.optimization.region_aware_refinement import partition_13_anatomical_regions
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
    get_hand_to_smplx_joint_map,
)
from singleview3d.reconstruction import (
    SMPLX_JOINT_NAME_TO_INDEX,
    MeshData,
    validate_mesh_data,
)
from singleview3d.utils.config import OptimizationConfig
from singleview3d.utils.logger import get_logger
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer

logger = get_logger("optimization.geometry_validation_86")


@dataclass(frozen=True)
class GeometryValidation86Result:
    """Complete output of Phase 8.6 regional 3D geometry audit & selective refinement."""

    shape_base_mesh: MeshData
    mesh_85: MeshData
    refined_mesh: MeshData
    subdivided_mesh: MeshData
    point_cloud: HumanPointCloud
    supervision: BoundarySupervision
    torso_masks: AnatomicalTorsoMasks
    hand_detection: HandDetectionResult
    surface_confidence: np.ndarray  # 0=prior_inferred, 1=low_conf_partial, 2=high_conf_observed
    vertex_curvature: np.ndarray
    edge_lengths_m: np.ndarray
    edges_np: np.ndarray
    regions_13: dict[str, np.ndarray]
    metrics: dict[str, Any]


def classify_surface_observation_confidence(
    mesh: MeshData,
    supervision: BoundarySupervision,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    occlusion_tolerance_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify vertices into 0=prior_inferred, 1=low_conf_partial, 2=high_conf_observed."""
    vis_np, _, _ = compute_visible_vertex_mask(
        mesh.vertices, mesh.faces, intrinsics, occlusion_tolerance_m
    )
    normals = compute_vertex_normals(mesh.vertices, mesh.faces)
    v_norm = np.maximum(np.linalg.norm(mesh.vertices, axis=1, keepdims=True), 1e-8)
    cos_inc = np.sum(normals * (-mesh.vertices / v_norm), axis=1)

    h, w = clean_depth_map.shape
    zs = np.maximum(mesh.vertices[:, 2], 0.2)
    u = np.clip(np.rint(intrinsics.fx * (mesh.vertices[:, 0] / zs) + intrinsics.cx).astype(int), 0, w - 1)
    v = np.clip(np.rint(intrinsics.fy * (mesh.vertices[:, 1] / zs) + intrinsics.cy).astype(int), 0, h - 1)

    has_d = valid_depth_mask[v, u] & (clean_depth_map[v, u] > 0.1)
    in_sil = supervision.clean_silhouette[v, u]
    d_err = np.abs(mesh.vertices[:, 2] - clean_depth_map[v, u])

    conf_cls = np.zeros(mesh.vertices.shape[0], dtype=np.int32)
    partial = vis_np & (cos_inc > 0.05)
    high = partial & (cos_inc > 0.35) & has_d & in_sil & (d_err <= 0.03)
    conf_cls[partial] = 1
    conf_cls[high] = 2
    return conf_cls, cos_inc


def compute_vertex_discrete_curvature(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Compute discrete mean-curvature proxy ||v - avg(neighbors)|| per vertex (in m)."""
    n_verts = vertices.shape[0]
    e01, e12, e20 = faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]
    edges = np.unique(np.sort(np.vstack((e01, e12, e20)), axis=1), axis=0)
    nbr_sum = np.zeros_like(vertices, dtype=np.float32)
    deg = np.zeros(n_verts, dtype=np.float32)
    np.add.at(nbr_sum, edges[:, 0], vertices[edges[:, 1]])
    np.add.at(nbr_sum, edges[:, 1], vertices[edges[:, 0]])
    np.add.at(deg, edges[:, 0], 1.0)
    np.add.at(deg, edges[:, 1], 1.0)
    nbr_avg = nbr_sum / np.maximum(deg[:, None], 1.0)
    return np.linalg.norm(vertices - nbr_avg, axis=1).astype(np.float32)


def audit_regional_3d_geometry(
    mesh: MeshData,
    ref_mesh: MeshData,
    regions_13: dict[str, np.ndarray],
    surface_conf: np.ndarray,
    curvature: np.ndarray,
    edges_np: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive per-region 3D geometry, resolution, and observation stats."""
    e_lens_mm = np.linalg.norm(mesh.vertices[edges_np[:, 0]] - mesh.vertices[edges_np[:, 1]], axis=1) * 1000.0
    v0, v1, v2 = mesh.vertices[mesh.faces[:, 0]], mesh.vertices[mesh.faces[:, 1]], mesh.vertices[mesh.faces[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    # Aspect ratio per face
    l0 = np.linalg.norm(v1 - v0, axis=1)
    l1 = np.linalg.norm(v2 - v1, axis=1)
    l2 = np.linalg.norm(v0 - v2, axis=1)
    s = 0.5 * (l0 + l1 + l2)
    inradius = np.maximum(tri_areas / np.maximum(s, 1e-10), 1e-10)
    aspect = np.maximum(np.maximum(l0, l1), l2) / (2.0 * np.sqrt(3.0) * inradius)

    fa, fb = _build_face_adjacency(mesh.faces)
    fn = np.cross(v1 - v0, v2 - v0)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-10)
    disp_mm = np.linalg.norm(mesh.vertices - ref_mesh.vertices, axis=1) * 1000.0

    out: dict[str, Any] = {}
    for g_name, sub_keys in EIGHT_REGIONS_MAP.items():
        vm = np.logical_or.reduce([regions_13[sk] for sk in sub_keys])
        fm = np.all(vm[mesh.faces], axis=1)
        em = vm[edges_np[:, 0]] & vm[edges_np[:, 1]]
        el = e_lens_mm[em]
        area_m2 = float(np.sum(tri_areas[fm])) if np.any(fm) else 1e-6
        adj_m = fm[fa] & fm[fb] if fa.size else np.zeros((0,), dtype=bool)
        norm_cons = round(float(np.mean(np.sum(fn[fa[adj_m]] * fn[fb[adj_m]], axis=1))), 4) if np.any(adj_m) else 1.0
        n_v = int(np.count_nonzero(vm))
        out[g_name] = {
            "vertices": n_v,
            "faces": int(np.count_nonzero(fm)),
            "mean_edge_mm": round(float(np.mean(el)), 2) if el.size else 0.0,
            "median_edge_mm": round(float(np.median(el)), 2) if el.size else 0.0,
            "min_edge_mm": round(float(np.min(el)), 2) if el.size else 0.0,
            "max_edge_mm": round(float(np.max(el)), 2) if el.size else 0.0,
            "median_aspect_ratio": round(float(np.median(aspect[fm])), 3) if np.any(fm) else 1.0,
            "normal_consistency": norm_cons,
            "mean_curvature_mm": round(float(np.mean(curvature[vm]) * 1000.0), 3),
            "mean_disp_vs_85_mm": round(float(np.mean(disp_mm[vm])), 3),
            "surface_density_verts_per_m2": round(float(n_v / max(area_m2, 1e-5)), 1),
            "high_conf_observed_pct": round(float(np.mean(surface_conf[vm] == 2) * 100.0), 1),
            "partial_observed_pct": round(float(np.mean(surface_conf[vm] == 1) * 100.0), 1),
            "prior_inferred_pct": round(float(np.mean(surface_conf[vm] == 0) * 100.0), 1),
            "valid_depth_support_pct": round(float(np.mean(surface_conf[vm] >= 1) * 100.0), 1),
        }
    return out


def audit_hands_and_fingers_86(
    mesh: MeshData,
    shape_base_mesh: MeshData,
    regions_13: dict[str, np.ndarray],
    hand_detection: HandDetectionResult,
    intrinsics: CameraIntrinsics,
) -> dict[str, Any]:
    """Independent left/right hand & per-finger geometry audit."""
    out: dict[str, Any] = {}
    for side, h_res in (("left", hand_detection.left), ("right", hand_detection.right)):
        if h_res is None:
            continue
        jmap = get_hand_to_smplx_joint_map(side)
        assoc = build_hand_joint_vertex_associations(
            shape_base_mesh, regions_13,
            HandDetectionResult(left=h_res if side == "left" else None, right=h_res if side == "right" else None, inference_time_ms=0.0),
            k_nearest=6,
        )
        # Reconstructed joint proxy positions from vertex neighborhoods
        lm_pos_3d: dict[int, np.ndarray] = {}
        e2d, e3d = [], []
        for item in assoc:
            pos = np.sum(item["weights"][:, None] * mesh.vertices[item["v_ids"]], axis=0)
            lm_pos_3d[item["lm_index"]] = pos
            zs = max(float(pos[2]), 0.2)
            u_p = intrinsics.fx * (pos[0] / zs) + intrinsics.cx
            v_p = intrinsics.fy * (pos[1] / zs) + intrinsics.cy
            e2d.append(float(np.hypot(u_p - item["u_px"], v_p - item["v_px"])))
            if item["xyz_cam"] is not None:
                e3d.append(float(np.linalg.norm(pos - np.asarray(item["xyz_cam"]))))

        # Finger lengths & pairwise fingertip separation
        finger_stats: dict[str, Any] = {}
        tips_3d: dict[str, np.ndarray] = {}
        for f_name, chain in FINGER_CHAINS.items():
            seg_len = 0.0
            ok = all(k in lm_pos_3d for k in chain)
            if ok:
                for a, b in zip(chain[:-1], chain[1:]):
                    seg_len += float(np.linalg.norm(lm_pos_3d[b] - lm_pos_3d[a]))
                tips_3d[f_name] = lm_pos_3d[chain[-1]]
            finger_stats[f_name] = {
                "mesh_length_mm": round(seg_len * 1000.0, 2) if ok else None,
                "obs_length_mm": round(h_res.finger_lengths_m[f_name] * 1000.0, 2) if f_name in h_res.finger_lengths_m else None,
            }

        # Palm width (index MCP=5 to pinky MCP=17)
        palm_w = (
            round(float(np.linalg.norm(lm_pos_3d[5] - lm_pos_3d[17]) * 1000.0), 2)
            if (5 in lm_pos_3d and 17 in lm_pos_3d) else None
        )
        # Adjacent fingertip separation check (< 10 mm flags potential finger crowding/intersection)
        tip_names = ["thumb", "index", "middle", "ring", "pinky"]
        min_tip_sep_mm = None
        if len(tips_3d) >= 2:
            seps = [
                float(np.linalg.norm(tips_3d[a] - tips_3d[b]) * 1000.0)
                for i, a in enumerate(tip_names) for b in tip_names[i + 1:]
                if a in tips_3d and b in tips_3d
            ]
            if seps:
                min_tip_sep_mm = round(min(seps), 2)

        out[side] = {
            "detected": h_res.detected,
            "score": h_res.score,
            "valid_depth_count": h_res.valid_depth_count,
            "valid_depth_pct": round(100.0 * h_res.valid_depth_count / max(len(h_res.landmarks), 1), 1),
            "reproj_2d_mean_px": round(float(np.mean(e2d)), 2) if e2d else None,
            "err_3d_mean_mm": round(float(np.mean(e3d) * 1000.0), 2) if e3d else None,
            "palm_width_mm": palm_w,
            "min_fingertip_separation_mm": min_tip_sep_mm,
            "hidden_palm_thickness_observable": False,
            "fingers": finger_stats,
        }
    return out


def refine_selective_geometry_86(
    shape_base_mesh: MeshData,
    mesh_85: MeshData,
    frame: RGBDFrame,
    point_cloud: HumanPointCloud,
    supervision: BoundarySupervision,
    surface_conf: np.ndarray,
    regions_13: dict[str, np.ndarray],
    hand_detection: HandDetectionResult,
    opt_config: OptimizationConfig,
    iterations: int = 35,
    lr: float = 0.0012,
) -> MeshData:
    """Apply minimal observation-only selective refinement preserving unmeasured priors."""
    device = torch.device("cpu")
    h, w = frame.depth_raw.shape
    obs_depth_t = torch.from_numpy(point_cloud.clean_depth_map).to(device).view(1, 1, h, w)
    obs_valid_t = torch.from_numpy(point_cloud.valid_mask.astype(np.float32)).to(device).view(1, 1, h, w)

    v_base_np = shape_base_mesh.vertices.astype(np.float32)
    v_base_t = torch.from_numpy(v_base_np).to(device)
    laplacian_t, edges_np, base_edge_len_t = build_graph_laplacian(
        v_base_np.shape[0], shape_base_mesh.faces, v_base_np, device
    )
    e0_t = torch.tensor(edges_np[:, 0], dtype=torch.long, device=device)
    e1_t = torch.tensor(edges_np[:, 1], dtype=torch.long, device=device)
    inv_base_len_t = 1.0 / torch.clamp(base_edge_len_t, min=0.002)

    vis_np, _, _ = compute_visible_vertex_mask(
        mesh_85.vertices, mesh_85.faces, frame.intrinsics, opt_config.occlusion_tolerance_m
    )
    vis_mask_t = torch.from_numpy(vis_np).to(device)
    # Lock prior-inferred (0) and protect face Z
    inferred_mask_t = torch.from_numpy(surface_conf == 0).to(device)
    face_mask_t = torch.from_numpy(identify_face_protection_mask(shape_base_mesh, radius_m=0.13)).to(device)

    # Only valid-depth 3D hand associations (no noisy 2D silhouette pull)
    hand_assoc = build_hand_joint_vertex_associations(shape_base_mesh, regions_13, hand_detection, k_nearest=6)
    hand_assoc_3d = [a for a in hand_assoc if a["xyz_cam"] is not None]

    disp_85_np = (mesh_85.vertices - v_base_np).astype(np.float32)
    disp_85_t = torch.from_numpy(disp_85_np).to(device)
    disp = torch.tensor(disp_85_np, dtype=torch.float32, device=device, requires_grad=True)

    # Strong anchor on chest_torso & low-confidence vertices so unmeasured regions stay unchanged
    anc_w = np.where(surface_conf == 2, 1.5, 12.0).astype(np.float32)
    anc_w[regions_13["chest_torso"]] = 25.0
    anc_w_t = torch.from_numpy(anc_w).to(device).unsqueeze(-1)

    optimizer = torch.optim.Adam([disp], lr=lr)
    for _ in range(iterations):
        optimizer.zero_grad()
        v_def = v_base_t + disp
        delta_86 = disp - disp_85_t

        l_depth, _ = compute_depth_loss_and_stats(
            v_def, vis_mask_t, obs_depth_t, obs_valid_t, frame.intrinsics,
            max_correspondence_m=0.10, huber_beta_m=0.015,
        )
        # 3D-only hand alignment on valid depth landmarks
        l_hand_3d = torch.tensor(0.0, device=device)
        if hand_assoc_3d:
            terms = []
            for item in hand_assoc_3d:
                v_ids = torch.tensor(item["v_ids"], dtype=torch.long, device=device)
                wt = torch.tensor(item["weights"], dtype=torch.float32, device=device).unsqueeze(-1)
                pos = torch.sum(wt * v_def[v_ids], dim=0)
                tgt = torch.tensor(item["xyz_cam"], dtype=torch.float32, device=device)
                d3 = torch.norm(pos - tgt)
                if float(d3.detach().item()) <= 0.06:
                    terms.append(F.smooth_l1_loss(d3, torch.zeros_like(d3), beta=0.010))
            if terms:
                l_hand_3d = torch.mean(torch.stack(terms))

        edge_lens = torch.sqrt(torch.sum((v_def[e0_t] - v_def[e1_t]) ** 2, dim=1) + 1e-10)
        l_edge = torch.mean(((edge_lens - base_edge_len_t) * inv_base_len_t) ** 2)
        l_lap = torch.mean(torch.sparse.mm(laplacian_t, delta_86) ** 2)
        l_anc = torch.mean(anc_w_t * (delta_86**2))
        l_inf = torch.mean(delta_86[inferred_mask_t] ** 2) if torch.any(inferred_mask_t) else torch.tensor(0.0, device=device)
        l_face_z = torch.mean(delta_86[face_mask_t, 2] ** 2) if torch.any(face_mask_t) else torch.tensor(0.0, device=device)

        loss = 24.0 * l_depth + 4.0 * l_hand_3d + 160.0 * l_lap + 3.0 * l_edge + 1.0 * l_anc + 40.0 * l_inf + 10.0 * l_face_z
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_([disp], max_norm=0.5)
        optimizer.step()

        # Cap selective refinement step at <= 15 mm from 8.5
        with torch.no_grad():
            d_now = disp - disp_85_t
            dn = torch.norm(d_now, dim=1, keepdim=True)
            disp.copy_(disp_85_t + d_now * torch.clamp(0.015 / torch.clamp(dn, min=1e-8), max=1.0))

    with torch.no_grad():
        v_ref = (v_base_t + disp).detach().cpu().numpy().astype(np.float32)

    refined = MeshData(
        vertices=v_ref,
        faces=mesh_85.faces.copy(),
        joints=mesh_85.joints.copy(),
        joint_names=mesh_85.joint_names,
    )
    validate_mesh_data(refined)
    return refined


def run_geometry_validation_86(
    shape_base_mesh: MeshData,
    mesh_85: MeshData,
    frame: RGBDFrame,
    completed_mask: np.ndarray,
    prob_map: np.ndarray | None,
    pose_landmarks_2d: list[Landmark2D],
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    hand_estimator: HandEstimator | None = None,
    apply_selective_refinement: bool = True,
) -> GeometryValidation86Result:
    """Execute Phase 8.6 regional 3D geometry audit & selective refinement."""
    tracemalloc.start()
    t0 = time.perf_counter()
    validate_mesh_data(shape_base_mesh)
    validate_mesh_data(mesh_85)

    point_cloud = build_clean_human_point_cloud(
        frame=frame,
        human_mask=completed_mask,
        realsense_3d_landmarks=realsense_3d_landmarks,
        config=opt_config,
        initial_mesh=mesh_85,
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
    torso_masks = build_anatomical_torso_and_limb_masks(
        pose_landmarks_2d=pose_landmarks_2d,
        human_mask=supervision.clean_silhouette,
        clean_depth_map=point_cloud.clean_depth_map,
        valid_depth_mask=point_cloud.valid_mask,
        intrinsics=frame.intrinsics,
        shape_base_mesh=shape_base_mesh,
    )
    est = hand_estimator or HandEstimator()
    hand_det = est.estimate_hands(frame, pose_landmarks_2d, point_cloud.clean_depth_map, point_cloud.valid_mask)
    regions_13 = partition_13_anatomical_regions(shape_base_mesh)

    edges_np = np.unique(
        np.sort(np.vstack((mesh_85.faces[:, [0, 1]], mesh_85.faces[:, [1, 2]], mesh_85.faces[:, [2, 0]])), axis=1),
        axis=0,
    )
    surf_conf_85, _ = classify_surface_observation_confidence(
        mesh_85, supervision, point_cloud.clean_depth_map, point_cloud.valid_mask,
        frame.intrinsics, opt_config.occlusion_tolerance_m,
    )
    curv_85 = compute_vertex_discrete_curvature(mesh_85.vertices, mesh_85.faces)
    reg_audit_85 = audit_regional_3d_geometry(mesh_85, mesh_85, regions_13, surf_conf_85, curv_85, edges_np)
    hand_audit_85 = audit_hands_and_fingers_86(mesh_85, shape_base_mesh, regions_13, hand_det, frame.intrinsics)
    res_audit = assess_mesh_resolution(mesh_85, regions_13)

    if apply_selective_refinement:
        refined_86 = refine_selective_geometry_86(
            shape_base_mesh, mesh_85, frame, point_cloud, supervision,
            surf_conf_85, regions_13, hand_det, opt_config,
        )
    else:
        refined_86 = mesh_85

    coarse_mask = regions_13["abdomen_waist"] | regions_13["hips"] | regions_13["legs_feet"]
    sub_mesh = subdivide_coarse_regions(refined_86, coarse_mask)

    surf_conf_86, _ = classify_surface_observation_confidence(
        refined_86, supervision, point_cloud.clean_depth_map, point_cloud.valid_mask,
        frame.intrinsics, opt_config.occlusion_tolerance_m,
    )
    curv_86 = compute_vertex_discrete_curvature(refined_86.vertices, refined_86.faces)
    reg_audit_86 = audit_regional_3d_geometry(refined_86, mesh_85, regions_13, surf_conf_86, curv_86, edges_np)
    hand_audit_86 = audit_hands_and_fingers_86(refined_86, shape_base_mesh, regions_13, hand_det, frame.intrinsics)

    # Depth MAE comparison 8.5 vs 8.6
    def _depth_mae_rmse(msh: MeshData) -> tuple[float | None, float | None]:
        ze = rasterize_exact_depth_buffer(msh.vertices, msh.faces, frame.intrinsics)
        both = point_cloud.valid_mask & (ze > 0.1) & (point_cloud.clean_depth_map > 0.1)
        if not np.any(both):
            return None, None
        err = np.abs(ze[both] - point_cloud.clean_depth_map[both])
        return round(float(np.mean(err)), 5), round(float(np.sqrt(np.mean(err**2))), 5)

    mae85, rmse85 = _depth_mae_rmse(mesh_85)
    mae86, rmse86 = _depth_mae_rmse(refined_86)

    disp_from_base = (refined_86.vertices - shape_base_mesh.vertices).astype(np.float32)
    lap_t, _, _ = build_graph_laplacian(refined_86.vertices.shape[0], refined_86.faces, shape_base_mesh.vertices, torch.device("cpu"))
    lap_e = float(torch.mean(torch.sparse.mm(lap_t, torch.from_numpy(disp_from_base)) ** 2).item())
    q_86 = audit_mesh_geometry(shape_base_mesh, refined_86, disp_from_base, lap_e)
    e_lens = np.linalg.norm(refined_86.vertices[edges_np[:, 0]] - refined_86.vertices[edges_np[:, 1]], axis=1)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics = {
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_memory_mb": round(peak_mem / (1024.0 * 1024.0), 2),
        "depth_comparison": {"85_mae_m": mae85, "85_rmse_m": rmse85, "86_mae_m": mae86, "86_rmse_m": rmse86},
        "surface_confidence_counts_85": {
            "high_conf_observed": int(np.sum(surf_conf_85 == 2)),
            "low_conf_partial": int(np.sum(surf_conf_85 == 1)),
            "prior_inferred": int(np.sum(surf_conf_85 == 0)),
        },
        "surface_confidence_counts_86": {
            "high_conf_observed": int(np.sum(surf_conf_86 == 2)),
            "low_conf_partial": int(np.sum(surf_conf_86 == 1)),
            "prior_inferred": int(np.sum(surf_conf_86 == 0)),
        },
        "regional_geometry_85": reg_audit_85,
        "regional_geometry_86": reg_audit_86,
        "hands_85": hand_audit_85,
        "hands_86": hand_audit_86,
        "torso_sub_regions": torso_masks.sub_region_stats,
        "mesh_resolution_audit": res_audit,
        "subdivided_topology": {"vertices": int(sub_mesh.vertices.shape[0]), "faces": int(sub_mesh.faces.shape[0])},
        "mesh_quality_86": q_86,
    }
    logger.info(
        "Phase 8.6 finished in %.2fs | depth_mae: %s->%s | high_obs=%d partial=%d inferred=%d",
        metrics["runtime_sec"], mae85, mae86,
        metrics["surface_confidence_counts_86"]["high_conf_observed"],
        metrics["surface_confidence_counts_86"]["low_conf_partial"],
        metrics["surface_confidence_counts_86"]["prior_inferred"],
    )
    return GeometryValidation86Result(
        shape_base_mesh=shape_base_mesh,
        mesh_85=mesh_85,
        refined_mesh=refined_86,
        subdivided_mesh=sub_mesh,
        point_cloud=point_cloud,
        supervision=supervision,
        torso_masks=torso_masks,
        hand_detection=hand_det,
        surface_confidence=surf_conf_86,
        vertex_curvature=curv_86,
        edge_lengths_m=e_lens,
        edges_np=edges_np,
        regions_13=regions_13,
        metrics=metrics,
    )
