"""Phase 8.8: Comprehensive quantitative mesh quality evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from singleview3d.camera import CameraIntrinsics
from singleview3d.optimization.loss_functions import compute_silhouette_iou
from singleview3d.optimization.mesh_quality_refinement import _build_face_adjacency
from singleview3d.reconstruction import MeshData
from singleview3d.visualization.point_cloud_builder import rasterize_exact_depth_buffer


def compute_mesh_volume_m3(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute signed closed-mesh volume in cubic meters."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    return abs(signed_vol)


def evaluate_mesh_quality_88(
    mesh: MeshData,
    orig_mesh: MeshData,
    shape_base_mesh: MeshData,
    clean_silhouette: np.ndarray,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    temporal_jitter_mm: float | None = None,
) -> dict[str, Any]:
    """Compute all 10 required Phase 8.8 quantitative quality metrics."""
    z_exact = rasterize_exact_depth_buffer(mesh.vertices, mesh.faces, intrinsics)
    sil = z_exact > 0.1
    iou = compute_silhouette_iou(sil, clean_silhouette)

    both = valid_depth_mask & sil & (clean_depth_map > 0.1)
    if np.any(both):
        d_err = np.abs(z_exact[both] - clean_depth_map[both])
        d_mae = round(float(np.mean(d_err)), 5)
        d_rmse = round(float(np.sqrt(np.mean(d_err**2))), 5)
    else:
        d_mae, d_rmse = None, None

    # Edge distortion vs shape_base_mesh
    edges = np.unique(
        np.sort(np.vstack((mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]])), axis=1),
        axis=0,
    )
    e_base = np.linalg.norm(shape_base_mesh.vertices[edges[:, 0]] - shape_base_mesh.vertices[edges[:, 1]], axis=1)
    e_curr = np.linalg.norm(mesh.vertices[edges[:, 0]] - mesh.vertices[edges[:, 1]], axis=1)
    rel_dist_pct = np.abs(e_curr - e_base) / np.maximum(e_base, 0.002) * 100.0

    # Triangle quality & degenerate count
    v0, v1, v2 = mesh.vertices[mesh.faces[:, 0]], mesh.vertices[mesh.faces[:, 1]], mesh.vertices[mesh.faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(fn, axis=1)
    l0 = np.linalg.norm(v1 - v0, axis=1)
    l1 = np.linalg.norm(v2 - v1, axis=1)
    l2 = np.linalg.norm(v0 - v2, axis=1)
    s = 0.5 * (l0 + l1 + l2)
    inradius = np.maximum(areas / np.maximum(s, 1e-10), 1e-10)
    aspect = np.maximum(np.maximum(l0, l1), l2) / (2.0 * np.sqrt(3.0) * inradius)

    # Normal consistency
    fa, fb = _build_face_adjacency(mesh.faces)
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-10)
    norm_cons = round(float(np.mean(np.sum(fn_u[fa] * fn_u[fb], axis=1))), 5) if fa.size else 1.0

    # Surface smoothness (mean discrete Laplacian displacement energy)
    nbr_sum = np.zeros_like(mesh.vertices, dtype=np.float32)
    deg = np.zeros(mesh.vertices.shape[0], dtype=np.float32)
    np.add.at(nbr_sum, edges[:, 0], mesh.vertices[edges[:, 1]])
    np.add.at(nbr_sum, edges[:, 1], mesh.vertices[edges[:, 0]])
    np.add.at(deg, edges[:, 0], 1.0)
    np.add.at(deg, edges[:, 1], 1.0)
    lap_vec = mesh.vertices - (nbr_sum / np.maximum(deg[:, None], 1.0))
    smoothness_mm = round(float(np.mean(np.linalg.norm(lap_vec, axis=1)) * 1000.0), 4)

    # Landmark / vertex displacement vs orig_mesh
    v_disp_mm = np.linalg.norm(mesh.vertices - orig_mesh.vertices, axis=1) * 1000.0
    j_disp_mm = np.linalg.norm(mesh.joints - orig_mesh.joints, axis=1) * 1000.0 if mesh.joints.size else np.zeros(1)

    vol_orig = compute_mesh_volume_m3(orig_mesh.vertices, orig_mesh.faces)
    vol_curr = compute_mesh_volume_m3(mesh.vertices, mesh.faces)
    vol_chg_pct = round(float((vol_curr - vol_orig) / max(vol_orig, 1e-8) * 100.0), 4)

    return {
        "depth_mae_m": d_mae,
        "depth_rmse_m": d_rmse,
        "silhouette_iou": iou,
        "landmark_disp_mean_mm": round(float(np.mean(j_disp_mm)), 3),
        "landmark_disp_max_mm": round(float(np.max(j_disp_mm)), 3),
        "vertex_disp_vs_86_mean_mm": round(float(np.mean(v_disp_mm)), 3),
        "vertex_disp_vs_86_max_mm": round(float(np.max(v_disp_mm)), 3),
        "edge_distortion_mean_pct": round(float(np.mean(rel_dist_pct)), 3),
        "edge_distortion_max_pct": round(float(np.max(rel_dist_pct)), 3),
        "median_aspect_ratio": round(float(np.median(aspect)), 3),
        "p95_aspect_ratio": round(float(np.percentile(aspect, 95)), 3),
        "degenerate_triangles": int(np.count_nonzero(areas <= 1e-10)),
        "near_degenerate_triangles_1e7": int(np.count_nonzero(areas < 1e-7)),
        "surface_smoothness_lap_mm": smoothness_mm,
        "normal_consistency": norm_cons,
        "volume_m3": round(vol_curr, 5),
        "volume_change_pct": vol_chg_pct,
        "temporal_jitter_mm": temporal_jitter_mm,
    }
