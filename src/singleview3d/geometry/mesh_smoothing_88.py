"""Phase 8.8: Confidence-aware mesh smoothing evaluation & feature-preserving selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from singleview3d.camera import CameraIntrinsics
from singleview3d.geometry.mesh_quality_88 import evaluate_mesh_quality_88
from singleview3d.optimization.surface_deformation import identify_face_protection_mask
from singleview3d.optimization.visibility import compute_vertex_normals
from singleview3d.reconstruction import MeshData, validate_mesh_data


@dataclass(frozen=True)
class SmoothingCandidateResult:
    """Evaluated smoothing candidate mesh and quality metrics."""

    method: str
    mesh: MeshData
    metrics: dict[str, Any]


def build_confidence_smoothing_weights(
    shape_base_mesh: MeshData,
    surface_confidence: np.ndarray,
    regions_13: dict[str, np.ndarray],
) -> np.ndarray:
    """Compute per-vertex smoothing strengths respecting confidence, face, and hand details."""
    n_verts = shape_base_mesh.vertices.shape[0]
    w = np.zeros(n_verts, dtype=np.float32)
    # 2=high_conf_observed (light smoothing), 1=low_conf_partial (moderate), 0=prior_inferred (moderate-strong)
    w[surface_confidence == 2] = 0.28
    w[surface_confidence == 1] = 0.65
    w[surface_confidence == 0] = 0.55

    # Protect facial details and finger geometry
    face_mask = identify_face_protection_mask(shape_base_mesh, radius_m=0.13)
    w[face_mask] = np.minimum(w[face_mask], 0.08)
    if "hands" in regions_13:
        w[regions_13["hands"]] = np.minimum(w[regions_13["hands"]], 0.12)
    return w


def _unique_edges(faces: np.ndarray) -> np.ndarray:
    return np.unique(
        np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1),
        axis=0,
    )


def _laplacian_step(
    verts: np.ndarray,
    edges: np.ndarray,
    step_scale: float | np.ndarray,
    normal_sigma: float | None = None,
    faces: np.ndarray | None = None,
) -> np.ndarray:
    n_verts = verts.shape[0]
    nbr_sum = np.zeros_like(verts, dtype=np.float32)
    w_sum = np.zeros(n_verts, dtype=np.float32)

    if normal_sigma is not None and faces is not None:
        v_norm = compute_vertex_normals(verts, faces)
        dots = np.clip(np.sum(v_norm[edges[:, 0]] * v_norm[edges[:, 1]], axis=1), -1.0, 1.0)
        ew = np.exp(-(1.0 - dots) / max(normal_sigma, 1e-3)).astype(np.float32)
    else:
        ew = np.ones(edges.shape[0], dtype=np.float32)

    np.add.at(nbr_sum, edges[:, 0], verts[edges[:, 1]] * ew[:, None])
    np.add.at(nbr_sum, edges[:, 1], verts[edges[:, 0]] * ew[:, None])
    np.add.at(w_sum, edges[:, 0], ew)
    np.add.at(w_sum, edges[:, 1], ew)

    avg = nbr_sum / np.maximum(w_sum[:, None], 1e-8)
    diff = avg - verts
    scale = step_scale[:, None] if isinstance(step_scale, np.ndarray) else step_scale
    return (verts + scale * diff).astype(np.float32)


def smooth_taubin(
    verts: np.ndarray, faces: np.ndarray, weights: np.ndarray, iterations: int = 8, lam: float = 0.45, mu: float = -0.47
) -> np.ndarray:
    edges = _unique_edges(faces)
    v = verts.astype(np.float32).copy()
    for _ in range(iterations):
        v = _laplacian_step(v, edges, lam * weights)
        v = _laplacian_step(v, edges, mu * weights)
    return v


def smooth_hc_laplacian(
    verts: np.ndarray, faces: np.ndarray, weights: np.ndarray, iterations: int = 6, alpha: float = 0.15, beta: float = 0.55
) -> np.ndarray:
    edges = _unique_edges(faces)
    orig = verts.astype(np.float32)
    p = orig.copy()
    for _ in range(iterations):
        q = p.copy()
        p = _laplacian_step(p, edges, weights * 0.65)
        b = p - (alpha * orig + (1.0 - alpha) * q)
        b_avg = _laplacian_step(b, edges, np.ones(verts.shape[0], dtype=np.float32)) - b
        p = p - (beta * b + (1.0 - beta) * (b + b_avg))
    return p.astype(np.float32)


def smooth_confidence_laplacian(
    verts: np.ndarray, faces: np.ndarray, weights: np.ndarray, iterations: int = 5
) -> np.ndarray:
    edges = _unique_edges(faces)
    v = verts.astype(np.float32).copy()
    for _ in range(iterations):
        v = _laplacian_step(v, edges, 0.35 * weights)
    return v


def smooth_normal_aware(
    verts: np.ndarray, faces: np.ndarray, weights: np.ndarray, iterations: int = 6, sigma_n: float = 0.25
) -> np.ndarray:
    edges = _unique_edges(faces)
    v = verts.astype(np.float32).copy()
    for _ in range(iterations):
        v = _laplacian_step(v, edges, 0.45 * weights, normal_sigma=sigma_n, faces=faces)
    return v


def smooth_local_feature_preserving(
    verts: np.ndarray,
    faces: np.ndarray,
    weights: np.ndarray,
    surface_confidence: np.ndarray,
    iterations: int = 8,
) -> np.ndarray:
    """Confidence-weighted Taubin + bilateral normal-aware pass preserving front observed Z."""
    edges = _unique_edges(faces)
    orig = verts.astype(np.float32)
    v = orig.copy()
    high_obs = surface_confidence == 2
    for _ in range(iterations):
        v = _laplacian_step(v, edges, 0.42 * weights, normal_sigma=0.30, faces=faces)
        v = _laplacian_step(v, edges, -0.44 * weights, normal_sigma=0.30, faces=faces)
        # Keep high-confidence observed vertices close to measured front Z
        v[high_obs, 2] = 0.70 * orig[high_obs, 2] + 0.30 * v[high_obs, 2]
    return v


def compare_smoothing_methods_88(
    orig_mesh: MeshData,
    shape_base_mesh: MeshData,
    surface_confidence: np.ndarray,
    regions_13: dict[str, np.ndarray],
    clean_silhouette: np.ndarray,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[SmoothingCandidateResult, list[SmoothingCandidateResult]]:
    """Evaluate all 5 smoothing methods and select the best quality/fidelity trade-off."""
    w = build_confidence_smoothing_weights(shape_base_mesh, surface_confidence, regions_13)
    candidates_verts = {
        "taubin": smooth_taubin(orig_mesh.vertices, orig_mesh.faces, w),
        "hc_laplacian": smooth_hc_laplacian(orig_mesh.vertices, orig_mesh.faces, w),
        "confidence_weighted_laplacian": smooth_confidence_laplacian(orig_mesh.vertices, orig_mesh.faces, w),
        "normal_aware": smooth_normal_aware(orig_mesh.vertices, orig_mesh.faces, w),
        "local_feature_preserving": smooth_local_feature_preserving(orig_mesh.vertices, orig_mesh.faces, w, surface_confidence),
    }

    results: list[SmoothingCandidateResult] = []
    for name, v_sm in candidates_verts.items():
        msh = MeshData(
            vertices=v_sm,
            faces=orig_mesh.faces.copy(),
            joints=orig_mesh.joints.copy(),
            joint_names=orig_mesh.joint_names,
        )
        validate_mesh_data(msh)
        qm = evaluate_mesh_quality_88(
            msh, orig_mesh, shape_base_mesh, clean_silhouette, clean_depth_map, valid_depth_mask, intrinsics
        )
        results.append(SmoothingCandidateResult(method=name, mesh=msh, metrics=qm))

    orig_q = evaluate_mesh_quality_88(
        orig_mesh, orig_mesh, shape_base_mesh, clean_silhouette, clean_depth_map, valid_depth_mask, intrinsics
    )
    orig_mae = orig_q["depth_mae_m"] or 0.01

    def _score(cand: SmoothingCandidateResult) -> float:
        m = cand.metrics
        if m["degenerate_triangles"] > 0 or abs(m["volume_change_pct"]) > 1.5:
            return -1e6
        mae = m["depth_mae_m"] if m["depth_mae_m"] is not None else orig_mae
        mae_pen = max(0.0, (mae - orig_mae) * 1000.0) * 4.0
        # Reward normal consistency & smoothness reduction, penalize shrinkage/depth loss
        return (
            100.0 * (m["normal_consistency"] - orig_q["normal_consistency"])
            + 5.0 * (orig_q["surface_smoothness_lap_mm"] - m["surface_smoothness_lap_mm"])
            - mae_pen
            - 0.5 * abs(m["volume_change_pct"])
        )

    best = max(results, key=_score)
    return best, results
