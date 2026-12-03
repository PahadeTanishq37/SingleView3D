"""Phase 8.1: Full-body observed & reconstructed 3D point-cloud generation engine."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import trimesh

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.optimization.depth_alignment import (
    HumanPointCloud,
    build_clean_human_point_cloud,
    save_point_cloud_ply,
)
from singleview3d.optimization.visibility import compute_vertex_normals
from singleview3d.pose import RealSense3DLandmark
from singleview3d.reconstruction.mesh_data import (
    GeometryMesh,
    validate_geometry_mesh,
)
from singleview3d.utils.config import OptimizationConfig

SUPPORTED_POINT_COUNTS: tuple[int, ...] = (25_000, 50_000, 100_000, 200_000)
INFERRED_NEUTRAL_RGB: tuple[int, int, int] = (155, 165, 178)


@dataclass(frozen=True)
class ReconstructedPointCloud:
    """Dense surface-sampled point cloud from the personalized SMPL-X mesh."""

    points: np.ndarray
    colors: np.ndarray
    is_observed: np.ndarray
    face_indices: np.ndarray
    normals: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class PointCloudGenerationResult:
    """Separate observed RGB-D cloud and reconstructed full-body cloud."""

    observed: HumanPointCloud
    reconstructed: ReconstructedPointCloud
    floor_rejection_stats: dict[str, Any] | None = None


def rasterize_exact_depth_buffer(
    vertices: np.ndarray,
    faces: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Rasterize a triangle mesh into a Z-buffer using perspective-correct barycentric depth."""
    h, w = intrinsics.height, intrinsics.width
    z_buf = np.full((h, w), np.inf, dtype=np.float32)

    z_verts = vertices[:, 2]
    face_z = z_verts[faces]
    valid = np.all(face_z > 0.1, axis=1)
    if not np.any(valid):
        return np.zeros((h, w), dtype=np.float32)

    faces_v = faces[valid]
    u_all = intrinsics.fx * (vertices[:, 0] / np.maximum(z_verts, 0.1)) + intrinsics.cx
    v_all = intrinsics.fy * (vertices[:, 1] / np.maximum(z_verts, 0.1)) + intrinsics.cy
    inv_z_all = 1.0 / np.maximum(z_verts, 0.1)

    u0, u1, u2 = u_all[faces_v[:, 0]], u_all[faces_v[:, 1]], u_all[faces_v[:, 2]]
    v0, v1, v2 = v_all[faces_v[:, 0]], v_all[faces_v[:, 1]], v_all[faces_v[:, 2]]
    iz0, iz1, iz2 = inv_z_all[faces_v[:, 0]], inv_z_all[faces_v[:, 1]], inv_z_all[faces_v[:, 2]]

    area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    non_zero = np.abs(area2) > 1e-6

    u_min = np.maximum(0, np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int32))
    u_max = np.minimum(w - 1, np.ceil(np.maximum(np.maximum(u0, u1), u2)).astype(np.int32))
    v_min = np.maximum(0, np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int32))
    v_max = np.minimum(h - 1, np.ceil(np.maximum(np.maximum(v0, v1), v2)).astype(np.int32))

    in_view = non_zero & (u_min <= u_max) & (v_min <= v_max)
    for idx in np.nonzero(in_view)[0]:
        xa, xb = int(u_min[idx]), int(u_max[idx])
        ya, yb = int(v_min[idx]), int(v_max[idx])
        px = np.arange(xa, xb + 1, dtype=np.float32)[None, :]
        py = np.arange(ya, yb + 1, dtype=np.float32)[:, None]

        inv_a = np.float32(1.0 / area2[idx])
        w0 = ((u1[idx] - px) * (v2[idx] - py) - (v1[idx] - py) * (u2[idx] - px)) * inv_a
        w1 = ((u2[idx] - px) * (v0[idx] - py) - (v2[idx] - py) * (u0[idx] - px)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        iz = w0 * iz0[idx] + w1 * iz1[idx] + w2 * iz2[idx]
        z_tri = np.where(inside & (iz > 1e-4), 1.0 / np.maximum(iz, 1e-4), np.inf)
        sub = z_buf[ya : yb + 1, xa : xb + 1]
        np.minimum(sub, z_tri, out=sub)

    return np.where(np.isfinite(z_buf), z_buf, np.float32(0.0))


def sample_surface_points(
    mesh: GeometryMesh,
    num_points: int = 100_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sample points uniformly by triangle area with interpolated normals."""
    validate_geometry_mesh(mesh)
    if num_points <= 0:
        raise ValueError(f"num_points must be positive, got {num_points}")

    verts = mesh.vertices.astype(np.float32, copy=False)
    faces = mesh.faces
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(np.sum(areas))
    if total_area <= 0.0:
        raise ValueError("Mesh has zero total surface area.")
    probs = (areas / total_area).astype(np.float64)
    probs /= np.sum(probs)

    rng = np.random.default_rng(seed)
    face_indices = rng.choice(faces.shape[0], size=num_points, replace=True, p=probs).astype(np.int64)

    r1 = np.sqrt(rng.random(num_points, dtype=np.float32))
    r2 = rng.random(num_points, dtype=np.float32)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2

    sel_f = faces[face_indices]
    points = (
        b0[:, None] * verts[sel_f[:, 0]]
        + b1[:, None] * verts[sel_f[:, 1]]
        + b2[:, None] * verts[sel_f[:, 2]]
    ).astype(np.float32)

    v_normals = compute_vertex_normals(verts, faces)
    normals = (
        b0[:, None] * v_normals[sel_f[:, 0]]
        + b1[:, None] * v_normals[sel_f[:, 1]]
        + b2[:, None] * v_normals[sel_f[:, 2]]
    )
    n_len = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    normals = (normals / n_len).astype(np.float32)
    return points, normals, face_indices


def _sample_bilinear_rgb(
    color_rgb: np.ndarray,
    u_px: np.ndarray,
    v_px: np.ndarray,
) -> np.ndarray:
    """Vectorized bilinear RGB sampling at floating-point pixel coordinates."""
    h, w, _ = color_rgb.shape
    u0 = np.clip(np.floor(u_px).astype(np.int32), 0, w - 1)
    v0 = np.clip(np.floor(v_px).astype(np.int32), 0, h - 1)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    du = (u_px - u0)[:, None].astype(np.float32)
    dv = (v_px - v0)[:, None].astype(np.float32)

    c00 = color_rgb[v0, u0].astype(np.float32)
    c10 = color_rgb[v0, u1].astype(np.float32)
    c01 = color_rgb[v1, u0].astype(np.float32)
    c11 = color_rgb[v1, u1].astype(np.float32)

    interp = (
        (1.0 - du) * (1.0 - dv) * c00
        + du * (1.0 - dv) * c10
        + (1.0 - du) * dv * c01
        + du * dv * c11
    )
    return np.clip(np.rint(interp), 0, 255).astype(np.uint8)


def classify_and_color_reconstructed_points(
    points: np.ndarray,
    normals: np.ndarray,
    mesh: GeometryMesh,
    frame: RGBDFrame,
    human_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    depth_tolerance_m: float = 0.04,
    occlusion_tolerance_m: float = 0.035,
    normal_cos_threshold: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Classify sampled mesh points as observed-supported vs. inferred and assign RGB."""
    intr = frame.intrinsics
    n_pts = points.shape[0]
    z = points[:, 2]
    pos_z = z > 0.1

    z_safe = np.maximum(z, 0.1)
    u_px = intr.fx * (points[:, 0] / z_safe) + intr.cx
    v_px = intr.fy * (points[:, 1] / z_safe) + intr.cy
    in_bounds = (
        pos_z
        & (u_px >= 0.0)
        & (u_px <= float(intr.width - 1))
        & (v_px >= 0.0)
        & (v_px <= float(intr.height - 1))
    )

    # Camera-facing check: view direction from point toward camera origin (0, 0, 0) is -points
    p_norm = np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-8)
    view_dir = -points / p_norm
    cos_inc = np.sum(normals * view_dir, axis=1)
    camera_facing = cos_inc > normal_cos_threshold

    z_buf = rasterize_exact_depth_buffer(mesh.vertices, mesh.faces, intr)
    u_int = np.clip(np.rint(u_px).astype(np.int32), 0, intr.width - 1)
    v_int = np.clip(np.rint(v_px).astype(np.int32), 0, intr.height - 1)

    buf_z = z_buf[v_int, u_int]
    not_occluded = (buf_z > 0.0) & (z <= buf_z + occlusion_tolerance_m)

    obs_z = clean_depth_map[v_int, u_int]
    has_obs_depth = human_mask[v_int, u_int] & (obs_z > 0.1)
    depth_match = has_obs_depth & (np.abs(z - obs_z) <= depth_tolerance_m)

    is_observed = in_bounds & camera_facing & not_occluded & depth_match

    colors = np.empty((n_pts, 3), dtype=np.uint8)
    colors[:] = np.array(INFERRED_NEUTRAL_RGB, dtype=np.uint8)
    if np.any(is_observed):
        colors[is_observed] = _sample_bilinear_rgb(
            frame.color, u_px[is_observed], v_px[is_observed]
        )

    stats = {
        "total_sampled": int(n_pts),
        "positive_depth": int(np.count_nonzero(pos_z)),
        "in_image_bounds": int(np.count_nonzero(in_bounds)),
        "camera_facing": int(np.count_nonzero(in_bounds & camera_facing)),
        "not_occluded": int(np.count_nonzero(in_bounds & camera_facing & not_occluded)),
        "observed_supported": int(np.count_nonzero(is_observed)),
        "inferred": int(n_pts - np.count_nonzero(is_observed)),
    }
    return is_observed, colors, stats


def build_full_body_point_clouds(
    frame: RGBDFrame,
    human_mask: np.ndarray,
    mesh: GeometryMesh,
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    num_points: int = 100_000,
    depth_tolerance_m: float = 0.04,
    occlusion_tolerance_m: float = 0.035,
    seed: int = 42,
    session_id: str = "",
    source_mesh_path: str = "",
    source_rgb_path: str = "",
    source_depth_path: str = "",
    floor_rejection_stats: dict[str, Any] | None = None,
) -> PointCloudGenerationResult:
    """Build separate observed RGB-D and complete reconstructed full-body point clouds."""
    t0 = time.perf_counter()
    observed = build_clean_human_point_cloud(
        frame=frame,
        human_mask=human_mask,
        realsense_3d_landmarks=realsense_3d_landmarks,
        config=opt_config,
    )

    points, normals, face_indices = sample_surface_points(
        mesh=mesh, num_points=num_points, seed=seed
    )
    is_observed, colors, cls_stats = classify_and_color_reconstructed_points(
        points=points,
        normals=normals,
        mesh=mesh,
        frame=frame,
        human_mask=human_mask,
        clean_depth_map=observed.clean_depth_map,
        depth_tolerance_m=depth_tolerance_m,
        occlusion_tolerance_m=occlusion_tolerance_m,
    )

    runtime_sec = round(time.perf_counter() - t0, 3)
    n_obs_sup = cls_stats["observed_supported"]
    n_inf = cls_stats["inferred"]
    intr = frame.intrinsics
    metadata: dict[str, Any] = {
        "session_id": session_id,
        "source_mesh_path": source_mesh_path,
        "source_rgb_path": source_rgb_path,
        "source_depth_path": source_depth_path,
        "mesh_vertices": int(mesh.vertices.shape[0]),
        "mesh_faces": int(mesh.faces.shape[0]),
        "observed_point_count": int(observed.points.shape[0]),
        "reconstructed_point_count": int(points.shape[0]),
        "observed_supported_count": n_obs_sup,
        "observed_supported_pct": round(100.0 * n_obs_sup / max(points.shape[0], 1), 2),
        "inferred_count": n_inf,
        "inferred_pct": round(100.0 * n_inf / max(points.shape[0], 1), 2),
        "sampling_density": int(num_points),
        "depth_tolerance_m": float(depth_tolerance_m),
        "occlusion_tolerance_m": float(occlusion_tolerance_m),
        "coordinate_system": "realsense_camera (+X right, +Y down, +Z forward, metres)",
        "camera_intrinsics": {
            "width": intr.width,
            "height": intr.height,
            "fx": intr.fx,
            "fy": intr.fy,
            "cx": intr.cx,
            "cy": intr.cy,
        },
        "classification_stats": cls_stats,
        "observed_extraction_stats": observed.stats,
        "floor_rejection_stats": floor_rejection_stats,
        "runtime_sec": runtime_sec,
    }

    reconstructed = ReconstructedPointCloud(
        points=points,
        colors=colors,
        is_observed=is_observed,
        face_indices=face_indices,
        normals=normals,
        metadata=metadata,
    )
    return PointCloudGenerationResult(
        observed=observed,
        reconstructed=reconstructed,
        floor_rejection_stats=floor_rejection_stats,
    )


def save_point_cloud_diagnostics(
    result: PointCloudGenerationResult,
    output_path: Path,
) -> Path:
    """Render 3D diagnostic comparison of Observed RGB-D vs Reconstructed Front/Rear."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 6), dpi=130)
    m = result.reconstructed.metadata
    fig.suptitle(
        f"Phase 8.1 Point Clouds | Observed={m['observed_point_count']} | "
        f"Reconstructed={m['reconstructed_point_count']} "
        f"({m['observed_supported_pct']}% Obs / {m['inferred_pct']}% Inferred)",
        fontsize=12,
    )

    def _scatter_panel(ax, pts: np.ndarray, cols: np.ndarray, elev: float, azim: float, title: str) -> None:
        if pts.shape[0] > 0:
            step = max(1, pts.shape[0] // 8000)
            p_sub = pts[::step]
            c_sub = cols[::step].astype(np.float32) / 255.0
            ax.scatter(p_sub[:, 0], p_sub[:, 2], -p_sub[:, 1], c=c_sub, s=1.0, alpha=0.85)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        ax.set_zlabel("-Y_cam (m)")

    rec = result.reconstructed
    obs = result.observed
    _scatter_panel(fig.add_subplot(1, 3, 1, projection="3d"), obs.points, obs.colors, 10.0, -90.0, "Observed RGB-D Cloud (Front)")
    _scatter_panel(fig.add_subplot(1, 3, 2, projection="3d"), rec.points, rec.colors, 10.0, -90.0, "Reconstructed Full Body (Front)")
    _scatter_panel(fig.add_subplot(1, 3, 3, projection="3d"), rec.points, rec.colors, 10.0, 90.0, "Reconstructed Full Body (Rear Inferred)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=130)
    plt.close(fig)
    return output_path


def export_point_cloud_bundle(
    result: PointCloudGenerationResult,
    out_dir: Path,
) -> dict[str, Path]:
    """Export all Phase 8.1 PLY clouds, JSON metadata, and diagnostic visualization."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = result.reconstructed

    p_obs = out_dir / "observed_point_cloud.ply"
    p_obs_meta = out_dir / "observed_point_cloud_metadata.json"
    save_point_cloud_ply(result.observed, p_obs, p_obs_meta)

    p_rec = out_dir / "reconstructed_full_body_cloud.ply"
    trimesh.PointCloud(vertices=rec.points, colors=rec.colors).export(str(p_rec), file_type="ply")

    p_obs_sup = out_dir / "observed_supported_points.ply"
    sup_mask = rec.is_observed
    trimesh.PointCloud(
        vertices=rec.points[sup_mask] if np.any(sup_mask) else np.empty((0, 3), dtype=np.float32),
        colors=rec.colors[sup_mask] if np.any(sup_mask) else np.empty((0, 3), dtype=np.uint8),
    ).export(str(p_obs_sup), file_type="ply")

    p_inf = out_dir / "inferred_points.ply"
    inf_mask = ~sup_mask
    trimesh.PointCloud(
        vertices=rec.points[inf_mask] if np.any(inf_mask) else np.empty((0, 3), dtype=np.float32),
        colors=rec.colors[inf_mask] if np.any(inf_mask) else np.empty((0, 3), dtype=np.uint8),
    ).export(str(p_inf), file_type="ply")

    p_meta = out_dir / "point_cloud_metadata.json"
    p_meta.write_text(json.dumps(rec.metadata, indent=2), encoding="utf-8")

    p_diag = out_dir / "point_cloud_diagnostics.png"
    save_point_cloud_diagnostics(result, p_diag)

    return {
        "observed_ply": p_obs,
        "observed_metadata": p_obs_meta,
        "reconstructed_ply": p_rec,
        "observed_supported_ply": p_obs_sup,
        "inferred_ply": p_inf,
        "metadata_json": p_meta,
        "diagnostics_png": p_diag,
    }
