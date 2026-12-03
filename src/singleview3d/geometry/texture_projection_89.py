"""Phase 8.9 Part A: Visibility-gated RGB texture projection onto SMPL-X mesh."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.visibility import compute_vertex_normals
from singleview3d.reconstruction import MeshData
from singleview3d.visualization.point_cloud_builder import (
    INFERRED_NEUTRAL_RGB,
    _sample_bilinear_rgb,
    rasterize_exact_depth_buffer,
)


@dataclass(frozen=True)
class TexturedMeshResult89:
    """RGB vertex-colored SMPL-X mesh with explicit observed-vs-inferred mask."""

    mesh: MeshData
    vertex_colors_rgb: np.ndarray  # (V, 3) uint8
    is_observed_textured: np.ndarray  # (V,) bool
    is_camera_facing: np.ndarray  # (V,) bool
    stats: dict[str, Any]


def project_rgb_texture_to_mesh(
    mesh: MeshData,
    frame: RGBDFrame,
    human_mask: np.ndarray,
    clean_depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    depth_tolerance_m: float = 0.06,
    occlusion_tolerance_m: float = 0.035,
    normal_cos_threshold: float = 0.05,
) -> TexturedMeshResult89:
    """Project aligned RGB image onto visible, non-occluded, foreground mesh vertices."""
    intr = frame.intrinsics
    verts = mesh.vertices
    n_verts = verts.shape[0]
    normals = compute_vertex_normals(verts, mesh.faces)

    z = verts[:, 2]
    pos_z = z > 0.1
    z_safe = np.maximum(z, 0.1)
    u_px = intr.fx * (verts[:, 0] / z_safe) + intr.cx
    v_px = intr.fy * (verts[:, 1] / z_safe) + intr.cy
    in_bounds = (
        pos_z
        & (u_px >= 0.0)
        & (u_px <= float(intr.width - 1))
        & (v_px >= 0.0)
        & (v_px <= float(intr.height - 1))
    )

    v_norm = np.maximum(np.linalg.norm(verts, axis=1, keepdims=True), 1e-8)
    cos_inc = np.sum(normals * (-verts / v_norm), axis=1)
    camera_facing = cos_inc > normal_cos_threshold

    z_buf = rasterize_exact_depth_buffer(verts, mesh.faces, intr)
    u_int = np.clip(np.rint(u_px).astype(np.int32), 0, intr.width - 1)
    v_int = np.clip(np.rint(v_px).astype(np.int32), 0, intr.height - 1)

    buf_z = z_buf[v_int, u_int]
    not_occluded = (buf_z > 0.0) & (z <= buf_z + occlusion_tolerance_m)

    # Dilate human_mask by 2px so exact silhouette rim vertices are not dropped for 1px jitter,
    # while still rejecting background wall/desk colors.
    fg_mask = cv2.dilate(human_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    in_fg = fg_mask[v_int, u_int]

    has_obs_d = valid_depth_mask[v_int, u_int] & (clean_depth_map[v_int, u_int] > 0.1)
    depth_ok = (~has_obs_d) | (np.abs(z - clean_depth_map[v_int, u_int]) <= depth_tolerance_m)

    is_textured = in_bounds & camera_facing & not_occluded & in_fg & depth_ok

    colors = np.empty((n_verts, 3), dtype=np.uint8)
    colors[:] = np.array(INFERRED_NEUTRAL_RGB, dtype=np.uint8)
    if np.any(is_textured):
        colors[is_textured] = _sample_bilinear_rgb(frame.color, u_px[is_textured], v_px[is_textured])

    n_vis = int(np.count_nonzero(in_bounds & camera_facing & not_occluded))
    n_tex = int(np.count_nonzero(is_textured))
    stats = {
        "total_vertices": n_verts,
        "visible_vertices": n_vis,
        "textured_vertices": n_tex,
        "inferred_untextured_vertices": n_verts - n_tex,
        "visible_rgb_coverage_pct": round(100.0 * n_tex / max(n_vis, 1), 2),
        "total_rgb_coverage_pct": round(100.0 * n_tex / max(n_verts, 1), 2),
    }
    return TexturedMeshResult89(
        mesh=mesh,
        vertex_colors_rgb=colors,
        is_observed_textured=is_textured,
        is_camera_facing=camera_facing,
        stats=stats,
    )


def export_textured_mesh_ply(tex_res: TexturedMeshResult89, out_path: Path) -> Path:
    """Export mesh with per-vertex RGB colors to PLY preserving topology."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tm = trimesh.Trimesh(
        vertices=tex_res.mesh.vertices,
        faces=tex_res.mesh.faces,
        vertex_colors=tex_res.vertex_colors_rgb,
        process=False,
    )
    tm.export(str(out_path))
    return out_path


def export_textured_mesh_obj(tex_res: TexturedMeshResult89, out_path: Path) -> Path:
    """Export mesh with per-vertex RGB colors (`v x y z r g b`) to OBJ preserving topology."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    verts = tex_res.mesh.vertices
    cols = tex_res.vertex_colors_rgb.astype(np.float32) / 255.0
    lines = [
        f"v {verts[i, 0]:.6f} {verts[i, 1]:.6f} {verts[i, 2]:.6f} "
        f"{cols[i, 0]:.4f} {cols[i, 1]:.4f} {cols[i, 2]:.4f}\n"
        for i in range(verts.shape[0])
    ]
    lines.extend(
        f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n"
        for f in tex_res.mesh.faces
    )
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path
