"""CPU visibility filtering, backface culling, and Z-buffer rasterization."""

from __future__ import annotations

import cv2
import numpy as np

from singleview3d.camera import CameraIntrinsics


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals for a triangular mesh."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    vertex_normals = np.zeros_like(vertices, dtype=np.float32)
    np.add.at(vertex_normals, faces[:, 0], face_normals)
    np.add.at(vertex_normals, faces[:, 1], face_normals)
    np.add.at(vertex_normals, faces[:, 2], face_normals)

    norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (vertex_normals / norms).astype(np.float32)


def rasterize_mesh_depth_and_silhouette(
    vertices: np.ndarray,
    faces: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a camera-coordinate mesh into a Z-buffer depth map and silhouette."""
    h, w = intrinsics.height, intrinsics.width
    depth_buffer = np.zeros((h, w), dtype=np.float32)

    z_verts = vertices[:, 2]
    face_z = z_verts[faces]
    valid_faces = np.all(face_z > 0.1, axis=1)
    if not np.any(valid_faces):
        return depth_buffer, np.zeros((h, w), dtype=bool)

    faces_v = faces[valid_faces]
    z_safe = np.maximum(z_verts, 0.1)
    u = intrinsics.fx * (vertices[:, 0] / z_safe) + intrinsics.cx
    v = intrinsics.fy * (vertices[:, 1] / z_safe) + intrinsics.cy
    uv = np.stack((u, v), axis=-1)

    face_centroids_z = np.mean(z_verts[faces_v], axis=1)
    # Painter's order: farthest triangles drawn first so nearest triangles overwrite.
    order = np.argsort(face_centroids_z)[::-1]
    tri_uv = np.rint(uv[faces_v[order]]).astype(np.int32)
    tri_z = face_centroids_z[order]

    for pts, z_val in zip(tri_uv, tri_z):
        cv2.fillConvexPoly(depth_buffer, pts, float(z_val))

    silhouette = depth_buffer > 0.0
    return depth_buffer, silhouette


def compute_visible_vertex_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    intrinsics: CameraIntrinsics,
    occlusion_tolerance_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify camera-facing, non-occluded mesh vertices.

    Rear-facing and self-occluded vertices are excluded so hidden surfaces are
    never penalized for lacking camera depth measurements.
    """
    normals = compute_vertex_normals(vertices, faces)
    # View direction from vertex toward camera origin (0, 0, 0) is -vertex.
    camera_facing = np.sum(normals * (-vertices), axis=1) > 0.0

    depth_buffer, silhouette = rasterize_mesh_depth_and_silhouette(
        vertices=vertices,
        faces=faces,
        intrinsics=intrinsics,
    )

    z = vertices[:, 2]
    in_front = z > 0.1
    z_safe = np.maximum(z, 0.1)
    u_int = np.rint(intrinsics.fx * (vertices[:, 0] / z_safe) + intrinsics.cx).astype(
        np.int32
    )
    v_int = np.rint(intrinsics.fy * (vertices[:, 1] / z_safe) + intrinsics.cy).astype(
        np.int32
    )

    h, w = intrinsics.height, intrinsics.width
    in_bounds = (u_int >= 0) & (u_int < w) & (v_int >= 0) & (v_int < h)

    visible = np.zeros(vertices.shape[0], dtype=bool)
    cand_idx = np.nonzero(camera_facing & in_front & in_bounds)[0]
    if cand_idx.size > 0:
        z_buf_vals = depth_buffer[v_int[cand_idx], u_int[cand_idx]]
        not_occluded = (z_buf_vals > 0.0) & (
            z[cand_idx] <= z_buf_vals + occlusion_tolerance_m
        )
        visible[cand_idx[not_occluded]] = True

    return visible, depth_buffer, silhouette
