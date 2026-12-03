"""3D mesh data container, topology validation, and OBJ/PLY export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from singleview3d.reconstruction.exceptions import InvalidMeshError


@dataclass(frozen=True)
class GeometryMesh:
    """Geometry-only triangular mesh without requiring SMPL-X joints."""

    vertices: np.ndarray
    faces: np.ndarray


def validate_geometry_mesh(mesh: GeometryMesh) -> None:
    """Validate vertex/face dimensions, finiteness, and triangular face index bounds."""
    if mesh.vertices.ndim != 2 or mesh.vertices.shape[1] != 3 or mesh.vertices.shape[0] == 0:
        raise InvalidMeshError(
            f"vertices must have non-empty shape (V, 3), got {mesh.vertices.shape}"
        )
    if not np.all(np.isfinite(mesh.vertices)):
        raise InvalidMeshError("vertices contain NaN or infinite coordinates")

    if mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3 or mesh.faces.shape[0] == 0:
        raise InvalidMeshError(
            f"faces must have non-empty shape (F, 3), got {mesh.faces.shape}"
        )
    if not np.issubdtype(mesh.faces.dtype, np.integer):
        raise InvalidMeshError(f"faces must have integer dtype, got {mesh.faces.dtype}")

    num_verts = mesh.vertices.shape[0]
    if int(np.min(mesh.faces)) < 0 or int(np.max(mesh.faces)) >= num_verts:
        raise InvalidMeshError(
            f"face indices out of bounds [0, {num_verts - 1}]: "
            f"min={np.min(mesh.faces)}, max={np.max(mesh.faces)}"
        )


def load_obj_geometry(obj_path: Path) -> GeometryMesh:
    """Load an OBJ triangular mesh preserving exact vertex and face order."""
    if not obj_path.is_file():
        raise FileNotFoundError(f"OBJ file not found: {obj_path}")
    loaded = trimesh.load(
        str(obj_path), file_type="obj", process=False, maintain_order=True
    )
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise InvalidMeshError(f"OBJ scene is empty: {obj_path}")
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh):
        raise InvalidMeshError(f"Expected Trimesh from {obj_path}, got {type(loaded)}")

    geom = GeometryMesh(
        vertices=np.asarray(loaded.vertices, dtype=np.float32),
        faces=np.asarray(loaded.faces, dtype=np.int64),
    )
    validate_geometry_mesh(geom)
    return geom


@dataclass(frozen=True)
class MeshData:
    """Triangular 3D human body mesh and extracted model joints."""

    vertices: np.ndarray
    faces: np.ndarray
    joints: np.ndarray
    joint_names: tuple[str, ...]


def validate_mesh_data(mesh: MeshData) -> None:
    """Validate vertex/face/joint dimensions, finiteness, and face index bounds."""
    if mesh.vertices.ndim != 2 or mesh.vertices.shape[1] != 3 or mesh.vertices.shape[0] == 0:
        raise InvalidMeshError(
            f"vertices must have non-empty shape (V, 3), got {mesh.vertices.shape}"
        )
    if not np.all(np.isfinite(mesh.vertices)):
        raise InvalidMeshError("vertices contain NaN or infinite coordinates")

    if mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3 or mesh.faces.shape[0] == 0:
        raise InvalidMeshError(
            f"faces must have non-empty shape (F, 3), got {mesh.faces.shape}"
        )
    if not np.issubdtype(mesh.faces.dtype, np.integer):
        raise InvalidMeshError(f"faces must have integer dtype, got {mesh.faces.dtype}")

    num_verts = mesh.vertices.shape[0]
    if int(np.min(mesh.faces)) < 0 or int(np.max(mesh.faces)) >= num_verts:
        raise InvalidMeshError(
            f"face indices out of bounds [0, {num_verts - 1}]: "
            f"min={np.min(mesh.faces)}, max={np.max(mesh.faces)}"
        )

    if mesh.joints.ndim != 2 or mesh.joints.shape[1] != 3 or mesh.joints.shape[0] == 0:
        raise InvalidMeshError(
            f"joints must have non-empty shape (J, 3), got {mesh.joints.shape}"
        )
    if not np.all(np.isfinite(mesh.joints)):
        raise InvalidMeshError("joints contain NaN or infinite coordinates")


def export_mesh_obj(mesh: MeshData, output_path: Path) -> Path:
    """Export MeshData to Wavefront OBJ format preserving topology."""
    validate_mesh_data(mesh)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    tm.export(str(output_path), file_type="obj")
    return output_path


def export_mesh_ply(mesh: MeshData, output_path: Path) -> Path:
    """Export MeshData to PLY format preserving topology."""
    validate_mesh_data(mesh)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    tm.export(str(output_path), file_type="ply")
    return output_path


def save_joints_json(mesh: MeshData, output_path: Path) -> Path:
    """Serialize SMPL-X 3D joint positions to JSON."""
    validate_mesh_data(mesh)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joints_list = []
    for idx, xyz in enumerate(mesh.joints):
        name = (
            mesh.joint_names[idx]
            if idx < len(mesh.joint_names)
            else f"joint_{idx}"
        )
        joints_list.append(
            {
                "index": idx,
                "name": name,
                "xyz_m": [round(float(v), 6) for v in xyz],
            }
        )
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "num_joints": int(mesh.joints.shape[0]),
                "joints": joints_list,
            },
            handle,
            indent=2,
        )
    return output_path
