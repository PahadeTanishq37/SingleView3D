"""Tests for Phase 8.8 confidence-aware mesh smoothing."""

from __future__ import annotations

import numpy as np

from singleview3d.camera import CameraIntrinsics
from singleview3d.geometry.mesh_smoothing_88 import (
    build_confidence_smoothing_weights,
    compare_smoothing_methods_88,
)
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData

SMPLX_JOINT_NAMES = tuple(SMPLX_JOINT_NAME_TO_INDEX.keys())


def _noisy_closed_octahedron() -> tuple[MeshData, np.ndarray, dict[str, np.ndarray]]:
    import trimesh
    sph = trimesh.creation.icosphere(subdivisions=2, radius=0.25)
    verts = sph.vertices.astype(np.float32) + np.array([0.0, 0.0, 2.0], dtype=np.float32)
    faces = sph.faces.astype(np.int64)
    n_v = verts.shape[0]
    joints = np.zeros((len(SMPLX_JOINT_NAMES), 3), dtype=np.float32)
    joints[:, 2] = 2.0
    joints[SMPLX_JOINT_NAME_TO_INDEX["head"]] = [0.0, -0.25, 2.0]
    mesh = MeshData(verts, faces, joints, SMPLX_JOINT_NAMES)
    conf = np.where(verts[:, 2] < 2.0, 2, 0).astype(np.int32)
    conf[1] = 2
    hands = np.zeros(n_v, dtype=bool)
    hands[1] = True
    regs = {"hands": hands}
    return mesh, conf, regs


def test_confidence_smoothing_weights_protect_face_and_hands() -> None:
    mesh, conf, regs = _noisy_closed_octahedron()
    w = build_confidence_smoothing_weights(mesh, conf, regs)
    assert w[1] <= 0.12  # hand vertex protected
    assert w[np.nonzero(conf == 0)[0][0]] > w[1]   # prior-inferred smoothed more than hands


def test_compare_smoothing_preserves_topology_and_avoids_shrinkage() -> None:
    mesh, conf, regs = _noisy_closed_octahedron()
    intr = CameraIntrinsics(
        fx=180.0, fy=180.0, cx=80.0, cy=60.0, width=160, height=120,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    sil = np.ones((120, 160), dtype=bool)
    depth = np.full((120, 160), 1.9, dtype=np.float32)
    valid = np.ones((120, 160), dtype=bool)
    best, all_cands = compare_smoothing_methods_88(mesh, mesh, conf, regs, sil, depth, valid, intr)
    assert len(all_cands) == 5
    assert best.mesh.vertices.shape == mesh.vertices.shape
    assert np.array_equal(best.mesh.faces, mesh.faces)
    assert np.all(np.isfinite(best.mesh.vertices))
    assert abs(best.metrics["volume_change_pct"]) < 15.0
