"""Tests for Phase 8.8 quantitative mesh quality metrics."""

from __future__ import annotations

import numpy as np

from singleview3d.camera import CameraIntrinsics
from singleview3d.geometry.mesh_quality_88 import compute_mesh_volume_m3, evaluate_mesh_quality_88
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData

SMPLX_JOINT_NAMES = tuple(SMPLX_JOINT_NAME_TO_INDEX.keys())


def test_mesh_quality_88_metrics_and_volume() -> None:
    verts = np.array(
        [[0.0, 0.2, 2.0], [0.2, 0.0, 2.0], [0.0, -0.2, 2.0], [-0.2, 0.0, 2.0], [0.0, 0.0, 1.85], [0.0, 0.0, 2.15]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]], dtype=np.int64)
    mesh = MeshData(verts, faces, np.zeros((len(SMPLX_JOINT_NAMES), 3), dtype=np.float32), SMPLX_JOINT_NAMES)
    vol = compute_mesh_volume_m3(verts, faces)
    assert vol > 0.0

    intr = CameraIntrinsics(
        fx=180.0, fy=180.0, cx=80.0, cy=60.0, width=160, height=120,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    m = evaluate_mesh_quality_88(
        mesh, mesh, mesh, np.ones((120, 160), dtype=bool), np.full((120, 160), 1.9, dtype=np.float32), np.ones((120, 160), dtype=bool), intr
    )
    assert m["degenerate_triangles"] == 0
    assert m["volume_change_pct"] == 0.0
    assert m["normal_consistency"] <= 1.0
