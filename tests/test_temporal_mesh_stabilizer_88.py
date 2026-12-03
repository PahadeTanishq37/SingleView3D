"""Tests for Phase 8.8 temporal mesh stabilizer."""

from __future__ import annotations

import numpy as np

from singleview3d.geometry.temporal_mesh_stabilizer_88 import (
    TemporalMeshStabilizer88,
    evaluate_stabilizer_sequences_88,
)
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData

SMPLX_JOINT_NAMES = tuple(SMPLX_JOINT_NAME_TO_INDEX.keys())


def test_stabilizer_reduces_static_jitter_and_tracks_moving_sequence() -> None:
    verts = np.array(
        [[0.0, 0.2, 2.0], [0.2, 0.0, 2.0], [0.0, -0.2, 2.0], [-0.2, 0.0, 2.0], [0.0, 0.0, 1.85], [0.0, 0.0, 2.15]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]], dtype=np.int64)
    joints = np.zeros((len(SMPLX_JOINT_NAMES), 3), dtype=np.float32)
    mesh = MeshData(verts, faces, joints, SMPLX_JOINT_NAMES)
    conf = np.array([1, 2, 2, 1, 2, 0], dtype=np.int32)
    regs = {"left_arm": np.array([False, True, False, False, False, False]), "hands": np.zeros(6, dtype=bool)}

    ev = evaluate_stabilizer_sequences_88(mesh, conf, regs)
    assert ev.static_stabilized_jitter_mm < ev.static_raw_jitter_mm
    assert ev.moving_stabilized_jitter_mm < ev.moving_raw_jitter_mm
    assert ev.moving_mean_lag_mm < 25.0

    stab = TemporalMeshStabilizer88()
    t_f, o_f, p_f = stab.stabilize_parameters(np.zeros(3), np.zeros(3), np.zeros(63), 0.0, 0.9)
    t_hold, _, _ = stab.stabilize_parameters(np.ones(3), np.ones(3), np.ones(63), 0.05, 0.1)
    assert np.allclose(t_hold, t_f)
