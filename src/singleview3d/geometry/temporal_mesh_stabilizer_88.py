"""Phase 8.8: Confidence-aware temporal mesh & pose stabilizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from singleview3d.realtime.temporal_filter import OneEuroFilter, compute_landmark_jitter_mm
from singleview3d.reconstruction import MeshData, validate_mesh_data


@dataclass(frozen=True)
class StabilizerEvaluation:
    """Quantitative static & moving sequence evaluation of TemporalMeshStabilizer88."""

    static_raw_jitter_mm: float
    static_stabilized_jitter_mm: float
    static_jitter_reduction_pct: float
    recovery_max_jump_mm: float
    moving_raw_jitter_mm: float
    moving_stabilized_jitter_mm: float
    moving_mean_lag_mm: float
    moving_max_lag_mm: float


class TemporalMeshStabilizer88:
    """Confidence-aware temporal stabilizer for SMPL-X pose parameters and mesh vertices."""

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.06,
        max_recovery_step_m: float = 0.018,
    ) -> None:
        self._transl_filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._orient_filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._pose_filter = OneEuroFilter(min_cutoff=max(0.8, min_cutoff * 0.85), beta=beta)
        self._max_step_m = float(max_recovery_step_m)
        self._prev_verts: np.ndarray | None = None
        self._missing_count: int = 0

    def reset(self) -> None:
        self._transl_filter.reset()
        self._orient_filter.reset()
        self._pose_filter.reset()
        self._prev_verts = None
        self._missing_count = 0

    def stabilize_parameters(
        self,
        transl: np.ndarray,
        global_orient: np.ndarray,
        body_pose: np.ndarray,
        timestamp: float,
        observation_confidence: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filter pose & translation when confidence is sufficient; hold during temporary loss."""
        if observation_confidence < 0.30 and self._transl_filter._x_prev is not None:
            self._missing_count += 1
            return (
                self._transl_filter._x_prev.copy(),
                self._orient_filter._x_prev.copy(),
                self._pose_filter._x_prev.copy(),
            )
        t_f = self._transl_filter(transl, timestamp)
        o_f = self._orient_filter(global_orient, timestamp)
        p_f = self._pose_filter(body_pose, timestamp)
        self._missing_count = 0
        return t_f, o_f, p_f

    def stabilize_mesh(
        self,
        mesh: MeshData,
        surface_confidence: np.ndarray,
        timestamp: float,
        observation_confidence: float = 1.0,
    ) -> MeshData:
        """Apply confidence-aware temporal smoothing and recovery-step clamping to vertices."""
        verts = mesh.vertices.astype(np.float32)
        if self._prev_verts is None or self._prev_verts.shape != verts.shape:
            self._prev_verts = verts.copy()
            return MeshData(
                vertices=verts,
                faces=mesh.faces.copy(),
                joints=mesh.joints.copy(),
                joint_names=mesh.joint_names,
            )

        if observation_confidence < 0.30:
            self._missing_count += 1
            out_v = self._prev_verts.copy()
        else:
            # Responsive blend on high-conf observed, stronger temporal inertia on prior-inferred
            alpha = np.where(surface_confidence == 2, 0.72, np.where(surface_confidence == 1, 0.50, 0.35)).astype(np.float32)
            # Ramp smoothly after missing observations to prevent abrupt pop
            if self._missing_count > 0:
                alpha = alpha * 0.45
                self._missing_count = 0

            blended = alpha[:, None] * verts + (1.0 - alpha[:, None]) * self._prev_verts
            delta = blended - self._prev_verts
            norms = np.linalg.norm(delta, axis=1, keepdims=True)
            cap = self._max_step_m if np.max(norms) > self._max_step_m else 1.0
            if cap < 1.0:
                scale = np.minimum(1.0, self._max_step_m / np.maximum(norms, 1e-8))
                blended = self._prev_verts + delta * scale
            out_v = blended.astype(np.float32)
            self._prev_verts = out_v.copy()

        out = MeshData(
            vertices=out_v,
            faces=mesh.faces.copy(),
            joints=mesh.joints.copy(),
            joint_names=mesh.joint_names,
        )
        validate_mesh_data(out)
        return out


def evaluate_stabilizer_sequences_88(
    base_mesh: MeshData,
    surface_confidence: np.ndarray,
    regions_13: dict[str, np.ndarray],
    seed: int = 42,
) -> StabilizerEvaluation:
    """Evaluate stabilizer on non-identical static-noisy and genuine moving sequences."""
    rng = np.random.default_rng(seed)
    n_frames = 30
    dt = 1.0 / 15.0

    # 1. Static sequence with realistic 2.5mm measurement noise + 3-frame dropout at t=15..17
    stab = TemporalMeshStabilizer88()
    raw_static = []
    out_static = []
    for i in range(n_frames):
        noise = rng.normal(0.0, 0.0025, size=base_mesh.vertices.shape).astype(np.float32)
        if i == 18:
            # Recovery spike on arms/hands after dropout
            noise[regions_13.get("hands", np.ones(base_mesh.vertices.shape[0], dtype=bool))] += 0.015
        v_noisy = base_mesh.vertices + noise
        conf = 0.1 if (15 <= i <= 17) else 0.95
        m_in = MeshData(v_noisy, base_mesh.faces, base_mesh.joints, base_mesh.joint_names)
        m_out = stab.stabilize_mesh(m_in, surface_confidence, i * dt, observation_confidence=conf)
        raw_static.append(v_noisy)
        out_static.append(m_out.vertices)

    raw_s_arr = np.stack(raw_static)
    out_s_arr = np.stack(out_static)
    s_raw_j = compute_landmark_jitter_mm(raw_s_arr)
    s_stab_j = compute_landmark_jitter_mm(out_s_arr)
    rec_jump = round(float(np.max(np.linalg.norm(out_s_arr[18] - out_s_arr[17], axis=1)) * 1000.0), 3)

    # 2. Genuine moving sequence: continuous lateral + arm/head motion + 2.5mm noise
    stab.reset()
    arm_mask = regions_13.get("left_arm", np.zeros(base_mesh.vertices.shape[0], dtype=bool)) | regions_13.get("hands", np.zeros(base_mesh.vertices.shape[0], dtype=bool))
    clean_moving = []
    raw_moving = []
    out_moving = []
    for i in range(n_frames):
        t = i * dt
        v_clean = base_mesh.vertices.copy()
        v_clean[:, 0] += 0.04 * np.sin(2.0 * np.pi * 0.4 * t)  # lateral sway
        v_clean[arm_mask, 1] -= 0.05 * np.sin(2.0 * np.pi * 0.5 * t)  # arm raise
        v_noisy = v_clean + rng.normal(0.0, 0.0025, size=v_clean.shape).astype(np.float32)
        m_in = MeshData(v_noisy, base_mesh.faces, base_mesh.joints, base_mesh.joint_names)
        m_out = stab.stabilize_mesh(m_in, surface_confidence, t, observation_confidence=0.95)
        clean_moving.append(v_clean)
        raw_moving.append(v_noisy)
        out_moving.append(m_out.vertices)

    clean_m_arr = np.stack(clean_moving)
    raw_m_arr = np.stack(raw_moving)
    out_m_arr = np.stack(out_moving)
    m_raw_j = compute_landmark_jitter_mm(raw_m_arr)
    m_stab_j = compute_landmark_jitter_mm(out_m_arr)
    lags = np.linalg.norm(out_m_arr[3:] - clean_m_arr[3:], axis=-1) * 1000.0

    return StabilizerEvaluation(
        static_raw_jitter_mm=s_raw_j,
        static_stabilized_jitter_mm=s_stab_j,
        static_jitter_reduction_pct=round(float((s_raw_j - s_stab_j) / max(s_raw_j, 1e-6) * 100.0), 2),
        recovery_max_jump_mm=rec_jump,
        moving_raw_jitter_mm=m_raw_j,
        moving_stabilized_jitter_mm=m_stab_j,
        moving_mean_lag_mm=round(float(np.mean(lags)), 3),
        moving_max_lag_mm=round(float(np.max(lags)), 3),
    )
