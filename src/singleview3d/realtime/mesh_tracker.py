"""Asynchronous incremental SMPL-X mesh tracker preserving Phase 8.6 geometry."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from singleview3d.camera import CameraIntrinsics
from singleview3d.optimization.visibility import compute_visible_vertex_mask
from singleview3d.realtime.observation_processor import LiveObservation
from singleview3d.realtime.perf_monitor import PerformanceMonitor
from singleview3d.realtime.pose_hand_tracker import TrackedPoseAndHands
from singleview3d.reconstruction import (
    SMPLXBodyParameters,
    SMPLXModel,
    get_mapped_index_pairs,
)
from singleview3d.utils.logger import get_logger

logger = get_logger("realtime.mesh_tracker")


@dataclass(frozen=True)
class LiveMeshSnapshot:
    """Thread-safe snapshot of tracked SMPL-X mesh and vertex observation status."""

    vertices: np.ndarray
    faces: np.ndarray
    vertex_confidence: np.ndarray  # 2=live_measured, 1=temporally_tracked, 0=prior_inferred_hidden
    seq: int
    timestamp: float


class AsyncMeshTracker:
    """Background worker updating SMPL-X pose/orientation/translation incrementally (~1-2 Hz)."""

    def __init__(
        self,
        smplx_model: SMPLXModel,
        init_params: SMPLXBodyParameters,
        reference_86_vertices: np.ndarray,
        faces: np.ndarray,
        perf: PerformanceMonitor | None = None,
        steps_per_update: int = 6,
        lr: float = 0.025,
    ) -> None:
        self._model = smplx_model
        self._params = init_params
        self._faces = faces.copy()
        self._perf = perf
        self._steps = max(2, int(steps_per_update))
        self._lr = float(lr)

        # Personalized Phase 8.6 surface offset relative to base SMPL-X parameters
        base_m = smplx_model.generate_mesh(init_params)
        self._surface_offset_86 = (reference_86_vertices - base_m.vertices).astype(np.float32)

        self._lock = threading.Lock()
        self._pending_input: tuple[LiveObservation, TrackedPoseAndHands] | None = None
        self._latest_snapshot = LiveMeshSnapshot(
            vertices=reference_86_vertices.astype(np.float32),
            faces=self._faces,
            vertex_confidence=np.ones(reference_86_vertices.shape[0], dtype=np.int32),
            seq=0,
            timestamp=time.perf_counter(),
        )
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        # Current continuous state tensors
        self._global_orient = torch.tensor(init_params.global_orient, dtype=torch.float32)
        self._transl = torch.tensor(init_params.transl, dtype=torch.float32)
        self._body_pose = torch.tensor(init_params.body_pose, dtype=torch.float32)
        self._betas = torch.tensor(init_params.betas, dtype=torch.float32)

    def submit_latest(self, obs: LiveObservation, pose: TrackedPoseAndHands) -> None:
        """Overwrite any pending tracking job with the newest frame (zero backlog)."""
        with self._lock:
            self._pending_input = (obs, pose)

    def get_latest_mesh(self) -> LiveMeshSnapshot:
        with self._lock:
            return self._latest_snapshot

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="AsyncMeshTracker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def step_once(self, obs: LiveObservation, pose: TrackedPoseAndHands) -> LiveMeshSnapshot:
        """Run one incremental SMPL-X tracking update (also callable synchronously in tests)."""
        t0 = time.perf_counter()
        intr = obs.frame.intrinsics

        # Gather mapped 3D + 2D targets from filtered pose
        pairs = get_mapped_index_pairs()
        valid_pairs = [
            (m_i, s_i) for m_i, s_i, _, _ in pairs
            if m_i < len(pose.pose_2d) and pose.pose_2d[m_i].in_image_bounds
        ]
        if not valid_pairs:
            return self.get_latest_mesh()

        s_idx_t = torch.tensor([p[1] for p in valid_pairs], dtype=torch.long)
        tgt_uv_t = torch.tensor([[pose.pose_2d[p[0]].u_px, pose.pose_2d[p[0]].v_px] for p in valid_pairs], dtype=torch.float32)
        has_3d = torch.tensor([bool(pose.body_valid[p[0]]) for p in valid_pairs], dtype=torch.bool)
        tgt_3d_t = torch.from_numpy(
            np.asarray([pose.body_xyz_filtered[p[0]] for p in valid_pairs], dtype=np.float32)
        )

        prev_orient = self._global_orient.detach().clone()
        prev_transl = self._transl.detach().clone()
        prev_pose = self._body_pose.detach().clone()

        orient = prev_orient.clone().requires_grad_(True)
        transl = prev_transl.clone().requires_grad_(True)
        bpose = prev_pose.clone().requires_grad_(True)
        opt = torch.optim.Adam([orient, transl, bpose], lr=self._lr)

        body_model = self._model._model  # SMPL-X PyTorch module
        for _ in range(self._steps):
            opt.zero_grad()
            out = body_model(
                betas=self._betas,
                global_orient=orient,
                transl=transl,
                body_pose=bpose,
                return_verts=True,
            )
            joints = out.joints[0, s_idx_t]
            zs = torch.clamp(joints[:, 2], min=0.2)
            u = intr.fx * (joints[:, 0] / zs) + intr.cx
            v = intr.fy * (joints[:, 1] / zs) + intr.cy
            l_2d = F.smooth_l1_loss(torch.stack((u, v), dim=-1), tgt_uv_t, beta=8.0)

            l_3d = (
                F.smooth_l1_loss(joints[has_3d], tgt_3d_t[has_3d], beta=0.04)
                if torch.any(has_3d) else torch.tensor(0.0)
            )
            l_temp = (
                12.0 * torch.mean((bpose - prev_pose) ** 2)
                + 25.0 * torch.mean((orient - prev_orient) ** 2)
                + 50.0 * torch.mean((transl - prev_transl) ** 2)
            )
            loss = 0.015 * l_2d + 8.0 * l_3d + l_temp
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([orient, transl, bpose], max_norm=0.8)
            opt.step()

        with torch.no_grad():
            self._global_orient = orient.detach()
            self._transl = transl.detach()
            self._body_pose = bpose.detach()
            out_final = body_model(
                betas=self._betas,
                global_orient=self._global_orient,
                transl=self._transl,
                body_pose=self._body_pose,
                return_verts=True,
            )
            v_new = out_final.vertices[0].detach().cpu().numpy().astype(np.float32) + self._surface_offset_86

        # Classify live_measured (2) vs temporally_tracked (1) vs prior_inferred_hidden (0)
        vis_np, _, _ = compute_visible_vertex_mask(v_new, self._faces, intr, 0.05)
        v_conf = np.zeros(v_new.shape[0], dtype=np.int32)
        v_conf[vis_np] = 1
        if np.any(vis_np):
            h, w = obs.clean_depth_m.shape
            zv = np.maximum(v_new[vis_np, 2], 0.2)
            pu = np.clip(np.rint(intr.fx * (v_new[vis_np, 0] / zv) + intr.cx).astype(int), 0, w - 1)
            pv = np.clip(np.rint(intr.fy * (v_new[vis_np, 1] / zv) + intr.cy).astype(int), 0, h - 1)
            has_d = obs.valid_depth_mask[pv, pu] & (np.abs(v_new[vis_np, 2] - obs.clean_depth_m[pv, pu]) <= 0.05)
            vis_idx = np.nonzero(vis_np)[0]
            v_conf[vis_idx[has_d]] = 2

        with self._lock:
            snap = LiveMeshSnapshot(
                vertices=v_new,
                faces=self._faces,
                vertex_confidence=v_conf,
                seq=self._latest_snapshot.seq + 1,
                timestamp=time.perf_counter(),
            )
            self._latest_snapshot = snap

        if self._perf is not None:
            self._perf.record_latency("mesh_tracking", (time.perf_counter() - t0) * 1000.0)
            self._perf.increment("mesh_updates")
        return snap

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            job = None
            with self._lock:
                if self._pending_input is not None:
                    job = self._pending_input
                    self._pending_input = None
            if job is None:
                time.sleep(0.01)
                continue
            try:
                self.step_once(job[0], job[1])
            except Exception as exc:
                logger.warning("Async mesh tracking step failed: %s", exc)
