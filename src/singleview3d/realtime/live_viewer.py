"""Live Open3D viewer for Phase 8.7 real-time point-cloud and tracked SMPL-X mesh."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import open3d as o3d

from singleview3d.realtime.mesh_tracker import LiveMeshSnapshot
from singleview3d.realtime.observation_processor import LiveObservation
from singleview3d.realtime.perf_monitor import PerformanceMonitor
from singleview3d.visualization.point_cloud_viewer import (
    compute_adaptive_point_size,
    compute_full_body_framing,
    to_open3d_display_coords,
)


@dataclass
class LiveViewerState:
    """Mutable display state for Phase 8.7 live Open3D viewer."""

    mode: str = "combined"  # observed, mesh, combined, confidence
    wireframe: bool = False
    inspection_mode: str = "full_body"
    should_exit: bool = False
    reset_requested: bool = True


class LiveOpen3DViewer:
    """Non-blocking Open3D visualizer with Phase 8.3 framing & adaptive point sizing."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 800,
        perf: PerformanceMonitor | None = None,
    ) -> None:
        self._width = width
        self._height = height
        self._perf = perf
        self.state = LiveViewerState()
        self._vis: Any = None
        self._obs_pcd = o3d.geometry.PointCloud()
        self._mesh_o3d = o3d.geometry.TriangleMesh()
        self._wire_o3d = o3d.geometry.LineSet()
        self._last_mesh_seq: int = -1
        self._display_center: np.ndarray | None = None
        self._display_verts: np.ndarray | None = None

    def open(self, initial_mesh: LiveMeshSnapshot) -> None:
        self._vis = o3d.visualization.VisualizerWithKeyCallback()
        self._vis.create_window("SingleView3D — Phase 8.7 Live Reconstruction", self._width, self._height)
        opt = self._vis.get_render_option()
        opt.background_color = np.array([0.08, 0.09, 0.11])
        opt.point_size = 3.2

        self._update_mesh_geometry(initial_mesh)
        self._vis.add_geometry(self._obs_pcd)
        self._vis.add_geometry(self._mesh_o3d)
        self._vis.add_geometry(self._wire_o3d)

        def _set_mode(mode: str) -> Any:
            def _cb(_vis: Any) -> bool:
                self.state.mode = mode
                return False
            return _cb

        def _toggle_wire(_vis: Any) -> bool:
            self.state.wireframe = not self.state.wireframe
            return False

        def _fit_full(_vis: Any) -> bool:
            self.state.inspection_mode = "full_body"
            self.state.reset_requested = True
            return False

        def _toggle_inspect(_vis: Any) -> bool:
            self.state.inspection_mode = "detail" if self.state.inspection_mode == "full_body" else "full_body"
            self.state.reset_requested = True
            return False

        def _reset_cam(_vis: Any) -> bool:
            self.state.reset_requested = True
            return False

        def _quit(_vis: Any) -> bool:
            self.state.should_exit = True
            return False

        self._vis.register_key_callback(ord("1"), _set_mode("observed"))
        self._vis.register_key_callback(ord("2"), _set_mode("mesh"))
        self._vis.register_key_callback(ord("3"), _set_mode("combined"))
        self._vis.register_key_callback(ord("4"), _set_mode("confidence"))
        self._vis.register_key_callback(ord("W"), _toggle_wire)
        self._vis.register_key_callback(ord("F"), _fit_full)
        self._vis.register_key_callback(ord("T"), _toggle_inspect)
        self._vis.register_key_callback(ord("R"), _reset_cam)
        self._vis.register_key_callback(ord("Q"), _quit)

    def _update_mesh_geometry(self, snap: LiveMeshSnapshot) -> None:
        v_vis, center = to_open3d_display_coords(snap.vertices, center=self._display_center)
        self._display_center = center
        self._display_verts = v_vis
        self._mesh_o3d.vertices = o3d.utility.Vector3dVector(v_vis)
        self._mesh_o3d.triangles = o3d.utility.Vector3iVector(snap.faces.astype(np.int32))
        self._mesh_o3d.compute_vertex_normals()

        if self.state.mode == "confidence":
            cols = np.zeros((v_vis.shape[0], 3), dtype=np.float64)
            cols[snap.vertex_confidence == 0] = [0.55, 0.60, 0.68]  # Prior-inferred
            cols[snap.vertex_confidence == 1] = [0.95, 0.64, 0.38]  # Temporally tracked
            cols[snap.vertex_confidence == 2] = [0.16, 0.62, 0.56]  # Live measured
        else:
            cols = np.full((v_vis.shape[0], 3), [0.68, 0.74, 0.82], dtype=np.float64)
        self._mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(cols)

        if self.state.wireframe:
            self._wire_o3d = o3d.geometry.LineSet.create_from_triangle_mesh(self._mesh_o3d)
            self._wire_o3d.paint_uniform_color([0.15, 0.85, 0.55])
        else:
            self._wire_o3d.points = o3d.utility.Vector3dVector(np.empty((0, 3)))
            self._wire_o3d.lines = o3d.utility.Vector2iVector(np.empty((0, 2), dtype=np.int32))

        self._last_mesh_seq = snap.seq

    def update_and_render(self, obs: LiveObservation | None, mesh_snap: LiveMeshSnapshot) -> bool:
        """Update Open3D buffers and poll events/render non-blockingly."""
        if self._vis is None or self.state.should_exit:
            return False

        t_buf0 = time.perf_counter()
        if obs is not None and self.state.mode in ("observed", "combined"):
            pts_v, _ = to_open3d_display_coords(obs.points_cam, center=self._display_center)
            self._obs_pcd.points = o3d.utility.Vector3dVector(pts_v)
            self._obs_pcd.colors = o3d.utility.Vector3dVector(obs.colors_rgb.astype(np.float64) / 255.0)
            self._vis.update_geometry(self._obs_pcd)
        elif self.state.mode not in ("observed", "combined"):
            self._obs_pcd.points = o3d.utility.Vector3dVector(np.empty((0, 3)))
            self._vis.update_geometry(self._obs_pcd)

        if mesh_snap.seq != self._last_mesh_seq or self.state.mode in ("mesh", "combined", "confidence"):
            if self.state.mode in ("mesh", "combined", "confidence"):
                self._update_mesh_geometry(mesh_snap)
            else:
                self._mesh_o3d.vertices = o3d.utility.Vector3dVector(np.empty((0, 3)))
                self._mesh_o3d.triangles = o3d.utility.Vector3iVector(np.empty((0, 3), dtype=np.int32))
            self._vis.update_geometry(self._mesh_o3d)
            self._vis.update_geometry(self._wire_o3d)

        if self._perf is not None:
            self._perf.record_latency("point_cloud_buffer_update", (time.perf_counter() - t_buf0) * 1000.0)

        t_r0 = time.perf_counter()
        if self.state.reset_requested and self._display_verts is not None:
            framing = compute_full_body_framing(
                self._display_verts, preset="front", viewport_width=self._width, viewport_height=self._height
            )
            ctr = self._vis.get_view_control()
            ctr.set_lookat(framing["lookat"].tolist())
            ctr.set_front(framing["front"].tolist())
            ctr.set_up(framing["up"].tolist())
            zoom_val = float(framing.get("zoom", 0.75))
            ctr.set_zoom(zoom_val if self.state.inspection_mode == "full_body" else max(0.35, zoom_val * 0.6))
            dist_m = float(framing.get("distance_m", 2.2))
            self._vis.get_render_option().point_size = compute_adaptive_point_size(
                dist_m, dist_m, density=25_000
            )
            self.state.reset_requested = False

        alive = self._vis.poll_events()
        self._vis.update_renderer()
        if self._perf is not None:
            self._perf.record_latency("rendering", (time.perf_counter() - t_r0) * 1000.0)
        return bool(alive) and not self.state.should_exit

    def close(self) -> None:
        if self._vis is not None:
            self._vis.destroy_window()
            self._vis = None
