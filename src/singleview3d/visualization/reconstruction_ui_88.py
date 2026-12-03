"""Phase 8.8: Integrated two-panel split-view reconstruction review interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import open3d as o3d

from singleview3d.reconstruction import MeshData, export_mesh_obj, export_mesh_ply
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel
from singleview3d.visualization.point_cloud_viewer import (
    compute_full_body_framing,
    to_open3d_display_coords,
)


@dataclass
class SplitViewUIState:
    """State for the two-panel reconstruction review UI."""

    session_id: str
    resolution_text: str
    capture_status: str
    render_mode: str = "smooth"  # smooth, wireframe, confidence
    show_diagnostic_pcd: bool = False  # Disabled by default per spec


def build_o3d_mesh_for_display(
    mesh: MeshData,
    surface_confidence: np.ndarray | None = None,
    render_mode: str = "smooth",
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray]:
    """Build upright smooth-shaded Open3D TriangleMesh with neutral or confidence colors."""
    v_disp, center = to_open3d_display_coords(mesh.vertices)
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(v_disp)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces.astype(np.int32))
    o3d_mesh.compute_vertex_normals()

    if render_mode == "confidence" and surface_confidence is not None:
        cols = np.zeros((v_disp.shape[0], 3), dtype=np.float64)
        cols[surface_confidence == 0] = [0.55, 0.60, 0.68]  # Prior-inferred
        cols[surface_confidence == 1] = [0.95, 0.64, 0.38]  # Partial observation
        cols[surface_confidence == 2] = [0.16, 0.62, 0.56]  # High-conf observed
    else:
        # Neutral warm-clay human surface appearance
        cols = np.full((v_disp.shape[0], 3), [0.78, 0.73, 0.69], dtype=np.float64)
    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(cols)
    return o3d_mesh, center


def render_split_view_screenshot_88(
    rgb_image: np.ndarray,
    mesh: MeshData,
    surface_confidence: np.ndarray,
    state: SplitViewUIState,
    out_path: Path,
    quality_summary: dict[str, Any] | None = None,
) -> Path:
    """Render a deterministic two-panel screenshot matching the split-view UI layout."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 7), dpi=130)
    # Left Panel: Exact captured RGB image
    ax_left = fig.add_subplot(1, 2, 1)
    ax_left.imshow(rgb_image)
    ax_left.set_title(
        f"Captured RGB | Session: {state.session_id}\n"
        f"Resolution: {state.resolution_text} | Status: {state.capture_status}",
        fontsize=9.5,
    )
    ax_left.axis("off")

    # Right Panel: Independent 3D SMPL-X mesh
    ax_right = fig.add_subplot(1, 2, 2, projection="3d")
    wire = state.render_mode == "wireframe"
    q_txt = ""
    if quality_summary:
        q_txt = (
            f"\nDepth MAE={quality_summary.get('depth_mae_m')}m | "
            f"NormalCons={quality_summary.get('normal_consistency')} | "
            f"VolChg={quality_summary.get('volume_change_pct')}%"
        )
    _plot_mesh_panel(
        ax_right,
        mesh.vertices,
        mesh.faces,
        wireframe=wire,
        elev=6,
        azim=-90,
        title=f"3D Reconstruction ({state.render_mode.title()}){q_txt}",
        y_down=True,
    )
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=130)
    plt.close(fig)
    return out_path


class SplitViewReconstructionUI:
    """Integrated single-window two-panel Open3D GUI for Phase 8.8 review."""

    def __init__(
        self,
        rgb_image: np.ndarray,
        mesh: MeshData,
        surface_confidence: np.ndarray,
        session_id: str,
        out_dir: Path,
        obs_points_cam: np.ndarray | None = None,
        obs_colors_rgb: np.ndarray | None = None,
        quality_summary: dict[str, Any] | None = None,
    ) -> None:
        self.rgb_image = rgb_image
        self.mesh = mesh
        self.surface_confidence = surface_confidence
        self.out_dir = out_dir
        self.obs_points_cam = obs_points_cam
        self.obs_colors_rgb = obs_colors_rgb
        self.quality_summary = quality_summary or {}
        h, w = rgb_image.shape[:2]
        self.state = SplitViewUIState(
            session_id=session_id,
            resolution_text=f"{w} x {h}",
            capture_status="Loaded (D455f Aligned RGB-D)",
        )
        self._scene: Any = None
        self._center: np.ndarray | None = None

    def export_obj(self, filename: str = "exported_mesh_88.obj") -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        p = self.out_dir / filename
        export_mesh_obj(self.mesh, p)
        return p

    def export_ply(self, filename: str = "exported_mesh_88.ply") -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        p = self.out_dir / filename
        export_mesh_ply(self.mesh, p)
        return p

    def launch(self) -> None:
        """Open the integrated two-panel Open3D GUI window."""
        gui = o3d.visualization.gui
        rendering = o3d.visualization.rendering

        app = gui.Application.instance
        app.initialize()
        win = app.create_window(f"SingleView3D Phase 8.8 — {self.state.session_id}", 1440, 820)

        em = win.theme.font_size
        root = gui.Horiz(0.5 * em, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))

        # LEFT PANEL: Captured RGB
        left_panel = gui.Vert(0.4 * em)
        left_panel.add_child(gui.Label(f"CAPTURED RGB | {self.state.session_id}"))
        left_panel.add_child(gui.Label(f"Resolution: {self.state.resolution_text} | Status: {self.state.capture_status}"))
        rgb_o3d = o3d.geometry.Image(np.ascontiguousarray(self.rgb_image))
        img_widget = gui.ImageWidget(rgb_o3d)
        left_panel.add_child(img_widget)

        # RIGHT PANEL: 3D Reconstruction + Controls
        right_panel = gui.Vert(0.4 * em)
        ctrl_row = gui.Horiz(0.35 * em)
        self._scene = gui.SceneWidget()
        self._scene.scene = rendering.Open3DScene(win.renderer)
        self._scene.scene.set_background([0.10, 0.11, 0.13, 1.0])
        self._scene.scene.scene.set_sun_light([-0.4, -0.6, -0.7], [1.0, 0.98, 0.95], 75000)
        self._scene.scene.scene.enable_sun_light(True)

        def _refresh_3d() -> None:
            sc = self._scene.scene
            for name in ("smplx_mesh", "smplx_wire", "diag_pcd"):
                if sc.has_geometry(name):
                    sc.remove_geometry(name)
            o3d_m, center = build_o3d_mesh_for_display(
                self.mesh, self.surface_confidence, self.state.render_mode
            )
            self._center = center
            mat = rendering.MaterialRecord()
            mat.shader = "defaultLit"
            mat.base_roughness = 0.65
            sc.add_geometry("smplx_mesh", o3d_m, mat)

            if self.state.render_mode == "wireframe":
                ls = o3d.geometry.LineSet.create_from_triangle_mesh(o3d_m)
                ls.paint_uniform_color([0.12, 0.85, 0.55])
                lmat = rendering.MaterialRecord()
                lmat.shader = "unlitLine"
                lmat.line_width = 1.2
                sc.add_geometry("smplx_wire", ls, lmat)

            if self.state.show_diagnostic_pcd and self.obs_points_cam is not None and self.obs_points_cam.shape[0] > 0:
                pts_d, _ = to_open3d_display_coords(self.obs_points_cam, center=center)
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts_d)
                if self.obs_colors_rgb is not None:
                    pcd.colors = o3d.utility.Vector3dVector(self.obs_colors_rgb.astype(np.float64) / 255.0)
                pmat = rendering.MaterialRecord()
                pmat.shader = "defaultUnlit"
                pmat.point_size = 3.0
                sc.add_geometry("diag_pcd", pcd, pmat)

        def _reset_cam() -> None:
            v_d, _ = to_open3d_display_coords(self.mesh.vertices, center=self._center)
            framing = compute_full_body_framing(v_d, preset="front", viewport_width=720, viewport_height=720)
            bounds = self._scene.scene.bounding_box
            self._scene.setup_camera(60.0, bounds, framing["lookat"])

        def _on_mode(mode: str) -> Any:
            def _cb() -> None:
                self.state.render_mode = mode
                _refresh_3d()
            return _cb

        def _on_pcd() -> None:
            self.state.show_diagnostic_pcd = not self.state.show_diagnostic_pcd
            _refresh_3d()

        for label, cb in (
            ("Smooth Mesh", _on_mode("smooth")),
            ("Wireframe", _on_mode("wireframe")),
            ("Confidence Map", _on_mode("confidence")),
            ("Toggle Point Cloud", _on_pcd),
            ("Reset 3D View", _reset_cam),
            ("Export OBJ", lambda: self.export_obj()),
            ("Export PLY", lambda: self.export_ply()),
        ):
            b = gui.Button(label)
            b.set_on_clicked(cb)
            ctrl_row.add_child(b)

        q_lbl = gui.Label(
            f"Quality: Depth MAE={self.quality_summary.get('depth_mae_m')}m | "
            f"NormalCons={self.quality_summary.get('normal_consistency')} | "
            f"Degenerate={self.quality_summary.get('degenerate_triangles')}"
        )
        right_panel.add_child(ctrl_row)
        right_panel.add_child(q_lbl)
        right_panel.add_child(self._scene)

        root.add_child(left_panel)
        root.add_child(right_panel)
        win.add_child(root)
        _refresh_3d()
        _reset_cam()
        app.run()
