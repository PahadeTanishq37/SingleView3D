"""Phase 8.9 Part E: Identity-preserving two-panel reconstruction review interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import open3d as o3d

from singleview3d.geometry.texture_projection_89 import (
    TexturedMeshResult89,
    export_textured_mesh_obj,
    export_textured_mesh_ply,
)
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel
from singleview3d.visualization.point_cloud_viewer import (
    compute_full_body_framing,
    to_open3d_display_coords,
)


@dataclass
class SplitViewUI89State:
    """Display state for Phase 8.9 two-panel UI (RGB-Textured Mesh default)."""

    session_id: str
    resolution_text: str
    capture_status: str
    render_mode: str = "textured"  # textured (default), smooth, point_cloud, confidence, wireframe


def build_o3d_mesh_89(
    tex_res: TexturedMeshResult89,
    surface_confidence: np.ndarray,
    render_mode: str = "textured",
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray]:
    """Build upright Open3D TriangleMesh with RGB texture, smooth neutral, or confidence colors."""
    v_disp, center = to_open3d_display_coords(tex_res.mesh.vertices)
    o3d_m = o3d.geometry.TriangleMesh()
    o3d_m.vertices = o3d.utility.Vector3dVector(v_disp)
    o3d_m.triangles = o3d.utility.Vector3iVector(tex_res.mesh.faces.astype(np.int32))
    o3d_m.compute_vertex_normals()

    if render_mode == "textured":
        cols = tex_res.vertex_colors_rgb.astype(np.float64) / 255.0
    elif render_mode == "confidence":
        cols = np.zeros((v_disp.shape[0], 3), dtype=np.float64)
        cols[surface_confidence == 0] = [0.55, 0.60, 0.68]
        cols[surface_confidence == 1] = [0.95, 0.64, 0.38]
        cols[surface_confidence == 2] = [0.16, 0.62, 0.56]
    else:
        cols = np.full((v_disp.shape[0], 3), [0.78, 0.73, 0.69], dtype=np.float64)
    o3d_m.vertex_colors = o3d.utility.Vector3dVector(cols)
    return o3d_m, center


def render_split_view_89_screenshot(
    rgb_image: np.ndarray,
    tex_res: TexturedMeshResult89,
    roi_bbox: tuple[int, int, int, int],
    state: SplitViewUI89State,
    out_path: Path,
) -> Path:
    """Render deterministic two-panel screenshot (Left=RGB+Face ROI, Right=Textured 3D Mesh)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 7), dpi=130)
    ax_l = fig.add_subplot(1, 2, 1)
    ax_l.imshow(rgb_image)
    x0, y0, x1, y1 = roi_bbox
    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#00e678", linewidth=1.8)
    ax_l.add_patch(rect)
    ax_l.set_title(
        f"Captured RGB | {state.session_id} ({state.resolution_text})\n"
        f"Status: {state.capture_status} | Green Box = Face ROI",
        fontsize=9,
    )
    ax_l.axis("off")

    ax_r = fig.add_subplot(1, 2, 2, projection="3d")
    verts = tex_res.mesh.vertices
    if state.render_mode == "textured":
        c01 = tex_res.vertex_colors_rgb.astype(np.float32) / 255.0
        ax_r.scatter(verts[:, 0], verts[:, 2], -verts[:, 1], c=c01, s=2.8)
        ax_r.view_init(elev=6, azim=-90)
        ax_r.set_xlabel("X (m)"); ax_r.set_ylabel("Z (m)"); ax_r.set_zlabel("-Y_cam (m)")
        ax_r.set_title(
            f"RGB-Textured 3D Reconstruction\n"
            f"(Visible RGB Coverage={tex_res.stats['visible_rgb_coverage_pct']}%)",
            fontsize=9,
        )
    else:
        _plot_mesh_panel(
            ax_r, verts, tex_res.mesh.faces, wireframe=(state.render_mode == "wireframe"),
            elev=6, azim=-90, title=f"3D Reconstruction ({state.render_mode.title()})", y_down=True,
        )
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=130)
    plt.close(fig)
    return out_path


class SplitViewReconstructionUI89:
    """Integrated two-panel Open3D GUI with RGB-textured mesh default and Face ROI preview."""

    def __init__(
        self,
        rgb_image: np.ndarray,
        tex_res: TexturedMeshResult89,
        surface_confidence: np.ndarray,
        roi_bbox: tuple[int, int, int, int],
        session_id: str,
        out_dir: Path,
        obs_points_cam: np.ndarray | None = None,
        obs_colors_rgb: np.ndarray | None = None,
    ) -> None:
        self.rgb_image = rgb_image
        self.tex_res = tex_res
        self.surface_confidence = surface_confidence
        self.roi_bbox = roi_bbox
        self.out_dir = out_dir
        self.obs_points_cam = obs_points_cam
        self.obs_colors_rgb = obs_colors_rgb
        h, w = rgb_image.shape[:2]
        self.state = SplitViewUI89State(
            session_id=session_id,
            resolution_text=f"{w} x {h}",
            capture_status="Loaded (D455f Aligned RGB-D)",
            render_mode="textured",
        )
        self._scene: Any = None
        self._center: np.ndarray | None = None

    def export_textured_obj(self, filename: str = "textured_mesh_89.obj") -> Path:
        return export_textured_mesh_obj(self.tex_res, self.out_dir / filename)

    def export_textured_ply(self, filename: str = "textured_mesh_89.ply") -> Path:
        return export_textured_mesh_ply(self.tex_res, self.out_dir / filename)

    def launch(self) -> None:
        gui = o3d.visualization.gui
        rendering = o3d.visualization.rendering

        app = gui.Application.instance
        app.initialize()
        win = app.create_window(f"SingleView3D Phase 8.9 — {self.state.session_id}", 1440, 820)
        em = win.theme.font_size
        root = gui.Horiz(0.5 * em, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))

        # LEFT PANEL: Original RGB + Face ROI preview
        left_panel = gui.Vert(0.4 * em)
        left_panel.add_child(gui.Label(f"CAPTURED RGB | {self.state.session_id} ({self.state.resolution_text})"))
        left_panel.add_child(gui.ImageWidget(o3d.geometry.Image(np.ascontiguousarray(self.rgb_image))))
        x0, y0, x1, y1 = self.roi_bbox
        face_crop = np.ascontiguousarray(self.rgb_image[max(0, y0):y1, max(0, x0):x1])
        if face_crop.size > 0:
            left_panel.add_child(gui.Label(f"Face ROI Preview ({x1 - x0}x{y1 - y0} px)"))
            left_panel.add_child(gui.ImageWidget(o3d.geometry.Image(face_crop)))

        # RIGHT PANEL: 3D Reconstruction
        right_panel = gui.Vert(0.4 * em)
        ctrl_row = gui.Horiz(0.35 * em)
        self._scene = gui.SceneWidget()
        self._scene.scene = rendering.Open3DScene(win.renderer)
        self._scene.scene.set_background([0.10, 0.11, 0.13, 1.0])
        self._scene.scene.scene.set_sun_light([-0.4, -0.6, -0.7], [1.0, 0.98, 0.95], 75000)
        self._scene.scene.scene.enable_sun_light(True)

        def _refresh_3d() -> None:
            sc = self._scene.scene
            for name in ("smplx_mesh", "smplx_wire", "obs_pcd"):
                if sc.has_geometry(name):
                    sc.remove_geometry(name)

            o3d_m, center = build_o3d_mesh_89(
                self.tex_res, self.surface_confidence, self.state.render_mode
            )
            self._center = center
            if self.state.render_mode == "point_cloud":
                if self.obs_points_cam is not None and self.obs_points_cam.shape[0] > 0:
                    pts_d, _ = to_open3d_display_coords(self.obs_points_cam, center=center)
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts_d)
                    if self.obs_colors_rgb is not None:
                        pcd.colors = o3d.utility.Vector3dVector(self.obs_colors_rgb.astype(np.float64) / 255.0)
                    pmat = rendering.MaterialRecord()
                    pmat.shader = "defaultUnlit"
                    pmat.point_size = 3.2
                    sc.add_geometry("obs_pcd", pcd, pmat)
                return

            mat = rendering.MaterialRecord()
            mat.shader = "defaultLit"
            mat.base_roughness = 0.72
            sc.add_geometry("smplx_mesh", o3d_m, mat)

            if self.state.render_mode == "wireframe":
                ls = o3d.geometry.LineSet.create_from_triangle_mesh(o3d_m)
                ls.paint_uniform_color([0.12, 0.85, 0.55])
                lmat = rendering.MaterialRecord()
                lmat.shader = "unlitLine"
                lmat.line_width = 1.2
                sc.add_geometry("smplx_wire", ls, lmat)

        def _reset_cam() -> None:
            v_d, _ = to_open3d_display_coords(self.tex_res.mesh.vertices, center=self._center)
            framing = compute_full_body_framing(v_d, preset="front", viewport_width=720, viewport_height=720)
            self._scene.setup_camera(60.0, self._scene.scene.bounding_box, framing["lookat"])

        def _on_mode(mode: str) -> Any:
            def _cb() -> None:
                self.state.render_mode = mode
                _refresh_3d()
            return _cb

        for label, cb in (
            ("RGB-Textured Mesh", _on_mode("textured")),
            ("Smooth Shaded", _on_mode("smooth")),
            ("RGB Point Cloud", _on_mode("point_cloud")),
            ("Confidence Map", _on_mode("confidence")),
            ("Wireframe", _on_mode("wireframe")),
            ("Reset View", _reset_cam),
            ("Export OBJ", lambda: self.export_textured_obj()),
            ("Export PLY", lambda: self.export_textured_ply()),
        ):
            b = gui.Button(label)
            b.set_on_clicked(cb)
            ctrl_row.add_child(b)

        right_panel.add_child(ctrl_row)
        right_panel.add_child(self._scene)
        root.add_child(left_panel)
        root.add_child(right_panel)
        win.add_child(root)
        _refresh_3d()
        _reset_cam()
        app.run()
