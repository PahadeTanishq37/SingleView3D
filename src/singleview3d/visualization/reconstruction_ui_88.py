"""Phase 8.8: Integrated two-panel split-view reconstruction review interface."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import open3d as o3d

from singleview3d.geometry.rgbd_point_cloud_89 import export_rgbd_point_cloud_ply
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
    render_mode: str = "smooth"  # smooth, wireframe, confidence, point_cloud
    show_diagnostic_pcd: bool = False  # Disabled by default per spec
    pcd_variant: str = "filtered"  # filtered or raw
    point_size: float = 4.2
    show_seg_mask: bool = False
    camera_preset: str = "front"
    framing_margin: float = 0.14


_LOGGER = logging.getLogger(__name__)


def _parse_vec3(val: Any, name: str) -> list[float]:
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid camera vector '{name}': expected 3 finite floats, got {val!r}")
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def validate_camera_framing(framing: dict[str, Any], default_distance: float = 2.2) -> dict[str, Any]:
    """Validate framing dict and supply safe logged fallbacks for incomplete presets."""
    if not isinstance(framing, dict):
        raise ValueError(f"Camera framing must be a dict, got {type(framing).__name__}")

    out = dict(framing)
    if "lookat" not in out or out["lookat"] is None:
        fallback_la = out.get("center", [0.0, 0.0, 0.0])
        _LOGGER.warning("Camera framing missing 'lookat'; using fallback %s", fallback_la)
        lookat = _parse_vec3(fallback_la, "lookat")
    else:
        lookat = _parse_vec3(out["lookat"], "lookat")

    if "up" not in out or out["up"] is None:
        _LOGGER.warning("Camera framing missing 'up'; using upright default [0.0, 1.0, 0.0]")
        up = [0.0, 1.0, 0.0]
    else:
        up = _parse_vec3(out["up"], "up")

    if "eye" not in out or out["eye"] is None:
        dist = float(out.get("optimal_distance_m", default_distance))
        if not np.isfinite(dist) or dist <= 1e-4:
            dist = default_distance
        front_raw = out.get("front", [0.0, 0.0, 1.0])
        front = np.asarray(_parse_vec3(front_raw, "front"), dtype=np.float64)
        fnorm = float(np.linalg.norm(front))
        front = front / fnorm if fnorm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        eye = (np.asarray(lookat, dtype=np.float64) + front * dist).tolist()
        _LOGGER.warning("Camera framing missing 'eye'; derived eye=%s from lookat/front/distance", eye)
    else:
        eye = _parse_vec3(out["eye"], "eye")

    if float(np.linalg.norm(np.asarray(eye) - np.asarray(lookat))) < 1e-6:
        raise ValueError(f"Invalid camera configuration: eye {eye} coincides with lookat {lookat}")

    out["lookat"] = lookat
    out["eye"] = eye
    out["up"] = up
    return out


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
        raw_points_cam: np.ndarray | None = None,
        raw_colors_rgb: np.ndarray | None = None,
        foreground_mask: np.ndarray | None = None,
        default_mode: str = "smooth",
    ) -> None:
        self.rgb_image = rgb_image
        self.mesh = mesh
        self.surface_confidence = surface_confidence
        self.out_dir = out_dir
        self.obs_points_cam = obs_points_cam
        self.obs_colors_rgb = obs_colors_rgb
        self.raw_points_cam = raw_points_cam
        self.raw_colors_rgb = raw_colors_rgb
        self.foreground_mask = foreground_mask
        self.quality_summary = quality_summary or {}
        h, w = rgb_image.shape[:2]
        self.state = SplitViewUIState(
            session_id=session_id,
            resolution_text=f"{w} x {h}",
            capture_status="Loaded (D455f Aligned RGB-D)",
            render_mode=default_mode,
        )
        self._scene: Any = None
        self._center: np.ndarray | None = None

    def compute_camera_framing(
        self,
        preset: str | None = None,
        viewport_width: int = 840,
        viewport_height: int = 720,
    ) -> dict[str, Any]:
        """Compute and validate auto-fit camera framing for the active geometry."""
        if preset is not None:
            self.state.camera_preset = preset
        if self.state.render_mode == "point_cloud":
            pts = (
                self.raw_points_cam
                if self.state.pcd_variant == "raw" and self.raw_points_cam is not None
                else self.obs_points_cam
            )
            if pts is not None and pts.shape[0] > 0:
                ref_pts, _ = to_open3d_display_coords(pts, center=self._center)
            else:
                ref_pts, _ = to_open3d_display_coords(self.mesh.vertices, center=self._center)
        else:
            ref_pts, _ = to_open3d_display_coords(self.mesh.vertices, center=self._center)

        target_fill = float(np.clip(1.0 - float(self.state.framing_margin), 0.45, 0.94))
        raw_framing = compute_full_body_framing(
            ref_pts,
            preset=self.state.camera_preset,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            vfov_deg=60.0,
            target_fill=target_fill,
        )
        return validate_camera_framing(raw_framing)

    def reset_camera_view(self, viewport_width: int = 840, viewport_height: int = 720) -> dict[str, Any]:
        """Restore the automatically fitted upright front view."""
        return self.compute_camera_framing(
            preset="front",
            viewport_width=viewport_width,
            viewport_height=viewport_height,
        )

    def export_point_cloud_ply(self, filename: str = "rgb_point_cloud_89.ply") -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pts = self.raw_points_cam if self.state.pcd_variant == "raw" and self.raw_points_cam is not None else self.obs_points_cam
        cols = self.raw_colors_rgb if self.state.pcd_variant == "raw" and self.raw_colors_rgb is not None else self.obs_colors_rgb
        if pts is None or cols is None:
            raise ValueError("No point cloud data available to export.")
        return export_rgbd_point_cloud_ply(pts, cols, self.out_dir / filename)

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

        # LEFT PANEL: Captured RGB (+ optional segmentation mask overlay)
        left_panel = gui.Vert(0.4 * em)
        left_panel.add_child(gui.Label(f"CAPTURED RGB | {self.state.session_id}"))
        left_panel.add_child(gui.Label(f"Resolution: {self.state.resolution_text} | Status: {self.state.capture_status}"))

        def _build_left_image() -> np.ndarray:
            img = self.rgb_image.copy()
            if self.state.show_seg_mask and self.foreground_mask is not None:
                fg = np.asarray(self.foreground_mask, dtype=bool)
                bg = ~fg
                img_f = img.astype(np.float32)
                img_f[bg] = img_f[bg] * 0.28
                img_f[fg, 1] = np.clip(img_f[fg, 1] * 0.85 + 38.0, 0, 255)
                img = img_f.astype(np.uint8)
            h_i, w_i = img.shape[:2]
            if w_i > 540:
                new_h = max(1, int(round(h_i * (540.0 / w_i))))
                img = cv2.resize(img, (540, new_h), interpolation=cv2.INTER_AREA)
            return img

        rgb_o3d = o3d.geometry.Image(np.ascontiguousarray(_build_left_image()))
        img_widget = gui.ImageWidget(rgb_o3d)
        left_panel.add_child(img_widget)

        def _on_toggle_seg_mask() -> None:
            self.state.show_seg_mask = not self.state.show_seg_mask
            img_widget.update_image(o3d.geometry.Image(np.ascontiguousarray(_build_left_image())))

        if self.foreground_mask is not None:
            seg_btn = gui.Button("Toggle Seg Mask")
            seg_btn.set_on_clicked(_on_toggle_seg_mask)
            left_panel.add_child(seg_btn)

        # RIGHT PANEL: 3D Reconstruction + Controls
        right_panel = gui.Vert(0.4 * em)
        ctrl_row = gui.Horiz(0.35 * em)
        pcd_row = gui.Horiz(0.35 * em)
        export_row = gui.Horiz(0.35 * em)
        self._scene = gui.SceneWidget()
        self._scene.scene = rendering.Open3DScene(win.renderer)
        self._scene.scene.set_background([0.03, 0.03, 0.04, 1.0])
        self._scene.scene.scene.set_sun_light([-0.4, -0.6, -0.7], [1.0, 0.98, 0.95], 75000)
        self._scene.scene.scene.enable_sun_light(True)

        def _active_pcd() -> tuple[np.ndarray | None, np.ndarray | None]:
            if self.state.pcd_variant == "raw" and self.raw_points_cam is not None:
                return self.raw_points_cam, self.raw_colors_rgb
            return self.obs_points_cam, self.obs_colors_rgb

        def _refresh_3d() -> None:
            sc = self._scene.scene
            for name in ("smplx_mesh", "smplx_wire", "diag_pcd"):
                if sc.has_geometry(name):
                    sc.remove_geometry(name)

            if self.state.render_mode == "point_cloud":
                sc.set_background([0.03, 0.03, 0.04, 1.0])
                pts, cols = _active_pcd()
                if pts is not None and pts.shape[0] > 0:
                    pts_d, center = to_open3d_display_coords(pts)
                    self._center = center
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts_d)
                    if cols is not None:
                        pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
                    pmat = rendering.MaterialRecord()
                    pmat.shader = "defaultUnlit"
                    pmat.point_size = float(self.state.point_size)
                    sc.add_geometry("diag_pcd", pcd, pmat)
                return

            sc.set_background([0.10, 0.11, 0.13, 1.0])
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

            if self.state.show_diagnostic_pcd:
                pts, cols = _active_pcd()
                if pts is not None and pts.shape[0] > 0:
                    pts_d, _ = to_open3d_display_coords(pts, center=center)
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts_d)
                    if cols is not None:
                        pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
                    pmat = rendering.MaterialRecord()
                    pmat.shader = "defaultUnlit"
                    pmat.point_size = float(self.state.point_size)
                    sc.add_geometry("diag_pcd", pcd, pmat)

        def _apply_camera(preset: str | None = None) -> None:
            vw = int(self._scene.frame.width) if self._scene.frame.width > 10 else 840
            vh = int(self._scene.frame.height) if self._scene.frame.height > 10 else 720
            framing = self.compute_camera_framing(preset=preset, viewport_width=vw, viewport_height=vh)
            bounds = self._scene.scene.bounding_box
            self._scene.setup_camera(60.0, bounds, framing["lookat"])
            self._scene.look_at(framing["lookat"], framing["eye"], framing["up"])

        def _on_mode(mode: str) -> Any:
            def _cb() -> None:
                self.state.render_mode = mode
                _refresh_3d()
                _apply_camera()
            return _cb

        def _on_pcd_overlay() -> None:
            self.state.show_diagnostic_pcd = not self.state.show_diagnostic_pcd
            _refresh_3d()

        def _on_toggle_raw_filtered() -> None:
            self.state.pcd_variant = "raw" if self.state.pcd_variant == "filtered" else "filtered"
            _refresh_3d()

        def _on_pt_size(delta: float) -> Any:
            def _cb() -> None:
                self.state.point_size = float(np.clip(self.state.point_size + delta, 1.5, 12.0))
                _refresh_3d()
            return _cb

        for label, cb in (
            ("RGB Point Cloud", _on_mode("point_cloud")),
            ("Smooth Mesh", _on_mode("smooth")),
            ("Wireframe", _on_mode("wireframe")),
            ("Confidence Map", _on_mode("confidence")),
            ("Toggle Point Cloud", _on_pcd_overlay),
        ):
            b = gui.Button(label)
            b.set_on_clicked(cb)
            ctrl_row.add_child(b)

        for label, cb in (
            ("Raw / Filtered", _on_toggle_raw_filtered),
            ("Pt -", _on_pt_size(-0.8)),
            ("Pt +", _on_pt_size(0.8)),
            ("Front", lambda: _apply_camera("front")),
            ("Side", lambda: _apply_camera("side")),
            ("Rear", lambda: _apply_camera("rear")),
            ("Reset View", lambda: _apply_camera("front")),
        ):
            b = gui.Button(label)
            b.set_on_clicked(cb)
            pcd_row.add_child(b)

        for label, cb in (
            ("Export Cloud PLY", lambda: self.export_point_cloud_ply()),
            ("Export Mesh PLY", lambda: self.export_ply()),
            ("Export OBJ", lambda: self.export_obj()),
        ):
            b = gui.Button(label)
            b.set_on_clicked(cb)
            export_row.add_child(b)

        q_lbl = gui.Label(
            f"Quality: Depth MAE={self.quality_summary.get('depth_mae_m')}m | "
            f"NormalCons={self.quality_summary.get('normal_consistency')} | "
            f"Degenerate={self.quality_summary.get('degenerate_triangles')}"
        )
        right_panel.add_child(ctrl_row)
        right_panel.add_child(pcd_row)
        right_panel.add_child(export_row)
        right_panel.add_child(q_lbl)
        right_panel.add_child(self._scene)

        root.add_child(left_panel)
        root.add_child(right_panel)
        win.add_child(root)
        _refresh_3d()
        _apply_camera()
        app.run()
