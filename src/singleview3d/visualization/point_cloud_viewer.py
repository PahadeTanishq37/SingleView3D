"""Phase 8.2 & 8.3: Interactive Open3D viewer with adaptive point rendering & framing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import trimesh

from singleview3d.reconstruction.mesh_data import GeometryMesh, load_obj_geometry

BACKGROUND_COLORS: dict[str, tuple[float, float, float]] = {
    "dark": (0.08, 0.09, 0.11),
    "light": (0.95, 0.96, 0.97),
    "slate": (0.20, 0.24, 0.29),
}
BACKGROUND_ORDER: tuple[str, ...] = ("dark", "light", "slate")
DENSITY_PRESETS: tuple[int, ...] = (100_000, 50_000, 25_000)

CAMERA_PRESETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "front": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "rear": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "side": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "top": ((0.0, 1.0, 0.01), (0.0, 0.0, -1.0)),
    "bottom": ((0.0, -1.0, 0.01), (0.0, 0.0, 1.0)),
}

DISPLAY_MODES: dict[str, dict[str, bool]] = {
    "observed": {"obs": True, "rec": False, "sup": False, "inf": False, "mesh": False, "wire": False},
    "reconstructed": {"obs": False, "rec": True, "sup": False, "inf": False, "mesh": False, "wire": False},
    "overlay": {"obs": True, "rec": True, "sup": False, "inf": False, "mesh": False, "wire": False},
    "observed_supported": {"obs": False, "rec": False, "sup": True, "inf": False, "mesh": False, "wire": False},
    "inferred": {"obs": False, "rec": False, "sup": False, "inf": True, "mesh": False, "wire": False},
    "solid_mesh": {"obs": False, "rec": False, "sup": False, "inf": False, "mesh": True, "wire": False},
    "wireframe": {"obs": False, "rec": False, "sup": False, "inf": False, "mesh": False, "wire": True},
    "full": {"obs": False, "rec": True, "sup": False, "inf": False, "mesh": False, "wire": True},
}


@dataclass
class ViewerState:
    """Mutable layer, inspection-mode, and rendering state for the Open3D viewer."""

    show_observed: bool = False
    show_reconstructed: bool = True
    show_observed_supported: bool = False
    show_inferred: bool = False
    show_solid_mesh: bool = False
    show_wireframe: bool = True
    point_size: float = 3.2
    point_size_offset: float = 0.0
    auto_point_size: bool = True
    inspection_mode: str = "full_body"  # "full_body" or "detail"
    background: str = "dark"
    density: int = 100_000
    preset: str = "front"

    def apply_mode(self, mode: str) -> None:
        if mode not in DISPLAY_MODES:
            raise ValueError(f"Unknown display mode '{mode}'. Valid: {tuple(DISPLAY_MODES)}")
        cfg = DISPLAY_MODES[mode]
        self.show_observed = cfg["obs"]
        self.show_reconstructed = cfg["rec"]
        self.show_observed_supported = cfg["sup"]
        self.show_inferred = cfg["inf"]
        self.show_solid_mesh = cfg["mesh"]
        self.show_wireframe = cfg["wire"]

    def adjust_point_size(self, delta: float, min_size: float = 1.0, max_size: float = 15.0) -> float:
        self.point_size_offset = float(np.clip(self.point_size_offset + delta, -4.0, 8.0))
        self.point_size = float(np.clip(self.point_size + delta, min_size, max_size))
        return self.point_size

    def toggle_inspection_mode(self) -> str:
        self.inspection_mode = "detail" if self.inspection_mode == "full_body" else "full_body"
        return self.inspection_mode

    def cycle_background(self) -> str:
        idx = BACKGROUND_ORDER.index(self.background) if self.background in BACKGROUND_ORDER else 0
        self.background = BACKGROUND_ORDER[(idx + 1) % len(BACKGROUND_ORDER)]
        return self.background

    def cycle_density(self) -> int:
        idx = DENSITY_PRESETS.index(self.density) if self.density in DENSITY_PRESETS else 0
        self.density = DENSITY_PRESETS[(idx + 1) % len(DENSITY_PRESETS)]
        return self.density


def to_open3d_display_coords(
    points: np.ndarray,
    center: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert RealSense camera coords (+X right, +Y down, +Z forward) to upright Open3D display."""
    if points.shape[0] == 0:
        c = np.zeros(3, dtype=np.float64) if center is None else center
        return np.empty((0, 3), dtype=np.float64), c
    disp = np.stack((points[:, 0], -points[:, 1], -points[:, 2]), axis=-1).astype(np.float64)
    if center is None:
        mins = np.min(disp, axis=0)
        maxs = np.max(disp, axis=0)
        center = 0.5 * (mins + maxs)
    return disp - center, center


def compute_full_body_framing(
    display_points: np.ndarray,
    preset: str = "front",
    viewport_width: int = 1280,
    viewport_height: int = 840,
    vfov_deg: float = 60.0,
    target_fill: float = 0.80,
    front_override: np.ndarray | None = None,
    up_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute camera distance & Open3D zoom targeting ~75-85% viewport height."""
    if preset not in CAMERA_PRESETS and front_override is None:
        raise ValueError(f"Unknown camera preset '{preset}'.")
    if display_points.shape[0] == 0:
        mins = np.array([-0.5, -0.9, -0.3], dtype=np.float64)
        maxs = np.array([0.5, 0.9, 0.3], dtype=np.float64)
    else:
        mins = np.min(display_points, axis=0)
        maxs = np.max(display_points, axis=0)

    center = 0.5 * (mins + maxs)
    extent = np.maximum(maxs - mins, 1e-4)

    if front_override is not None and up_override is not None:
        f_vec = np.asarray(front_override, dtype=np.float64)
        u_vec = np.asarray(up_override, dtype=np.float64)
    else:
        f_t, u_t = CAMERA_PRESETS[preset]
        f_vec = np.array(f_t, dtype=np.float64)
        u_vec = np.array(u_t, dtype=np.float64)

    f_vec = f_vec / max(float(np.linalg.norm(f_vec)), 1e-8)
    r_vec = np.cross(u_vec, f_vec)
    if float(np.linalg.norm(r_vec)) < 1e-6:
        r_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        r_vec = r_vec / float(np.linalg.norm(r_vec))
    u_vec = np.cross(f_vec, r_vec)
    u_vec = u_vec / max(float(np.linalg.norm(u_vec)), 1e-8)

    proj_height = float(np.sum(np.abs(u_vec) * extent))
    proj_width = float(np.sum(np.abs(r_vec) * extent))

    aspect = max(float(viewport_width) / max(float(viewport_height), 1.0), 0.1)
    tan_half_vfov = float(np.tan(np.deg2rad(vfov_deg) * 0.5))
    fill = float(np.clip(target_fill, 0.40, 0.95))

    d_h = (0.5 * proj_height) / (fill * tan_half_vfov)
    d_w = (0.5 * proj_width) / (fill * tan_half_vfov * aspect)
    optimal_distance = max(d_h, d_w, 0.5)

    # Open3D's default ViewControl places distance ~ 1.65 * max(extent) at zoom=1.0
    base_o3d_dist = max(float(np.max(extent)) * 1.65, 0.5)
    zoom = float(np.clip(optimal_distance / base_o3d_dist, 0.30, 1.20))

    eye = center + f_vec * optimal_distance

    return {
        "bbox_min": mins,
        "bbox_max": maxs,
        "center": center,
        "extent": extent,
        "proj_height": proj_height,
        "proj_width": proj_width,
        "optimal_distance_m": optimal_distance,
        "min_distance_m": 0.25 * optimal_distance,
        "max_distance_m": 3.50 * optimal_distance,
        "lookat": center.tolist(),
        "eye": eye.tolist(),
        "front": f_vec.tolist(),
        "up": u_vec.tolist(),
        "zoom": zoom,
    }


def compute_bounding_box_and_camera(
    display_points: np.ndarray,
    preset: str = "front",
    viewport_width: int = 1280,
    viewport_height: int = 840,
) -> dict[str, Any]:
    """Compute centered bounding box and full-body framing parameters for a preset."""
    return compute_full_body_framing(
        display_points=display_points,
        preset=preset,
        viewport_width=viewport_width,
        viewport_height=viewport_height,
    )


def compute_adaptive_point_size(
    camera_distance_m: float,
    full_body_distance_m: float,
    density: int = 100_000,
    min_size: float = 1.5,
    max_size: float = 7.5,
    user_offset: float = 0.0,
) -> float:
    """Compute camera-distance- and density-aware point size without modifying geometry.

    - At full-body or zoomed-out distances, increases point size so the surface stays
      continuous and readable.
    - At close-up detail distances, reduces point size to prevent spherical overlap.
    """
    d_safe = max(float(camera_distance_m), 0.15)
    d_ref = max(float(full_body_distance_m), 0.30)
    density_scale = (100_000.0 / max(float(density), 10_000.0)) ** 0.35
    base_full_px = 3.2 * density_scale
    dist_ratio = d_safe / d_ref
    raw_size = base_full_px * (dist_ratio**0.65) + float(user_offset)
    return float(np.clip(raw_size, min_size, max_size))


def load_ply_points_and_colors(ply_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load XYZ points and normalized RGB colors [0, 1] from a PLY file."""
    if not ply_path.is_file():
        raise FileNotFoundError(f"PLY file not found: {ply_path}")
    pc = trimesh.load(str(ply_path), process=False)
    pts = np.asarray(pc.vertices, dtype=np.float32)
    if hasattr(pc, "colors") and pc.colors is not None and len(pc.colors) == len(pts):
        cols = np.asarray(pc.colors[:, :3], dtype=np.float32) / 255.0
    else:
        cols = np.full((pts.shape[0], 3), 0.7, dtype=np.float32)
    return pts, cols


def _subsample_for_density(
    pts: np.ndarray,
    cols: np.ndarray,
    target_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice pre-generated point arrays deterministically without resampling."""
    if pts.shape[0] <= target_count or target_count <= 0:
        return pts, cols
    idx = np.linspace(0, pts.shape[0] - 1, num=target_count, dtype=np.int64)
    return pts[idx], cols[idx]


def _make_o3d_pcd(points: np.ndarray, colors_01: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors_01, 0.0, 1.0).astype(np.float64))
    return pcd


def _make_o3d_mesh_and_wireframe(
    mesh: GeometryMesh,
    center: np.ndarray,
) -> tuple[o3d.geometry.TriangleMesh, o3d.geometry.LineSet]:
    disp_v, _ = to_open3d_display_coords(mesh.vertices, center=center)
    o3d_m = o3d.geometry.TriangleMesh()
    o3d_m.vertices = o3d.utility.Vector3dVector(disp_v)
    o3d_m.triangles = o3d.utility.Vector3iVector(mesh.faces.astype(np.int32))
    o3d_m.compute_vertex_normals()
    o3d_m.paint_uniform_color([0.65, 0.78, 0.88])

    wire = o3d.geometry.LineSet.create_from_triangle_mesh(o3d_m)
    wire.paint_uniform_color([0.18, 0.55, 0.85])
    return o3d_m, wire


def load_session_viewer_layers(
    session_dir: Path,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], GeometryMesh | None, list[str]]:
    """Load all available Phase 8.1 PLY layers and final OBJ mesh for a session."""
    pc_dir = session_dir / "point_cloud_63h"
    layer_files = {
        "observed": pc_dir / "observed_point_cloud.ply",
        "reconstructed": pc_dir / "reconstructed_full_body_cloud.ply",
        "observed_supported": pc_dir / "observed_supported_points.ply",
        "inferred": pc_dir / "inferred_points.ply",
    }
    layers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    warnings: list[str] = []
    for key, p in layer_files.items():
        if p.is_file():
            layers[key] = load_ply_points_and_colors(p)
        else:
            warnings.append(f"Optional layer '{key}' not found: {p}")

    mesh_63g = session_dir / "full_body_63g" / "full_body_mesh_63g.obj"
    mesh_63f = session_dir / "personalized_mesh_refined_63f" / "refined_mesh_63f.obj"
    mesh_path = mesh_63g if mesh_63g.is_file() else (mesh_63f if mesh_63f.is_file() else None)
    mesh = load_obj_geometry(mesh_path) if mesh_path is not None else None
    if mesh is None:
        warnings.append(f"Optional final OBJ mesh not found in {session_dir}")
    return layers, mesh, warnings


def _print_help() -> None:
    print(
        "\n[SingleView3D Phase 8.3 Open3D Controls]\n"
        "  Mouse : Left-drag Rotate | Scroll Zoom | Right/Middle-drag Pan\n"
        "  Views : 1=Front 2=Rear 3=Left 4=Right 5=Top 6=Bottom R=Reset\n"
        "  Frame : F=Fit Complete Body | T=Toggle Full-Body / Detail Inspection\n"
        "  Layers: O=Observed C=Reconstructed V=Obs-Supported I=Inferred\n"
        "          M=Solid Mesh W=Wireframe B=Observed+Reconstructed Overlay\n"
        "  Style : +/= Point Size Up | - Point Size Down | D=Density | G=Background\n"
        "  Other : H=Help | Q/Esc=Quit\n"
    )


def _get_camera_distance(vis: o3d.visualization.Visualizer, target: np.ndarray) -> float | None:
    try:
        params = vis.get_view_control().convert_to_pinhole_camera_parameters()
        ext = params.extrinsic
        r_mat = ext[:3, :3]
        t_vec = ext[:3, 3]
        cam_pos = -(r_mat.T @ t_vec)
        return float(np.linalg.norm(cam_pos - target))
    except Exception:
        return None


def launch_point_cloud_viewer(
    reconstructed_pts: np.ndarray,
    reconstructed_cols_01: np.ndarray,
    observed_pts: np.ndarray | None = None,
    observed_cols_01: np.ndarray | None = None,
    observed_supported_pts: np.ndarray | None = None,
    observed_supported_cols_01: np.ndarray | None = None,
    inferred_pts: np.ndarray | None = None,
    inferred_cols_01: np.ndarray | None = None,
    mesh: GeometryMesh | None = None,
    mode: str = "full",
    density: int = 100_000,
    point_size: float | None = None,
    background: str = "dark",
    window_title: str = "SingleView3D - Full-Body 3D Point Cloud Viewer",
    viewport_width: int = 1280,
    viewport_height: int = 840,
) -> None:
    """Launch interactive Open3D viewer with adaptive point sizing & full-body framing."""
    ref_candidates = [
        reconstructed_pts,
        observed_pts if observed_pts is not None else np.empty((0, 3), dtype=np.float32),
        observed_supported_pts if observed_supported_pts is not None else np.empty((0, 3), dtype=np.float32),
        inferred_pts if inferred_pts is not None else np.empty((0, 3), dtype=np.float32),
    ]
    ref_pts = next((arr for arr in ref_candidates if arr.shape[0] > 0), None)
    if ref_pts is None and mesh is None:
        raise ValueError("Cannot open viewer: no point clouds or mesh layers available.")
    if ref_pts is None and mesh is not None:
        ref_pts = mesh.vertices

    disp_ref, shared_center = to_open3d_display_coords(ref_pts)
    base_framing = compute_full_body_framing(
        disp_ref, preset="front", viewport_width=viewport_width, viewport_height=viewport_height
    )
    full_dist = float(base_framing["optimal_distance_m"])
    body_center = np.asarray(base_framing["center"], dtype=np.float64)

    init_ps = (
        float(np.clip(point_size, 1.0, 15.0))
        if point_size is not None
        else compute_adaptive_point_size(full_dist, full_dist, density=density)
    )
    state = ViewerState(
        point_size=init_ps,
        background=background if background in BACKGROUND_COLORS else "dark",
        density=density,
    )
    state.apply_mode(mode)

    def _build_pcd_dict(target_density: int) -> dict[str, o3d.geometry.PointCloud | None]:
        out: dict[str, o3d.geometry.PointCloud | None] = {}
        raw_map = {
            "reconstructed": (reconstructed_pts, reconstructed_cols_01),
            "observed": (observed_pts, observed_cols_01),
            "observed_supported": (observed_supported_pts, observed_supported_cols_01),
            "inferred": (inferred_pts, inferred_cols_01),
        }
        for name, (pts, cols) in raw_map.items():
            if pts is not None and pts.shape[0] > 0:
                c = cols if cols is not None else np.full((pts.shape[0], 3), 0.7, dtype=np.float32)
                p_sub, c_sub = _subsample_for_density(pts, c, target_density)
                disp_p, _ = to_open3d_display_coords(p_sub, center=shared_center)
                out[name] = _make_o3d_pcd(disp_p, c_sub)
            else:
                out[name] = None
        return out

    pcds = _build_pcd_dict(state.density)
    o3d_mesh, o3d_wire = (
        _make_o3d_mesh_and_wireframe(mesh, center=shared_center) if mesh is not None else (None, None)
    )

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=window_title, width=viewport_width, height=viewport_height)

    def _apply_camera(preset: str, zoom_scale: float = 1.0) -> None:
        state.preset = preset
        cam_cfg = compute_full_body_framing(
            disp_ref, preset=preset, viewport_width=viewport_width, viewport_height=viewport_height
        )
        ctr = vis.get_view_control()
        ctr.set_lookat(cam_cfg["lookat"])
        ctr.set_front(cam_cfg["front"])
        ctr.set_up(cam_cfg["up"])
        ctr.set_zoom(float(np.clip(cam_cfg["zoom"] * zoom_scale, 0.25, 1.25)))
        ctr.set_constant_z_near(0.05)
        ctr.set_constant_z_far(20.0)

    def _fit_current_view(zoom_scale: float = 1.0) -> None:
        ctr = vis.get_view_control()
        try:
            ext = ctr.convert_to_pinhole_camera_parameters().extrinsic
            r_mat = ext[:3, :3]
            front_cur = -r_mat[2, :]
            up_cur = -r_mat[1, :]
            cam_cfg = compute_full_body_framing(
                disp_ref,
                preset=state.preset,
                viewport_width=viewport_width,
                viewport_height=viewport_height,
                front_override=front_cur,
                up_override=up_cur,
            )
            ctr.set_lookat(cam_cfg["lookat"])
            ctr.set_front(cam_cfg["front"])
            ctr.set_up(cam_cfg["up"])
            ctr.set_zoom(float(np.clip(cam_cfg["zoom"] * zoom_scale, 0.25, 1.25)))
        except Exception:
            _apply_camera(state.preset, zoom_scale=zoom_scale)

    def _sync(reset_bbox: bool = False) -> None:
        vis.clear_geometries()
        if state.show_reconstructed and pcds["reconstructed"] is not None:
            vis.add_geometry(pcds["reconstructed"], reset_bounding_box=reset_bbox)
        if state.show_observed and pcds["observed"] is not None:
            vis.add_geometry(pcds["observed"], reset_bounding_box=reset_bbox)
        if state.show_observed_supported and pcds["observed_supported"] is not None:
            vis.add_geometry(pcds["observed_supported"], reset_bounding_box=reset_bbox)
        if state.show_inferred and pcds["inferred"] is not None:
            vis.add_geometry(pcds["inferred"], reset_bounding_box=reset_bbox)
        if state.show_solid_mesh and o3d_mesh is not None:
            vis.add_geometry(o3d_mesh, reset_bounding_box=reset_bbox)
        if state.show_wireframe and o3d_wire is not None:
            vis.add_geometry(o3d_wire, reset_bounding_box=reset_bbox)
        opt = vis.get_render_option()
        opt.point_size = state.point_size
        opt.background_color = np.array(BACKGROUND_COLORS[state.background])

    _sync(reset_bbox=True)
    _apply_camera("front")

    last_dist = [-1.0]

    def _on_animation_frame(_v) -> bool:
        d = _get_camera_distance(vis, body_center)
        if d is not None and abs(d - last_dist[0]) > 0.02:
            last_dist[0] = d
            if state.auto_point_size:
                new_ps = compute_adaptive_point_size(
                    d, full_dist, density=state.density, user_offset=state.point_size_offset
                )
                if abs(new_ps - state.point_size) > 0.05:
                    state.point_size = new_ps
                    vis.get_render_option().point_size = new_ps
        return False

    vis.register_animation_callback(_on_animation_frame)

    for kc, pr in (
        (ord("1"), "front"), (ord("2"), "rear"), (ord("3"), "left"),
        (ord("4"), "right"), (ord("5"), "top"), (ord("6"), "bottom"), (ord("R"), "front"),
    ):
        vis.register_key_callback(kc, lambda _v, p=pr: _apply_camera(p) or False)

    def _on_fit(_v) -> bool:
        state.inspection_mode = "full_body"
        _fit_current_view(zoom_scale=1.0)
        return False

    def _on_toggle_inspection(_v) -> bool:
        mode_now = state.toggle_inspection_mode()
        scale = 0.45 if mode_now == "detail" else 1.0
        _fit_current_view(zoom_scale=scale)
        print(f"[Viewer] Inspection mode: {mode_now}")
        return False

    vis.register_key_callback(ord("F"), _on_fit)
    vis.register_key_callback(ord("T"), _on_toggle_inspection)
    vis.register_key_callback(ord("O"), lambda _v: (setattr(state, "show_observed", not state.show_observed), _sync(False))[1] or False)
    vis.register_key_callback(ord("C"), lambda _v: (setattr(state, "show_reconstructed", not state.show_reconstructed), _sync(False))[1] or False)
    vis.register_key_callback(ord("V"), lambda _v: (setattr(state, "show_observed_supported", not state.show_observed_supported), _sync(False))[1] or False)
    vis.register_key_callback(ord("I"), lambda _v: (setattr(state, "show_inferred", not state.show_inferred), _sync(False))[1] or False)
    vis.register_key_callback(ord("M"), lambda _v: (setattr(state, "show_solid_mesh", not state.show_solid_mesh), _sync(False))[1] or False)
    vis.register_key_callback(ord("W"), lambda _v: (setattr(state, "show_wireframe", not state.show_wireframe), _sync(False))[1] or False)
    vis.register_key_callback(ord("B"), lambda _v: (state.apply_mode("overlay"), _sync(False))[1] or False)
    vis.register_key_callback(ord("="), lambda _v: (setattr(vis.get_render_option(), "point_size", state.adjust_point_size(0.5))) and False)
    vis.register_key_callback(ord("-"), lambda _v: (setattr(vis.get_render_option(), "point_size", state.adjust_point_size(-0.5))) and False)

    def _on_density(_v) -> bool:
        new_d = state.cycle_density()
        nonlocal pcds
        pcds = _build_pcd_dict(new_d)
        last_dist[0] = -1.0  # Trigger adaptive point-size refresh for new density
        _sync(False)
        print(f"[Viewer] Display density: {new_d} points")
        return False

    def _on_bg(_v) -> bool:
        bg_name = state.cycle_background()
        vis.get_render_option().background_color = np.array(BACKGROUND_COLORS[bg_name])
        return False

    vis.register_key_callback(ord("D"), _on_density)
    vis.register_key_callback(ord("G"), _on_bg)
    vis.register_key_callback(ord("H"), lambda _v: _print_help() or False)

    _print_help()
    vis.run()
    vis.destroy_window()
