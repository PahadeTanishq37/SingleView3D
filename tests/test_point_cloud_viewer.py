"""Headless unit tests for Phase 8.2 & 8.3 interactive Open3D point cloud viewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from singleview3d.reconstruction import load_obj_geometry
from singleview3d.visualization import (
    CAMERA_PRESETS,
    DISPLAY_MODES,
    ViewerState,
    compute_adaptive_point_size,
    compute_bounding_box_and_camera,
    compute_full_body_framing,
    launch_point_cloud_viewer,
    load_ply_points_and_colors,
    load_session_viewer_layers,
    to_open3d_display_coords,
)


def test_coordinate_conversion_and_consistent_layer_alignment() -> None:
    """All layers share one center so observed, reconstructed, and mesh align identically."""
    rec = np.array([[0.0, -0.8, 2.0], [0.0, 0.8, 2.0]], dtype=np.float32)
    obs = np.array([[0.0, -0.8, 2.0]], dtype=np.float32)
    orig_rec = rec.copy()

    disp_rec, center = to_open3d_display_coords(rec)
    disp_obs, _ = to_open3d_display_coords(obs, center=center)

    np.testing.assert_array_equal(rec, orig_rec)
    assert disp_rec[0, 1] > disp_rec[1, 1]
    np.testing.assert_allclose(disp_obs[0], disp_rec[0], atol=1e-6)


def test_full_body_framing_aspect_ratios_and_all_six_presets() -> None:
    """Framing adapts to bounding box and viewport aspect ratio for all 6 presets."""
    disp_pts = np.array([[-0.35, -0.85, -0.15], [0.35, 0.85, 0.15]], dtype=np.float64)
    for preset in ("front", "rear", "left", "right", "top", "bottom"):
        assert preset in CAMERA_PRESETS
        cfg = compute_bounding_box_and_camera(disp_pts, preset=preset, viewport_width=1280, viewport_height=840)
        np.testing.assert_allclose(cfg["center"], [0.0, 0.0, 0.0], atol=1e-6)
        assert 0.30 <= cfg["zoom"] <= 1.20
        assert cfg["optimal_distance_m"] >= 0.5

    # Narrower viewport requires larger distance to avoid horizontal clipping
    wide = compute_full_body_framing(disp_pts, preset="front", viewport_width=1600, viewport_height=800)
    tall = compute_full_body_framing(disp_pts, preset="front", viewport_width=600, viewport_height=1200)
    assert tall["optimal_distance_m"] >= wide["optimal_distance_m"]


def test_adaptive_point_size_zoom_behavior_and_limits() -> None:
    """Point size increases at full-body/zoom-out distances and decreases up close within limits."""
    d_full = 2.4
    ps_close = compute_adaptive_point_size(0.7, d_full, density=100_000)
    ps_full = compute_adaptive_point_size(d_full, d_full, density=100_000)
    ps_far = compute_adaptive_point_size(4.5, d_full, density=100_000)
    assert 1.5 <= ps_close < ps_full < ps_far <= 7.5

    # Lower density gets larger point size to remain continuous
    ps_25k = compute_adaptive_point_size(d_full, d_full, density=25_000)
    assert ps_25k > ps_full


def test_viewer_state_modes_inspection_toggle_and_limits() -> None:
    """Display modes, inspection toggle (F/T), point-size limits, background, and density work."""
    st = ViewerState()
    for mode_name in DISPLAY_MODES:
        st.apply_mode(mode_name)
    st.apply_mode("full")
    assert st.show_reconstructed is True and st.show_wireframe is True and st.show_solid_mesh is False

    assert st.inspection_mode == "full_body"
    assert st.toggle_inspection_mode() == "detail"
    assert st.toggle_inspection_mode() == "full_body"

    assert st.adjust_point_size(20.0) == 15.0
    assert st.adjust_point_size(-50.0) == 1.0
    assert st.cycle_background() == "light"
    assert st.cycle_background() == "slate"
    assert st.cycle_background() == "dark"
    assert st.cycle_density() == 50_000
    assert st.cycle_density() == 25_000
    assert st.cycle_density() == 100_000


def test_ply_obj_loading_and_missing_optional_layer_handling(tmp_path: Path) -> None:
    """Loads PLY/OBJ when present and emits clear warnings without failing on missing optional layers."""
    sess_dir = tmp_path / "session_test"
    pc_dir = sess_dir / "point_cloud_63h"
    pc_dir.mkdir(parents=True)
    mesh_dir = sess_dir / "full_body_63g"
    mesh_dir.mkdir(parents=True)

    pts = np.array([[0.1, 0.2, 1.8], [-0.1, -0.2, 1.9]], dtype=np.float32)
    cols = np.array([[255, 0, 128], [0, 255, 0]], dtype=np.uint8)
    trimesh.PointCloud(vertices=pts, colors=cols).export(str(pc_dir / "reconstructed_full_body_cloud.ply"))

    box = trimesh.creation.box(extents=(0.4, 0.8, 0.2))
    box.export(str(mesh_dir / "full_body_mesh_63g.obj"))

    layers, mesh, warnings = load_session_viewer_layers(sess_dir)
    assert "reconstructed" in layers
    assert mesh is not None and mesh.vertices.shape[0] > 0
    assert len(warnings) == 3

    loaded_pts, loaded_cols = load_ply_points_and_colors(pc_dir / "reconstructed_full_body_cloud.ply")
    np.testing.assert_allclose(loaded_pts, pts, atol=1e-5)
    np.testing.assert_allclose(loaded_cols, cols.astype(np.float32) / 255.0, atol=1e-2)
    geom = load_obj_geometry(mesh_dir / "full_body_mesh_63g.obj")
    assert geom.faces.shape[1] == 3

    with pytest.raises(ValueError):
        launch_point_cloud_viewer(
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
        )
