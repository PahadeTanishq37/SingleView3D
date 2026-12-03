"""Unit tests for Phase 8.1 full-body point cloud generation engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.reconstruction import GeometryMesh, InvalidMeshError, load_obj_geometry
from singleview3d.utils.config import OptimizationConfig, OptimizationWeightsConfig
from singleview3d.visualization import (
    INFERRED_NEUTRAL_RGB,
    build_full_body_point_clouds,
    classify_and_color_reconstructed_points,
    export_point_cloud_bundle,
    rasterize_exact_depth_buffer,
    sample_surface_points,
)


def _make_box_geometry(center_z: float = 2.0) -> GeometryMesh:
    """Create a closed watertight box in camera space (front at z-0.1, rear at z+0.1)."""
    tm = trimesh.creation.box(extents=(0.4, 0.8, 0.2))
    verts = (tm.vertices + np.array([0.0, 0.0, center_z])).astype(np.float32)
    return GeometryMesh(vertices=verts, faces=np.asarray(tm.faces, dtype=np.int64))


def test_obj_geometry_loader_preserves_topology_and_rejects_invalid(tmp_path: Path) -> None:
    """load_obj_geometry preserves vertex/face order and rejects empty or invalid files."""
    geom = _make_box_geometry()
    obj_path = tmp_path / "box.obj"
    trimesh.Trimesh(vertices=geom.vertices, faces=geom.faces, process=False).export(str(obj_path))

    loaded = load_obj_geometry(obj_path)
    np.testing.assert_allclose(loaded.vertices, geom.vertices, atol=1e-5)
    np.testing.assert_array_equal(loaded.faces, geom.faces)

    bad_obj = tmp_path / "empty.obj"
    bad_obj.write_text("# empty\n", encoding="utf-8")
    with pytest.raises(InvalidMeshError):
        load_obj_geometry(bad_obj)

    with pytest.raises(FileNotFoundError):
        load_obj_geometry(tmp_path / "missing.obj")


def test_deterministic_area_sampling_normals_and_face_consistency() -> None:
    """Surface sampling is deterministic, unit-normal, and points lie on their source face."""
    geom = _make_box_geometry()
    p1, n1, f1 = sample_surface_points(geom, num_points=25_000, seed=7)
    p2, n2, f2 = sample_surface_points(geom, num_points=25_000, seed=7)

    assert p1.shape == (25_000, 3) and p1.dtype == np.float32
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(n1, n2)
    np.testing.assert_array_equal(f1, f2)
    assert np.all(np.isfinite(p1))
    assert np.all((f1 >= 0) & (f1 < geom.faces.shape[0]))
    np.testing.assert_allclose(np.linalg.norm(n1, axis=1), 1.0, atol=1e-4)

    # Verify sampled points lie in the plane of their source face
    v0 = geom.vertices[geom.faces[f1, 0]]
    v1 = geom.vertices[geom.faces[f1, 1]]
    v2 = geom.vertices[geom.faces[f1, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
    plane_dist = np.abs(np.sum((p1 - v0) * fn, axis=1))
    assert np.max(plane_dist) < 1e-5


def test_observed_vs_inferred_classification_occlusion_and_rgb() -> None:
    """Front observed points get RGB; rear/occluded/behind-camera points are inferred."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    geom = _make_box_geometry(center_z=2.0)  # Front face z=1.9, rear face z=2.1

    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    rgb[:, :, 0] = 200  # Distinctive red channel
    rgb[:, :, 1] = 80
    rgb[:, :, 2] = 40
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    human_mask[150:330, 380:470] = True
    depth_raw[150:330, 380:470] = 1900  # Matches front face z=1.90 m

    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")
    clean_depth = depth_raw.astype(np.float32) * 0.001

    pts, norms, _ = sample_surface_points(geom, num_points=6000, seed=42)
    is_obs, colors, stats = classify_and_color_reconstructed_points(
        pts, norms, geom, frame, human_mask, clean_depth, depth_tolerance_m=0.04
    )

    # Front points (z ~ 1.9) should have observed-supported points with RGB ~(200, 80, 40)
    assert stats["observed_supported"] > 0
    assert stats["inferred"] > 0
    obs_cols = colors[is_obs]
    assert np.mean(obs_cols[:, 0]) > 180 and np.mean(obs_cols[:, 2]) < 60

    # Rear points (z > 2.05) must NEVER be classified as observed
    rear = pts[:, 2] > 2.05
    assert np.any(rear)
    assert not np.any(is_obs[rear])
    np.testing.assert_array_equal(colors[rear][0], np.array(INFERRED_NEUTRAL_RGB, dtype=np.uint8))

    # Positive depth & exact rasterizer check
    z_buf = rasterize_exact_depth_buffer(geom.vertices, geom.faces, intr)
    assert np.isclose(z_buf[240, 424], 1.9, atol=0.01)


def test_empty_observed_cloud_and_ply_roundtrip(tmp_path: Path) -> None:
    """Empty observed mask marks all reconstructed points inferred; PLY export reloads cleanly."""
    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    geom = _make_box_geometry(center_z=2.0)
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    empty_mask = np.zeros((480, 848), dtype=bool)
    frame = build_rgbd_frame(rgb, depth_raw, 0.0, 1, 0.001, intr, "SN")

    res = build_full_body_point_clouds(
        frame=frame,
        human_mask=empty_mask,
        mesh=geom,
        opt_config=OptimizationConfig(weights=OptimizationWeightsConfig()),
        num_points=25_000,
        session_id="test_empty",
    )
    assert res.observed.points.shape[0] == 0
    assert res.reconstructed.points.shape == (25_000, 3)
    assert not np.any(res.reconstructed.is_observed)

    paths = export_point_cloud_bundle(res, tmp_path / "pc_out")
    for p in paths.values():
        assert p.is_file()
    reloaded = trimesh.load(str(paths["reconstructed_ply"]))
    assert reloaded.vertices.shape == (25_000, 3)
    np.testing.assert_allclose(reloaded.vertices, res.reconstructed.points, atol=1e-4)
