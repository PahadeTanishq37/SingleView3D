"""Unit tests for Phase 8.9 RGB texture projection, occlusion rejection, and split-view UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.geometry.texture_projection_89 import (
    export_textured_mesh_obj,
    export_textured_mesh_ply,
    project_rgb_texture_to_mesh,
)
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.visualization.point_cloud_builder import INFERRED_NEUTRAL_RGB
from singleview3d.visualization.reconstruction_ui_89 import (
    SplitViewReconstructionUI89,
    SplitViewUI89State,
    render_split_view_89_screenshot,
)

SMPLX_JOINT_NAMES = tuple(SMPLX_JOINT_NAME_TO_INDEX.keys())


def _sample_frame_and_mesh() -> tuple[RGBDFrame, MeshData]:
    h, w = 120, 160
    intr = CameraIntrinsics(
        fx=180.0, fy=180.0, cx=80.0, cy=60.0, width=w, height=h,
        distortion_model="none", distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = [20, 200, 40]  # foreground green
    depth_raw = np.full((h, w), 1850, dtype=np.uint16)
    frame = RGBDFrame(
        color=rgb, depth_raw=depth_raw, depth_meters=depth_raw.astype(np.float32) * 0.001,
        depth_scale=0.001, intrinsics=intr, timestamp=0.0, frame_number=1, camera_serial="test",
    )
    verts = np.array(
        [[0.0, 0.2, 2.0], [0.2, 0.0, 2.0], [0.0, -0.2, 2.0], [-0.2, 0.0, 2.0], [0.0, 0.0, 1.85], [0.0, 0.0, 2.15]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]], dtype=np.int64)
    mesh = MeshData(verts, faces, np.zeros((len(SMPLX_JOINT_NAMES), 3), dtype=np.float32), SMPLX_JOINT_NAMES)
    return frame, mesh


def test_texture_projection_colors_visible_and_marks_rear_inferred(tmp_path: Path) -> None:
    frame, mesh = _sample_frame_and_mesh()
    mask = np.ones((120, 160), dtype=bool)
    res = project_rgb_texture_to_mesh(mesh, frame, mask, frame.depth_meters, frame.depth_raw > 0)
    # Vertex 4 (front z=1.85) must be textured green; vertex 5 (rear z=2.15) must remain inferred neutral gray
    assert res.is_observed_textured[4]
    assert not res.is_observed_textured[5]
    assert tuple(res.vertex_colors_rgb[4]) == (20, 200, 40)
    assert tuple(res.vertex_colors_rgb[5]) == INFERRED_NEUTRAL_RGB

    ply_p = export_textured_mesh_ply(res, tmp_path / "tex.ply")
    obj_p = export_textured_mesh_obj(res, tmp_path / "tex.obj")
    assert ply_p.is_file() and obj_p.is_file()


def test_texture_projection_rejects_background_pixels() -> None:
    frame, mesh = _sample_frame_and_mesh()
    mask = np.zeros((120, 160), dtype=bool)  # empty human mask -> background everywhere
    res = project_rgb_texture_to_mesh(mesh, frame, mask, frame.depth_meters, frame.depth_raw > 0)
    assert not np.any(res.is_observed_textured)


def test_ui_89_default_mode_is_textured_and_renders_split_shot(tmp_path: Path) -> None:
    frame, mesh = _sample_frame_and_mesh()
    mask = np.ones((120, 160), dtype=bool)
    res = project_rgb_texture_to_mesh(mesh, frame, mask, frame.depth_meters, frame.depth_raw > 0)
    conf = np.array([1, 2, 2, 1, 2, 0], dtype=np.int32)
    ui = SplitViewReconstructionUI89(frame.color, res, conf, (40, 20, 120, 100), "s89", tmp_path)
    assert ui.state.render_mode == "textured"
    shot = render_split_view_89_screenshot(
        frame.color, res, (40, 20, 120, 100), SplitViewUI89State("s89", "160 x 120", "Loaded"), tmp_path / "shot.png"
    )
    assert shot.is_file()
