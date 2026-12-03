"""Tests for Phase 8.8 two-panel split-view reconstruction UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.visualization.reconstruction_ui_88 import (
    SplitViewReconstructionUI,
    SplitViewUIState,
    build_o3d_mesh_for_display,
    render_split_view_screenshot_88,
)

SMPLX_JOINT_NAMES = tuple(SMPLX_JOINT_NAME_TO_INDEX.keys())


def test_split_view_ui_layout_exports_and_modes(tmp_path: Path) -> None:
    rgb = np.full((120, 160, 3), 180, dtype=np.uint8)
    verts = np.array([[0.0, 0.2, 2.0], [0.2, 0.0, 2.0], [0.0, -0.2, 2.0], [-0.2, 0.0, 2.0], [0.0, 0.0, 1.85]], dtype=np.float32)
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
    mesh = MeshData(verts, faces, np.zeros((len(SMPLX_JOINT_NAMES), 3), dtype=np.float32), SMPLX_JOINT_NAMES)
    conf = np.array([1, 2, 2, 1, 2], dtype=np.int32)

    ui = SplitViewReconstructionUI(rgb, mesh, conf, "test_session", tmp_path)
    assert ui.state.resolution_text == "160 x 120"
    assert ui.state.show_diagnostic_pcd is False

    obj_p = ui.export_obj()
    ply_p = ui.export_ply()
    assert obj_p.is_file() and ply_p.is_file()

    o3d_m, _ = build_o3d_mesh_for_display(mesh, conf, render_mode="confidence")
    assert len(o3d_m.vertices) == 5 and o3d_m.has_vertex_normals()

    shot = render_split_view_screenshot_88(
        rgb, mesh, conf, SplitViewUIState("test_session", "160 x 120", "Loaded"), tmp_path / "split.png"
    )
    assert shot.is_file()
