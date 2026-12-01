"""Unit tests for Phase 5 SMPL-X integration, export, mapping, and fitting."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from singleview3d.camera import CameraIntrinsics
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import (
    MEDIAPIPE_TO_SMPLX_JOINT_MAP,
    SMPLX_JOINT_NAME_TO_INDEX,
    UNMATCHED_MEDIAPIPE_LANDMARKS,
    InvalidMeshError,
    MeshData,
    PoseFitter,
    SMPLXModel,
    SMPLXModelNotFoundError,
    check_smplx_availability,
    create_neutral_parameters,
    export_mesh_obj,
    export_mesh_ply,
    get_mapped_index_pairs,
    project_joints_to_image,
    resolve_smplx_model_file,
    save_fitting_metrics_json,
    save_joints_json,
    save_parameters_json,
    validate_body_parameters,
    validate_mesh_data,
)
from singleview3d.utils.config import SMPLXConfig
from singleview3d.visualization import render_fitted_landmark_overlay, render_mesh_views
from singleview3d.visualization.mesh_renderer import _display_vertices


def _sample_smplx_config(model_dir: str = "models/smplx") -> SMPLXConfig:
    return SMPLXConfig(
        model_dir=model_dir,
        gender="neutral",
        ext="npz",
        num_betas=10,
        num_expression_coeffs=10,
        fitting_iterations=5,
        learning_rate=0.05,
        pose_reg_weight=0.01,
    )


class _MockDifferentiableSMPLX(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        base_verts = torch.tensor(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("base_verts", base_verts)
        self.register_buffer("base_joints", torch.zeros((55, 3), dtype=torch.float32))

    def forward(self, betas, global_orient, body_pose, transl, **kwargs):
        verts = self.base_verts.unsqueeze(0) + transl.unsqueeze(1)
        joints = self.base_joints.unsqueeze(0) + transl.unsqueeze(1) + 0.01 * body_pose[:, :3].unsqueeze(1)
        return SimpleNamespace(vertices=verts, joints=joints)


def test_missing_smplx_model_raises_and_availability_false(tmp_path: Path) -> None:
    """Missing official SMPL-X files raise SMPLXModelNotFoundError."""
    avail = check_smplx_availability(tmp_path)
    assert avail == {"neutral": False, "male": False, "female": False}
    with pytest.raises(SMPLXModelNotFoundError, match="SMPLX_NEUTRAL"):
        resolve_smplx_model_file(tmp_path, gender="neutral", ext="npz")


def test_smplx_cpu_enforcement() -> None:
    """Non-CPU device is rejected."""
    with pytest.raises(ValueError, match="CPU"):
        SMPLXModel(_sample_smplx_config(), device="cuda")

    model = SMPLXModel(_sample_smplx_config(), device="cpu")
    assert model.device == torch.device("cpu")


def test_mesh_validation_and_obj_ply_export(tmp_path: Path) -> None:
    """MeshData validates finiteness/topology and exports valid OBJ and PLY files."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.5, 0.5]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    joints = np.zeros((55, 3), dtype=np.float32)
    mesh = MeshData(
        vertices=verts,
        faces=faces,
        joints=joints,
        joint_names=tuple(f"j_{i}" for i in range(55)),
    )
    validate_mesh_data(mesh)

    obj_path = export_mesh_obj(mesh, tmp_path / "test.obj")
    ply_path = export_mesh_ply(mesh, tmp_path / "test.ply")
    joints_path = save_joints_json(mesh, tmp_path / "joints.json")
    views_path = render_mesh_views(mesh, tmp_path / "views.png")
    assert obj_path.is_file() and obj_path.stat().st_size > 0
    assert ply_path.is_file() and ply_path.stat().st_size > 0
    assert joints_path.is_file()
    assert views_path.is_file() and views_path.stat().st_size > 0

    bad_verts = verts.copy()
    bad_verts[0, 0] = np.nan
    with pytest.raises(InvalidMeshError, match="NaN"):
        validate_mesh_data(MeshData(bad_verts, faces, joints, ("j_0",)))

    bad_faces = np.array([[0, 1, 99]], dtype=np.int64)
    with pytest.raises(InvalidMeshError, match="out of bounds"):
        validate_mesh_data(MeshData(verts, bad_faces, joints, ("j_0",)))


def test_landmark_mapping_and_body_parameters(tmp_path: Path) -> None:
    """Explicit MediaPipe-to-SMPL-X mapping and parameter validation work."""
    pairs = get_mapped_index_pairs()
    assert len(pairs) == len(MEDIAPIPE_TO_SMPLX_JOINT_MAP)
    assert "left_shoulder" in MEDIAPIPE_TO_SMPLX_JOINT_MAP
    assert "left_hip" in MEDIAPIPE_TO_SMPLX_JOINT_MAP
    assert "left_eye" in UNMATCHED_MEDIAPIPE_LANDMARKS

    params = create_neutral_parameters()
    validate_body_parameters(params)
    out = save_parameters_json(params, tmp_path / "params.json")
    assert out.is_file()


def test_pose_fitter_runs_on_cpu_with_mocked_smplx() -> None:
    """PoseFitter optimizes global_orient, transl, and body_pose on CPU."""
    model = SMPLXModel(_sample_smplx_config(), device="cpu")
    model._model = _MockDifferentiableSMPLX()

    mesh = model.generate_mesh()
    assert mesh.vertices.shape == (4, 3)
    assert mesh.faces.shape == (2, 3)
    assert mesh.joints.shape == (55, 3)

    intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, "none", [0.0] * 5)
    landmarks = [
        Landmark2D(
            index=idx,
            name=f"lm_{idx}",
            x_norm=0.5,
            y_norm=0.5,
            z_norm=0.0,
            u_px=424.0,
            v_px=240.0,
            u_int=424,
            v_int=240,
            in_image_bounds=True,
            visibility=0.95,
            presence=0.99,
        )
        for idx in range(33)
    ]

    fitter = PoseFitter(_sample_smplx_config())
    fitted, metrics = fitter.fit(model, landmarks, intr)
    assert metrics["iterations"] == 5
    assert metrics["num_joint_constraints"] > 0
    assert metrics["final_mean_error_px"] is not None
    validate_body_parameters(fitted)


def test_projection_rejects_behind_camera_and_display_y_down(tmp_path: Path) -> None:
    """Projection explicitly rejects Z <= 0 and y_down display flips vertical axis only."""
    intr = CameraIntrinsics(848, 480, 400.0, 400.0, 424.0, 240.0, "none", [0.0] * 5)
    joints = np.zeros((55, 3), dtype=np.float32)
    # Put 'head' (index 15) in front at Z=2.0m, and 'left_shoulder' (16) behind camera Z=-1.0m
    joints[SMPLX_JOINT_NAME_TO_INDEX["head"]] = np.array([0.0, -0.5, 2.0], dtype=np.float32)
    joints[SMPLX_JOINT_NAME_TO_INDEX["left_shoulder"]] = np.array([0.2, -0.3, -1.0], dtype=np.float32)

    landmarks = [
        Landmark2D(
            index=idx,
            name=f"lm_{idx}",
            x_norm=0.5,
            y_norm=0.5,
            z_norm=0.0,
            u_px=424.0,
            v_px=140.0,
            u_int=424,
            v_int=140,
            in_image_bounds=True,
            visibility=1.0,
            presence=1.0,
        )
        for idx in range(33)
    ]

    summary = project_joints_to_image(joints, landmarks, intr)
    assert summary["num_behind_camera_joints"] >= 1
    assert summary["num_positive_depth_joints"] >= 1
    head_entry = [j for j in summary["per_joint"] if j["joint_name"] == "head"][0]
    assert head_entry["valid_projection"] is True
    assert head_entry["error_px"] == 0.0

    l_sh_entry = [j for j in summary["per_joint"] if j["joint_name"] == "left_shoulder"][0]
    assert l_sh_entry["valid_projection"] is False
    assert l_sh_entry["reason"] == "behind_or_on_camera_plane"

    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    overlay_path = render_fitted_landmark_overlay(rgb, summary, tmp_path / "overlay.png")
    metrics_path = save_fitting_metrics_json(summary, tmp_path / "metrics.json")
    assert overlay_path.is_file() and metrics_path.is_file()

    verts = np.array([[0.1, -0.7, 2.0], [0.2, 0.8, 2.0]], dtype=np.float32)
    verts_copy = verts.copy()
    disp = _display_vertices(verts, y_down=True)
    np.testing.assert_array_equal(verts, verts_copy)
    assert disp[0, 2] > disp[1, 2]  # Head (-0.7m) renders above feet (+0.8m)
