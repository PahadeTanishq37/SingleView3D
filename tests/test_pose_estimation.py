"""Unit tests for Phase 4 pose estimation, 3D depth back-projection, and skeleton."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.pose import (
    LANDMARK_NAME_TO_INDEX,
    POSE_LANDMARK_NAMES,
    POSE_SKELETON_CONNECTIONS,
    PoseEstimator,
    PoseModelNotFoundError,
    backproject_pixel_to_camera,
    normalized_to_pixel,
    render_3d_skeleton,
    sample_robust_depth,
    save_pose_outputs,
)
from singleview3d.utils.config import PoseConfig


def _sample_pose_config() -> PoseConfig:
    return PoseConfig(
        model_variant="full",
        model_path="models/pose/pose_landmarker_full.task",
        num_poses=1,
        min_detection_confidence=0.5,
        min_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        min_visibility_confidence=0.5,
        depth_sample_radius_px=2,
        min_valid_depth_samples=3,
        max_depth_dispersion_m=0.1,
        boundary_margin_px=2,
    )


def _sample_intrinsics(w: int = 848, h: int = 480) -> CameraIntrinsics:
    return CameraIntrinsics(
        width=w,
        height=h,
        fx=400.0,
        fy=400.0,
        cx=424.0,
        cy=240.0,
        distortion_model="distortion.brown_conrady",
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )


class _MockLandmarker:
    def __init__(self, detected: bool = True) -> None:
        self._detected = detected

    def detect(self, mp_image) -> SimpleNamespace:
        if not self._detected:
            return SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])

        norm_lms = []
        world_lms = []
        for idx in range(33):
            # Place landmark 0 at center, landmark 11 inside mask, landmark 32 on zero-depth
            x = 0.5 if idx != 32 else 0.1
            y = 0.5 if idx != 32 else 0.1
            norm_lms.append(
                SimpleNamespace(x=x, y=y, z=-0.1, visibility=0.95, presence=0.98)
            )
            world_lms.append(
                SimpleNamespace(x=0.01 * idx, y=-0.5, z=-0.2, visibility=0.95, presence=0.98)
            )
        return SimpleNamespace(
            pose_landmarks=[norm_lms],
            pose_world_landmarks=[world_lms],
        )

    def close(self) -> None:
        pass


def test_landmark_mapping_and_skeleton_connections() -> None:
    """All 33 MediaPipe landmarks and skeleton indices are valid."""
    assert len(POSE_LANDMARK_NAMES) == 33
    assert LANDMARK_NAME_TO_INDEX["nose"] == 0
    assert LANDMARK_NAME_TO_INDEX["left_shoulder"] == 11
    assert LANDMARK_NAME_TO_INDEX["right_shoulder"] == 12
    assert LANDMARK_NAME_TO_INDEX["left_hip"] == 23
    assert LANDMARK_NAME_TO_INDEX["right_hip"] == 24
    assert LANDMARK_NAME_TO_INDEX["right_foot_index"] == 32
    for a, b in POSE_SKELETON_CONNECTIONS:
        assert 0 <= a < 33 and 0 <= b < 33


def test_normalized_to_pixel_and_backprojection() -> None:
    """Normalized conversion and pinhole back-projection match exact formulas."""
    u_px, v_px, u_int, v_int, in_bounds = normalized_to_pixel(0.5, 0.5, 848, 480)
    assert (u_int, v_int, in_bounds) == (424, 240, True)
    assert np.isclose(u_px, 424.0) and np.isclose(v_px, 240.0)

    _, _, _, _, out_bounds = normalized_to_pixel(1.1, 0.5, 848, 480)
    assert out_bounds is False

    intr = _sample_intrinsics(848, 480)
    x, y, z = backproject_pixel_to_camera(424.0 + 40.0, 240.0 - 20.0, 2.0, intr)
    assert np.isclose(z, 2.0)
    assert np.isclose(x, 0.2)
    assert np.isclose(y, -0.1)


def test_robust_depth_sampling_rejects_zeros_and_background() -> None:
    """Zero depth and pixels outside human_mask are excluded from median depth."""
    depth_raw = np.full((20, 20), 5000, dtype=np.uint16)  # 5.0m background
    human_mask = np.zeros((20, 20), dtype=bool)
    human_mask[8:13, 8:13] = True
    depth_raw[8:13, 8:13] = 2000  # 2.0m human
    depth_raw[10, 10] = 0         # Zero depth at exact center
    depth_raw[9, 9] = 2100        # Slight variation

    count, median_m, dispersion_m = sample_robust_depth(
        depth_raw=depth_raw,
        depth_scale=0.001,
        u_int=10,
        v_int=10,
        radius_px=2,
        human_mask=human_mask,
    )
    assert count == 24
    assert median_m is not None and np.isclose(median_m, 2.0)
    assert dispersion_m is not None and dispersion_m < 0.05


def test_missing_pose_model_raises(tmp_path: Path) -> None:
    """Missing PoseLandmarker file raises PoseModelNotFoundError."""
    est = PoseEstimator(_sample_pose_config(), project_root=tmp_path)
    with pytest.raises(PoseModelNotFoundError, match="pose_landmarker_full.task"):
        est.load_model()


def test_pose_estimator_coordinate_separation_and_json_output(tmp_path: Path) -> None:
    """PoseEstimator separates MediaPipe world and RealSense 3D, rejects zero depth, and saves JSONs."""
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth_raw = np.zeros((480, 848), dtype=np.uint16)
    human_mask = np.zeros((480, 848), dtype=bool)
    # Valid human region around center (424, 240); (85, 48) stays zero/background
    depth_raw[220:260, 400:450] = 2000
    human_mask[220:260, 400:450] = True

    frame = build_rgbd_frame(
        color=rgb,
        depth_raw=depth_raw,
        timestamp=100.0,
        frame_number=1,
        depth_scale=0.001,
        intrinsics=_sample_intrinsics(),
        camera_serial="SN-TEST",
    )

    est = PoseEstimator(_sample_pose_config(), landmarker_backend=_MockLandmarker(True))
    res = est.estimate_pose(rgb=rgb, frame=frame, human_mask=human_mask)

    assert res.detected is True
    assert len(res.landmarks_2d) == 33
    assert len(res.world_landmarks) == 33
    assert len(res.realsense_3d_landmarks) == 33

    # Center landmark 0 is valid at Z=2.0m; landmark 32 at (85,48) has no depth -> invalid
    assert res.realsense_3d_landmarks[0].valid is True
    assert res.realsense_3d_landmarks[0].xyz_m is not None
    assert np.isclose(res.realsense_3d_landmarks[0].xyz_m[2], 2.0)
    assert res.realsense_3d_landmarks[32].valid is False
    assert res.realsense_3d_landmarks[32].xyz_m is None
    assert "missing_depth" in res.realsense_3d_landmarks[32].flags

    # MediaPipe world coords remain distinct from RealSense camera coords
    assert np.isclose(res.world_landmarks[0].z_m, -0.2)

    out_dir = save_pose_outputs(
        rgb=rgb,
        pose_result=res,
        pose_config=_sample_pose_config(),
        output_dir=tmp_path / "pose",
        camera_serial="SN-TEST",
        frame_number=1,
    )
    for fname in (
        "pose_landmarks.json",
        "pose_landmarks_2d.png",
        "pose_landmarks_3d.json",
        "pose_skeleton_3d.png",
        "pose_metadata.json",
    ):
        assert (out_dir / fname).is_file()

    data_3d = json.loads((out_dir / "pose_landmarks_3d.json").read_text(encoding="utf-8"))
    assert "realsense_3d_landmarks" in data_3d
    assert "mediapipe_world_landmarks" in data_3d


def test_no_pose_detected_and_empty_3d_skeleton() -> None:
    """Missing person detection is handled cleanly without crashing."""
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    est = PoseEstimator(_sample_pose_config(), landmarker_backend=_MockLandmarker(False))
    res = est.estimate_pose(rgb=rgb)
    assert res.detected is False
    assert res.landmarks_2d == []
    canvas = render_3d_skeleton(res.realsense_3d_landmarks)
    assert canvas.shape == (480, 848, 3)
