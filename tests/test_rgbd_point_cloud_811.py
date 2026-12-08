"""Regression tests for Phase 8.11 foot-floor separation, ankle/footwear preservation & PLY export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from singleview3d.camera.calibration import CameraIntrinsics
from singleview3d.camera.frames import RGBDFrame
from singleview3d.geometry.boundary_annotation_810b import (
    LABEL_FOREGROUND,
    LABEL_IGNORE,
    create_empty_annotation,
    evaluate_mask_against_annotation,
)
from singleview3d.geometry.rgbd_point_cloud_89 import export_rgbd_point_cloud_ply
from singleview3d.geometry.rgbd_point_cloud_811 import (
    FootFloorConfig811,
    evaluate_811_variant,
    refine_foot_floor_and_lower_leg_mask_811,
)
from singleview3d.pose.pose_result import RealSense3DLandmark
from singleview3d.utils.config import OptimizationConfig


def _make_synthetic_person_and_floor() -> tuple[RGBDFrame, np.ndarray, np.ndarray, list[RealSense3DLandmark]]:
    h, w = 120, 120
    intr = CameraIntrinsics(width=w, height=h, fx=400.0, fy=400.0, cx=60.0, cy=60.0, distortion_model="none", distortion_coeffs=[0.0]*5)
    color = np.full((h, w, 3), 110, dtype=np.uint8)
    depth_raw = np.zeros((h, w), dtype=np.uint16)

    # Body + ankles + footwear at z=2.0m (y_cam from -0.25 to +0.20m)
    depth_raw[20:100, 42:54] = 2000  # left leg/ankle/foot
    depth_raw[20:100, 66:78] = 2000  # right leg/ankle/foot
    depth_raw[20:70, 42:78] = 2000   # torso

    # Flat horizontal floor at y_cam = +0.22m (rows 100..112, cols 20..100)
    # y_cam = (v - 60) * z / 400 = 0.22 => z = 88 / (v - 60)
    for v in range(100, 113):
        z_floor = 0.22 * 400.0 / max(v - 60, 1)
        depth_raw[v, 20:100] = int(round(z_floor * 1000.0))
        color[v, 20:100] = [190, 40, 40]  # red carpet

    # Invalid depth pixel inside left foot (must NOT be auto-treated as background)
    depth_raw[95, 48] = 0

    frame = RGBDFrame(
        color=color,
        depth_raw=depth_raw,
        depth_meters=depth_raw.astype(np.float32) * 0.001,
        timestamp=0.0,
        frame_number=1,
        depth_scale=0.001,
        intrinsics=intr,
        camera_serial="test_811",
    )
    fg_mask = np.zeros((h, w), dtype=bool)
    fg_mask[20:100, 42:54] = True
    fg_mask[20:100, 66:78] = True
    fg_mask[20:70, 42:78] = True
    fg_mask[100:110, 25:95] = True  # carpet contamination

    prob = np.where(fg_mask, 0.85, 0.05).astype(np.float32)
    lms = [
        RealSense3DLandmark(index=27, name="left_ankle", valid=True, xyz_m=(-0.06, 0.17, 2.0), depth_sample_count=10, median_depth_m=2.0, depth_dispersion_m=0.01, inside_segmentation_mask=True, near_mask_boundary=False, flags=[]),
        RealSense3DLandmark(index=28, name="right_ankle", valid=True, xyz_m=(0.06, 0.17, 2.0), depth_sample_count=10, median_depth_m=2.0, depth_dispersion_m=0.01, inside_segmentation_mask=True, near_mask_boundary=False, flags=[]),
        RealSense3DLandmark(index=31, name="left_foot_index", valid=True, xyz_m=(-0.06, 0.19, 2.0), depth_sample_count=10, median_depth_m=2.0, depth_dispersion_m=0.01, inside_segmentation_mask=True, near_mask_boundary=False, flags=[]),
        RealSense3DLandmark(index=32, name="right_foot_index", valid=True, xyz_m=(0.06, 0.19, 2.0), depth_sample_count=10, median_depth_m=2.0, depth_dispersion_m=0.01, inside_segmentation_mask=True, near_mask_boundary=False, flags=[]),
    ]
    return frame, fg_mask, prob, lms


def test_foot_floor_separation_preserves_ankles_footwear_and_invalid_depth() -> None:
    frame, fg_mask, prob, lms = _make_synthetic_person_and_floor()
    orig_copy = fg_mask.copy()
    cfg = FootFloorConfig811()
    out = refine_foot_floor_and_lower_leg_mask_811(frame, fg_mask, prob, cfg, lms)

    # Original mask must not be mutated
    assert np.array_equal(fg_mask, orig_copy)
    refined = out["refined_mask"]

    # Ankles & lower legs preserved
    assert np.all(refined[80:98, 44:52])
    assert np.all(refined[80:98, 68:76])
    # Invalid depth pixel inside foot is preserved (not treated as background)
    assert refined[95, 48]
    # Left/right foot ROIs are distinct
    assert not np.any(out["left_foot_roi"] & out["right_foot_roi"])
    # Far carpet pixels rejected
    assert np.count_nonzero(out["floor_rejected_mask"]) > 200
    assert not np.any(refined[105:110, 25:35])


def test_811_ablation_ignore_unannotated_and_ply_roundtrip(tmp_path: Path) -> None:
    frame, fg_mask, prob, lms = _make_synthetic_person_and_floor()
    bundle = create_empty_annotation("sess_811", 120, 120)
    bundle.label_mask[20:100, 42:54] = LABEL_FOREGROUND
    bundle.label_mask[20:100, 66:78] = LABEL_FOREGROUND
    bundle.label_mask[20:70, 42:78] = LABEL_FOREGROUND
    bundle.label_mask[102:110, 25:40] = LABEL_IGNORE  # ignored region

    out = evaluate_811_variant(
        frame, fg_mask, fg_mask, prob, OptimizationConfig(), FootFloorConfig811(), bundle, lms
    )
    ev_strict = evaluate_mask_against_annotation(out["refined_mask"], bundle, treat_unannotated_as_bg=False)
    assert ev_strict["ignore_pixels"] > 0
    assert out["gt_eval_full"]["status"] == "evaluated"

    ply_p = tmp_path / "cloud_811.ply"
    export_rgbd_point_cloud_ply(out["cloud_3d"]["points"], out["cloud_3d"]["colors"], ply_p, normals=out["cloud_3d"]["normals"])
    reloaded = o3d.io.read_point_cloud(str(ply_p))
    assert len(reloaded.points) == out["cloud_3d"]["points"].shape[0]
    assert reloaded.has_colors() and reloaded.has_normals()
