"""Unit tests for Phase 8.10 confidence-aware boundary selection, region-specific filtering & ablation."""

from __future__ import annotations

import numpy as np

from singleview3d.camera.calibration import CameraIntrinsics
from singleview3d.camera.frames import RGBDFrame
from singleview3d.geometry.rgbd_point_cloud_810 import (
    PointCloudConfig810,
    build_confidence_aware_boundary_masks_810,
    extract_rgbd_human_point_cloud_810,
)
from singleview3d.pose.pose_result import RealSense3DLandmark
from singleview3d.utils.config import OptimizationConfig


def _make_frame_and_masks() -> tuple[RGBDFrame, np.ndarray, np.ndarray, np.ndarray, list[RealSense3DLandmark]]:
    h, w = 100, 100
    intr = CameraIntrinsics(width=w, height=h, fx=400.0, fy=400.0, cx=50.0, cy=50.0, distortion_model="none", distortion_coeffs=[0.0]*5)
    color = np.full((h, w, 3), 120, dtype=np.uint8)
    depth_raw = np.zeros((h, w), dtype=np.uint16)
    depth_raw[15:85, 30:70] = 2000  # 2.0m person
    # Inject 6.5m background false positive inside prob/human_mask on right edge
    depth_raw[20:60, 72:88] = 6500
    color[20:60, 72:88] = [230, 230, 230]

    frame = RGBDFrame(
        color=color,
        depth_raw=depth_raw,
        depth_meters=depth_raw.astype(np.float32) * 0.001,
        timestamp=0.0,
        frame_number=1,
        depth_scale=0.001,
        intrinsics=intr,
        camera_serial="test_810",
    )
    hmask = np.zeros((h, w), dtype=bool)
    hmask[15:85, 30:70] = True
    hmask[20:60, 72:88] = True  # background leakage
    cmask = np.zeros((h, w), dtype=bool)
    cmask[15:85, 30:70] = True
    prob = np.where(hmask, 0.85, 0.05).astype(np.float32)

    lms = [
        RealSense3DLandmark(index=0, name="nose", valid=True, xyz_m=(0.0, -0.15, 2.0), depth_sample_count=10, median_depth_m=2.0, depth_dispersion_m=0.01, inside_segmentation_mask=True, near_mask_boundary=False, flags=[]),
        RealSense3DLandmark(index=11, name="left_shoulder", valid=True, xyz_m=(0.1, -0.05, 2.0), depth_sample_count=10, median_depth_m=2.0, depth_dispersion_m=0.01, inside_segmentation_mask=True, near_mask_boundary=False, flags=[]),
        RealSense3DLandmark(index=12, name="right_shoulder", valid=True, xyz_m=(-0.1, -0.05, 2.0), depth_sample_count=10, median_depth_m=2.0, depth_dispersion_m=0.01, inside_segmentation_mask=True, near_mask_boundary=False, flags=[]),
    ]
    return frame, hmask, cmask, prob, lms


def test_boundary_selection_rejects_background_depth_leakage() -> None:
    frame, hmask, cmask, prob, lms = _make_frame_and_masks()
    cfg = PointCloudConfig810(variant_name="B_boundary_only", use_improved_boundary=True, use_improved_depth_filter=False, use_region_specific_filter=False)
    masks = build_confidence_aware_boundary_masks_810(frame, prob, hmask, cmask, OptimizationConfig(), cfg, lms)
    # 6.5m background leakage at cols 72..88 must be excluded from final_selected_mask
    assert np.count_nonzero(masks.final_selected_mask[20:60, 72:88]) == 0
    assert np.count_nonzero(masks.final_selected_mask[15:85, 30:70]) > 2500


def test_ablation_variants_a_and_e_run_and_preserve_measured_points() -> None:
    frame, hmask, cmask, prob, lms = _make_frame_and_masks()
    for v_name, imp_b, imp_d, reg in (
        ("A_baseline_891", False, False, False),
        ("E_region_specific", True, True, True),
    ):
        cfg = PointCloudConfig810(
            variant_name=v_name,
            use_improved_boundary=imp_b,
            use_improved_depth_filter=imp_d,
            use_region_specific_filter=reg,
            enable_ground_plane_removal=False,
        )
        out = extract_rgbd_human_point_cloud_810(frame, hmask, cmask, prob, OptimizationConfig(), cfg, lms)
        pts = out["result"].points
        assert pts.shape[0] > 2000
        assert np.allclose(np.median(pts[:, 2]), 2.0, atol=0.02)
        assert "anatomical_regions_10" in out["diagnostics"]
        assert "geometric_quality" in out["diagnostics"]
