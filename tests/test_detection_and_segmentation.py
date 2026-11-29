"""Unit tests for Phase 3 human detection and segmentation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from singleview3d.camera import CameraIntrinsics, build_rgbd_frame
from singleview3d.detection import HumanDetector
from singleview3d.preprocessing import HumanSegmentation, save_segmentation_outputs
from singleview3d.utils.config import PreprocessingConfig, SegmentationConfig


class _MockConfidenceMask:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def numpy_view(self) -> np.ndarray:
        return self._arr


class _MockSegmenterBackend:
    def __init__(self, prob_mask: np.ndarray) -> None:
        self._prob_mask = prob_mask
        self.closed = False

    def segment(self, mp_image) -> SimpleNamespace:
        return SimpleNamespace(confidence_masks=[_MockConfidenceMask(self._prob_mask)])

    def close(self) -> None:
        self.closed = True


def _sample_seg_config(min_area: int = 100) -> SegmentationConfig:
    return SegmentationConfig(
        model_name="mediapipe_selfie_segmenter",
        model_path="models/segmentation/selfie_segmenter.tflite",
        probability_threshold=0.5,
        min_subject_area_px=min_area,
        min_valid_depth_coverage=0.5,
        background_color=(10, 20, 30),
        boundary_margin_px=2,
    )


def _sample_frame(h: int = 40, w: int = 60) -> tuple:
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    depth_raw = np.full((h, w), 1500, dtype=np.uint16)
    # Introduce zero/invalid depth in top-left quadrant of subject
    depth_raw[10:15, 20:25] = 0
    intrinsics = CameraIntrinsics(
        width=w,
        height=h,
        fx=100.0,
        fy=100.0,
        cx=w / 2.0,
        cy=h / 2.0,
        distortion_model="distortion.brown_conrady",
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )
    frame = build_rgbd_frame(
        color=rgb,
        depth_raw=depth_raw,
        timestamp=1000.0,
        frame_number=5,
        depth_scale=0.001,
        intrinsics=intrinsics,
        camera_serial="D455F-MOCK",
    )
    return frame


def test_missing_model_raises_file_not_found(tmp_path: Path) -> None:
    """Missing TFLite model raises FileNotFoundError with download guidance."""
    seg = HumanSegmentation(_sample_seg_config(), project_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="selfie_segmenter.tflite"):
        seg.load_model()


def test_binary_mask_thresholding_and_rgb_depth_masking() -> None:
    """Thresholding, RGB background masking, and uint16 depth preservation work."""
    seg = HumanSegmentation(_sample_seg_config())
    prob = np.array([[0.2, 0.6], [0.49, 0.9]], dtype=np.float32)

    mask_default = seg.create_binary_mask(prob)
    np.testing.assert_array_equal(
        mask_default, np.array([[False, True], [False, True]])
    )

    mask_high = seg.create_binary_mask(prob, threshold=0.8)
    np.testing.assert_array_equal(
        mask_high, np.array([[False, False], [False, True]])
    )

    rgb = np.full((2, 2, 3), 255, dtype=np.uint8)
    rgb_copy = rgb.copy()
    isolated_rgb = seg.apply_mask_to_rgb(rgb, mask_default)
    np.testing.assert_array_equal(rgb, rgb_copy)
    np.testing.assert_array_equal(isolated_rgb[0, 0], np.array([10, 20, 30]))
    np.testing.assert_array_equal(isolated_rgb[0, 1], np.array([255, 255, 255]))

    depth_raw = np.array([[1000, 1500], [2000, 2500]], dtype=np.uint16)
    isolated_depth = seg.apply_mask_to_depth(depth_raw, mask_default)
    assert isolated_depth.dtype == np.uint16
    np.testing.assert_array_equal(
        isolated_depth, np.array([[0, 1500], [0, 2500]], dtype=np.uint16)
    )


def test_detector_bbox_and_primary_person_selection() -> None:
    """HumanDetector computes exact bbox and selects candidates by area descending."""
    prob = np.zeros((30, 40), dtype=np.float32)
    prob[5:25, 10:20] = 0.9   # Area = 200 (primary)
    prob[2:7, 25:30] = 0.8    # Area = 25 (secondary)
    binary = prob >= 0.5

    detector = HumanDetector()
    res0, mask0 = detector.detect_from_mask(prob, binary, min_area_px=10, person_index=0)
    assert res0.detected is True
    assert res0.num_candidates == 2
    assert res0.pixel_area == 200
    assert res0.bbox is not None
    assert (res0.bbox.x_min, res0.bbox.y_min, res0.bbox.x_max, res0.bbox.y_max) == (10, 5, 20, 25)
    assert int(np.count_nonzero(mask0)) == 200

    res1, mask1 = detector.detect_from_mask(prob, binary, min_area_px=10, person_index=1)
    assert res1.pixel_area == 25
    assert int(np.count_nonzero(mask1)) == 25


def test_full_segmentation_pipeline_and_output_saving(tmp_path: Path) -> None:
    """Mocked segmentation produces valid point cloud, depth stats, and all 7 output files."""
    frame = _sample_frame(40, 60)
    prob = np.zeros((40, 60), dtype=np.float32)
    prob[10:30, 20:40] = 0.92  # 20x20 = 400 px; 25 px have depth=0 -> 375 valid depth px

    backend = _MockSegmenterBackend(prob)
    seg = HumanSegmentation(_sample_seg_config(min_area=100), segmenter_backend=backend)
    result = seg.segment(frame)

    assert result.detection.detected is True
    assert result.detection.pixel_area == 400
    assert result.isolated_depth_raw.dtype == np.uint16
    assert result.depth_stats["valid_depth_pixels"] == 375
    assert result.depth_stats["invalid_depth_pixels"] == 25
    assert result.depth_stats["mean_depth_m"] == 1.5
    assert result.point_cloud_points.shape == (375, 3)
    assert result.point_cloud_colors.shape == (375, 3)

    prep_cfg = PreprocessingConfig(min_depth_m=0.3, max_depth_m=4.0, clip_depth=True, colormap="turbo")
    out_dir = save_segmentation_outputs(
        frame=frame,
        result=result,
        prep_config=prep_cfg,
        seg_config=_sample_seg_config(min_area=100),
        output_dir=tmp_path / "processed" / "session_test",
    )

    for fname in (
        "human_mask.png",
        "human_probability.png",
        "human_rgb.png",
        "human_depth_raw.png",
        "human_depth_visualization.png",
        "segmentation_overlay.png",
        "segmentation_metadata.json",
    ):
        assert (out_dir / fname).is_file()

    saved_depth = cv2.imread(str(out_dir / "human_depth_raw.png"), cv2.IMREAD_UNCHANGED)
    assert saved_depth.dtype == np.uint16
    np.testing.assert_array_equal(saved_depth, result.isolated_depth_raw)

    meta = json.loads((out_dir / "segmentation_metadata.json").read_text(encoding="utf-8"))
    assert meta["depth_quality"]["valid_depth_pixels"] == 375
    assert meta["point_cloud_valid_points"] == 375
