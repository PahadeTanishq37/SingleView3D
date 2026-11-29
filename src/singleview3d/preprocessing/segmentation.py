"""CPU-based human segmentation, RGB-D masking, point-cloud input, and diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from singleview3d.camera.frames import RGBDFrame
from singleview3d.detection import HumanDetectionResult, HumanDetector
from singleview3d.preprocessing.depth import preprocess_depth
from singleview3d.utils.config import PreprocessingConfig, SegmentationConfig, get_project_root
from singleview3d.utils.logger import get_logger

logger = get_logger("preprocessing.segmentation")

OFFICIAL_SELFIE_SEGMENTER_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)


@dataclass(frozen=True)
class SegmentationResult:
    """Complete Phase 3 human segmentation, RGB-D isolation, and quality metrics."""

    probability_mask: np.ndarray
    binary_mask: np.ndarray
    detection: HumanDetectionResult
    isolated_rgb: np.ndarray
    isolated_depth_raw: np.ndarray
    isolated_depth_meters: np.ndarray
    point_cloud_points: np.ndarray
    point_cloud_colors: np.ndarray
    depth_stats: dict[str, Any]
    quality_stats: dict[str, Any]
    warnings: list[str]


def extract_human_point_cloud(
    frame: RGBDFrame,
    binary_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project valid human depth pixels into 3D camera coordinates (meters)."""
    valid = binary_mask & (frame.depth_raw > 0) & np.isfinite(frame.depth_meters)
    if not np.any(valid):
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
        )

    v_idx, u_idx = np.nonzero(valid)
    z = frame.depth_meters[v_idx, u_idx].astype(np.float32)
    intr = frame.intrinsics
    x = (u_idx.astype(np.float32) - np.float32(intr.cx)) * z / np.float32(intr.fx)
    y = (v_idx.astype(np.float32) - np.float32(intr.cy)) * z / np.float32(intr.fy)

    points = np.stack((x, y, z), axis=-1).astype(np.float32)
    colors = frame.color[v_idx, u_idx].astype(np.uint8)
    return points, colors


class HumanSegmentation:
    """CPU human segmentation using MediaPipe Image Segmenter."""

    def __init__(
        self,
        config: SegmentationConfig,
        project_root: Path | None = None,
        segmenter_backend: Any = None,
    ) -> None:
        self._config = config
        self._project_root = project_root or get_project_root()
        self._segmenter = segmenter_backend
        self._detector = HumanDetector()
        self._model_path = self._resolve_model_path(config.model_path)

    def _resolve_model_path(self, model_path: str | Path) -> Path:
        path = Path(model_path)
        if not path.is_absolute():
            path = self._project_root / path
        return path

    def load_model(self, model_path: str | Path | None = None) -> None:
        """Load the MediaPipe ImageSegmenter TFLite model from disk."""
        target_path = (
            self._resolve_model_path(model_path)
            if model_path is not None
            else self._model_path
        )
        if not target_path.is_file():
            raise FileNotFoundError(
                f"Segmentation model file not found: {target_path}\n"
                f"Download the official MediaPipe Selfie Segmenter (Apache 2.0) from:\n"
                f"  {OFFICIAL_SELFIE_SEGMENTER_URL}\n"
                f"and place it at: {target_path}"
            )

        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(target_path)),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._model_path = target_path
        logger.info("Loaded segmentation model '%s' from %s", self._config.model_name, target_path)

    def _predict_probability_mask(self, rgb: np.ndarray) -> np.ndarray:
        if self._segmenter is None:
            self.load_model()

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        seg_result = self._segmenter.segment(mp_image)
        if not seg_result.confidence_masks:
            raise RuntimeError("Segmentation model returned no confidence masks.")

        # Selfie segmenter outputs foreground human confidence at index 0 (or last if 2-class).
        if len(seg_result.confidence_masks) == 1:
            prob = seg_result.confidence_masks[0].numpy_view()
        else:
            prob = seg_result.confidence_masks[-1].numpy_view()

        prob_f32 = np.squeeze(np.clip(prob.astype(np.float32), 0.0, 1.0))
        if prob_f32.shape[:2] != rgb.shape[:2]:
            prob_f32 = cv2.resize(
                prob_f32,
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        return prob_f32

    def create_binary_mask(
        self,
        probability_mask: np.ndarray,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Convert a [0, 1] probability mask into a boolean mask."""
        thresh = (
            float(threshold)
            if threshold is not None
            else self._config.probability_threshold
        )
        if not (0.0 < thresh < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {thresh}")
        return probability_mask >= np.float32(thresh)

    def apply_mask_to_rgb(
        self,
        rgb: np.ndarray,
        binary_mask: np.ndarray,
        background_color: tuple[int, int, int] | None = None,
    ) -> np.ndarray:
        """Isolate human pixels in RGB, setting background to configurable color."""
        if rgb.shape[:2] != binary_mask.shape[:2]:
            raise ValueError(
                f"RGB shape {rgb.shape[:2]} does not match mask shape {binary_mask.shape[:2]}"
            )
        bg = background_color if background_color is not None else self._config.background_color
        isolated = np.empty_like(rgb)
        isolated[:, :] = np.array(bg, dtype=np.uint8)
        isolated[binary_mask] = rgb[binary_mask]
        return isolated

    def apply_mask_to_depth(
        self,
        depth_raw: np.ndarray,
        binary_mask: np.ndarray,
    ) -> np.ndarray:
        """Apply binary human mask to uint16 depth, preserving original uint16 values."""
        if depth_raw.dtype != np.uint16:
            raise ValueError(f"depth_raw must be uint16, got {depth_raw.dtype}")
        if depth_raw.shape != binary_mask.shape:
            raise ValueError(
                f"depth_raw shape {depth_raw.shape} does not match mask shape {binary_mask.shape}"
            )
        isolated = np.zeros_like(depth_raw, dtype=np.uint16)
        isolated[binary_mask] = depth_raw[binary_mask]
        return isolated

    def calculate_segmentation_statistics(
        self,
        probability_mask: np.ndarray,
        binary_mask: np.ndarray,
        depth_raw: np.ndarray,
        depth_scale: float,
        detection: HumanDetectionResult,
        raw_component_count: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        """Compute depth quality, segmentation quality, and advisory warnings."""
        h, w = binary_mask.shape
        total_pixels = int(h * w)
        mask_area = int(np.count_nonzero(binary_mask))
        coverage_ratio = round(mask_area / total_pixels, 6) if total_pixels > 0 else 0.0

        # Depth quality inside human mask (exclude invalid / zero-depth values).
        if mask_area > 0:
            masked_depth_raw = depth_raw[binary_mask]
            valid_mask = masked_depth_raw > 0
            valid_count = int(np.count_nonzero(valid_mask))
            invalid_count = int(mask_area - valid_count)
            valid_pct = round((valid_count / mask_area) * 100.0, 2)
            if valid_count > 0:
                valid_m = masked_depth_raw[valid_mask].astype(np.float32) * np.float32(
                    depth_scale
                )
                mean_d = round(float(np.mean(valid_m)), 4)
                median_d = round(float(np.median(valid_m)), 4)
                min_d = round(float(np.min(valid_m)), 4)
                max_d = round(float(np.max(valid_m)), 4)
            else:
                mean_d = median_d = min_d = max_d = None
        else:
            valid_count = invalid_count = 0
            valid_pct = 0.0
            mean_d = median_d = min_d = max_d = None

        depth_stats: dict[str, Any] = {
            "valid_depth_pixels": valid_count,
            "invalid_depth_pixels": invalid_count,
            "valid_depth_percentage": valid_pct,
            "mean_depth_m": mean_d,
            "median_depth_m": median_d,
            "min_valid_depth_m": min_d,
            "max_valid_depth_m": max_d,
        }

        # Segmentation confidence statistics.
        if mask_area > 0:
            probs = probability_mask[binary_mask]
            conf_stats = {
                "min": round(float(np.min(probs)), 4),
                "mean": round(float(np.mean(probs)), 4),
                "max": round(float(np.max(probs)), 4),
                "std": round(float(np.std(probs)), 4),
            }
        else:
            conf_stats = {"min": None, "mean": None, "max": None, "std": None}

        margin = self._config.boundary_margin_px
        touches_top = bool(np.any(binary_mask[: margin + 1, :])) if mask_area > 0 else False
        touches_bottom = (
            bool(np.any(binary_mask[max(0, h - margin - 1) :, :]))
            if mask_area > 0
            else False
        )
        touches_left = bool(np.any(binary_mask[:, : margin + 1])) if mask_area > 0 else False
        touches_right = (
            bool(np.any(binary_mask[:, max(0, w - margin - 1) :]))
            if mask_area > 0
            else False
        )
        within_boundaries = (
            mask_area > 0
            and not (touches_top or touches_bottom or touches_left or touches_right)
        )

        warnings: list[str] = []
        if mask_area == 0 or not detection.detected:
            warnings.append("No human subject detected above probability threshold.")
        else:
            if touches_top or touches_bottom:
                warnings.append(
                    "Subject touches top or bottom image boundary; head or feet may be cut off."
                )
            if touches_left or touches_right:
                warnings.append(
                    "Subject touches left or right image boundary; limbs may be clipped."
                )
            if mask_area < self._config.min_subject_area_px:
                warnings.append(
                    f"Subject area ({mask_area} px) is smaller than configured minimum "
                    f"({self._config.min_subject_area_px} px)."
                )
            if raw_component_count > 1:
                warnings.append(
                    f"Segmentation appears fragmented ({raw_component_count} disconnected regions)."
                )
            if (valid_pct / 100.0) < self._config.min_valid_depth_coverage:
                warnings.append(
                    f"Valid depth coverage ({valid_pct:.1f}%) is below minimum threshold "
                    f"({self._config.min_valid_depth_coverage * 100.0:.1f}%)."
                )

        quality_stats: dict[str, Any] = {
            "human_mask_area_px": mask_area,
            "bbox": detection.bbox.to_dict() if detection.bbox is not None else None,
            "mask_coverage_ratio": coverage_ratio,
            "confidence_stats": conf_stats,
            "touches_top_edge": touches_top,
            "touches_bottom_edge": touches_bottom,
            "touches_left_edge": touches_left,
            "touches_right_edge": touches_right,
            "subject_within_boundaries": within_boundaries,
            "raw_component_count": int(raw_component_count),
        }
        return depth_stats, quality_stats, warnings

    def segment(
        self,
        frame: RGBDFrame,
        threshold: float | None = None,
        person_index: int = 0,
    ) -> SegmentationResult:
        """Run human segmentation, primary subject isolation, and RGB-D masking."""
        prob_mask = self._predict_probability_mask(frame.color)
        raw_binary = self.create_binary_mask(prob_mask, threshold=threshold)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            raw_binary.astype(np.uint8), connectivity=8
        )
        significant_components = sum(
            1
            for lid in range(1, num_labels)
            if int(stats[lid, cv2.CC_STAT_AREA]) >= max(100, self._config.min_subject_area_px // 10)
        )

        detection, primary_mask = self._detector.detect_from_mask(
            probability_mask=prob_mask,
            binary_mask=raw_binary,
            min_area_px=self._config.min_subject_area_px,
            person_index=person_index,
        )

        isolated_rgb = self.apply_mask_to_rgb(frame.color, primary_mask)
        isolated_depth_raw = self.apply_mask_to_depth(frame.depth_raw, primary_mask)
        isolated_depth_meters = (
            isolated_depth_raw.astype(np.float32) * np.float32(frame.depth_scale)
        )
        points, colors = extract_human_point_cloud(frame, primary_mask)

        depth_stats, quality_stats, warnings = self.calculate_segmentation_statistics(
            probability_mask=prob_mask,
            binary_mask=primary_mask,
            depth_raw=frame.depth_raw,
            depth_scale=frame.depth_scale,
            detection=detection,
            raw_component_count=max(significant_components, 1 if detection.detected else 0),
        )

        for warn in warnings:
            logger.warning("Segmentation quality warning: %s", warn)

        return SegmentationResult(
            probability_mask=prob_mask,
            binary_mask=primary_mask,
            detection=detection,
            isolated_rgb=isolated_rgb,
            isolated_depth_raw=isolated_depth_raw,
            isolated_depth_meters=isolated_depth_meters,
            point_cloud_points=points,
            point_cloud_colors=colors,
            depth_stats=depth_stats,
            quality_stats=quality_stats,
            warnings=warnings,
        )

    def close(self) -> None:
        if self._segmenter is not None and hasattr(self._segmenter, "close"):
            self._segmenter.close()
            self._segmenter = None


def _label_panel(img_bgr: np.ndarray, title: str) -> np.ndarray:
    panel = img_bgr.copy()
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        panel,
        title,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def create_segmentation_diagnostic_panel(
    frame: RGBDFrame,
    result: SegmentationResult,
    prep_config: PreprocessingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 6-panel diagnostic image (A-F) and human-only depth visualization."""
    orig_rgb_bgr = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
    isolated_rgb_bgr = cv2.cvtColor(result.isolated_rgb, cv2.COLOR_RGB2BGR)

    mask_u8 = (result.binary_mask.astype(np.uint8)) * 255
    mask_bgr = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)

    orig_depth_vis = preprocess_depth(
        depth_raw=frame.depth_raw,
        depth_scale=frame.depth_scale,
        min_depth_m=prep_config.min_depth_m,
        max_depth_m=prep_config.max_depth_m,
        clip_depth=prep_config.clip_depth,
        colormap=prep_config.colormap,
    ).visualization_bgr

    human_depth_vis = preprocess_depth(
        depth_raw=result.isolated_depth_raw,
        depth_scale=frame.depth_scale,
        min_depth_m=prep_config.min_depth_m,
        max_depth_m=prep_config.max_depth_m,
        clip_depth=prep_config.clip_depth,
        colormap=prep_config.colormap,
    ).visualization_bgr

    overlay = orig_rgb_bgr.copy()
    green_tint = np.zeros_like(overlay)
    green_tint[:, :] = (0, 220, 0)
    overlay[result.binary_mask] = cv2.addWeighted(
        overlay[result.binary_mask], 0.65, green_tint[result.binary_mask], 0.35, 0
    )
    if result.detection.bbox is not None:
        b = result.detection.bbox
        cv2.rectangle(overlay, (b.x_min, b.y_min), (b.x_max, b.y_max), (0, 255, 255), 2)
    if result.detection.center is not None:
        cx, cy = int(round(result.detection.center[0])), int(round(result.detection.center[1]))
        cv2.circle(overlay, (cx, cy), 5, (0, 0, 255), -1)

    top_row = np.hstack(
        (
            _label_panel(orig_rgb_bgr, "A. Original RGB"),
            _label_panel(mask_bgr, "B. Human Mask"),
            _label_panel(isolated_rgb_bgr, "C. Isolated Human RGB"),
        )
    )
    bottom_row = np.hstack(
        (
            _label_panel(orig_depth_vis, "D. Original Depth"),
            _label_panel(human_depth_vis, "E. Human-Only Depth"),
            _label_panel(overlay, "F. BBox + Mask Overlay"),
        )
    )
    return np.vstack((top_row, bottom_row)), human_depth_vis


def save_segmentation_outputs(
    frame: RGBDFrame,
    result: SegmentationResult,
    prep_config: PreprocessingConfig,
    seg_config: SegmentationConfig,
    output_dir: Path,
) -> Path:
    """Save all Phase 3 masks, isolated RGB-D, diagnostic panel, and metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_u8 = (result.binary_mask.astype(np.uint8)) * 255
    prob_u8 = np.clip(result.probability_mask * 255.0, 0, 255).astype(np.uint8)
    isolated_rgb_bgr = cv2.cvtColor(result.isolated_rgb, cv2.COLOR_RGB2BGR)

    diagnostic_panel, human_depth_vis = create_segmentation_diagnostic_panel(
        frame=frame,
        result=result,
        prep_config=prep_config,
    )

    cv2.imwrite(str(output_dir / "human_mask.png"), mask_u8)
    cv2.imwrite(str(output_dir / "human_probability.png"), prob_u8)
    cv2.imwrite(str(output_dir / "human_rgb.png"), isolated_rgb_bgr)
    cv2.imwrite(str(output_dir / "human_depth_raw.png"), result.isolated_depth_raw)
    cv2.imwrite(str(output_dir / "human_depth_visualization.png"), human_depth_vis)
    cv2.imwrite(str(output_dir / "segmentation_overlay.png"), diagnostic_panel)

    metadata = {
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": seg_config.model_name,
        "probability_threshold": seg_config.probability_threshold,
        "camera_serial": frame.camera_serial,
        "frame_number": frame.frame_number,
        "depth_scale_m_per_unit": frame.depth_scale,
        "detection": result.detection.to_dict(),
        "depth_quality": result.depth_stats,
        "segmentation_quality": result.quality_stats,
        "point_cloud_valid_points": int(result.point_cloud_points.shape[0]),
        "warnings": result.warnings,
    }
    with (output_dir / "segmentation_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return output_dir
