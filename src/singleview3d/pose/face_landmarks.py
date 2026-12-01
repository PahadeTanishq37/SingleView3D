"""Canonical MediaPipe Face Landmarker semantic subset and ROI helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from singleview3d.pose.pose_result import Landmark2D

# Semantic subset of MediaPipe 478-point Face Mesh indices.
FACE_SEMANTIC_LANDMARKS: dict[str, int] = {
    "nose_tip": 1,
    "nose_bridge_top": 168,
    "nose_bridge_mid": 6,
    "nose_wing_right": 49,
    "nose_wing_left": 279,
    "right_eye_outer": 33,
    "right_eye_inner": 133,
    "left_eye_inner": 362,
    "left_eye_outer": 263,
    "right_eyebrow_outer": 70,
    "right_eyebrow_mid": 65,
    "right_eyebrow_inner": 55,
    "left_eyebrow_inner": 285,
    "left_eyebrow_mid": 295,
    "left_eyebrow_outer": 300,
    "mouth_right": 61,
    "upper_lip_top": 0,
    "mouth_left": 291,
    "lower_lip_bottom": 17,
    "chin": 152,
    "forehead_top": 10,
    "right_temple": 234,
    "left_temple": 454,
}

# Reliability weights (higher for rigid inner-face features, lower for contour/brows).
FACE_LANDMARK_WEIGHTS: dict[str, float] = {
    "nose_tip": 1.5,
    "nose_bridge_top": 1.2,
    "nose_bridge_mid": 1.2,
    "nose_wing_right": 1.0,
    "nose_wing_left": 1.0,
    "right_eye_outer": 1.2,
    "right_eye_inner": 1.2,
    "left_eye_inner": 1.2,
    "left_eye_outer": 1.2,
    "right_eyebrow_outer": 0.6,
    "right_eyebrow_mid": 0.6,
    "right_eyebrow_inner": 0.6,
    "left_eyebrow_inner": 0.6,
    "left_eyebrow_mid": 0.6,
    "left_eyebrow_outer": 0.6,
    "mouth_right": 1.1,
    "upper_lip_top": 1.0,
    "mouth_left": 1.1,
    "lower_lip_bottom": 1.0,
    "chin": 0.8,
    "forehead_top": 0.4,
    "right_temple": 0.4,
    "left_temple": 0.4,
}


@dataclass(frozen=True)
class FaceLandmark2D:
    """Single facial landmark in original image coordinates."""

    name: str
    mediapipe_index: int
    u_px: float
    v_px: float
    u_int: int
    v_int: int
    in_image_bounds: bool
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FaceDetectionResult:
    """Result of MediaPipe FaceLandmarker on an upscaled head ROI."""

    detected: bool
    roi_bbox: tuple[int, int, int, int]
    upscale_factor: int
    semantic_landmarks: list[FaceLandmark2D]
    all_landmarks_uv: list[tuple[float, float]]
    facial_depth_stats: dict[str, Any]
    inference_time_ms: float


def extract_head_roi_from_pose(
    pose_landmarks_2d: list[Landmark2D],
    image_width: int,
    image_height: int,
    scale_margin: float = 1.8,
) -> tuple[int, int, int, int]:
    """Compute a square head ROI (x0, y0, x1, y1) from pose head landmarks 0..10."""
    head_lms = [lm for lm in pose_landmarks_2d if lm.index <= 10 and lm.in_image_bounds]
    if not head_lms:
        raise ValueError("No valid pose head landmarks (0..10) available for ROI.")

    xs = [lm.u_px for lm in head_lms]
    ys = [lm.v_px for lm in head_lms]
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    span = max(max(xs) - min(xs), max(ys) - min(ys), 24.0)
    half = span * scale_margin

    x0 = max(0, int(np.floor(cx - half)))
    y0 = max(0, int(np.floor(cy - half)))
    x1 = min(image_width, int(np.ceil(cx + half)))
    y1 = min(image_height, int(np.ceil(cy + half)))
    return (x0, y0, x1, y1)


def roi_normalized_to_image_px(
    x_norm: float,
    y_norm: float,
    roi_bbox: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[float, float, int, int, bool]:
    """Map normalized [0, 1] ROI coordinates back to original image pixels."""
    x0, y0, x1, y1 = roi_bbox
    u_px = float(x0) + float(x_norm) * float(x1 - x0)
    v_px = float(y0) + float(y_norm) * float(y1 - y0)
    u_int = int(round(u_px))
    v_int = int(round(v_px))
    in_bounds = (0 <= u_int < image_width) and (0 <= v_int < image_height)
    return u_px, v_px, u_int, v_int, in_bounds
