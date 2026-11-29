"""Canonical 33 MediaPipe Pose landmark definitions and coordinate helpers."""

from __future__ import annotations

POSE_LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

LANDMARK_NAME_TO_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(POSE_LANDMARK_NAMES)
}

KEY_BODY_LANDMARKS: dict[str, tuple[str, ...]] = {
    "head": ("nose", "left_eye", "right_eye", "left_ear", "right_ear"),
    "upper_body": (
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
    ),
    "torso": ("left_hip", "right_hip"),
    "lower_body": (
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
        "left_heel",
        "right_heel",
        "left_foot_index",
        "right_foot_index",
    ),
}


def normalized_to_pixel(
    x_norm: float,
    y_norm: float,
    width: int,
    height: int,
) -> tuple[float, float, int, int, bool]:
    """Convert normalized [0, 1] coordinates into pixel coordinates and bounds flag."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}")

    u_px = float(x_norm) * float(width)
    v_px = float(y_norm) * float(height)
    u_int = int(round(u_px))
    v_int = int(round(v_px))
    in_bounds = (0 <= u_int < width) and (0 <= v_int < height)
    return u_px, v_px, u_int, v_int, in_bounds
