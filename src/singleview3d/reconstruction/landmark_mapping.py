"""Explicit named mapping between MediaPipe 33 landmarks and SMPL-X body joints."""

from __future__ import annotations

from smplx.joint_names import JOINT_NAMES as SMPLX_JOINT_NAMES

from singleview3d.pose.landmarks import LANDMARK_NAME_TO_INDEX

SMPLX_JOINT_NAME_TO_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(SMPLX_JOINT_NAMES)
}

# Direct 1-to-1 named correspondence between MediaPipe Pose landmarks and SMPL-X joints.
MEDIAPIPE_TO_SMPLX_JOINT_MAP: dict[str, str] = {
    "left_shoulder": "left_shoulder",
    "right_shoulder": "right_shoulder",
    "left_elbow": "left_elbow",
    "right_elbow": "right_elbow",
    "left_wrist": "left_wrist",
    "right_wrist": "right_wrist",
    "left_hip": "left_hip",
    "right_hip": "right_hip",
    "left_knee": "left_knee",
    "right_knee": "right_knee",
    "left_ankle": "left_ankle",
    "right_ankle": "right_ankle",
    "left_foot_index": "left_foot",
    "right_foot_index": "right_foot",
    "nose": "head",
}

# SMPL-X joints without a single 1-to-1 MediaPipe landmark that can be approximated
# as the midpoint of symmetric MediaPipe landmarks.
MEDIAPIPE_MIDPOINT_TO_SMPLX_JOINT: dict[str, tuple[str, str]] = {
    "neck": ("left_shoulder", "right_shoulder"),
    "pelvis": ("left_hip", "right_hip"),
}

# MediaPipe landmarks intentionally left unmapped for body-pose fitting.
UNMATCHED_MEDIAPIPE_LANDMARKS: tuple[str, ...] = (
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
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_heel",
    "right_heel",
)


def get_mapped_index_pairs() -> list[tuple[int, int, str, str]]:
    """Return (mediapipe_idx, smplx_idx, mp_name, smplx_name) for direct mappings."""
    pairs: list[tuple[int, int, str, str]] = []
    for mp_name, smplx_name in MEDIAPIPE_TO_SMPLX_JOINT_MAP.items():
        if mp_name not in LANDMARK_NAME_TO_INDEX:
            raise KeyError(f"Unknown MediaPipe landmark: {mp_name}")
        if smplx_name not in SMPLX_JOINT_NAME_TO_INDEX:
            raise KeyError(f"Unknown SMPL-X joint: {smplx_name}")
        pairs.append(
            (
                LANDMARK_NAME_TO_INDEX[mp_name],
                SMPLX_JOINT_NAME_TO_INDEX[smplx_name],
                mp_name,
                smplx_name,
            )
        )
    return pairs
