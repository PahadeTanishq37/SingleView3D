"""Explicit documented mapping between MediaPipe facial landmarks and SMPL-X."""

from __future__ import annotations

from singleview3d.pose.face_landmarks import FACE_SEMANTIC_LANDMARKS
from singleview3d.reconstruction.landmark_mapping import SMPLX_JOINT_NAME_TO_INDEX

# Uses SMPL-X's built-in 51-point FLAME/iBUG facial landmark embedder (JOINT_NAMES[76..126]).
MEDIAPIPE_FACE_TO_SMPLX_MAP: dict[str, str] = {
    "nose_bridge_top": "nose1",
    "nose_bridge_mid": "nose2",
    "nose_tip": "nose4",
    "nose_wing_right": "right_nose_2",
    "nose_wing_left": "left_nose_2",
    "right_eye_outer": "right_eye1",
    "right_eye_inner": "right_eye4",
    "left_eye_inner": "left_eye1",
    "left_eye_outer": "left_eye4",
    "right_eyebrow_outer": "right_eye_brow1",
    "right_eyebrow_mid": "right_eye_brow3",
    "right_eyebrow_inner": "right_eye_brow5",
    "left_eyebrow_inner": "left_eye_brow5",
    "left_eyebrow_mid": "left_eye_brow3",
    "left_eyebrow_outer": "left_eye_brow1",
    "mouth_right": "right_mouth_1",
    "upper_lip_top": "mouth_top",
    "mouth_left": "left_mouth_1",
    "lower_lip_bottom": "mouth_bottom",
}

UNMAPPED_FACE_LANDMARKS: dict[str, str] = {
    "chin": "Not in SMPL-X 51-point inner-face embedder (requires dynamic contour).",
    "forehead_top": "No fixed SMPL-X joint correspondence.",
    "right_temple": "No fixed SMPL-X joint correspondence.",
    "left_temple": "No fixed SMPL-X joint correspondence.",
}


def get_face_mapped_pairs() -> list[tuple[str, int, str, int]]:
    """Return (mp_name, mp_idx, smplx_name, smplx_joint_idx) for valid mappings."""
    pairs: list[tuple[str, int, str, int]] = []
    for mp_name, smplx_name in MEDIAPIPE_FACE_TO_SMPLX_MAP.items():
        if mp_name not in FACE_SEMANTIC_LANDMARKS:
            raise KeyError(f"Unknown MediaPipe face landmark: {mp_name}")
        if smplx_name not in SMPLX_JOINT_NAME_TO_INDEX:
            raise KeyError(f"Unknown SMPL-X facial joint: {smplx_name}")
        pairs.append(
            (
                mp_name,
                FACE_SEMANTIC_LANDMARKS[mp_name],
                smplx_name,
                SMPLX_JOINT_NAME_TO_INDEX[smplx_name],
            )
        )
    return pairs
