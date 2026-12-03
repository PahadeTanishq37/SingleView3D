"""MediaPipe Hand Landmarker wrapper, 2D/3D hand landmark extraction, and SMPL-X mapping."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from singleview3d.camera import RGBDFrame
from singleview3d.pose.landmarks import LANDMARK_NAME_TO_INDEX
from singleview3d.pose.pose_result import Landmark2D
from singleview3d.reconstruction.landmark_mapping import SMPLX_JOINT_NAME_TO_INDEX
from singleview3d.utils.config import get_project_root
from singleview3d.utils.logger import get_logger

logger = get_logger("pose.hand_estimator")

OFFICIAL_HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

HAND_LANDMARK_NAMES: tuple[str, ...] = (
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_FINGER_MCP",
    "INDEX_FINGER_PIP",
    "INDEX_FINGER_DIP",
    "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP",
    "MIDDLE_FINGER_PIP",
    "MIDDLE_FINGER_DIP",
    "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP",
    "RING_FINGER_PIP",
    "RING_FINGER_DIP",
    "RING_FINGER_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
)

FINGER_CHAINS: dict[str, tuple[int, ...]] = {
    "thumb": (0, 1, 2, 3, 4),
    "index": (0, 5, 6, 7, 8),
    "middle": (0, 9, 10, 11, 12),
    "ring": (0, 13, 14, 15, 16),
    "pinky": (0, 17, 18, 19, 20),
}


def get_hand_to_smplx_joint_map(side: str) -> dict[int, int]:
    """Map 21 MediaPipe hand landmark indices to SMPL-X joint indices for 'left' or 'right'."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    p = side
    name_map = {
        0: f"{p}_wrist",
        1: f"{p}_thumb1",
        2: f"{p}_thumb2",
        3: f"{p}_thumb3",
        4: f"{p}_thumb",
        5: f"{p}_index1",
        6: f"{p}_index2",
        7: f"{p}_index3",
        8: f"{p}_index",
        9: f"{p}_middle1",
        10: f"{p}_middle2",
        11: f"{p}_middle3",
        12: f"{p}_middle",
        13: f"{p}_ring1",
        14: f"{p}_ring2",
        15: f"{p}_ring3",
        16: f"{p}_ring",
        17: f"{p}_pinky1",
        18: f"{p}_pinky2",
        19: f"{p}_pinky3",
        20: f"{p}_pinky",
    }
    return {
        lm_idx: SMPLX_JOINT_NAME_TO_INDEX[j_name]
        for lm_idx, j_name in name_map.items()
        if j_name in SMPLX_JOINT_NAME_TO_INDEX
    }


@dataclass(frozen=True)
class HandLandmark2D:
    """Single 2D+depth hand landmark in full-image pixel and optional RealSense 3D coordinates."""

    index: int
    name: str
    u_px: float
    v_px: float
    depth_m: float | None
    xyz_cam: tuple[float, float, float] | None
    confidence: float


@dataclass(frozen=True)
class SingleHandResult:
    """Detection and 21-landmark result for one hand ('left' or 'right')."""

    side: str
    detected: bool
    roi_bbox: tuple[int, int, int, int]
    upscale_factor: int
    landmarks: list[HandLandmark2D]
    finger_lengths_m: dict[str, float]
    valid_depth_count: int
    score: float


@dataclass(frozen=True)
class HandDetectionResult:
    """Combined left + right hand detection result."""

    left: SingleHandResult | None
    right: SingleHandResult | None
    inference_time_ms: float


def extract_hand_roi_from_pose(
    pose_landmarks_2d: list[Landmark2D],
    side: str,
    img_w: int,
    img_h: int,
    min_half_size_px: int = 56,
) -> tuple[int, int, int, int]:
    """Compute a padded square hand ROI bounding box around wrist/finger pose landmarks."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    prefix = "left" if side == "left" else "right"
    names = [f"{prefix}_wrist", f"{prefix}_pinky", f"{prefix}_index", f"{prefix}_thumb"]
    pts: list[tuple[float, float]] = []
    wrist_pt: tuple[float, float] | None = None
    for n in names:
        idx = LANDMARK_NAME_TO_INDEX[n]
        if idx < len(pose_landmarks_2d):
            lm = pose_landmarks_2d[idx]
            if lm.in_image_bounds:
                pts.append((lm.u_px, lm.v_px))
                if n.endswith("wrist"):
                    wrist_pt = (lm.u_px, lm.v_px)

    if not pts:
        return (0, 0, min(img_w, 128), min(img_h, 128))

    arr = np.asarray(pts, dtype=np.float32)
    cx, cy = (
        float(np.mean(arr[:, 0])),
        float(np.mean(arr[:, 1])),
    )
    if wrist_pt is not None and arr.shape[0] > 1:
        # Bias center slightly past wrist toward fingertips
        cx = 0.35 * wrist_pt[0] + 0.65 * cx
        cy = 0.35 * wrist_pt[1] + 0.65 * cy

    span = max(
        float(np.max(arr[:, 0]) - np.min(arr[:, 0])),
        float(np.max(arr[:, 1]) - np.min(arr[:, 1])),
    )
    half = max(int(round(span * 1.45)), min_half_size_px)
    x0 = max(0, int(round(cx - half)))
    y0 = max(0, int(round(cy - half)))
    x1 = min(img_w, int(round(cx + half)))
    y1 = min(img_h, int(round(cy + half)))
    if x1 <= x0 + 8:
        x1 = min(img_w, x0 + 16)
    if y1 <= y0 + 8:
        y1 = min(img_h, y0 + 16)
    return (x0, y0, x1, y1)


def _sample_depth_3x3(
    u_px: float,
    v_px: float,
    clean_depth_map: np.ndarray,
    valid_mask: np.ndarray,
) -> float | None:
    h, w = clean_depth_map.shape
    ui = int(np.clip(round(u_px), 0, w - 1))
    vi = int(np.clip(round(v_px), 0, h - 1))
    y0, y1 = max(0, vi - 1), min(h, vi + 2)
    x0, x1 = max(0, ui - 1), min(w, ui + 2)
    patch_v = valid_mask[y0:y1, x0:x1]
    patch_d = clean_depth_map[y0:y1, x0:x1]
    vals = patch_d[patch_v & (patch_d > 0.1)]
    if vals.size == 0:
        return None
    return float(np.median(vals))


class HandEstimator:
    """CPU MediaPipe HandLandmarker on upscaled left/right hand crops."""

    def __init__(
        self,
        model_path: str | Path = "models/hand/hand_landmarker.task",
        project_root: Path | None = None,
        upscale_factor: int = 3,
        landmarker_backend: Any = None,
    ) -> None:
        self._project_root = project_root or get_project_root()
        p = Path(model_path)
        self._model_path = p if p.is_absolute() else (self._project_root / p)
        self._upscale_factor = upscale_factor
        self._landmarker = landmarker_backend

    def load_model(self) -> None:
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"HandLandmarker model not found: {self._model_path}\n"
                f"Download from: {OFFICIAL_HAND_LANDMARKER_URL}"
            )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=self._model_path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        logger.info("Loaded MediaPipe HandLandmarker from %s", self._model_path)

    def _detect_single_hand(
        self,
        frame: RGBDFrame,
        pose_landmarks_2d: list[Landmark2D],
        side: str,
        clean_depth_map: np.ndarray | None,
        valid_depth_mask: np.ndarray | None,
    ) -> SingleHandResult:
        h, w = frame.color.shape[:2]
        roi_bbox = extract_hand_roi_from_pose(pose_landmarks_2d, side, w, h)
        x0, y0, x1, y1 = roi_bbox
        crop = frame.color[y0:y1, x0:x1]
        up = cv2.resize(
            crop,
            (crop.shape[1] * self._upscale_factor, crop.shape[0] * self._upscale_factor),
            interpolation=cv2.INTER_CUBIC,
        )
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=up)
        res = self._landmarker.detect(mp_img)

        if not getattr(res, "hand_landmarks", None):
            return SingleHandResult(
                side=side,
                detected=False,
                roi_bbox=roi_bbox,
                upscale_factor=self._upscale_factor,
                landmarks=[],
                finger_lengths_m={},
                valid_depth_count=0,
                score=0.0,
            )

        raw_lms = res.hand_landmarks[0]
        score = 0.85
        if getattr(res, "handedness", None) and res.handedness[0]:
            score = float(getattr(res.handedness[0][0], "score", 0.85))

        intr = frame.intrinsics
        roi_w = float(x1 - x0)
        roi_h = float(y1 - y0)
        lms_out: list[HandLandmark2D] = []
        n_valid_d = 0
        for idx, lm in enumerate(raw_lms):
            if idx >= len(HAND_LANDMARK_NAMES):
                break
            u_px = float(x0 + lm.x * roi_w)
            v_px = float(y0 + lm.y * roi_h)
            z_m: float | None = None
            xyz: tuple[float, float, float] | None = None
            if clean_depth_map is not None and valid_depth_mask is not None:
                z_m = _sample_depth_3x3(u_px, v_px, clean_depth_map, valid_depth_mask)
                if z_m is not None:
                    n_valid_d += 1
                    x_cam = (u_px - intr.cx) * z_m / intr.fx
                    y_cam = (v_px - intr.cy) * z_m / intr.fy
                    xyz = (float(x_cam), float(y_cam), float(z_m))
            lms_out.append(
                HandLandmark2D(
                    index=idx,
                    name=HAND_LANDMARK_NAMES[idx],
                    u_px=u_px,
                    v_px=v_px,
                    depth_m=z_m,
                    xyz_cam=xyz,
                    confidence=score,
                )
            )

        finger_lengths: dict[str, float] = {}
        for f_name, chain in FINGER_CHAINS.items():
            seg_sum = 0.0
            ok = True
            for a, b in zip(chain[:-1], chain[1:]):
                if a < len(lms_out) and b < len(lms_out) and lms_out[a].xyz_cam and lms_out[b].xyz_cam:
                    pa = np.asarray(lms_out[a].xyz_cam, dtype=np.float32)
                    pb = np.asarray(lms_out[b].xyz_cam, dtype=np.float32)
                    seg_sum += float(np.linalg.norm(pb - pa))
                else:
                    ok = False
                    break
            if ok:
                finger_lengths[f_name] = round(seg_sum, 4)

        return SingleHandResult(
            side=side,
            detected=True,
            roi_bbox=roi_bbox,
            upscale_factor=self._upscale_factor,
            landmarks=lms_out,
            finger_lengths_m=finger_lengths,
            valid_depth_count=n_valid_d,
            score=round(score, 4),
        )

    def estimate_hands(
        self,
        frame: RGBDFrame,
        pose_landmarks_2d: list[Landmark2D],
        clean_depth_map: np.ndarray | None = None,
        valid_depth_mask: np.ndarray | None = None,
    ) -> HandDetectionResult:
        """Detect left and right 21-point hand landmarks on upscaled RGB hand crops."""
        if self._landmarker is None:
            self.load_model()
        t0 = time.perf_counter()
        left = self._detect_single_hand(frame, pose_landmarks_2d, "left", clean_depth_map, valid_depth_mask)
        right = self._detect_single_hand(frame, pose_landmarks_2d, "right", clean_depth_map, valid_depth_mask)
        inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return HandDetectionResult(left=left, right=right, inference_time_ms=inf_ms)
