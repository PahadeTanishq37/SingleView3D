"""MediaPipe Face Landmarker wrapper and facial RealSense depth extraction."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from singleview3d.camera import RGBDFrame
from singleview3d.pose.face_landmarks import (
    FACE_LANDMARK_WEIGHTS,
    FACE_SEMANTIC_LANDMARKS,
    FaceDetectionResult,
    FaceLandmark2D,
    extract_head_roi_from_pose,
    roi_normalized_to_image_px,
)
from singleview3d.pose.pose_result import Landmark2D
from singleview3d.utils.config import get_project_root
from singleview3d.utils.logger import get_logger

logger = get_logger("pose.face_estimator")

OFFICIAL_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def extract_facial_depth_stats(
    frame: RGBDFrame,
    roi_bbox: tuple[int, int, int, int],
    human_mask: np.ndarray | None = None,
    mad_k: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract clean RealSense facial depth inside `roi_bbox`, rejecting outliers."""
    x0, y0, x1, y1 = roi_bbox
    h, w = frame.depth_raw.shape
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True
    if human_mask is not None:
        roi_mask &= human_mask

    depth_m = frame.depth_raw.astype(np.float32) * np.float32(frame.depth_scale)
    nonzero = roi_mask & (frame.depth_raw > 0) & np.isfinite(depth_m)
    nonzero_count = int(np.count_nonzero(nonzero))

    if nonzero_count == 0:
        return (
            np.zeros_like(depth_m, dtype=np.float32),
            np.zeros((h, w), dtype=bool),
            {
                "roi_pixels": int((x1 - x0) * (y1 - y0)),
                "nonzero_pixels": 0,
                "valid_facial_depth_pixels": 0,
                "rejected_outliers": 0,
                "median_depth_m": None,
                "mad_m": None,
            },
        )

    vals = depth_m[nonzero]
    med_z = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med_z)))
    sigma = max(1.4826 * mad, 0.04)  # 4 cm floor for nose-to-ear depth variation
    clean_mask = nonzero & (np.abs(depth_m - med_z) <= mad_k * sigma)
    valid_count = int(np.count_nonzero(clean_mask))

    clean_depth = np.where(clean_mask, depth_m, np.float32(0.0))
    return (
        clean_depth,
        clean_mask,
        {
            "roi_pixels": int((x1 - x0) * (y1 - y0)),
            "nonzero_pixels": nonzero_count,
            "valid_facial_depth_pixels": valid_count,
            "rejected_outliers": nonzero_count - valid_count,
            "median_depth_m": round(med_z, 4),
            "mad_m": round(mad, 4),
        },
    )


class FaceEstimator:
    """CPU MediaPipe FaceLandmarker on upscaled head ROI."""

    def __init__(
        self,
        model_path: str | Path = "models/face/face_landmarker.task",
        project_root: Path | None = None,
        upscale_factor: int = 4,
        landmarker_backend: Any = None,
    ) -> None:
        self._project_root = project_root or get_project_root()
        path = Path(model_path)
        self._model_path = path if path.is_absolute() else (self._project_root / path)
        self._upscale_factor = upscale_factor
        self._landmarker = landmarker_backend

    def load_model(self) -> None:
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"FaceLandmarker model not found: {self._model_path}\n"
                f"Download from: {OFFICIAL_FACE_LANDMARKER_URL}"
            )
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=self._model_path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        logger.info("Loaded MediaPipe FaceLandmarker from %s", self._model_path)

    def estimate_face(
        self,
        rgb: np.ndarray,
        pose_landmarks_2d: list[Landmark2D],
        frame: RGBDFrame | None = None,
        human_mask: np.ndarray | None = None,
    ) -> FaceDetectionResult:
        if self._landmarker is None:
            self.load_model()

        h, w = rgb.shape[:2]
        roi_bbox = extract_head_roi_from_pose(pose_landmarks_2d, w, h)
        x0, y0, x1, y1 = roi_bbox
        crop = rgb[y0:y1, x0:x1]
        up = cv2.resize(
            crop,
            (crop.shape[1] * self._upscale_factor, crop.shape[0] * self._upscale_factor),
            interpolation=cv2.INTER_CUBIC,
        )

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=up)
        t0 = time.perf_counter()
        res = self._landmarker.detect(mp_img)
        inf_ms = (time.perf_counter() - t0) * 1000.0

        depth_stats: dict[str, Any] = {}
        if frame is not None:
            _, _, depth_stats = extract_facial_depth_stats(
                frame, roi_bbox, human_mask=human_mask
            )

        if not res.face_landmarks:
            logger.warning("No face detected inside head ROI %s.", roi_bbox)
            return FaceDetectionResult(
                detected=False,
                roi_bbox=roi_bbox,
                upscale_factor=self._upscale_factor,
                semantic_landmarks=[],
                all_landmarks_uv=[],
                facial_depth_stats=depth_stats,
                inference_time_ms=round(inf_ms, 3),
            )

        raw_lms = res.face_landmarks[0]
        all_uv: list[tuple[float, float]] = []
        for lm in raw_lms:
            u_px, v_px, _, _, _ = roi_normalized_to_image_px(
                lm.x, lm.y, roi_bbox, w, h
            )
            all_uv.append((u_px, v_px))

        semantic: list[FaceLandmark2D] = []
        for name, mp_idx in FACE_SEMANTIC_LANDMARKS.items():
            if mp_idx >= len(raw_lms):
                continue
            lm = raw_lms[mp_idx]
            u_px, v_px, u_int, v_int, in_bounds = roi_normalized_to_image_px(
                lm.x, lm.y, roi_bbox, w, h
            )
            semantic.append(
                FaceLandmark2D(
                    name=name,
                    mediapipe_index=mp_idx,
                    u_px=u_px,
                    v_px=v_px,
                    u_int=u_int,
                    v_int=v_int,
                    in_image_bounds=in_bounds,
                    weight=FACE_LANDMARK_WEIGHTS.get(name, 1.0),
                )
            )

        return FaceDetectionResult(
            detected=True,
            roi_bbox=roi_bbox,
            upscale_factor=self._upscale_factor,
            semantic_landmarks=semantic,
            all_landmarks_uv=all_uv,
            facial_depth_stats=depth_stats,
            inference_time_ms=round(inf_ms, 3),
        )

    def close(self) -> None:
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            self._landmarker.close()
            self._landmarker = None
