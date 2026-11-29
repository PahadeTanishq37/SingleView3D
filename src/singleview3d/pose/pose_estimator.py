"""MediaPipe Pose Landmarker wrapper and Phase 4 output serialization."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from singleview3d.camera import RGBDFrame
from singleview3d.pose.exceptions import PoseModelNotFoundError
from singleview3d.pose.landmark_3d import extract_realsense_3d_landmarks
from singleview3d.pose.landmarks import POSE_LANDMARK_NAMES, normalized_to_pixel
from singleview3d.pose.pose_result import (
    Landmark2D,
    MediaPipeWorldLandmark,
    PoseResult,
    RealSense3DLandmark,
)
from singleview3d.pose.skeleton import draw_2d_skeleton, render_3d_skeleton
from singleview3d.utils.config import PoseConfig, get_project_root
from singleview3d.utils.logger import get_logger

logger = get_logger("pose.estimator")

OFFICIAL_POSE_LANDMARKER_FULL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


class PoseEstimator:
    """CPU-based 33-landmark MediaPipe Pose Landmarker and RealSense 3D extractor."""

    def __init__(
        self,
        config: PoseConfig,
        project_root: Path | None = None,
        landmarker_backend: Any = None,
    ) -> None:
        self._config = config
        self._project_root = project_root or get_project_root()
        self._landmarker = landmarker_backend
        self._model_path = self._resolve_model_path(config.model_path)

    def _resolve_model_path(self, model_path: str | Path) -> Path:
        path = Path(model_path)
        if not path.is_absolute():
            path = self._project_root / path
        return path

    def load_model(self, model_path: str | Path | None = None) -> None:
        """Load the MediaPipe PoseLandmarker task bundle from disk."""
        target_path = (
            self._resolve_model_path(model_path)
            if model_path is not None
            else self._model_path
        )
        if not target_path.is_file():
            raise PoseModelNotFoundError(
                f"Pose model file not found: {target_path}\n"
                f"Download the official MediaPipe Pose Landmarker Full model (Apache 2.0) from:\n"
                f"  {OFFICIAL_POSE_LANDMARKER_FULL_URL}\n"
                f"and place it at: {target_path}"
            )

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=target_path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=self._config.num_poses,
            min_pose_detection_confidence=self._config.min_detection_confidence,
            min_pose_presence_confidence=self._config.min_presence_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._model_path = target_path
        logger.info(
            "Loaded MediaPipe PoseLandmarker (%s) from %s",
            self._config.model_variant,
            target_path,
        )

    def estimate_pose(
        self,
        rgb: np.ndarray,
        frame: RGBDFrame | None = None,
        human_mask: np.ndarray | None = None,
    ) -> PoseResult:
        """Detect 33 landmarks from RGB and optionally back-project using RealSense depth."""
        if self._landmarker is None:
            self.load_model()

        height, width = rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        t0 = time.perf_counter()
        mp_result = self._landmarker.detect(mp_image)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        num_poses = len(mp_result.pose_landmarks) if mp_result.pose_landmarks else 0
        if num_poses == 0:
            logger.warning("No pose detected in input RGB image.")
            return PoseResult(
                detected=False,
                num_poses_detected=0,
                landmarks_2d=[],
                world_landmarks=[],
                realsense_3d_landmarks=[],
                inference_time_ms=round(inference_ms, 3),
                quality_summary={
                    "detected": False,
                    "total_landmarks": 0,
                    "valid_3d_landmarks": 0,
                    "invalid_3d_landmarks": 0,
                },
            )

        raw_norm = mp_result.pose_landmarks[0]
        landmarks_2d: list[Landmark2D] = []
        for idx, lm in enumerate(raw_norm):
            name = (
                POSE_LANDMARK_NAMES[idx]
                if idx < len(POSE_LANDMARK_NAMES)
                else f"landmark_{idx}"
            )
            u_px, v_px, u_int, v_int, in_bounds = normalized_to_pixel(
                lm.x, lm.y, width=width, height=height
            )
            landmarks_2d.append(
                Landmark2D(
                    index=idx,
                    name=name,
                    x_norm=float(lm.x),
                    y_norm=float(lm.y),
                    z_norm=float(lm.z),
                    u_px=u_px,
                    v_px=v_px,
                    u_int=u_int,
                    v_int=v_int,
                    in_image_bounds=in_bounds,
                    visibility=float(lm.visibility)
                    if getattr(lm, "visibility", None) is not None
                    else None,
                    presence=float(lm.presence)
                    if getattr(lm, "presence", None) is not None
                    else None,
                )
            )

        world_landmarks: list[MediaPipeWorldLandmark] = []
        if mp_result.pose_world_landmarks:
            for idx, wlm in enumerate(mp_result.pose_world_landmarks[0]):
                name = (
                    POSE_LANDMARK_NAMES[idx]
                    if idx < len(POSE_LANDMARK_NAMES)
                    else f"landmark_{idx}"
                )
                world_landmarks.append(
                    MediaPipeWorldLandmark(
                        index=idx,
                        name=name,
                        x_m=float(wlm.x),
                        y_m=float(wlm.y),
                        z_m=float(wlm.z),
                        visibility=float(wlm.visibility)
                        if getattr(wlm, "visibility", None) is not None
                        else None,
                        presence=float(wlm.presence)
                        if getattr(wlm, "presence", None) is not None
                        else None,
                    )
                )

        realsense_3d: list[RealSense3DLandmark] = []
        if frame is not None:
            realsense_3d = extract_realsense_3d_landmarks(
                landmarks_2d=landmarks_2d,
                frame=frame,
                config=self._config,
                human_mask=human_mask,
            )

        valid_3d = sum(1 for lm in realsense_3d if lm.valid)
        invalid_3d = len(realsense_3d) - valid_3d
        vis_vals = [lm.visibility for lm in landmarks_2d if lm.visibility is not None]
        pres_vals = [lm.presence for lm in landmarks_2d if lm.presence is not None]

        quality_summary: dict[str, Any] = {
            "detected": True,
            "total_landmarks": len(landmarks_2d),
            "in_bounds_landmarks": sum(1 for lm in landmarks_2d if lm.in_image_bounds),
            "valid_3d_landmarks": valid_3d,
            "invalid_3d_landmarks": invalid_3d,
            "mean_visibility": round(float(np.mean(vis_vals)), 4) if vis_vals else None,
            "mean_presence": round(float(np.mean(pres_vals)), 4) if pres_vals else None,
        }

        return PoseResult(
            detected=True,
            num_poses_detected=num_poses,
            landmarks_2d=landmarks_2d,
            world_landmarks=world_landmarks,
            realsense_3d_landmarks=realsense_3d,
            inference_time_ms=round(inference_ms, 3),
            quality_summary=quality_summary,
        )

    def close(self) -> None:
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            self._landmarker.close()
            self._landmarker = None


def save_pose_outputs(
    rgb: np.ndarray,
    pose_result: PoseResult,
    pose_config: PoseConfig,
    output_dir: Path,
    camera_serial: str | None = None,
    frame_number: int | None = None,
) -> Path:
    """Save 2D/3D pose JSONs, 2D/3D skeleton images, and pose metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    skel_2d_bgr = draw_2d_skeleton(
        rgb=rgb,
        landmarks_2d=pose_result.landmarks_2d,
        realsense_3d=pose_result.realsense_3d_landmarks or None,
    )
    skel_3d_bgr = render_3d_skeleton(
        realsense_3d=pose_result.realsense_3d_landmarks,
        width=rgb.shape[1],
        height=rgb.shape[0],
    )

    cv2.imwrite(str(output_dir / "pose_landmarks_2d.png"), skel_2d_bgr)
    cv2.imwrite(str(output_dir / "pose_skeleton_3d.png"), skel_3d_bgr)

    with (output_dir / "pose_landmarks.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "detected": pose_result.detected,
                "num_poses_detected": pose_result.num_poses_detected,
                "image_resolution": {
                    "width": int(rgb.shape[1]),
                    "height": int(rgb.shape[0]),
                },
                "landmarks_2d": [lm.to_dict() for lm in pose_result.landmarks_2d],
            },
            handle,
            indent=2,
        )

    with (output_dir / "pose_landmarks_3d.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "coordinate_systems": {
                    "realsense_camera_3d": "Meters in RealSense color-aligned camera frame (+X right, +Y down, +Z forward)",
                    "mediapipe_world_3d": "Meters in MediaPipe hip-centered model-relative frame (kept separate)",
                },
                "realsense_3d_landmarks": [
                    lm.to_dict() for lm in pose_result.realsense_3d_landmarks
                ],
                "mediapipe_world_landmarks": [
                    lm.to_dict() for lm in pose_result.world_landmarks
                ],
            },
            handle,
            indent=2,
        )

    with (output_dir / "pose_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_variant": pose_config.model_variant,
                "model_path": pose_config.model_path,
                "camera_serial": camera_serial,
                "frame_number": frame_number,
                "inference_time_ms": pose_result.inference_time_ms,
                "quality_summary": pose_result.quality_summary,
                "depth_sampling_config": {
                    "radius_px": pose_config.depth_sample_radius_px,
                    "min_valid_depth_samples": pose_config.min_valid_depth_samples,
                    "max_depth_dispersion_m": pose_config.max_depth_dispersion_m,
                },
            },
            handle,
            indent=2,
        )

    return output_dir
