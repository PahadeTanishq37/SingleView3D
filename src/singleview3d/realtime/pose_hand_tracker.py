"""Real-time body pose (33) and hand (21x2) tracking with temporal filtering."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from singleview3d.pose.hand_estimator import HandDetectionResult, HandEstimator
from singleview3d.pose.landmark_3d import extract_realsense_3d_landmarks
from singleview3d.pose.landmarks import POSE_LANDMARK_NAMES, normalized_to_pixel
from singleview3d.pose.pose_estimator import PoseEstimator
from singleview3d.pose.pose_result import Landmark2D, RealSense3DLandmark
from singleview3d.realtime.observation_processor import LiveObservation
from singleview3d.realtime.perf_monitor import PerformanceMonitor
from singleview3d.realtime.temporal_filter import ConfidenceAwareLandmarkFilter


@dataclass(frozen=True)
class TrackedPoseAndHands:
    """Filtered 33 body landmarks (2D+3D) and 21-point left/right hand detections."""

    pose_2d: list[Landmark2D]
    pose_3d: list[RealSense3DLandmark]
    body_xyz_filtered: np.ndarray
    body_valid: np.ndarray
    hand_detection: HandDetectionResult


class RealtimePoseAndHandTracker:
    """Live MediaPipe Pose + HandLandmarker tracker with One Euro temporal smoothing."""

    def __init__(
        self,
        pose_estimator: PoseEstimator,
        hand_estimator: HandEstimator | None = None,
        project_root: Path | None = None,
        perf: PerformanceMonitor | None = None,
        hand_interval: int = 1,
    ) -> None:
        self._pose = pose_estimator
        self._hand = hand_estimator or HandEstimator(project_root=project_root)
        self._perf = perf
        self._hand_interval = max(1, int(hand_interval))
        self._body_filter = ConfidenceAwareLandmarkFilter(num_landmarks=33, dims=3, min_confidence=0.35, max_missing_frames=8)
        self._frame_idx = 0
        self._last_pose_2d: list[Landmark2D] = []
        self._last_hand: HandDetectionResult = HandDetectionResult(left=None, right=None, inference_time_ms=0.0)

    def track(
        self,
        obs: LiveObservation,
        drop_hands: bool = False,
    ) -> TrackedPoseAndHands:
        self._frame_idx += 1
        frame = obs.frame
        h, w = frame.depth_raw.shape

        # 1. Pose Landmarker (33 landmarks)
        t_p0 = time.perf_counter()
        pose_2d: list[Landmark2D] = []
        if getattr(self._pose, "_landmarker", None) is None and hasattr(self._pose, "load_model"):
            self._pose.load_model()
        if getattr(self._pose, "_landmarker", None) is not None:
            import mediapipe as mp
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.color)
            res = self._pose._landmarker.detect(mp_img)
            if getattr(res, "pose_landmarks", None):
                for idx, lm in enumerate(res.pose_landmarks[0]):
                    if idx >= len(POSE_LANDMARK_NAMES):
                        break
                    u_px, v_px, u_int, v_int, in_bounds = normalized_to_pixel(lm.x, lm.y, w, h)
                    pose_2d.append(
                        Landmark2D(
                            index=idx,
                            name=POSE_LANDMARK_NAMES[idx],
                            x_norm=float(lm.x),
                            y_norm=float(lm.y),
                            z_norm=float(lm.z),
                            u_px=u_px,
                            v_px=v_px,
                            u_int=u_int,
                            v_int=v_int,
                            in_image_bounds=in_bounds,
                            visibility=float(getattr(lm, "visibility", 0.9)),
                            presence=float(getattr(lm, "presence", 0.9)),
                        )
                    )
        if not pose_2d and self._last_pose_2d:
            pose_2d = self._last_pose_2d
        else:
            self._last_pose_2d = pose_2d

        pose_3d = extract_realsense_3d_landmarks(pose_2d, frame, self._pose._config) if pose_2d else []
        raw_xyz = np.zeros((33, 3), dtype=np.float32)
        raw_conf = np.zeros(33, dtype=np.float32)
        for lm3 in pose_3d:
            if lm3.valid and lm3.xyz_m is not None:
                raw_xyz[lm3.index] = lm3.xyz_m
                vis_c = pose_2d[lm3.index].visibility if lm3.index < len(pose_2d) else 0.9
                raw_conf[lm3.index] = vis_c if vis_c is not None else 0.9
        filt_xyz, filt_valid = self._body_filter.update(raw_xyz, raw_conf, frame.timestamp)
        if self._perf is not None:
            self._perf.record_latency("pose_inference", (time.perf_counter() - t_p0) * 1000.0)

        # 2. Hand Landmarker (21x2 landmarks)
        t_h0 = time.perf_counter()
        if not drop_hands and pose_2d and (self._frame_idx % self._hand_interval == 1 or self._last_hand.left is None):
            hand_det = self._hand.estimate_hands(frame, pose_2d, obs.clean_depth_m, obs.valid_depth_mask)
            self._last_hand = hand_det
        else:
            hand_det = HandDetectionResult(left=None, right=None, inference_time_ms=0.0) if drop_hands else self._last_hand
        if self._perf is not None:
            self._perf.record_latency("hand_inference", (time.perf_counter() - t_h0) * 1000.0)

        return TrackedPoseAndHands(
            pose_2d=pose_2d,
            pose_3d=pose_3d,
            body_xyz_filtered=filt_xyz,
            body_valid=filt_valid,
            hand_detection=hand_det,
        )
