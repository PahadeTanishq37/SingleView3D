"""Real-time depth preprocessing, smoothed segmentation, and observed point-cloud generation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from singleview3d.camera import RGBDFrame
from singleview3d.preprocessing.depth import preprocess_depth
from singleview3d.preprocessing.segmentation import HumanSegmentation
from singleview3d.realtime.perf_monitor import PerformanceMonitor
from singleview3d.realtime.temporal_filter import TemporalMaskSmoother
from singleview3d.utils.config import PreprocessingConfig, SegmentationConfig


@dataclass(frozen=True)
class LiveObservation:
    """Processed RGB-D observation for a single frame."""

    frame: RGBDFrame
    clean_depth_m: np.ndarray
    valid_depth_mask: np.ndarray
    human_mask: np.ndarray
    prob_map: np.ndarray
    points_cam: np.ndarray
    colors_rgb: np.ndarray


class RealtimeObservationProcessor:
    """Fast CPU depth cleaning, temporal segmentation, and strided point-cloud back-projection."""

    def __init__(
        self,
        preproc_config: PreprocessingConfig,
        seg_config: SegmentationConfig,
        project_root: Path | None = None,
        seg_interval: int = 1,
        max_points: int = 25_000,
        perf: PerformanceMonitor | None = None,
        segmenter: HumanSegmentation | None = None,
    ) -> None:
        self._preproc_cfg = preproc_config
        self._seg = segmenter or HumanSegmentation(seg_config, project_root=project_root)
        self._seg_interval = max(1, int(seg_interval))
        self._max_points = max(1000, int(max_points))
        self._perf = perf
        self._mask_smoother = TemporalMaskSmoother(alpha=0.55, threshold=0.50)
        self._frame_idx = 0
        self._last_raw_prob: np.ndarray | None = None

    def process(self, frame: RGBDFrame, force_seg_failure: bool = False) -> LiveObservation:
        self._frame_idx += 1

        # 1. Depth preprocessing
        t_d0 = time.perf_counter()
        prep = preprocess_depth(
            frame.depth_raw,
            frame.depth_scale,
            min_depth_m=self._preproc_cfg.min_depth_m,
            max_depth_m=self._preproc_cfg.max_depth_m,
        )
        clean_depth, valid_d = prep.clipped_depth_meters, prep.valid_mask
        if self._perf is not None:
            self._perf.record_latency("depth_preprocessing", (time.perf_counter() - t_d0) * 1000.0)

        # 2. Segmentation (with frame skipping & failure resilience)
        t_s0 = time.perf_counter()
        raw_prob: np.ndarray | None = None
        if not force_seg_failure and (self._frame_idx % self._seg_interval == 1 or self._last_raw_prob is None):
            try:
                if getattr(self._seg, "_segmenter", None) is None and hasattr(self._seg, "load_model"):
                    self._seg.load_model()
                if getattr(self._seg, "_segmenter", None) is not None:
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.color)
                    seg_res = self._seg._segmenter.segment(mp_img)
                    if getattr(seg_res, "confidence_masks", None):
                        raw_prob = np.asarray(seg_res.confidence_masks[0].numpy_view(), dtype=np.float32)
                        if raw_prob.shape != frame.depth_raw.shape:
                            raw_prob = cv2.resize(raw_prob, (frame.intrinsics.width, frame.intrinsics.height))
                        self._last_raw_prob = raw_prob
            except Exception:
                raw_prob = None
        else:
            raw_prob = self._last_raw_prob

        if raw_prob is None and self._last_raw_prob is None:
            # Fallback to depth-valid foreground mask if segmentation hasn't initialized yet
            raw_prob = valid_d.astype(np.float32)

        prob_smooth, human_mask = self._mask_smoother.update(raw_prob)
        if self._perf is not None:
            self._perf.record_latency("segmentation", (time.perf_counter() - t_s0) * 1000.0)

        # 3. Calibrated point-cloud back-projection
        t_p0 = time.perf_counter()
        fg = human_mask & valid_d & (clean_depth > 0.1)
        v_idx, u_idx = np.nonzero(fg)
        if v_idx.size > self._max_points:
            step = max(1, v_idx.size // self._max_points)
            v_idx = v_idx[::step][: self._max_points]
            u_idx = u_idx[::step][: self._max_points]

        if v_idx.size > 0:
            z = clean_depth[v_idx, u_idx].astype(np.float32)
            intr = frame.intrinsics
            x = (u_idx.astype(np.float32) - np.float32(intr.cx)) * z / np.float32(intr.fx)
            y = (v_idx.astype(np.float32) - np.float32(intr.cy)) * z / np.float32(intr.fy)
            pts = np.stack((x, y, z), axis=-1).astype(np.float32)
            cols = frame.color[v_idx, u_idx].astype(np.uint8)
        else:
            pts = np.empty((0, 3), dtype=np.float32)
            cols = np.empty((0, 3), dtype=np.uint8)

        if self._perf is not None:
            self._perf.record_latency("point_cloud_generation", (time.perf_counter() - t_p0) * 1000.0)

        return LiveObservation(
            frame=frame,
            clean_depth_m=clean_depth,
            valid_depth_mask=valid_d,
            human_mask=human_mask,
            prob_map=prob_smooth,
            points_cam=pts,
            colors_rgb=cols,
        )
