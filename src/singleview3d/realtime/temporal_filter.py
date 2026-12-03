"""Temporal filtering (One Euro, confidence-aware landmark smoothing, mask EMA)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _smoothing_factor(t_e: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * t_e
    return r / (r + 1.0)


def _exponential_smoothing(a: float, x: np.ndarray, x_prev: np.ndarray) -> np.ndarray:
    return a * x + (1.0 - a) * x_prev


class OneEuroFilter:
    """Vector One Euro Filter balancing low-speed jitter suppression and fast-motion responsiveness."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x: np.ndarray, timestamp: float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float32)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x_arr.copy()
            self._dx_prev = np.zeros_like(x_arr)
            self._t_prev = float(timestamp)
            return x_arr.copy()

        t_e = max(float(timestamp) - self._t_prev, 1e-4)
        a_d = _smoothing_factor(t_e, self.d_cutoff)
        dx = (x_arr - self._x_prev) / t_e
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(dx_hat))
        a = _smoothing_factor(t_e, cutoff)
        x_hat = _exponential_smoothing(a, x_arr, self._x_prev)

        self._x_prev = x_hat.copy()
        self._dx_prev = dx_hat.copy()
        self._t_prev = float(timestamp)
        return x_hat


class ConfidenceAwareLandmarkFilter:
    """Per-landmark One Euro filter with confidence gating and missing-observation holdover."""

    def __init__(
        self,
        num_landmarks: int,
        dims: int = 3,
        min_confidence: float = 0.35,
        max_missing_frames: int = 8,
        min_cutoff: float = 1.3,
        beta: float = 0.05,
    ) -> None:
        self.num_landmarks = num_landmarks
        self.dims = dims
        self.min_confidence = min_confidence
        self.max_missing_frames = max_missing_frames
        self._filters = [OneEuroFilter(min_cutoff=min_cutoff, beta=beta) for _ in range(num_landmarks)]
        self._last_valid = np.zeros((num_landmarks, dims), dtype=np.float32)
        self._valid = np.zeros(num_landmarks, dtype=bool)
        self._missing_streak = np.zeros(num_landmarks, dtype=np.int32)

    def update(
        self,
        coords: np.ndarray,
        confidences: Sequence[float] | np.ndarray,
        timestamp: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter observed landmarks; hold last valid pose briefly if occluded."""
        c_arr = np.asarray(coords, dtype=np.float32)
        conf_arr = np.asarray(confidences, dtype=np.float32)
        out = np.zeros((self.num_landmarks, self.dims), dtype=np.float32)
        out_valid = np.zeros(self.num_landmarks, dtype=bool)

        for i in range(self.num_landmarks):
            is_obs = (
                conf_arr[i] >= self.min_confidence
                and np.all(np.isfinite(c_arr[i]))
                and (self.dims < 3 or c_arr[i, 2] > 0.05)
            )
            if is_obs:
                filtered = self._filters[i](c_arr[i], timestamp)
                self._last_valid[i] = filtered
                self._valid[i] = True
                self._missing_streak[i] = 0
                out[i] = filtered
                out_valid[i] = True
            elif self._valid[i] and self._missing_streak[i] < self.max_missing_frames:
                self._missing_streak[i] += 1
                out[i] = self._last_valid[i]
                out_valid[i] = True
            else:
                self._valid[i] = False
                self._filters[i].reset()
        return out, out_valid


class TemporalMaskSmoother:
    """EMA smoother for segmentation probability maps to prevent flicker deformation."""

    def __init__(self, alpha: float = 0.55, threshold: float = 0.50) -> None:
        self.alpha = float(alpha)
        self.threshold = float(threshold)
        self._prob_ema: np.ndarray | None = None

    def reset(self) -> None:
        self._prob_ema = None

    def update(self, prob_map: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Update EMA probability map; returns (smoothed_prob, binary_mask)."""
        if prob_map is None:
            if self._prob_ema is None:
                raise ValueError("No previous probability map available on segmentation failure.")
            return self._prob_ema, self._prob_ema >= self.threshold

        p = prob_map.astype(np.float32)
        if self._prob_ema is None or self._prob_ema.shape != p.shape:
            self._prob_ema = p.copy()
        else:
            self._prob_ema = self.alpha * p + (1.0 - self.alpha) * self._prob_ema
        return self._prob_ema, self._prob_ema >= self.threshold


def compute_landmark_jitter_mm(trajectory: np.ndarray) -> float:
    """Compute RMS frame-to-frame second-difference jitter (in mm) over valid frames."""
    if trajectory.shape[0] < 3:
        return 0.0
    accel = trajectory[2:] - 2.0 * trajectory[1:-1] + trajectory[:-2]
    return round(float(np.sqrt(np.mean(np.sum(accel**2, axis=-1))) * 1000.0), 3)
