"""RGB-D depth masking, optional distance clipping, and visualization."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

COLORMAP_MAP = {
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "plasma": cv2.COLORMAP_PLASMA,
    "inferno": cv2.COLORMAP_INFERNO,
}


@dataclass(frozen=True)
class PreprocessedDepth:
    """Preprocessed depth outputs preserving raw depth arrays."""

    depth_raw: np.ndarray
    depth_meters: np.ndarray
    valid_mask: np.ndarray
    clipped_depth_meters: np.ndarray
    visualization_bgr: np.ndarray


def create_depth_visualization(
    depth_meters: np.ndarray,
    valid_mask: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
    colormap: str = "turbo",
) -> np.ndarray:
    """Render an 8-bit BGR colormap of depth for human inspection only."""
    cmap_code = COLORMAP_MAP.get(colormap.lower(), cv2.COLORMAP_TURBO)
    span = max(max_depth_m - min_depth_m, 1e-6)

    normalized = np.zeros(depth_meters.shape, dtype=np.uint8)
    if np.any(valid_mask):
        clamped = np.clip(depth_meters[valid_mask], min_depth_m, max_depth_m)
        scaled = ((clamped - min_depth_m) / span) * 255.0
        normalized[valid_mask] = scaled.astype(np.uint8)

    colorized = cv2.applyColorMap(normalized, cmap_code)
    colorized[~valid_mask] = 0
    return colorized


def preprocess_depth(
    depth_raw: np.ndarray,
    depth_scale: float,
    min_depth_m: float = 0.3,
    max_depth_m: float = 4.0,
    clip_depth: bool = True,
    colormap: str = "turbo",
) -> PreprocessedDepth:
    """Mask invalid/zero depth, optionally clip by distance, and build visualization.

    The original `depth_raw` uint16 array is never modified.
    """
    if depth_raw.dtype != np.uint16:
        raise ValueError(f"depth_raw must be uint16, got {depth_raw.dtype}")
    if depth_scale <= 0:
        raise ValueError(f"depth_scale must be positive, got {depth_scale}")
    if min_depth_m >= max_depth_m:
        raise ValueError("min_depth_m must be strictly less than max_depth_m")

    depth_meters = depth_raw.astype(np.float32) * np.float32(depth_scale)
    valid_mask = (depth_raw > 0) & np.isfinite(depth_meters)
    if clip_depth:
        valid_mask = (
            valid_mask
            & (depth_meters >= np.float32(min_depth_m))
            & (depth_meters <= np.float32(max_depth_m))
        )

    clipped_depth_meters = np.where(valid_mask, depth_meters, np.float32(0.0))
    visualization_bgr = create_depth_visualization(
        depth_meters=depth_meters,
        valid_mask=valid_mask,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        colormap=colormap,
    )

    return PreprocessedDepth(
        depth_raw=depth_raw,
        depth_meters=depth_meters,
        valid_mask=valid_mask,
        clipped_depth_meters=clipped_depth_meters,
        visualization_bgr=visualization_bgr,
    )
