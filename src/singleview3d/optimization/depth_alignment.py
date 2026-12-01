"""Clean human-only point cloud extraction and adaptive outlier filtering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from singleview3d.camera import RGBDFrame
from singleview3d.pose import RealSense3DLandmark
from singleview3d.reconstruction import MeshData
from singleview3d.utils.config import OptimizationConfig


@dataclass(frozen=True)
class HumanPointCloud:
    """Clean camera-coordinate human point cloud and aligned depth map."""

    points: np.ndarray
    colors: np.ndarray
    clean_depth_map: np.ndarray
    valid_mask: np.ndarray
    stats: dict[str, Any]


def build_clean_human_point_cloud(
    frame: RGBDFrame,
    human_mask: np.ndarray,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None,
    config: OptimizationConfig,
    initial_mesh: MeshData | None = None,
) -> HumanPointCloud:
    """Extract a clean human-only point cloud from uint16 RealSense depth.

    Uses valid 3D pose landmarks (and/or initial mesh depth) to adaptively bound
    the plausible body depth range and reject background leakage without an
    arbitrary fixed depth band.
    """
    if frame.depth_raw.dtype != np.uint16:
        raise ValueError(f"depth_raw must be uint16, got {frame.depth_raw.dtype}")
    if human_mask.shape != frame.depth_raw.shape:
        raise ValueError(
            f"human_mask shape {human_mask.shape} != depth shape {frame.depth_raw.shape}"
        )
    if frame.depth_scale <= 0:
        raise ValueError(f"depth_scale must be positive, got {frame.depth_scale}")

    raw_mask_pixels = int(np.count_nonzero(human_mask))
    depth_m = frame.depth_raw.astype(np.float32) * np.float32(frame.depth_scale)
    nonzero_mask = human_mask & (frame.depth_raw > 0) & np.isfinite(depth_m)
    nonzero_pixels = int(np.count_nonzero(nonzero_mask))

    if nonzero_pixels == 0:
        return HumanPointCloud(
            points=np.empty((0, 3), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.uint8),
            clean_depth_map=np.zeros_like(depth_m, dtype=np.float32),
            valid_mask=np.zeros_like(human_mask, dtype=bool),
            stats={
                "raw_mask_pixels": raw_mask_pixels,
                "nonzero_depth_pixels": 0,
                "kept_points": 0,
                "rejected_outliers": 0,
                "z_low_m": None,
                "z_high_m": None,
                "median_z_m": None,
            },
        )

    # Determine adaptive plausible body-depth bounds from 3D landmarks / initial mesh.
    ref_z_values: list[float] = []
    if realsense_3d_landmarks:
        for lm in realsense_3d_landmarks:
            if lm.valid and lm.xyz_m is not None and lm.xyz_m[2] > 0:
                ref_z_values.append(float(lm.xyz_m[2]))

    if not ref_z_values and initial_mesh is not None:
        valid_mesh_z = initial_mesh.vertices[:, 2]
        valid_mesh_z = valid_mesh_z[valid_mesh_z > 0]
        if valid_mesh_z.size > 0:
            ref_z_values = [
                float(np.percentile(valid_mesh_z, 5)),
                float(np.percentile(valid_mesh_z, 95)),
            ]

    if ref_z_values:
        z_low = max(0.1, min(ref_z_values) - config.landmark_depth_margin_m)
        z_high = max(ref_z_values) + config.landmark_depth_margin_m
        band_mask = nonzero_mask & (depth_m >= z_low) & (depth_m <= z_high)
    else:
        z_low = None
        z_high = None
        band_mask = nonzero_mask

    # Statistical MAD outlier rejection on the remaining foreground depths.
    band_depths = depth_m[band_mask]
    if band_depths.size > 0:
        med_z = float(np.median(band_depths))
        mad = float(np.median(np.abs(band_depths - med_z)))
        robust_sigma = max(1.4826 * mad, 0.08)  # Floor at 8 cm to protect extremities
        clean_mask = band_mask & (
            np.abs(depth_m - med_z) <= config.mad_outlier_k * robust_sigma
        )
    else:
        med_z = None
        clean_mask = band_mask

    kept_points = int(np.count_nonzero(clean_mask))
    rejected_outliers = nonzero_pixels - kept_points

    v_idx, u_idx = np.nonzero(clean_mask)
    z = depth_m[v_idx, u_idx]
    intr = frame.intrinsics
    x = (u_idx.astype(np.float32) - np.float32(intr.cx)) * z / np.float32(intr.fx)
    y = (v_idx.astype(np.float32) - np.float32(intr.cy)) * z / np.float32(intr.fy)

    points = np.stack((x, y, z), axis=-1).astype(np.float32)
    colors = frame.color[v_idx, u_idx].astype(np.uint8)
    clean_depth_map = np.where(clean_mask, depth_m, np.float32(0.0))

    return HumanPointCloud(
        points=points,
        colors=colors,
        clean_depth_map=clean_depth_map,
        valid_mask=clean_mask,
        stats={
            "raw_mask_pixels": raw_mask_pixels,
            "nonzero_depth_pixels": nonzero_pixels,
            "kept_points": kept_points,
            "rejected_outliers": rejected_outliers,
            "z_low_m": round(z_low, 4) if z_low is not None else None,
            "z_high_m": round(z_high, 4) if z_high is not None else None,
            "median_z_m": round(med_z, 4) if med_z is not None else None,
        },
    )


def save_point_cloud_ply(
    point_cloud: HumanPointCloud,
    ply_path: Path,
    metadata_path: Path | None = None,
) -> Path:
    """Export the clean human point cloud as PLY and optional metadata JSON."""
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    pc = trimesh.PointCloud(vertices=point_cloud.points, colors=point_cloud.colors)
    pc.export(str(ply_path), file_type="ply")

    if metadata_path is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(point_cloud.stats, handle, indent=2)
    return ply_path
