"""RealSense depth sampling, pinhole back-projection, and 3D landmark quality."""

from __future__ import annotations

import cv2
import numpy as np

from singleview3d.camera import CameraIntrinsics, RGBDFrame
from singleview3d.pose.pose_result import Landmark2D, RealSense3DLandmark
from singleview3d.utils.config import PoseConfig


def backproject_pixel_to_camera(
    u: float,
    v: float,
    z_m: float,
    intrinsics: CameraIntrinsics,
) -> tuple[float, float, float]:
    """Back-project a pixel (u, v) and depth z_m (meters) into camera 3D [X, Y, Z]."""
    if z_m <= 0:
        raise ValueError(f"Depth z_m must be positive for back-projection, got {z_m}")
    x_m = (float(u) - float(intrinsics.cx)) * float(z_m) / float(intrinsics.fx)
    y_m = (float(v) - float(intrinsics.cy)) * float(z_m) / float(intrinsics.fy)
    return (x_m, y_m, float(z_m))


def sample_robust_depth(
    depth_raw: np.ndarray,
    depth_scale: float,
    u_int: int,
    v_int: int,
    radius_px: int,
    human_mask: np.ndarray | None = None,
) -> tuple[int, float | None, float | None]:
    """Sample local neighborhood around (u_int, v_int) and return robust median depth.

    Ignores zero/invalid depth and rejects background pixels when `human_mask` is given.
    """
    h, w = depth_raw.shape
    if not (0 <= u_int < w and 0 <= v_int < h):
        return 0, None, None

    x0 = max(0, u_int - radius_px)
    x1 = min(w, u_int + radius_px + 1)
    y0 = max(0, v_int - radius_px)
    y1 = min(h, v_int + radius_px + 1)

    patch_depth = depth_raw[y0:y1, x0:x1]
    valid = patch_depth > 0
    if human_mask is not None:
        patch_mask = human_mask[y0:y1, x0:x1]
        valid = valid & patch_mask

    sample_count = int(np.count_nonzero(valid))
    if sample_count == 0:
        return 0, None, None

    depths_m = patch_depth[valid].astype(np.float32) * np.float32(depth_scale)
    median_m = float(np.median(depths_m))
    dispersion_m = float(np.std(depths_m))
    return sample_count, median_m, dispersion_m


def _compute_interior_mask(
    human_mask: np.ndarray | None,
    margin_px: int,
) -> np.ndarray | None:
    if human_mask is None or margin_px <= 0:
        return human_mask
    kernel_size = 2 * margin_px + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    eroded = cv2.erode(human_mask.astype(np.uint8), kernel, iterations=1)
    return eroded > 0


def extract_realsense_3d_landmarks(
    landmarks_2d: list[Landmark2D],
    frame: RGBDFrame,
    config: PoseConfig,
    human_mask: np.ndarray | None = None,
) -> list[RealSense3DLandmark]:
    """Compute camera-coordinate 3D landmarks from aligned RealSense depth and intrinsics."""
    if human_mask is not None and human_mask.shape != frame.depth_raw.shape:
        raise ValueError(
            f"human_mask shape {human_mask.shape} != depth shape {frame.depth_raw.shape}"
        )

    interior_mask = _compute_interior_mask(human_mask, config.boundary_margin_px)
    results: list[RealSense3DLandmark] = []

    for lm in landmarks_2d:
        flags: list[str] = []

        if lm.visibility is not None and lm.visibility < config.min_visibility_confidence:
            flags.append("occluded")
        if lm.presence is not None and lm.presence < config.min_presence_confidence:
            flags.append("low_confidence")

        if not lm.in_image_bounds:
            flags.append("out_of_bounds")
            results.append(
                RealSense3DLandmark(
                    index=lm.index,
                    name=lm.name,
                    valid=False,
                    xyz_m=None,
                    depth_sample_count=0,
                    median_depth_m=None,
                    depth_dispersion_m=None,
                    inside_segmentation_mask=False if human_mask is not None else None,
                    near_mask_boundary=False if human_mask is not None else None,
                    flags=flags,
                )
            )
            continue

        inside_mask: bool | None = None
        near_boundary: bool | None = None
        if human_mask is not None:
            inside_mask = bool(human_mask[lm.v_int, lm.u_int])
            if not inside_mask:
                flags.append("outside_mask")
                near_boundary = False
            elif interior_mask is not None:
                near_boundary = not bool(interior_mask[lm.v_int, lm.u_int])
                if near_boundary:
                    flags.append("near_mask_boundary")
            else:
                near_boundary = False

        sample_count, median_m, dispersion_m = sample_robust_depth(
            depth_raw=frame.depth_raw,
            depth_scale=frame.depth_scale,
            u_int=lm.u_int,
            v_int=lm.v_int,
            radius_px=config.depth_sample_radius_px,
            human_mask=human_mask,
        )

        depth_valid = True
        if sample_count < config.min_valid_depth_samples or median_m is None:
            flags.append("missing_depth")
            depth_valid = False
        elif dispersion_m is not None and dispersion_m > config.max_depth_dispersion_m:
            flags.append("high_depth_dispersion")
            depth_valid = False

        xyz_m = (
            backproject_pixel_to_camera(lm.u_px, lm.v_px, median_m, frame.intrinsics)
            if depth_valid and median_m is not None
            else None
        )

        results.append(
            RealSense3DLandmark(
                index=lm.index,
                name=lm.name,
                valid=xyz_m is not None,
                xyz_m=xyz_m,
                depth_sample_count=sample_count,
                median_depth_m=median_m,
                depth_dispersion_m=dispersion_m,
                inside_segmentation_mask=inside_mask,
                near_mask_boundary=near_boundary,
                flags=flags,
            )
        )

    return results
