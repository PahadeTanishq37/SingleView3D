"""33-landmark pose skeleton graph and 2D/3D visualizations."""

from __future__ import annotations

import cv2
import numpy as np

from singleview3d.pose.pose_result import Landmark2D, RealSense3DLandmark

# Standard MediaPipe 33-landmark skeleton connections
POSE_SKELETON_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm & hand
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Right arm & hand
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Left leg & foot
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right leg & foot
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)


def draw_2d_skeleton(
    rgb: np.ndarray,
    landmarks_2d: list[Landmark2D],
    realsense_3d: list[RealSense3DLandmark] | None = None,
) -> np.ndarray:
    """Draw 2D landmarks and skeleton connections on RGB, returning a BGR image."""
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not landmarks_2d:
        cv2.putText(
            canvas,
            "No pose detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return canvas

    lm_by_idx = {lm.index: lm for lm in landmarks_2d}
    valid_3d_by_idx = (
        {lm.index: lm.valid for lm in realsense_3d} if realsense_3d else {}
    )

    for idx_a, idx_b in POSE_SKELETON_CONNECTIONS:
        lm_a = lm_by_idx.get(idx_a)
        lm_b = lm_by_idx.get(idx_b)
        if lm_a is None or lm_b is None:
            continue
        if not (lm_a.in_image_bounds and lm_b.in_image_bounds):
            continue
        cv2.line(
            canvas,
            (lm_a.u_int, lm_a.v_int),
            (lm_b.u_int, lm_b.v_int),
            (255, 220, 0),
            2,
            cv2.LINE_AA,
        )

    for lm in landmarks_2d:
        if not lm.in_image_bounds:
            continue
        has_3d = valid_3d_by_idx.get(lm.index, False)
        color = (0, 220, 0) if has_3d else (0, 140, 255)
        cv2.circle(canvas, (lm.u_int, lm.v_int), 4, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (lm.u_int, lm.v_int), 5, (20, 20, 20), 1, cv2.LINE_AA)

    valid_count = sum(1 for v in valid_3d_by_idx.values() if v)
    cv2.putText(
        canvas,
        f"Landmarks: {len(landmarks_2d)} | Valid 3D: {valid_count} (green=3D, orange=2D only)",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def render_3d_skeleton(
    realsense_3d: list[RealSense3DLandmark],
    width: int = 848,
    height: int = 480,
) -> np.ndarray:
    """Render a 3D RealSense camera-coordinate skeleton projection onto a BGR canvas.

    Only valid 3D landmarks are plotted and connected; invalid landmarks are omitted.
    """
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    valid_map = {
        lm.index: lm.xyz_m
        for lm in realsense_3d
        if lm.valid and lm.xyz_m is not None
    }

    if not valid_map:
        cv2.putText(
            canvas,
            "No valid RealSense 3D landmarks available",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
        return canvas

    coords = np.array(list(valid_map.values()), dtype=np.float32)
    center = np.mean(coords, axis=0)
    centered = coords - center

    # Slight yaw rotation (20 deg) so depth (Z) variation is visually apparent.
    theta = np.deg2rad(20.0)
    rot_y = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ],
        dtype=np.float32,
    )
    rotated = centered @ rot_y.T

    span_x = max(float(np.ptp(rotated[:, 0])), 0.5)
    span_y = max(float(np.ptp(rotated[:, 1])), 0.5)
    scale = min((width * 0.72) / span_x, (height * 0.76) / span_y)

    projected: dict[int, tuple[int, int]] = {}
    for idx, pt_rot in zip(valid_map.keys(), rotated):
        px = int(round(width * 0.5 + pt_rot[0] * scale))
        py = int(round(height * 0.5 + pt_rot[1] * scale))
        projected[idx] = (px, py)

    for idx_a, idx_b in POSE_SKELETON_CONNECTIONS:
        if idx_a in projected and idx_b in projected:
            cv2.line(
                canvas,
                projected[idx_a],
                projected[idx_b],
                (255, 200, 60),
                2,
                cv2.LINE_AA,
            )

    for idx, (px, py) in projected.items():
        z_val = valid_map[idx][2]
        cv2.circle(canvas, (px, py), 5, (0, 230, 110), -1, cv2.LINE_AA)
        if idx in {0, 11, 12, 15, 16, 23, 24, 27, 28}:
            cv2.putText(
                canvas,
                f"{z_val:.2f}m",
                (px + 6, py - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )

    cv2.putText(
        canvas,
        f"RealSense 3D Skeleton (valid={len(valid_map)}/33, center Z={center[2]:.2f}m)",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas
