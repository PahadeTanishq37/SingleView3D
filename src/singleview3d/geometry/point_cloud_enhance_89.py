"""Phase 8.9 Part C: Edge-aware depth filtering, SOR/ROR, and regional point-cloud quality."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open3d as o3d

from singleview3d.camera import RGBDFrame
from singleview3d.optimization.depth_alignment import build_clean_human_point_cloud
from singleview3d.optimization.region_aware_refinement import _build_pixel_region_map
from singleview3d.pose import RealSense3DLandmark
from singleview3d.reconstruction import MeshData
from singleview3d.utils.config import OptimizationConfig


@dataclass(frozen=True)
class EnhancedPointCloud89:
    """Filtered observed RGB-D human point cloud with normals and regional density stats."""

    raw_points: np.ndarray
    raw_colors: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    normals: np.ndarray
    stats: dict[str, Any]


def enhance_observed_point_cloud_89(
    frame: RGBDFrame,
    human_mask: np.ndarray,
    mesh: MeshData,
    opt_config: OptimizationConfig,
    realsense_3d_landmarks: list[RealSense3DLandmark] | None = None,
    edge_grad_thresh_m: float = 0.08,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 2.2,
) -> EnhancedPointCloud89:
    """Filter flying silhouette pixels and statistical outliers without erasing fingers/face."""
    pc_raw = build_clean_human_point_cloud(
        frame=frame,
        human_mask=human_mask,
        realsense_3d_landmarks=realsense_3d_landmarks,
        config=opt_config,
        initial_mesh=mesh,
    )

    # 1. Edge-aware depth discontinuity rejection
    depth_m = pc_raw.clean_depth_map
    gx = cv2.Sobel(depth_m, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(depth_m, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad = np.sqrt(gx**2 + gy**2)
    edge_clean_mask = pc_raw.valid_mask & (grad <= edge_grad_thresh_m)

    v_idx, u_idx = np.nonzero(edge_clean_mask)
    if v_idx.size == 0:
        return EnhancedPointCloud89(
            raw_points=pc_raw.points,
            raw_colors=pc_raw.colors,
            points=pc_raw.points,
            colors=pc_raw.colors,
            normals=np.zeros_like(pc_raw.points),
            stats={"raw_points": int(pc_raw.points.shape[0]), "filtered_points": int(pc_raw.points.shape[0]), "rejected_pct": 0.0, "regional_density": {}},
        )

    intr = frame.intrinsics
    z = depth_m[v_idx, u_idx].astype(np.float32)
    x = (u_idx.astype(np.float32) - intr.cx) * z / intr.fx
    y = (v_idx.astype(np.float32) - intr.cy) * z / intr.fy
    pts_edge = np.stack((x, y, z), axis=-1).astype(np.float32)
    cols_edge = frame.color[v_idx, u_idx].astype(np.uint8)

    # 2. Open3D Statistical Outlier Removal + Normal Estimation
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_edge.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(cols_edge.astype(np.float64) / 255.0)
    if pts_edge.shape[0] > sor_neighbors:
        pcd_clean, ind = pcd.remove_statistical_outlier(nb_neighbors=sor_neighbors, std_ratio=sor_std_ratio)
        ind_np = np.asarray(ind, dtype=np.int64)
        u_kept, v_kept = u_idx[ind_np], v_idx[ind_np]
    else:
        pcd_clean = pcd
        u_kept, v_kept = u_idx, v_idx

    pcd_clean.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=20))
    pts_out = np.asarray(pcd_clean.points, dtype=np.float32)
    cols_out = np.clip(np.rint(np.asarray(pcd_clean.colors) * 255.0), 0, 255).astype(np.uint8)
    norms_out = np.asarray(pcd_clean.normals, dtype=np.float32)

    # Regional density breakdown
    pix_reg = _build_pixel_region_map(mesh, human_mask & (depth_m > 0.1), depth_m, intr)
    kept_img = np.zeros_like(human_mask, dtype=bool)
    kept_img[v_kept, u_kept] = True
    reg_groups = {
        "head_face": ("face_head", "neck"),
        "hands": ("hands",),
        "torso": ("chest_torso", "abdomen_waist", "hips"),
        "arms": ("shoulders", "left_arm", "right_arm"),
        "legs": ("left_thigh", "right_thigh", "knees", "legs_feet"),
    }
    reg_density: dict[str, int] = {}
    for g_name, sks in reg_groups.items():
        gm = np.zeros_like(human_mask)
        for sk in sks:
            gm |= pix_reg[sk]
        reg_density[g_name] = int(np.count_nonzero(gm & kept_img))

    n_raw = int(pc_raw.points.shape[0])
    n_filt = int(pts_out.shape[0])
    rej_pct = round(100.0 * max(0, n_raw - n_filt) / max(n_raw, 1), 2)
    return EnhancedPointCloud89(
        raw_points=pc_raw.points,
        raw_colors=pc_raw.colors,
        points=pts_out,
        colors=cols_out,
        normals=norms_out,
        stats={
            "raw_points": n_raw,
            "edge_filtered_points": int(pts_edge.shape[0]),
            "filtered_points": n_filt,
            "rejected_points": max(0, n_raw - n_filt),
            "rejected_pct": rej_pct,
            "regional_point_counts": reg_density,
        },
    )


def save_enhanced_point_cloud_ply(pcd_res: EnhancedPointCloud89, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcd_res.points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(pcd_res.colors.astype(np.float64) / 255.0)
    if pcd_res.normals.shape == pcd_res.points.shape:
        pcd.normals = o3d.utility.Vector3dVector(pcd_res.normals.astype(np.float64))
    o3d.io.write_point_cloud(str(out_path), pcd)
    return out_path
