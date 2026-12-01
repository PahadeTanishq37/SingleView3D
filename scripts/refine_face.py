"""CLI entrypoint for Phase 6.2 face-aware SMPL-X head/face refinement."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_smplx import _load_saved_landmarks_2d  # noqa: E402
from optimize_depth import _load_smplx_parameters  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.optimization import (  # noqa: E402
    compute_visible_vertex_mask,
    rasterize_mesh_depth_and_silhouette,
    refine_head_and_face,
)
from singleview3d.pose import FaceEstimator  # noqa: E402
from singleview3d.preprocessing.depth import create_depth_visualization  # noqa: E402
from singleview3d.reconstruction import (  # noqa: E402
    MeshData,
    SMPLXModel,
    export_mesh_obj,
    export_mesh_ply,
    save_parameters_json,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def _draw_face_crop_panel(
    rgb: np.ndarray,
    roi_bbox: tuple[int, int, int, int],
    reproj: dict,
    mesh: MeshData,
    intrinsics,
    title: str,
    scale: int = 4,
) -> np.ndarray:
    x0, y0, x1, y1 = roi_bbox
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Draw SMPL-X head contour + visible vertices
    _, sil = rasterize_mesh_depth_and_silhouette(mesh.vertices, mesh.faces, intrinsics)
    contours, _ = cv2.findContours(
        sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, contours, -1, (0, 165, 255), 1)

    crop = canvas[y0:y1, x0:x1]
    enlarged = cv2.resize(
        crop, (crop.shape[1] * scale, crop.shape[0] * scale), interpolation=cv2.INTER_CUBIC
    )

    for pt in reproj.get("per_point", []):
        tu, tv = pt["target_uv"]
        t_pt = (int(round((tu - x0) * scale)), int(round((tv - y0) * scale)))
        cv2.circle(enlarged, t_pt, 4, (0, 220, 0), -1, cv2.LINE_AA)
        if pt.get("valid") and pt.get("projected_uv") is not None:
            pu, pv = pt["projected_uv"]
            p_pt = (int(round((pu - x0) * scale)), int(round((pv - y0) * scale)))
            cv2.line(enlarged, t_pt, p_pt, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(enlarged, p_pt, 3, (0, 0, 255), -1, cv2.LINE_AA)

    cv2.rectangle(enlarged, (0, 0), (enlarged.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        enlarged,
        title,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return enlarged


def _draw_full_body_overlay(
    rgb: np.ndarray,
    mesh: MeshData,
    intrinsics,
    metrics: dict,
) -> np.ndarray:
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis_mask, _, sil = compute_visible_vertex_mask(mesh.vertices, mesh.faces, intrinsics)
    vis_verts = mesh.vertices[vis_mask]
    if vis_verts.shape[0] > 0:
        z_s = np.maximum(vis_verts[:, 2], 0.1)
        u = np.rint(intrinsics.fx * (vis_verts[:, 0] / z_s) + intrinsics.cx).astype(np.int32)
        v = np.rint(intrinsics.fy * (vis_verts[:, 1] / z_s) + intrinsics.cy).astype(np.int32)
        ok = (u >= 0) & (u < intrinsics.width) & (v >= 0) & (v < intrinsics.height)
        for px, py in zip(u[ok], v[ok]):
            canvas[py, px] = (0, 255, 180)

    contours, _ = cv2.findContours(
        sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, contours, -1, (0, 165, 255), 2)

    af = metrics["after_face"]
    bf = metrics["before_face"]
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"Phase 6.2 Face-Refined | Face Err: {bf['mean_error_px']} -> {af['mean_error_px']} px | Head IoU: {bf['head_roi_silhouette_iou']} -> {af['head_roi_silhouette_iou']}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.2 face-aware SMPL-X head/face refinement on CPU."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=80,
        help="Head/face optimization iterations (default: 80).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.refine_face")

    input_dir = args.input if args.input.is_absolute() else (PROJECT_ROOT / args.input)
    session_name = input_dir.name

    processed_root = Path(config.outputs.processed_dir)
    if not processed_root.is_absolute():
        processed_root = PROJECT_ROOT / processed_root
    outputs_root = Path(config.outputs.outputs_dir)
    if not outputs_root.is_absolute():
        outputs_root = PROJECT_ROOT / outputs_root

    mask_path = processed_root / session_name / "human_mask.png"
    pose_2d_path = processed_root / session_name / "pose" / "pose_landmarks.json"
    p61_params_path = (
        outputs_root / session_name / "depth_optimized_refined" / "refined_parameters.json"
    )
    out_dir = outputs_root / session_name / "face_refined"

    for req in (mask_path, pose_2d_path, p61_params_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    human_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    pose_landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    p61_params = _load_smplx_parameters(p61_params_path)

    face_estimator = FaceEstimator(project_root=PROJECT_ROOT)
    try:
        face_result = face_estimator.estimate_face(
            rgb=frame.color,
            pose_landmarks_2d=pose_landmarks_2d,
            frame=frame,
            human_mask=human_mask,
        )
    finally:
        face_estimator.close()

    if not face_result.detected:
        logger.error("Face detection failed on head ROI; aborting.")
        return 1

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=p61_params.gender)
    before_mesh = model.generate_mesh(p61_params)

    ref_result = refine_head_and_face(
        smplx_model=model,
        frame=frame,
        human_mask=human_mask,
        face_result=face_result,
        pose_landmarks_2d=pose_landmarks_2d,
        base_params=p61_params,
        iterations=args.iterations,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(ref_result.refined_mesh, out_dir / "face_refined_mesh.obj")
    export_mesh_ply(ref_result.refined_mesh, out_dir / "face_refined_mesh.ply")
    save_parameters_json(ref_result.refined_params, out_dir / "face_refined_parameters.json")

    with (out_dir / "face_landmarks_2d.json").open("w", encoding="utf-8") as h:
        json.dump(
            {
                "roi_bbox": list(face_result.roi_bbox),
                "upscale_factor": face_result.upscale_factor,
                "inference_time_ms": face_result.inference_time_ms,
                "semantic_landmarks": [lm.to_dict() for lm in face_result.semantic_landmarks],
            },
            h,
            indent=2,
        )

    # Extract 3D RealSense coordinates for valid facial landmarks
    face_3d_list = []
    for lm in face_result.semantic_landmarks:
        z_val = (
            float(ref_result.facial_depth_map[lm.v_int, lm.u_int])
            if lm.in_image_bounds and ref_result.facial_depth_mask[lm.v_int, lm.u_int]
            else 0.0
        )
        xyz = (
            [
                round((lm.u_px - frame.intrinsics.cx) * z_val / frame.intrinsics.fx, 5),
                round((lm.v_px - frame.intrinsics.cy) * z_val / frame.intrinsics.fy, 5),
                round(z_val, 5),
            ]
            if z_val > 0.0
            else None
        )
        face_3d_list.append({"name": lm.name, "valid_depth": z_val > 0.0, "xyz_m": xyz})

    with (out_dir / "face_landmarks_3d.json").open("w", encoding="utf-8") as h:
        json.dump(
            {
                "facial_depth_stats": face_result.facial_depth_stats,
                "landmarks_3d": face_3d_list,
            },
            h,
            indent=2,
        )

    with (out_dir / "face_refined_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(ref_result.metrics, h, indent=2)

    # Visualizations
    x0, y0, x1, y1 = face_result.roi_bbox
    d_vals = ref_result.facial_depth_map[ref_result.facial_depth_mask]
    d_min = float(np.min(d_vals)) if d_vals.size > 0 else 1.5
    d_max = float(np.max(d_vals)) if d_vals.size > 0 else 2.5
    face_depth_vis = create_depth_visualization(
        ref_result.facial_depth_map, ref_result.facial_depth_mask, d_min, d_max, "turbo"
    )
    face_depth_crop = cv2.resize(
        face_depth_vis[y0:y1, x0:x1],
        ((x1 - x0) * 4, (y1 - y0) * 4),
        interpolation=cv2.INTER_NEAREST,
    )
    cv2.imwrite(str(out_dir / "face_depth_visualization.png"), face_depth_crop)

    orig_crop = cv2.resize(
        cv2.cvtColor(frame.color[y0:y1, x0:x1], cv2.COLOR_RGB2BGR),
        ((x1 - x0) * 4, (y1 - y0) * 4),
        interpolation=cv2.INTER_CUBIC,
    )
    cv2.rectangle(orig_crop, (0, 0), (orig_crop.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(orig_crop, "1. Original Head ROI", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    before_panel = _draw_face_crop_panel(
        frame.color,
        face_result.roi_bbox,
        ref_result.before_face_reproj,
        before_mesh,
        frame.intrinsics,
        f"2. Before (6.1): {ref_result.metrics['before_face']['mean_error_px']} px",
    )
    after_panel = _draw_face_crop_panel(
        frame.color,
        face_result.roi_bbox,
        ref_result.after_face_reproj,
        ref_result.refined_mesh,
        frame.intrinsics,
        f"3. After (6.2): {ref_result.metrics['after_face']['mean_error_px']} px",
    )
    cv2.imwrite(str(out_dir / "face_landmark_overlay.png"), after_panel)

    cv2.rectangle(face_depth_crop, (0, 0), (face_depth_crop.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(face_depth_crop, "4. Facial Depth ROI", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    comparison = np.vstack(
        (np.hstack((orig_crop, before_panel)), np.hstack((after_panel, face_depth_crop)))
    )
    cv2.imwrite(str(out_dir / "face_crop_comparison.png"), comparison)

    full_overlay = _draw_full_body_overlay(
        frame.color, ref_result.refined_mesh, frame.intrinsics, ref_result.metrics
    )
    cv2.imwrite(str(out_dir / "full_body_face_refined_overlay.png"), full_overlay)

    logger.info("Phase 6.2 outputs saved to: %s", out_dir)
    print(f"Face-refined outputs saved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
