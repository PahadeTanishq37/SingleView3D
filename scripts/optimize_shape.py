"""CLI entrypoint for Phase 6.3 Part A: Controlled Personalized SMPL-X Shape Optimization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_smplx import _load_saved_landmarks_2d  # noqa: E402
from optimize_depth import (  # noqa: E402
    _load_realsense_3d_landmarks,
    _load_smplx_parameters,
)
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.optimization import (  # noqa: E402
    optimize_controlled_shape,
    save_shape_comparison_image,
)
from singleview3d.pose import FaceDetectionResult, FaceLandmark2D  # noqa: E402
from singleview3d.reconstruction import (  # noqa: E402
    SMPLXModel,
    export_mesh_obj,
    export_mesh_ply,
    save_parameters_json,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def _load_face_detection(face_json_path: Path) -> FaceDetectionResult | None:
    if not face_json_path.is_file():
        return None
    raw = json.loads(face_json_path.read_text(encoding="utf-8"))
    lms = [
        FaceLandmark2D(
            name=str(item["name"]),
            mediapipe_index=int(item["mediapipe_index"]),
            u_px=float(item["u_px"]),
            v_px=float(item["v_px"]),
            u_int=int(item["u_int"]),
            v_int=int(item["v_int"]),
            in_image_bounds=bool(item["in_image_bounds"]),
            weight=float(item["weight"]),
        )
        for item in raw.get("semantic_landmarks", [])
    ]
    roi = tuple(int(v) for v in raw["roi_bbox"])
    return FaceDetectionResult(
        detected=bool(lms),
        roi_bbox=(roi[0], roi[1], roi[2], roi[3]),
        upscale_factor=int(raw.get("upscale_factor", 4)),
        semantic_landmarks=lms,
        all_landmarks_uv=[],
        facial_depth_stats={},
        inference_time_ms=float(raw.get("inference_time_ms", 0.0)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.3 Part A controlled SMPL-X shape (betas-only) optimization."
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
        default=60,
        help="Shape optimization iterations (default: 60).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.optimize_shape")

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
    pose_3d_path = processed_root / session_name / "pose" / "pose_landmarks_3d.json"
    p62_params_path = (
        outputs_root / session_name / "face_refined" / "face_refined_parameters.json"
    )
    face_2d_path = (
        outputs_root / session_name / "face_refined" / "face_landmarks_2d.json"
    )
    out_dir = outputs_root / session_name / "geometry_refined"

    for req in (mask_path, pose_2d_path, p62_params_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    human_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    pose_landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    realsense_3d = _load_realsense_3d_landmarks(pose_3d_path)
    p62_params = _load_smplx_parameters(p62_params_path)
    face_result = _load_face_detection(face_2d_path)

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=p62_params.gender)

    res = optimize_controlled_shape(
        smplx_model=model,
        frame=frame,
        human_mask=human_mask,
        pose_landmarks_2d=pose_landmarks_2d,
        base_params=p62_params,
        opt_config=config.optimization_refined,
        realsense_3d_landmarks=realsense_3d,
        face_result=face_result,
        iterations=args.iterations,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(res.final_mesh, out_dir / "personalized_shape_mesh.obj")
    export_mesh_ply(res.final_mesh, out_dir / "personalized_shape_mesh.ply")
    save_parameters_json(res.final_params, out_dir / "personalized_shape_parameters.json")
    with (out_dir / "shape_optimization_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(res.metrics, h, indent=2)
    with (out_dir / "shape_optimization_loss_history.json").open("w", encoding="utf-8") as h:
        json.dump(res.loss_history, h, indent=2)

    save_shape_comparison_image(
        rgb=frame.color,
        baseline_mesh=res.baseline_mesh,
        final_mesh=res.final_mesh,
        frame=frame,
        metrics=res.metrics,
        output_path=out_dir / "shape_comparison.png",
    )

    logger.info("Phase 6.3 Part A outputs saved to: %s", out_dir)
    print(f"Shape-refined outputs saved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
