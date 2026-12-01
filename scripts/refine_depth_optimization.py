"""CLI entrypoint for Phase 6.1 depth optimization refinement and fair evaluation."""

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
from optimize_depth import (  # noqa: E402
    _load_realsense_3d_landmarks,
    _load_smplx_parameters,
)
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.optimization import (  # noqa: E402
    DepthGuidedOptimizer,
    build_clean_human_point_cloud,
    build_depth_consistent_silhouette,
    build_fixed_evaluation_set,
    compare_anatomical_stability,
    compute_anatomical_metrics,
    evaluate_models_on_fixed_set,
    render_depth_residual_map,
    render_mesh_rgb_overlay,
    save_optimization_diagnostics,
)
from singleview3d.reconstruction import (  # noqa: E402
    SMPLXModel,
    export_mesh_obj,
    export_mesh_ply,
    save_parameters_json,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 6.1 refined depth optimization and fair Phase 5/6/6.1 evaluation."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.refine_depth_optimization")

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
    p5_params_path = outputs_root / session_name / "smplx" / "smplx_parameters.json"
    p6_params_path = (
        outputs_root / session_name / "depth_optimized" / "depth_optimized_parameters.json"
    )
    out_dir = outputs_root / session_name / "depth_optimized_refined"

    for req in (mask_path, pose_2d_path, p5_params_path, p6_params_path):
        if not req.is_file():
            logger.error("Required input file missing: %s", req)
            return 1

    frame = load_saved_rgbd_frame(input_dir)
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    landmarks_2d = _load_saved_landmarks_2d(pose_2d_path)
    realsense_3d = _load_realsense_3d_landmarks(pose_3d_path)

    p5_params = _load_smplx_parameters(p5_params_path)
    p6_params = _load_smplx_parameters(p6_params_path)

    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=p5_params.gender)

    p5_mesh = model.generate_mesh(p5_params)
    p6_mesh = model.generate_mesh(p6_params)

    opt_cfg = config.optimization_refined
    clean_pc = build_clean_human_point_cloud(
        frame=frame,
        human_mask=raw_mask,
        realsense_3d_landmarks=realsense_3d,
        config=opt_cfg,
        initial_mesh=p5_mesh,
    )
    refined_silhouette, sil_stats = build_depth_consistent_silhouette(
        human_mask=raw_mask,
        depth_raw=frame.depth_raw,
        clean_depth_valid_mask=clean_pc.valid_mask,
        hole_dilation_px=opt_cfg.silhouette_hole_dilation_px,
    )
    logger.info("Depth-consistent silhouette: %s", sil_stats)

    optimizer = DepthGuidedOptimizer(opt_cfg)
    refined_result = optimizer.optimize(
        smplx_model=model,
        frame=frame,
        human_mask=refined_silhouette,
        landmarks_2d=landmarks_2d,
        initial_params=p5_params,
        realsense_3d_landmarks=realsense_3d,
    )

    fixed_eval_set = build_fixed_evaluation_set(clean_pc, max_points=4000)
    fixed_eval_metrics = evaluate_models_on_fixed_set(
        models={
            "phase5": p5_mesh,
            "phase6": p6_mesh,
            "phase6_1_refined": refined_result.optimized_mesh,
        },
        fixed_eval_set=fixed_eval_set,
        eval_silhouette=refined_silhouette,
        raw_mask=raw_mask,
        landmarks_2d=landmarks_2d,
        intrinsics=frame.intrinsics,
    )

    anat_p5 = compute_anatomical_metrics(p5_mesh)
    anat_p6 = compute_anatomical_metrics(p6_mesh)
    anat_p61 = compute_anatomical_metrics(refined_result.optimized_mesh)
    fixed_eval_metrics["anatomical_stability"] = {
        "phase5_vs_phase6": compare_anatomical_stability(anat_p5, anat_p6),
        "phase5_vs_phase6_1": compare_anatomical_stability(anat_p5, anat_p61),
    }
    fixed_eval_metrics["silhouette_refinement_stats"] = sil_stats

    out_dir.mkdir(parents=True, exist_ok=True)
    export_mesh_obj(refined_result.optimized_mesh, out_dir / "refined_mesh.obj")
    export_mesh_ply(refined_result.optimized_mesh, out_dir / "refined_mesh.ply")
    save_parameters_json(refined_result.optimized_params, out_dir / "refined_parameters.json")

    with (out_dir / "refined_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(refined_result.metrics, h, indent=2)
    with (out_dir / "fixed_evaluation_metrics.json").open("w", encoding="utf-8") as h:
        json.dump(fixed_eval_metrics, h, indent=2)
    with (out_dir / "loss_history.json").open("w", encoding="utf-8") as h:
        json.dump(refined_result.loss_history, h, indent=2)

    render_mesh_rgb_overlay(
        frame.color, refined_result, frame, out_dir / "refined_overlay.png"
    )
    both_valid = clean_pc.valid_mask & (refined_result.predicted_depth_map > 0.0)
    render_depth_residual_map(
        refined_result.depth_residual_map,
        both_valid,
        out_dir / "refined_depth_residual.png",
    )
    diag_path = save_optimization_diagnostics(
        frame=frame,
        human_mask=refined_silhouette,
        result=refined_result,
        output_dir=out_dir,
    )
    # Rename optimization_diagnostics.png to refined_diagnostics.png cleanly.
    target_diag = out_dir / "refined_diagnostics.png"
    if target_diag.exists():
        target_diag.unlink()
    diag_path.rename(target_diag)

    logger.info("Phase 6.1 refined outputs saved to: %s", out_dir)
    print(f"Refined outputs saved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
