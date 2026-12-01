"""CLI entrypoint for Phase 5 SMPL-X mesh generation, 2D fitting, and export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from singleview3d.camera import load_calibration_json  # noqa: E402
from singleview3d.pose import Landmark2D  # noqa: E402
from singleview3d.reconstruction import (  # noqa: E402
    PoseFitter,
    ReconstructionError,
    SMPLXModel,
    create_neutral_parameters,
    export_mesh_obj,
    project_joints_to_image,
    save_fitting_metrics_json,
    save_joints_json,
    save_parameters_json,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization import (  # noqa: E402
    render_fitted_landmark_overlay,
    render_mesh_views,
    view_mesh_interactive,
)


def _load_saved_landmarks_2d(pose_json_path: Path) -> list[Landmark2D]:
    data = json.loads(pose_json_path.read_text(encoding="utf-8"))
    landmarks: list[Landmark2D] = []
    for item in data.get("landmarks_2d", []):
        landmarks.append(
            Landmark2D(
                index=int(item["index"]),
                name=str(item["name"]),
                x_norm=float(item["x_norm"]),
                y_norm=float(item["y_norm"]),
                z_norm=float(item["z_norm"]),
                u_px=float(item["u_px"]),
                v_px=float(item["v_px"]),
                u_int=int(item["u_int"]),
                v_int=int(item["v_int"]),
                in_image_bounds=bool(item["in_image_bounds"]),
                visibility=item.get("visibility"),
                presence=item.get("presence"),
            )
        )
    return landmarks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SMPL-X 3D human body mesh and optionally fit to 2D pose."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    parser.add_argument(
        "--gender",
        choices=("neutral", "male", "female"),
        default=None,
        help="SMPL-X model gender (defaults to settings.yaml).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Directory containing official SMPL-X model files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to data/outputs/<session>/smplx).",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Run initial 2D MediaPipe landmark pose fitting and export fitted_mesh.obj.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive 3D mesh viewer after generation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.generate_smplx")

    input_dir = args.input if args.input.is_absolute() else (PROJECT_ROOT / args.input)
    session_name = input_dir.name

    output_dir = args.output_dir
    if output_dir is None:
        outputs_root = Path(config.outputs.outputs_dir)
        if not outputs_root.is_absolute():
            outputs_root = PROJECT_ROOT / outputs_root
        output_dir = outputs_root / session_name / "smplx"
    elif not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    gender = args.gender or config.smplx.gender
    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")

    try:
        model.load_model(model_dir=args.model_dir, gender=gender)
        neutral_params = create_neutral_parameters(
            gender=gender,
            num_betas=config.smplx.num_betas,
            num_expression_coeffs=config.smplx.num_expression_coeffs,
        )
        neutral_mesh = model.generate_mesh(neutral_params)
        obj_path, ply_path = model.export_mesh(
            neutral_mesh, output_dir=output_dir, stem="smplx_neutral"
        )
        save_joints_json(neutral_mesh, output_dir / "smplx_joints.json")
        save_parameters_json(neutral_params, output_dir / "smplx_parameters.json")
        render_mesh_views(
            neutral_mesh,
            output_path=output_dir / "smplx_neutral_views.png",
            title=f"SMPL-X ({gender}) Neutral Mesh",
            y_down=False,
        )

        logger.info(
            "Generated neutral SMPL-X mesh: vertices=%d, faces=%d, joints=%d",
            neutral_mesh.vertices.shape[0],
            neutral_mesh.faces.shape[0],
            neutral_mesh.joints.shape[0],
        )
        logger.info("Exported OBJ: %s", obj_path)
        logger.info("Exported PLY: %s", ply_path)
        print(f"SMPL-X outputs saved: {output_dir}")

        mesh_to_view = neutral_mesh
        viewer_y_down = False
        if args.fit:
            processed_root = Path(config.outputs.processed_dir)
            if not processed_root.is_absolute():
                processed_root = PROJECT_ROOT / processed_root
            pose_json = processed_root / session_name / "pose" / "pose_landmarks.json"
            cal_json = input_dir / "calibration.json"
            rgb_path = input_dir / "rgb.png"
            if not pose_json.is_file() or not cal_json.is_file() or not rgb_path.is_file():
                raise FileNotFoundError(
                    f"Fitting requires {pose_json}, {cal_json}, and {rgb_path}."
                )

            landmarks_2d = _load_saved_landmarks_2d(pose_json)
            calibration = load_calibration_json(cal_json)
            fitter = PoseFitter(config.smplx)
            fitted_params, fit_metrics = fitter.fit(
                smplx_model=model,
                landmarks_2d=landmarks_2d,
                intrinsics=calibration.intrinsics,
            )
            fitted_mesh = model.generate_mesh(fitted_params)
            export_mesh_obj(fitted_mesh, output_dir / "fitted_mesh.obj")
            save_parameters_json(fitted_params, output_dir / "smplx_parameters.json")
            save_fitting_metrics_json(fit_metrics, output_dir / "smplx_fitting_metrics.json")

            render_mesh_views(
                fitted_mesh,
                output_path=output_dir / "smplx_fitted_views.png",
                title=f"SMPL-X ({gender}) 2D-Fitted Mesh (Camera Frame)",
                y_down=True,
            )

            rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            reproj = project_joints_to_image(
                fitted_mesh.joints, landmarks_2d, calibration.intrinsics
            )
            render_fitted_landmark_overlay(
                rgb=rgb,
                reprojection_summary=reproj,
                output_path=output_dir / "smplx_fitted_landmark_overlay.png",
            )

            logger.info(
                "Fitted mesh saved: %s | mean_err=%.2f px | median=%.2f px | max=%.2f px",
                output_dir / "fitted_mesh.obj",
                fit_metrics["final_mean_error_px"],
                fit_metrics["final_median_error_px"],
                fit_metrics["final_max_error_px"],
            )
            mesh_to_view = fitted_mesh
            viewer_y_down = True

        if args.show:
            view_mesh_interactive(mesh_to_view, y_down=viewer_y_down)
    except (FileNotFoundError, ReconstructionError, ValueError) as exc:
        logger.error("SMPL-X generation stopped: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
