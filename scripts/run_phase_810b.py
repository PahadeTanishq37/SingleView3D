"""CLI runner for Phase 8.10B independent boundary annotation & GT evaluation."""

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

import singleview3d.pose  # noqa: E402, F401
from optimize_depth import _load_realsense_3d_landmarks  # noqa: E402
from segment_human import load_saved_rgbd_frame  # noqa: E402
from singleview3d.geometry.boundary_annotation_810b import (  # noqa: E402
    evaluate_mask_against_annotation,
    load_annotation_bundle,
    save_810b_visuals,
    save_annotation_bundle,
)
from singleview3d.geometry.rgbd_point_cloud_810 import extract_rgbd_human_point_cloud_810  # noqa: E402
from singleview3d.geometry.rgbd_point_cloud_810a import (  # noqa: E402
    PRESET_FAST_CPU,
    PRESET_OFFLINE_QUALITY,
    compute_segmentation_agreement_810a,
)
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402
from singleview3d.visualization.annotation_ui_810b import ManualAnnotationUI810B  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 8.10B annotation & independent boundary evaluation.")
    parser.add_argument("--session-id", type=str, required=True, help="Session ID.")
    parser.add_argument("--annotate", action="store_true", help="Launch interactive manual annotation UI.")
    parser.add_argument(
        "--treat-unannotated-as-bg",
        action="store_true",
        help="Treat unannotated pixels as background when FG is annotated (still excludes IGNORE).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_phase_810b")

    sid = args.session_id
    raw_dir = PROJECT_ROOT / "data" / "raw" / sid
    proc_dir = PROJECT_ROOT / "data" / "processed" / sid
    out_root = PROJECT_ROOT / "data" / "outputs" / sid
    out_dir = out_root / "phase_810b"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_saved_rgbd_frame(raw_dir)
    h, w = frame.color.shape[:2]
    hmask_path = proc_dir / "human_mask.png"
    cmask_path = out_root / "full_body_63g" / "initial_fit_63g" / "completed_human_mask.png"
    orig_mask = cv2.imread(str(hmask_path), cv2.IMREAD_GRAYSCALE) > 0 if hmask_path.is_file() else (frame.depth_raw > 0)
    comp_mask = cv2.imread(str(cmask_path), cv2.IMREAD_GRAYSCALE) > 0 if cmask_path.is_file() else orig_mask
    prob_path = proc_dir / "human_probability.png"
    prob_map = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 if prob_path.is_file() else None
    pose_3d_path = proc_dir / "pose" / "pose_landmarks_3d.json"
    lm3d = _load_realsense_3d_landmarks(pose_3d_path) if pose_3d_path.is_file() else None

    out_b = extract_rgbd_human_point_cloud_810(frame, orig_mask, comp_mask, prob_map, config.optimization, PRESET_FAST_CPU, lm3d)
    out_e = extract_rgbd_human_point_cloud_810(frame, orig_mask, comp_mask, prob_map, config.optimization, PRESET_OFFLINE_QUALITY, lm3d)
    mask_b = out_b["result"].foreground_mask
    mask_e = out_e["result"].foreground_mask

    bundle = load_annotation_bundle(out_dir, sid, h, w)
    if args.annotate:
        ui = ManualAnnotationUI810B(
            rgb_image=frame.color,
            depth_meters=frame.depth_meters,
            original_mask=orig_mask,
            completed_mask=comp_mask,
            variant_b_mask=mask_b,
            variant_e_mask=mask_e,
            bundle=bundle,
            out_dir=out_dir,
        )
        ui.launch()
        bundle = load_annotation_bundle(out_dir, sid, h, w)
    else:
        save_annotation_bundle(bundle, out_dir)

    eval_b = evaluate_mask_against_annotation(mask_b, bundle, treat_unannotated_as_bg=args.treat_unannotated_as_bg)
    eval_e = evaluate_mask_against_annotation(mask_e, bundle, treat_unannotated_as_bg=args.treat_unannotated_as_bg)

    # Keep Phase 8.10A segmentation-agreement separately named
    seg_agr_b = compute_segmentation_agreement_810a(frame, orig_mask, mask_b, config.optimization, lm3d)
    seg_agr_e = compute_segmentation_agreement_810a(frame, orig_mask, mask_e, config.optimization, lm3d)
    seg_agr_b.pop("masks", None)
    seg_agr_e.pop("masks", None)

    save_810b_visuals(
        frame.color, mask_b, mask_e, bundle, eval_b, eval_e, out_dir,
        treat_unannotated_as_bg=args.treat_unannotated_as_bg,
    )

    summary = {
        "session_id": sid,
        "status": eval_e["status"],
        "annotation_coverage_pct": eval_e["annotation_coverage_pct"],
        "manually_annotated_eval_pixels": eval_e["annotated_eval_pixels"],
        "ignore_pixels": eval_e["ignore_pixels"],
        "variant_b_manual_gt_eval": eval_b,
        "variant_e_manual_gt_eval": eval_e,
        "phase_810a_segmentation_agreement": {
            "variant_b": seg_agr_b,
            "variant_e": seg_agr_e,
        },
    }
    (out_dir / "qa_810b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# Phase 8.10B Boundary Validation Report — `{sid}`",
        "",
        f"- Status: **`{summary['status']}`**",
        f"- Annotation Coverage: `{summary['annotation_coverage_pct']}%`",
        f"- Manually Annotated Eval Pixels (FG+BG): `{summary['manually_annotated_eval_pixels']}`",
        f"- Ignored Pixels (IGNORE): `{summary['ignore_pixels']}`",
        "",
    ]
    if summary["status"] == "ready_for_annotation":
        lines.extend([
            "## Next Step",
            "Workflow is ready for manual annotation. No ground-truth metrics have been fabricated.",
            f"Launch annotator: `.\\.venv\\Scripts\\python.exe scripts\\run_phase_810b.py --session-id {sid} --annotate`",
        ])
    else:
        mb, me = eval_b["metrics"], eval_e["metrics"]
        lines.extend([
            "## Manual Ground-Truth Comparison (Variant B vs Variant E)",
            f"- Variant B: Precision=`{mb['precision']}`, Recall=`{mb['recall']}`, IoU=`{mb['iou']}`, F1=`{mb['f1']}`",
            f"- Variant E: Precision=`{me['precision']}`, Recall=`{me['recall']}`, IoU=`{me['iou']}`, F1=`{me['f1']}`",
        ])
    (out_dir / "phase_810b_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved Phase 8.10B outputs to %s (status=%s)", out_dir, summary["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
