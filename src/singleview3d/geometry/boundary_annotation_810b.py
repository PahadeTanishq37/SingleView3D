"""Phase 8.10B: Independent manual boundary annotation storage, regional evaluation & visuals."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

# Label values stored in the uint8 annotation PNG
LABEL_UNANNOTATED = 0
LABEL_FOREGROUND = 1
LABEL_BACKGROUND = 2
LABEL_IGNORE = 3

ANNOTATION_REGIONS_810B: tuple[str, ...] = (
    "unassigned",
    "head_face",
    "neck",
    "torso",
    "left_arm",
    "right_arm",
    "left_hand",
    "right_hand",
    "pelvis",
    "left_thigh",
    "right_thigh",
    "left_lower_leg",
    "right_lower_leg",
    "left_foot",
    "right_foot",
)


@dataclass
class AnnotationBundle810B:
    """Saved manual ground-truth label mask, region mask, and metadata."""

    session_id: str
    label_mask: np.ndarray  # uint8: 0=unannotated, 1=fg, 2=bg, 3=ignore
    region_mask: np.ndarray  # uint8: index into ANNOTATION_REGIONS_810B
    metadata: dict[str, Any]


def create_empty_annotation(session_id: str, height: int, width: int) -> AnnotationBundle810B:
    """Create a blank (100% unannotated) bundle—never auto-labeling uncertain pixels."""
    return AnnotationBundle810B(
        session_id=session_id,
        label_mask=np.full((height, width), LABEL_UNANNOTATED, dtype=np.uint8),
        region_mask=np.zeros((height, width), dtype=np.uint8),
        metadata={
            "session_id": session_id,
            "width": int(width),
            "height": int(height),
            "label_legend": {
                "0": "UNANNOTATED",
                "1": "FOREGROUND",
                "2": "BACKGROUND",
                "3": "IGNORE",
            },
            "regions": list(ANNOTATION_REGIONS_810B),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def save_annotation_bundle(bundle: AnnotationBundle810B, out_dir: Path) -> tuple[Path, Path, Path]:
    """Save independent PNG masks and metadata JSON under phase_810b."""
    out_dir.mkdir(parents=True, exist_ok=True)
    label_path = out_dir / "manual_gt_labels_810b.png"
    region_path = out_dir / "manual_gt_regions_810b.png"
    meta_path = out_dir / "manual_gt_metadata_810b.json"

    cv2.imwrite(str(label_path), bundle.label_mask.astype(np.uint8))
    cv2.imwrite(str(region_path), bundle.region_mask.astype(np.uint8))

    n_total = int(bundle.label_mask.size)
    n_fg = int(np.count_nonzero(bundle.label_mask == LABEL_FOREGROUND))
    n_bg = int(np.count_nonzero(bundle.label_mask == LABEL_BACKGROUND))
    n_ign = int(np.count_nonzero(bundle.label_mask == LABEL_IGNORE))
    n_ann = n_fg + n_bg

    meta = dict(bundle.metadata)
    meta.update(
        {
            "session_id": bundle.session_id,
            "width": int(bundle.label_mask.shape[1]),
            "height": int(bundle.label_mask.shape[0]),
            "counts": {
                "total_pixels": n_total,
                "foreground_pixels": n_fg,
                "background_pixels": n_bg,
                "ignore_pixels": n_ign,
                "annotated_eval_pixels": n_ann,
                "unannotated_pixels": n_total - n_ann - n_ign,
                "annotation_coverage_pct": round(100.0 * (n_ann + n_ign) / max(n_total, 1), 2),
            },
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return label_path, region_path, meta_path


def load_annotation_bundle(out_dir: Path, session_id: str, height: int, width: int) -> AnnotationBundle810B:
    """Load saved annotation PNGs and JSON, or return an empty unannotated bundle."""
    label_path = out_dir / "manual_gt_labels_810b.png"
    region_path = out_dir / "manual_gt_regions_810b.png"
    meta_path = out_dir / "manual_gt_metadata_810b.json"

    if not label_path.is_file():
        return create_empty_annotation(session_id, height, width)

    lbl = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
    if lbl is None or lbl.shape != (height, width):
        raise ValueError(f"Saved annotation mask shape mismatch at {label_path}")

    if region_path.is_file():
        reg = cv2.imread(str(region_path), cv2.IMREAD_GRAYSCALE)
        if reg is None or reg.shape != (height, width):
            reg = np.zeros((height, width), dtype=np.uint8)
    else:
        reg = np.zeros((height, width), dtype=np.uint8)

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return AnnotationBundle810B(
        session_id=session_id,
        label_mask=lbl.astype(np.uint8),
        region_mask=reg.astype(np.uint8),
        metadata=meta,
    )


def _extract_boundary(mask: np.ndarray) -> np.ndarray:
    m_u8 = mask.astype(np.uint8)
    ero = cv2.erode(m_u8, np.ones((3, 3), np.uint8)) > 0
    return mask & (~ero)


def evaluate_mask_against_annotation(
    pred_mask: np.ndarray,
    bundle: AnnotationBundle810B,
    tolerances: tuple[int, ...] = (1, 2, 3, 5),
    treat_unannotated_as_bg: bool = False,
) -> dict[str, Any]:
    """Evaluate predicted foreground mask over annotated pixels (optionally treating unannotated as BG)."""
    lbl = bundle.label_mask
    if treat_unannotated_as_bg and np.any(lbl == LABEL_FOREGROUND):
        eval_mask = lbl != LABEL_IGNORE
        gt_fg = lbl == LABEL_FOREGROUND
        gt_bg = (lbl == LABEL_BACKGROUND) | (lbl == LABEL_UNANNOTATED)
    else:
        eval_mask = (lbl == LABEL_FOREGROUND) | (lbl == LABEL_BACKGROUND)
        gt_fg = lbl == LABEL_FOREGROUND
        gt_bg = lbl == LABEL_BACKGROUND
    n_fg = int(np.count_nonzero(gt_fg))
    n_bg = int(np.count_nonzero(gt_bg))
    n_ign = int(np.count_nonzero(lbl == LABEL_IGNORE))
    n_eval = n_fg + n_bg

    if n_eval == 0:
        return {
            "status": "ready_for_annotation",
            "annotated_eval_pixels": 0,
            "foreground_gt_pixels": 0,
            "background_gt_pixels": 0,
            "ignore_pixels": n_ign,
            "annotation_coverage_pct": round(100.0 * n_ign / max(int(lbl.size), 1), 2),
            "metrics": None,
        }

    pred_eval = pred_mask & eval_mask

    tp = int(np.count_nonzero(pred_eval & gt_fg))
    fp = int(np.count_nonzero(pred_eval & gt_bg))
    fn = int(np.count_nonzero((~pred_eval) & gt_fg))

    prec = round(tp / max(tp + fp, 1), 4)
    rec = round(tp / max(tp + fn, 1), 4)
    iou = round(tp / max(tp + fp + fn, 1), 4)
    f1 = round((2.0 * prec * rec) / max(prec + rec, 1e-8), 4)

    # Boundary metrics at 1, 2, 3, 5 pixel tolerances restricted to eval_mask
    gt_b = _extract_boundary(gt_fg) & eval_mask
    pred_b = _extract_boundary(pred_mask) & eval_mask
    boundary_by_tol: dict[str, dict[str, float]] = {}
    for tol in tolerances:
        k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
        gt_dil = cv2.dilate(gt_b.astype(np.uint8), k) > 0
        pred_dil = cv2.dilate(pred_b.astype(np.uint8), k) > 0
        b_tp_p = int(np.count_nonzero(pred_b & gt_dil))
        b_tp_g = int(np.count_nonzero(gt_b & pred_dil))
        bp = round(b_tp_p / max(int(np.count_nonzero(pred_b)), 1), 4)
        br = round(b_tp_g / max(int(np.count_nonzero(gt_b)), 1), 4)
        bf1 = round((2.0 * bp * br) / max(bp + br, 1e-8), 4)
        boundary_by_tol[f"tol_{tol}px"] = {"precision": bp, "recall": br, "f1": bf1}

    # Per-region metrics (only for regions with annotated eval pixels)
    per_region: dict[str, Any] = {}
    for r_idx, r_name in enumerate(ANNOTATION_REGIONS_810B):
        if r_idx == 0:
            continue
        r_eval = eval_mask & (bundle.region_mask == r_idx)
        n_r = int(np.count_nonzero(r_eval))
        if n_r == 0:
            continue
        r_tp = int(np.count_nonzero(pred_mask & gt_fg & r_eval))
        r_fp = int(np.count_nonzero(pred_mask & gt_bg & r_eval))
        r_fn = int(np.count_nonzero((~pred_mask) & gt_fg & r_eval))
        per_region[r_name] = {
            "annotated_pixels": n_r,
            "precision": round(r_tp / max(r_tp + r_fp, 1), 4),
            "recall": round(r_tp / max(r_tp + r_fn, 1), 4),
            "iou": round(r_tp / max(r_tp + r_fp + r_fn, 1), 4),
            "fp_pixels": r_fp,
            "fn_pixels": r_fn,
        }

    return {
        "status": "evaluated",
        "annotated_eval_pixels": n_eval,
        "foreground_gt_pixels": n_fg,
        "background_gt_pixels": n_bg,
        "ignore_pixels": n_ign,
        "annotation_coverage_pct": round(100.0 * (n_eval + n_ign) / max(int(lbl.size), 1), 2),
        "metrics": {
            "precision": prec,
            "recall": rec,
            "iou": iou,
            "f1": f1,
            "false_positive_bg_pixels": fp,
            "false_negative_human_pixels": fn,
            "boundary": boundary_by_tol,
            "per_region": per_region,
        },
    }


def _render_gt_comparison_img(
    rgb: np.ndarray,
    pred_mask: np.ndarray,
    bundle: AnnotationBundle810B,
    treat_unannotated_as_bg: bool = False,
) -> np.ndarray:
    """Color-code TP (green), FP (red), FN (blue), IGNORE (yellow), UNANNOTATED (dimmed)."""
    vis = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
    lbl = bundle.label_mask
    if treat_unannotated_as_bg and np.any(lbl == LABEL_FOREGROUND):
        eval_m = lbl != LABEL_IGNORE
        gt_fg = lbl == LABEL_FOREGROUND
        gt_bg = (lbl == LABEL_BACKGROUND) | (lbl == LABEL_UNANNOTATED)
    else:
        eval_m = (lbl == LABEL_FOREGROUND) | (lbl == LABEL_BACKGROUND)
        gt_fg = lbl == LABEL_FOREGROUND
        gt_bg = lbl == LABEL_BACKGROUND

    tp = eval_m & pred_mask & gt_fg
    fp = eval_m & pred_mask & gt_bg
    fn = eval_m & (~pred_mask) & gt_fg
    ign = lbl == LABEL_IGNORE

    vis[tp] = [60, 200, 90]
    vis[fp] = [230, 60, 60]
    vis[fn] = [70, 140, 245]
    vis[ign] = [235, 200, 50]
    return vis


def save_810b_visuals(
    rgb: np.ndarray,
    mask_b: np.ndarray,
    mask_e: np.ndarray,
    bundle: AnnotationBundle810B,
    eval_b: dict[str, Any],
    eval_e: dict[str, Any],
    out_dir: Path,
    treat_unannotated_as_bg: bool = False,
) -> None:
    """Save all five Phase 8.10B visual comparison PNGs."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. manual_annotation_preview_810b.png
    prev = (rgb.astype(np.float32) * 0.45).astype(np.uint8)
    prev[bundle.label_mask == LABEL_FOREGROUND] = [60, 200, 90]
    prev[bundle.label_mask == LABEL_BACKGROUND] = [230, 60, 60]
    prev[bundle.label_mask == LABEL_IGNORE] = [235, 200, 50]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), dpi=130, facecolor=(0.05, 0.05, 0.06))
    ax[0].imshow(rgb); ax[0].set_title("Captured RGB", color="white"); ax[0].set_axis_off()
    ax[1].imshow(prev); ax[1].set_title("Manual GT (G=FG, R=BG, Y=IGNORE, Dim=Unannotated)", color="white"); ax[1].set_axis_off()
    fig.tight_layout()
    fig.savefig(str(out_dir / "manual_annotation_preview_810b.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2 & 3. Variant B and Variant E GT comparisons
    vis_b = _render_gt_comparison_img(rgb, mask_b, bundle, treat_unannotated_as_bg=treat_unannotated_as_bg)
    vis_e = _render_gt_comparison_img(rgb, mask_e, bundle, treat_unannotated_as_bg=treat_unannotated_as_bg)
    for fname, vis, title in (
        ("variant_b_ground_truth_comparison_810b.png", vis_b, "Variant B vs Manual GT (G=TP, R=FP, B=FN, Y=IGNORE)"),
        ("variant_e_ground_truth_comparison_810b.png", vis_e, "Variant E vs Manual GT (G=TP, R=FP, B=FN, Y=IGNORE)"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5), dpi=130, facecolor=(0.05, 0.05, 0.06))
        ax.imshow(vis); ax.set_title(title, color="white"); ax.set_axis_off()
        fig.tight_layout(); fig.savefig(str(out_dir / fname), dpi=130, facecolor=fig.get_facecolor()); plt.close(fig)

    # 4. boundary_error_comparison_810b.png (side-by-side B vs E + B^E disagreement)
    disagree = np.zeros_like(rgb)
    disagree[mask_b & (~mask_e)] = [255, 140, 40]  # B only
    disagree[(~mask_b) & mask_e] = [60, 200, 255]  # E only
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=130, facecolor=(0.05, 0.05, 0.06))
    for a, img, t in zip(
        axes,
        (vis_b, vis_e, disagree),
        ("Variant B vs GT", "Variant E vs GT", "B vs E Disagreement (Orange=B only, Cyan=E only)"),
    ):
        a.imshow(img); a.set_title(t, color="white", fontsize=9); a.set_axis_off()
    fig.tight_layout(); fig.savefig(str(out_dir / "boundary_error_comparison_810b.png"), dpi=130, facecolor=fig.get_facecolor()); plt.close(fig)

    # 5. regional_boundary_quality_810b.png
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=130, facecolor=(0.05, 0.05, 0.06))
    ax.set_facecolor((0.08, 0.08, 0.10))
    regs_b = (eval_b.get("metrics") or {}).get("per_region", {})
    regs_e = (eval_e.get("metrics") or {}).get("per_region", {})
    common_regs = [r for r in ANNOTATION_REGIONS_810B if r in regs_b and r in regs_e]
    if common_regs:
        x = np.arange(len(common_regs))
        w_bar = 0.36
        ax.bar(x - w_bar / 2, [regs_b[r]["iou"] for r in common_regs], width=w_bar, label="Variant B IoU", color="#ff9f43")
        ax.bar(x + w_bar / 2, [regs_e[r]["iou"] for r in common_regs], width=w_bar, label="Variant E IoU", color="#2ed573")
        ax.set_xticks(x); ax.set_xticklabels(common_regs, rotation=30, ha="right", color="white")
        ax.set_ylim(0.0, 1.05); ax.legend()
        ax.set_title("Per-Region IoU vs Manual GT", color="white")
    else:
        ax.text(0.5, 0.5, "Ready for manual annotation\n(No annotated region IoUs yet)", ha="center", va="center", color="white", fontsize=12)
        ax.set_axis_off()
    fig.tight_layout(); fig.savefig(str(out_dir / "regional_boundary_quality_810b.png"), dpi=130, facecolor=fig.get_facecolor()); plt.close(fig)
