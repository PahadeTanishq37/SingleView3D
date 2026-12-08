"""Unit tests for Phase 8.10B manual boundary annotation, UI state & independent evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from singleview3d.geometry.boundary_annotation_810b import (
    ANNOTATION_REGIONS_810B,
    LABEL_BACKGROUND,
    LABEL_FOREGROUND,
    LABEL_IGNORE,
    LABEL_UNANNOTATED,
    create_empty_annotation,
    evaluate_mask_against_annotation,
    load_annotation_bundle,
    save_annotation_bundle,
)
from singleview3d.visualization.annotation_ui_810b import ManualAnnotationUI810B


def test_annotation_save_and_load_roundtrip(tmp_path: Path) -> None:
    bundle = create_empty_annotation("sess_1", 60, 80)
    assert np.all(bundle.label_mask == LABEL_UNANNOTATED)

    bundle.label_mask[10:30, 20:50] = LABEL_FOREGROUND
    bundle.label_mask[0:10, 0:20] = LABEL_BACKGROUND
    bundle.label_mask[30:40, 20:50] = LABEL_IGNORE
    bundle.region_mask[10:30, 20:50] = ANNOTATION_REGIONS_810B.index("torso")

    lbl_p, reg_p, meta_p = save_annotation_bundle(bundle, tmp_path)
    assert lbl_p.is_file() and reg_p.is_file() and meta_p.is_file()

    reloaded = load_annotation_bundle(tmp_path, "sess_1", 60, 80)
    assert np.array_equal(reloaded.label_mask, bundle.label_mask)
    assert np.array_equal(reloaded.region_mask, bundle.region_mask)
    assert reloaded.metadata["counts"]["foreground_pixels"] == 600
    assert reloaded.metadata["counts"]["background_pixels"] == 200
    assert reloaded.metadata["counts"]["ignore_pixels"] == 300


def test_ignore_and_unannotated_pixels_excluded_from_metrics() -> None:
    bundle = create_empty_annotation("sess_2", 60, 60)
    # 100 FG pixels, 100 BG pixels, 400 IGNORE pixels
    bundle.label_mask[10:20, 10:20] = LABEL_FOREGROUND
    bundle.label_mask[30:40, 30:40] = LABEL_BACKGROUND
    bundle.label_mask[40:60, 40:60] = LABEL_IGNORE

    # Predict FG on GT FG + IGNORE + UNANNOTATED (0 FP on GT BG!)
    pred = np.zeros((60, 60), dtype=bool)
    pred[10:20, 10:20] = True
    pred[40:60, 40:60] = True  # inside IGNORE
    pred[0:5, 0:5] = True      # inside UNANNOTATED

    ev = evaluate_mask_against_annotation(pred, bundle)
    assert ev["status"] == "evaluated"
    assert ev["annotated_eval_pixels"] == 200
    assert ev["ignore_pixels"] == 400
    m = ev["metrics"]
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["iou"] == 1.0
    assert m["false_positive_bg_pixels"] == 0
    assert m["false_negative_human_pixels"] == 0


def test_unannotated_bundle_returns_ready_for_annotation() -> None:
    bundle = create_empty_annotation("sess_empty", 50, 50)
    pred = np.ones((50, 50), dtype=bool)
    ev = evaluate_mask_against_annotation(pred, bundle)
    assert ev["status"] == "ready_for_annotation"
    assert ev["metrics"] is None


def test_boundary_tolerances_and_per_region_metrics(tmp_path: Path) -> None:
    bundle = create_empty_annotation("sess_reg", 80, 80)
    # Head FG [10:30, 30:50], Head BG surrounding [5:35, 25:55] \ FG
    bundle.label_mask[5:35, 25:55] = LABEL_BACKGROUND
    bundle.label_mask[10:30, 30:50] = LABEL_FOREGROUND
    bundle.region_mask[5:35, 25:55] = ANNOTATION_REGIONS_810B.index("head_face")

    # Left foot FG [55:70, 20:35], BG [50:75, 15:40]
    bundle.label_mask[50:75, 15:40] = LABEL_BACKGROUND
    bundle.label_mask[55:70, 20:35] = LABEL_FOREGROUND
    bundle.region_mask[50:75, 15:40] = ANNOTATION_REGIONS_810B.index("left_foot")

    # Shift predicted head by 2px so tol_1px < tol_3px
    pred = np.zeros((80, 80), dtype=bool)
    pred[12:32, 30:50] = True
    pred[55:70, 20:35] = True

    save_annotation_bundle(bundle, tmp_path)
    reloaded = load_annotation_bundle(tmp_path, "sess_reg", 80, 80)
    ev1 = evaluate_mask_against_annotation(pred, reloaded, tolerances=(1, 2, 3, 5))
    ev2 = evaluate_mask_against_annotation(pred, reloaded, tolerances=(1, 2, 3, 5))
    assert ev1 == ev2

    b = ev1["metrics"]["boundary"]
    assert set(b.keys()) == {"tol_1px", "tol_2px", "tol_3px", "tol_5px"}
    assert b["tol_3px"]["f1"] >= b["tol_1px"]["f1"]

    regs = ev1["metrics"]["per_region"]
    assert "head_face" in regs and "left_foot" in regs
    assert "torso" not in regs  # unannotated region excluded
    assert regs["left_foot"]["iou"] == 1.0


def test_annotation_ui_brush_polygon_undo_redo_and_render(tmp_path: Path) -> None:
    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    depth = np.full((64, 64), 2.0, dtype=np.float32)
    m = np.zeros((64, 64), dtype=bool)
    m[16:48, 16:48] = True
    bundle = create_empty_annotation("ui_test", 64, 64)
    ui = ManualAnnotationUI810B(rgb, depth, m, m, m, m, bundle, tmp_path)

    ui._push_undo()
    ui.apply_brush(32, 32)
    assert np.count_nonzero(ui.bundle.label_mask == LABEL_FOREGROUND) > 0
    assert ui.undo() is True
    assert np.count_nonzero(ui.bundle.label_mask == LABEL_FOREGROUND) == 0
    assert ui.redo() is True
    assert np.count_nonzero(ui.bundle.label_mask == LABEL_FOREGROUND) > 0

    ui.state.polygon_pts = [(10, 10), (20, 10), (20, 20)]
    assert ui.commit_polygon() is True
    canvas = ui.render_canvas()
    assert canvas.shape == (660, 1020, 3)


def test_treat_unannotated_as_bg_still_excludes_ignore() -> None:
    bundle = create_empty_annotation("fg_only", 40, 40)
    bundle.label_mask[10:20, 10:20] = LABEL_FOREGROUND
    bundle.label_mask[25:35, 25:35] = LABEL_IGNORE
    pred = np.zeros((40, 40), dtype=bool)
    pred[10:20, 10:20] = True
    pred[25:35, 25:35] = True  # inside IGNORE, must not count as FP!
    ev = evaluate_mask_against_annotation(pred, bundle, treat_unannotated_as_bg=True)
    assert ev["status"] == "evaluated"
    assert ev["metrics"]["precision"] == 1.0
    assert ev["metrics"]["recall"] == 1.0
    assert ev["metrics"]["false_positive_bg_pixels"] == 0
