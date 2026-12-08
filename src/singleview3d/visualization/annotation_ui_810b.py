"""Phase 8.10B: Lightweight interactive OpenCV manual boundary annotation tool."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from singleview3d.geometry.boundary_annotation_810b import (
    ANNOTATION_REGIONS_810B,
    LABEL_BACKGROUND,
    LABEL_FOREGROUND,
    LABEL_IGNORE,
    LABEL_UNANNOTATED,
    AnnotationBundle810B,
    save_annotation_bundle,
)


@dataclass
class AnnotationUIState810B:
    """Mutable interactive state for manual FG/BG/IGNORE & region annotation."""

    active_layer: int = 0  # 0..6
    active_label: int = LABEL_FOREGROUND
    active_region_idx: int = 1
    tool_mode: str = "brush"  # "brush" or "polygon"
    brush_radius: int = 6
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    polygon_pts: list[tuple[int, int]] = field(default_factory=list)


class ManualAnnotationUI810B:
    """Interactive OpenCV annotator supporting zoom/pan, brush, polygon, undo/redo & save."""

    LAYER_NAMES: tuple[str, ...] = (
        "1:Captured RGB",
        "2:Original Human Mask",
        "3:Completed Mask",
        "4:Variant B Mask",
        "5:Variant E Mask",
        "6:Depth Visualization",
        "7:B vs E Disagreement",
    )

    def __init__(
        self,
        rgb_image: np.ndarray,
        depth_meters: np.ndarray,
        original_mask: np.ndarray,
        completed_mask: np.ndarray,
        variant_b_mask: np.ndarray,
        variant_e_mask: np.ndarray,
        bundle: AnnotationBundle810B,
        out_dir: Path,
    ) -> None:
        self.rgb_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        self.h, self.w = rgb_image.shape[:2]
        self.bundle = bundle
        self.out_dir = out_dir
        self.state = AnnotationUIState810B()
        self._undo_stack: list[tuple[np.ndarray, np.ndarray]] = []
        self._redo_stack: list[tuple[np.ndarray, np.ndarray]] = []
        self._drawing = False
        self._panning = False
        self._last_mouse: tuple[int, int] = (0, 0)

        # Precompute 7 reference layers (BGR uint8)
        d_clip = np.clip(depth_meters, 0.4, 3.5)
        d_u8 = np.where(depth_meters > 0, ((d_clip - 0.4) / 3.1 * 255.0), 0).astype(np.uint8)
        depth_bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
        depth_bgr[depth_meters <= 0] = [15, 15, 18]

        def _tint_mask(m: np.ndarray, bgr: tuple[int, int, int]) -> np.ndarray:
            out = (self.rgb_bgr.astype(np.float32) * 0.55).astype(np.uint8)
            out[m] = np.clip(out[m].astype(np.float32) * 0.4 + np.array(bgr, np.float32) * 0.6, 0, 255).astype(np.uint8)
            return out

        disagree = (self.rgb_bgr.astype(np.float32) * 0.45).astype(np.uint8)
        disagree[variant_b_mask & (~variant_e_mask)] = [40, 140, 255]  # Orange BGR = B only
        disagree[(~variant_b_mask) & variant_e_mask] = [255, 200, 50]  # Cyan BGR = E only

        self.layers: tuple[np.ndarray, ...] = (
            self.rgb_bgr,
            _tint_mask(original_mask, (90, 210, 90)),
            _tint_mask(completed_mask, (210, 180, 70)),
            _tint_mask(variant_b_mask, (40, 150, 240)),
            _tint_mask(variant_e_mask, (80, 230, 120)),
            depth_bgr,
            disagree,
        )

    def _push_undo(self) -> None:
        self._undo_stack.append((self.bundle.label_mask.copy(), self.bundle.region_mask.copy()))
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append((self.bundle.label_mask.copy(), self.bundle.region_mask.copy()))
        lbl, reg = self._undo_stack.pop()
        self.bundle.label_mask[:] = lbl
        self.bundle.region_mask[:] = reg
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append((self.bundle.label_mask.copy(), self.bundle.region_mask.copy()))
        lbl, reg = self._redo_stack.pop()
        self.bundle.label_mask[:] = lbl
        self.bundle.region_mask[:] = reg
        return True

    def apply_brush(self, ix: int, iy: int) -> None:
        r = int(max(1, self.state.brush_radius))
        cv2.circle(self.bundle.label_mask, (ix, iy), r, int(self.state.active_label), thickness=-1)
        if self.state.active_label != LABEL_UNANNOTATED:
            cv2.circle(self.bundle.region_mask, (ix, iy), r, int(self.state.active_region_idx), thickness=-1)
        else:
            cv2.circle(self.bundle.region_mask, (ix, iy), r, 0, thickness=-1)

    def commit_polygon(self) -> bool:
        if len(self.state.polygon_pts) < 3:
            self.state.polygon_pts.clear()
            return False
        self._push_undo()
        pts = np.asarray(self.state.polygon_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(self.bundle.label_mask, [pts], int(self.state.active_label))
        reg_val = int(self.state.active_region_idx) if self.state.active_label != LABEL_UNANNOTATED else 0
        cv2.fillPoly(self.bundle.region_mask, [pts], reg_val)
        self.state.polygon_pts.clear()
        return True

    def _screen_to_image(self, sx: int, sy: int, disp_w: int = 1020, disp_h: int = 620) -> tuple[int, int]:
        scale = min(disp_w / self.w, disp_h / self.h) * self.state.zoom
        ox = (disp_w - self.w * scale) * 0.5 + self.state.pan_x
        oy = (disp_h - self.h * scale) * 0.5 + self.state.pan_y
        ix = int(np.clip(round((sx - ox) / max(scale, 1e-4)), 0, self.w - 1))
        iy = int(np.clip(round((sy - oy) / max(scale, 1e-4)), 0, self.h - 1))
        return ix, iy

    def render_canvas(self, disp_w: int = 1020, disp_h: int = 660) -> np.ndarray:
        base = self.layers[self.state.active_layer].copy()
        lbl = self.bundle.label_mask
        overlay = base.copy()
        overlay[lbl == LABEL_FOREGROUND] = [60, 210, 80]
        overlay[lbl == LABEL_BACKGROUND] = [60, 60, 235]
        overlay[lbl == LABEL_IGNORE] = [40, 210, 240]
        blended = cv2.addWeighted(base, 0.58, overlay, 0.42, 0)
        # Keep unannotated pixels clearly dimmed slightly or crisp base
        unann = lbl == LABEL_UNANNOTATED
        blended[unann] = base[unann]

        for pt in self.state.polygon_pts:
            cv2.circle(blended, pt, 3, (0, 255, 255), -1)
        if len(self.state.polygon_pts) >= 2:
            cv2.polylines(blended, [np.asarray(self.state.polygon_pts, np.int32)], False, (0, 255, 255), 1)

        view_h = disp_h - 42
        canvas = np.full((disp_h, disp_w, 3), 24, dtype=np.uint8)
        scale = min(disp_w / self.w, view_h / self.h) * self.state.zoom
        ox = int((disp_w - self.w * scale) * 0.5 + self.state.pan_x)
        oy = int((view_h - self.h * scale) * 0.5 + self.state.pan_y)
        M = np.float32([[scale, 0, ox], [0, scale, oy]])
        canvas[:view_h] = cv2.warpAffine(blended, M, (disp_w, view_h), flags=cv2.INTER_NEAREST)

        lbl_names = {0: "ERASE", 1: "FG", 2: "BG", 3: "IGNORE"}
        reg_name = ANNOTATION_REGIONS_810B[self.state.active_region_idx]
        hud = (
            f"{self.LAYER_NAMES[self.state.active_layer]} | Tool:{self.state.tool_mode}(r={self.state.brush_radius}) "
            f"| Label:{lbl_names[self.state.active_label]} | Region:{reg_name} | "
            f"[1-7]Layer [F/G/I/E]Label [B/P]Tool [N/M]Reg [U/R]Undo/Redo [S]Save [Q]Quit"
        )
        cv2.putText(canvas, hud[:128], (10, disp_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1)
        return canvas

    def launch(self) -> None:
        """Open interactive OpenCV annotation window."""
        win_name = f"Phase 8.10B Manual Annotator - {self.bundle.session_id}"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1020, 660)

        def _on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
            if event == cv2.EVENT_MOUSEWHEEL:
                self.state.zoom = float(np.clip(self.state.zoom * (1.15 if flags > 0 else 0.87), 0.5, 8.0))
                return
            if event == cv2.EVENT_RBUTTONDOWN or event == cv2.EVENT_MBUTTONDOWN:
                self._panning = True
                self._last_mouse = (x, y)
                return
            if event == cv2.EVENT_RBUTTONUP or event == cv2.EVENT_MBUTTONUP:
                self._panning = False
                return
            if event == cv2.EVENT_MOUSEMOVE and self._panning:
                self.state.pan_x += x - self._last_mouse[0]
                self.state.pan_y += y - self._last_mouse[1]
                self._last_mouse = (x, y)
                return

            ix, iy = self._screen_to_image(x, y)
            if self.state.tool_mode == "brush":
                if event == cv2.EVENT_LBUTTONDOWN:
                    self._push_undo()
                    self._drawing = True
                    self.apply_brush(ix, iy)
                elif event == cv2.EVENT_MOUSEMOVE and self._drawing:
                    self.apply_brush(ix, iy)
                elif event == cv2.EVENT_LBUTTONUP:
                    self._drawing = False
            elif self.state.tool_mode == "polygon":
                if event == cv2.EVENT_LBUTTONDOWN:
                    self.state.polygon_pts.append((ix, iy))
                elif event == cv2.EVENT_LBUTTONDBLCLK:
                    self.commit_polygon()

        cv2.setMouseCallback(win_name, _on_mouse)
        while True:
            cv2.imshow(win_name, self.render_canvas())
            k = cv2.waitKey(20) & 0xFF
            if k in (ord("q"), 27):
                break
            elif ord("1") <= k <= ord("7"):
                self.state.active_layer = k - ord("1")
            elif k == ord("f"):
                self.state.active_label = LABEL_FOREGROUND
            elif k == ord("g"):
                self.state.active_label = LABEL_BACKGROUND
            elif k == ord("i"):
                self.state.active_label = LABEL_IGNORE
            elif k == ord("e"):
                self.state.active_label = LABEL_UNANNOTATED
            elif k == ord("b"):
                self.state.tool_mode = "brush"
            elif k == ord("p"):
                self.state.tool_mode = "polygon"
            elif k in (13, 10) and self.state.tool_mode == "polygon":
                self.commit_polygon()
            elif k == ord("["):
                self.state.brush_radius = max(1, self.state.brush_radius - 1)
            elif k == ord("]"):
                self.state.brush_radius = min(40, self.state.brush_radius + 1)
            elif k == ord("n"):
                self.state.active_region_idx = (self.state.active_region_idx + 1) % len(ANNOTATION_REGIONS_810B)
            elif k == ord("m"):
                self.state.active_region_idx = (self.state.active_region_idx - 1) % len(ANNOTATION_REGIONS_810B)
            elif k == ord("u"):
                self.undo()
            elif k == ord("r"):
                self.redo()
            elif k == ord("s"):
                save_annotation_bundle(self.bundle, self.out_dir)
        cv2.destroyWindow(win_name)
